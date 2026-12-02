// kmc_engine_v32_fast.cpp
// A faster thermal readout for the welded codes: the same Markov chain and the same four decoders
// as kmc_engine_v19_decoders.cpp, with less work per flip and no work past the point where a
// lifetime is decided.
//
// Reuses kmc_engine_v19_decoders.cpp verbatim (its `main` is renamed, as kmc_engine_v27_trace.cpp
// does) and adds these modes:
//
//   kmc_engine_v32 fast_readout       <file.code> <beta> <trials> <seed_off> <log10 t0> <log10 t1>
//                                     <n_grid> <max_flips> <threads> [p_stop] [k_stop]
//   kmc_engine_v32 fast_joint_readout <X_err.code> <Z_err.code> <the same arguments from beta on>
//   kmc_engine_v32 lockstep_readout, lockstep_joint_readout       the V19 sampler in the same harness
//   kmc_engine_v32 fast_nopair_readout, fast_nopair_joint_readout the fast sampler without its shortcut
//   kmc_engine_v32 <any of these with _selftest for _readout>     also rebuilds the state from the error
//                                     at every decoded grid time and checks every correction's syndrome
//
// All of them run the trajectories of a call side by side, one grid time at a time ("lockstep"),
// and differ only in the sampler that moves a trajectory between grid times.
//
// The stopping rule. After every grid time the engine counts, for each of the four decoders, the
// trajectories that decode correctly there (a trajectory out of flip budget counts as failed, as
// in every parser). Once all four counts are at most `p_stop * trials` at `k_stop` grid times in
// a row, the call ends: later grid times get the character `S` in every trajectory that still had
// budget. `S` means "not simulated". Up to the stop every trajectory is exactly what it would have
// been without the rule, so a lifetime read off before the stop (`t_0.80` with p_stop = 0.5: the
// curve has fallen from 0.80 to 0.50 before anything is cut) and its bootstrap interval do not
// depend on it: a resampled curve of 64 trajectories is still at 0.80 where the sample is at
// 0.50 about once in a million draws. `k_stop = 0` switches the rule off. Defaults: p_stop = 0.5,
// k_stop = 1. On a grid of four points per decade the last interval holds 44% of the simulated
// time, so each further grid time asked for (k_stop = 2, to see more of the curve's tail) nearly
// doubles the cost. The rule sees only the trajectories of its own call, so a whole arm should
// be one call (64 trajectories of one error type, or 64 + 64 of both, fit one 104-core node).
//
// Joint calls. A `_joint_` mode takes both error types of one code and prints two lines, the
// first file's first. The trajectories are those of the two single calls (same seeds). The rule
// is applied to the curve the parsers use for the code's lifetime, the product of the two pass
// fractions: the call ends once p_X * p_Z <= p_stop for all four decoders at `k_stop` grid times
// in a row. This stops the longer-lived error type as soon as the shorter-lived one has decided
// the lifetime, which is most of the saving on an unbalanced code. A parser has to treat `S`
// there as it treats `C`: the combined lifetime is measured, but the lifetime of the error type
// that had not crossed 0.80 by the stop is only a lower bound. (After a single call `S` can be
// read as a failure, because that error type's own curve is below p_stop before anything is cut.)
// A self-dual code has two identical files; give it a single call.
//
// `lockstep_readout` moves trajectories with the V19 sampler, copied here statement for statement:
// same seeds, same order of RNG calls, same bucket moves. With the rule off its `bits_*` strings
// equal those of `paired_readout` byte for byte, and with the rule on they equal them up to the
// stop. It exists to check the lockstep harness and the rule against committed log lines. Build
// it with `-ffp-contract=off`: a fused multiply-add in the rate sum would change the last bit of
// the total rate and with it the trajectory.
//
// `fast_readout` moves trajectories with a different sampler for the same chain (heat-bath rates
// 1 / (1 + exp(beta * dE)), dE = change in the number of violated checks):
//   * A qubit's rate depends only on its number of checks `deg` and on how many of them are
//     violated, `nv`: dE = deg - 2 nv. Qubits with nv = 0 ("bulk") are never moved between lists.
//     They are proposed from fixed per-degree lists at their vacuum rate; a proposal that lands
//     on a qubit with nv > 0 is a null event (time advances, nothing flips). Qubits with nv > 0
//     ("active") sit in one bucket per value of dE and are proposed at their true rate. This is
//     uniformization: the flip rate of every qubit is exactly the heat-bath rate.
//   * A flip updates each neighbouring qubit once. For every qubit the engine stores its distinct
//     neighbours with a bit mask of the checks they share, so the change of a neighbour's `nv`
//     is two popcounts. (V19 moves a neighbour between buckets once per shared check, and moves
//     the roughly 40 neighbours of a nucleation in and out of an N-entry bucket.)
//   * A flip that raises the energy and is undone by the very next event is not carried out
//     (see `CoreFastT`). `fast_nopair_readout` is the same sampler without this step.
// Its random stream differs from V19's, so its trajectories are different samples of the same
// process: it is checked statistically, not bit for bit (`slurm_v32_engine_tests.sh` and
// `src/parse_v32_engine_tests.py`). The list of violated checks handed to the decoders is
// maintained exactly as in V19. A pair of flips that is skipped counts as two flips towards
// `max_flips` and `mean_flips`, so flip budgets mean what they meant in V19.
//
// Output: one line per error type, `FAST_READOUT`, `FAST_NOPAIR_READOUT` or `LOCKSTEP_READOUT`,
// with the fields of `PAIRED_READOUT` up to and including `bits_bposd=`, then
//   stop=<p_stop>:<k_stop> stopped_at=<grid index of the last simulated time, -1 if not stopped>
//   joint=<1|2>/2          only in a joint call
//   max_flips=<budget> events=<events drawn, summed> nulls=<null events, summed>
//   tE=[[E,time],...]   time spent at each number E of violated checks, summed over trajectories
// Wall time, time per flip and the split between moving and reading out go to stderr.
//
// All other modes are forwarded to the V19 `main` unchanged.
//
//   g++ -O3 -std=c++20 -pthread -march=x86-64-v3 -ffp-contract=off kmc_engine_v32_fast.cpp -o kmc_engine_v32

#define main kmc_engine_v19_main
#include "kmc_engine_v19_decoders.cpp"
#undef main

#include <barrier>
#include <cstdio>
#include <cstring>

namespace v32 {

constexpr int E_HIST = 512;        // energies above this share the last bin of `tE`
enum class Status { REACHED, CAPPED };

inline uint64_t v19_seed(const Code& code, double beta, int g_tr) {
    return 887766551ULL + 104729ULL * (uint64_t)(g_tr + 1) + (uint64_t)(beta * 1000)
           + (uint64_t)code.N * 97ULL + (uint64_t)code.K * 1000003ULL + (uint64_t)code.M_stab * 37ULL;
}

// =========================================================================================
// The V19 sampler as a stepper (statement-for-statement copy of the `paired_readout` loop body)
// =========================================================================================
struct TablesV19 {
    int max_dE10 = 0, nb_tot = 0;
    std::vector<double> rates;
    TablesV19(const Code& code, double beta) {
        for (int q = 0; q < code.N; ++q) {
            int s = 0;
            for (int c : code.q_to_checks[q]) s += code.j_tenths[c];
            max_dE10 = std::max(max_dE10, s);
        }
        nb_tot = 2 * max_dE10 + 1;
        rates.assign(nb_tot, 0.0);
        for (int b = 0; b < nb_tot; ++b) {
            double dE = 0.1 * (double)(b - max_dE10);
            rates[b] = 1.0 / (1.0 + std::exp(beta * dE));
        }
    }
};

struct CoreV19 {
    static constexpr uint64_t SEED_SALT = 0ULL;
    const Code& code;
    const TablesV19& T;
    std::uniform_real_distribution<double> uni{0.0, 1.0};
    std::exponential_distribution<double> exp_d{1.0};
    std::mt19937_64 rng;
    std::vector<uint8_t> e, in_dirty_e, s;
    std::vector<int> q_b, q_p, act, pos_act, dirty_e;
    std::vector<std::vector<int>> buckets;
    std::vector<double> Q_cum, tE;
    double t = 0.0, t_next = 0.0, Qt = 0.0;
    bool pending = false;
    int64_t flips = 0, events = 0, nulls = 0, repeats = 0;
    int last_q = -1;

    CoreV19(const Code& c, const TablesV19& tb)
        : code(c), T(tb), e(c.N, 0), in_dirty_e(c.N, 0), s(c.M_check, 0), q_b(c.N, 0), q_p(c.N, 0),
          pos_act(c.M_check, -1), buckets(tb.nb_tot), Q_cum(tb.nb_tot, 0.0), tE(E_HIST, 0.0) {}

    void reset(uint64_t seed) {
        rng.seed(seed);
        for (int q : dirty_e) { e[q] = 0; in_dirty_e[q] = 0; } dirty_e.clear();
        for (int c : act) { s[c] = 0; pos_act[c] = -1; } act.clear();
        for (auto& bk : buckets) bk.clear();
        for (int q = 0; q < code.N; ++q) {
            int dE10 = 0;
            for (int c : code.q_to_checks[q]) dE10 += code.j_tenths[c];
            int rb = dE10 + T.max_dE10;
            q_b[q] = rb; q_p[q] = (int)buckets[rb].size(); buckets[rb].push_back(q);
        }
        t = 0.0; pending = false; flips = events = nulls = repeats = 0; last_q = -1;
        std::fill(tE.begin(), tE.end(), 0.0);
    }

    inline void set_b(int q, int new_b) {
        int old_b = q_b[q];
        if (old_b == new_b) return;
        int p = q_p[q], lq = buckets[old_b].back();
        buckets[old_b][p] = lq; q_p[lq] = p; buckets[old_b].pop_back();
        q_b[q] = new_b; q_p[q] = (int)buckets[new_b].size(); buckets[new_b].push_back(q);
    }
    inline void tog_c(int c) {
        if (!s[c]) { s[c] = 1; pos_act[c] = (int)act.size(); act.push_back(c); }
        else {
            s[c] = 0; int p = pos_act[c], lc = act.back();
            act[p] = lc; pos_act[lc] = p; act.pop_back(); pos_act[c] = -1;
        }
    }

    // Runs until the state at `t_target` is known (the next event lies at or after it) or the flip
    // budget is spent. The drawn waiting time is kept across calls, as in the V19 loop.
    Status advance(double t_target, int64_t max_flips) {
        const int nb_tot = T.nb_tot;
        const std::vector<double>& rates = T.rates;
        while (true) {
            if (!pending) {
                if (flips >= max_flips) return Status::CAPPED;
                double Qs = 0.0;
                for (int b = 0; b < nb_tot; ++b) { Qs += rates[b] * (double)buckets[b].size(); Q_cum[b] = Qs; }
                Qt = Qs;
                double dt = exp_d(rng) / Qt;
                t_next = t + dt;
                pending = true;
            }
            if (t_target <= t_next) return Status::REACHED;
            tE[std::min((int)act.size(), E_HIST - 1)] += t_next - t;
            t = t_next; pending = false; ++events;
            double r = uni(rng) * Qt;
            int cb = (int)(std::lower_bound(Q_cum.begin(), Q_cum.end(), r) - Q_cum.begin());
            if (cb >= nb_tot) cb = nb_tot - 1;
            while (buckets[cb].empty() && cb > 0) --cb;
            while (buckets[cb].empty() && cb < nb_tot - 1) ++cb;

            int q = buckets[cb][rng() % buckets[cb].size()];
            repeats += (q == last_q); last_q = (q == last_q) ? -1 : q;
            if (!in_dirty_e[q]) { in_dirty_e[q] = 1; dirty_e.push_back(q); }
            e[q] ^= 1; ++flips;
            for (int c : code.q_to_checks[q]) {
                uint8_t was = s[c];
                tog_c(c);
                int db = (was ? +2 : -2) * code.j_tenths[c];
                for (int q2 : code.checks[c]) set_b(q2, q_b[q2] + db);
            }
        }
    }

    bool self_check() const { return true; }
};

// =========================================================================================
// The fast sampler: fixed bulk lists with null events, active buckets, one update per neighbour
// =========================================================================================
struct TablesFast {
    struct Nb { uint32_t q, mask; };
    int N = 0, maxdeg = 0, nclass = 0;
    std::vector<int> qc_off, qc, nb_off;
    std::vector<uint8_t> deg;
    std::vector<Nb> nb;
    std::vector<std::vector<int>> by_deg;   // qubits by number of checks (never changes)
    std::vector<double> rate;               // rate[dE + maxdeg], dE = -maxdeg .. maxdeg
    std::vector<double> st_cum;             // running sum of rate(+d) * |by_deg[d]|
    double Q_static = 0.0;

    TablesFast(const Code& code, double beta) {
        N = code.N; maxdeg = code.max_q_deg; nclass = 2 * maxdeg + 1;
        if (maxdeg > 32) { std::cerr << "fast_readout needs at most 32 checks per qubit\n"; std::exit(1); }
        for (int c = 0; c < code.M_check; ++c) {
            if (code.j_tenths[c] != 10) { std::cerr << "fast_readout needs unit couplings\n"; std::exit(1); }
        }
        qc_off.assign(N + 1, 0); deg.assign(N, 0);
        for (int q = 0; q < N; ++q) {
            deg[q] = (uint8_t)code.q_to_checks[q].size();
            qc_off[q + 1] = qc_off[q] + (int)code.q_to_checks[q].size();
        }
        qc.resize(qc_off[N]);
        for (int q = 0; q < N; ++q) std::copy(code.q_to_checks[q].begin(), code.q_to_checks[q].end(), qc.begin() + qc_off[q]);

        rate.assign(nclass, 0.0);
        for (int b = 0; b < nclass; ++b) rate[b] = 1.0 / (1.0 + std::exp(beta * (double)(b - maxdeg)));
        by_deg.resize(maxdeg + 1);
        for (int q = 0; q < N; ++q) by_deg[deg[q]].push_back(q);
        st_cum.assign(maxdeg + 1, 0.0);
        double cum = 0.0;
        for (int d = 0; d <= maxdeg; ++d) { cum += rate[d + maxdeg] * (double)by_deg[d].size(); st_cum[d] = cum; }
        Q_static = cum;

        // distinct neighbours of q, each with the mask of q's checks that contain it
        nb_off.assign(N + 1, 0);
        std::vector<uint32_t> mask(N, 0);
        std::vector<int> touched;
        for (int q = 0; q < N; ++q) {
            touched.clear();
            const auto& cs = code.q_to_checks[q];
            for (size_t i = 0; i < cs.size(); ++i) {
                for (int q2 : code.checks[cs[i]]) {
                    if (q2 == q) continue;
                    if (!mask[q2]) touched.push_back(q2);
                    mask[q2] |= (1u << i);
                }
            }
            for (int q2 : touched) { nb.push_back({(uint32_t)q2, mask[q2]}); mask[q2] = 0; }
            nb_off[q + 1] = (int)nb.size();
        }
    }
};

// PAIRS = true adds the there-and-back shortcut. When the chosen flip raises the energy, the
// sampler first asks whether the next event would be the same qubit flipping back, which it
// decides from the total rate after the flip (a read-only pass over the neighbours). If so, both
// flips are skipped: the clock advances by the two waiting times and nothing else changes. If a
// grid time falls inside the stay in the excited state, the first flip is done for real and the
// return flip is kept as the pending event, so the readout sees the excited state. If not, the
// flip is done and the next event is drawn from all others (the return flip is excluded, by
// rejection). This is the same chain: the outcome "flips straight back" has exactly its
// probability rate(back) / total rate, and the two branches are exactly its two conditionals.
template <bool PAIRS>
struct CoreFastT {
    static constexpr uint64_t SEED_SALT = PAIRS ? 0x9E3779B97F4A7C15ULL : 0xC2B2AE3D27D4EB4FULL;   // not the V19 streams
    struct QS { int32_t bpos; uint8_t nv, deg; uint16_t pad; };   // one cache line per neighbour update
    const Code& code;
    const TablesFast& T;
    std::uniform_real_distribution<double> uni{0.0, 1.0};
    std::exponential_distribution<double> exp_d{1.0};
    std::mt19937_64 rng;
    std::vector<uint8_t> e, in_dirty_e, s;
    std::vector<QS> qs;
    std::vector<int> act, pos_act, dirty_e;
    std::vector<std::vector<int>> bucket;   // active qubits (nv > 0) by dE + maxdeg
    std::vector<double> tE;
    double t = 0.0, t_next = 0.0, Qtot = 0.0;
    bool pending = false;
    int excl_q = -1;                        // the next event is known not to be a flip of this qubit
    int forced_q = -1;                      // the pending event is the return flip of this qubit
    int last_q = -1;
    int64_t flips = 0, events = 0, nulls = 0, repeats = 0;

    CoreFastT(const Code& c, const TablesFast& tb)
        : code(c), T(tb), e(c.N, 0), in_dirty_e(c.N, 0), s(c.M_check, 0), qs(c.N),
          pos_act(c.M_check, -1), bucket(tb.nclass), tE(E_HIST, 0.0) {
        for (int q = 0; q < c.N; ++q) qs[q] = QS{-1, 0, tb.deg[q], 0};
    }

    void reset(uint64_t seed) {
        rng.seed(seed);
        for (int q : dirty_e) { e[q] = 0; in_dirty_e[q] = 0; } dirty_e.clear();
        for (int c : act) { s[c] = 0; pos_act[c] = -1; } act.clear();
        for (auto& bk : bucket) { for (int q : bk) { qs[q].nv = 0; qs[q].bpos = -1; } bk.clear(); }
        t = 0.0; pending = false; excl_q = forced_q = last_q = -1;
        flips = events = nulls = repeats = 0;
        std::fill(tE.begin(), tE.end(), 0.0);
    }

    inline void set_nv(int q, int nv_new) {
        QS& x = qs[q];
        const int nv_old = x.nv, base = (int)x.deg + T.maxdeg;
        if (nv_old) {
            std::vector<int>& B = bucket[base - 2 * nv_old];
            const int p = x.bpos, lq = B.back();
            B[p] = lq; qs[lq].bpos = p; B.pop_back();
        }
        if (nv_new) {
            std::vector<int>& B = bucket[base - 2 * nv_new];
            x.bpos = (int)B.size(); B.push_back(q);
        }
        x.nv = (uint8_t)nv_new;
    }

    inline void flip(int q) {
        if (!in_dirty_e[q]) { in_dirty_e[q] = 1; dirty_e.push_back(q); }
        e[q] ^= 1; ++flips;
        const int o = T.qc_off[q], d = T.deg[q];
        uint32_t was = 0;
        for (int i = 0; i < d; ++i) {              // the violated-check list, exactly as V19's tog_c
            const int c = T.qc[o + i];
            if (!s[c]) { s[c] = 1; pos_act[c] = (int)act.size(); act.push_back(c); }
            else {
                was |= (1u << i);
                s[c] = 0; int p = pos_act[c], lc = act.back();
                act[p] = lc; pos_act[lc] = p; act.pop_back(); pos_act[c] = -1;
            }
        }
        set_nv(q, d - (int)qs[q].nv);
        const TablesFast::Nb* p = T.nb.data() + T.nb_off[q];
        const TablesFast::Nb* const pe = T.nb.data() + T.nb_off[q + 1];
        for (; p != pe; ++p) {
            const int delta = __builtin_popcount(p->mask) - 2 * __builtin_popcount(p->mask & was);
            if (delta) set_nv((int)p->q, (int)qs[p->q].nv + delta);
        }
    }

    inline double active_rate() const {
        const double* rate = T.rate.data();
        double qa = 0.0;
        for (int b = 0; b < T.nclass; ++b) qa += rate[b] * (double)bucket[b].size();
        return qa;
    }

    // Change of the total rate if q (which has nv < deg / 2) were flipped. Reads only.
    inline double rate_change(int q) const {
        const double* rate = T.rate.data();
        const int o = T.qc_off[q], d = T.deg[q], md = T.maxdeg;
        uint32_t was = 0;
        for (int i = 0; i < d; ++i) was |= (uint32_t)s[T.qc[o + i]] << i;
        const int nv0 = qs[q].nv, nv1 = d - nv0;
        double dq = rate[d - 2 * nv1 + md];
        if (nv0) dq -= rate[d - 2 * nv0 + md];
        const TablesFast::Nb* p = T.nb.data() + T.nb_off[q];
        const TablesFast::Nb* const pe = T.nb.data() + T.nb_off[q + 1];
        for (; p != pe; ++p) {
            const int delta = __builtin_popcount(p->mask) - 2 * __builtin_popcount(p->mask & was);
            if (!delta) continue;
            const QS x = qs[p->q];
            const int base = (int)x.deg + md, n0 = x.nv, n1 = n0 + delta;
            if (n0) dq -= rate[base - 2 * n0];
            if (n1) dq += rate[base - 2 * n1];
        }
        return dq;
    }

    // One proposal from the current rates: a qubit to flip, or -1 for a null event.
    inline int propose() {
        double u = uni(rng) * Qtot;
        if (u < T.Q_static) {                   // bulk proposal at the vacuum rate
            int d = 0;
            while (d < T.maxdeg && T.st_cum[d] <= u) ++d;
            while (T.by_deg[d].empty() && d > 0) --d;
            const std::vector<int>& L = T.by_deg[d];
            const int q = L[rng() % L.size()];
            return qs[q].nv ? -1 : q;           // an active qubit: its flips come from its bucket
        }
        u -= T.Q_static;                        // active proposal at the true rate
        const double* rate = T.rate.data();
        const int nc = T.nclass;
        int b = 0;
        double c = 0.0;
        for (; b < nc; ++b) { c += rate[b] * (double)bucket[b].size(); if (u < c) break; }
        if (b >= nc) b = nc - 1;
        while (bucket[b].empty() && b > 0) --b;
        if (bucket[b].empty()) return -1;
        return bucket[b][rng() % bucket[b].size()];
    }

    Status advance(double t_target, int64_t max_flips) {
        const double* rate = T.rate.data();
        while (true) {
            if (!pending) {
                if (flips >= max_flips) return Status::CAPPED;
                Qtot = T.Q_static + active_rate();
                t_next = t + exp_d(rng) / Qtot;
                pending = true;
            }
            if (t_target <= t_next) return Status::REACHED;
            tE[std::min((int)act.size(), E_HIST - 1)] += t_next - t;
            t = t_next; pending = false; ++events;
            if (forced_q >= 0) { const int q = forced_q; forced_q = -1; flip(q); continue; }
            int q;
            do { q = propose(); } while (q >= 0 && q == excl_q);
            excl_q = -1;
            if (q < 0) { ++nulls; continue; }
            __builtin_prefetch(T.nb.data() + T.nb_off[q]);
            __builtin_prefetch((const char*)(T.nb.data() + T.nb_off[q]) + 64);
            __builtin_prefetch((const char*)(T.nb.data() + T.nb_off[q]) + 128);
            __builtin_prefetch(T.qc.data() + T.qc_off[q]);
            if (PAIRS) {
                const int dE = (int)qs[q].deg - 2 * (int)qs[q].nv;
                if (dE > 0) {
                    const double Q2 = Qtot + rate_change(q);
                    const double dt2 = exp_d(rng) / Q2;
                    if (uni(rng) * Q2 < rate[T.maxdeg - dE]) {     // the next event undoes this flip
                        const double t2 = t + dt2;
                        if (t_target <= t2) {                        // a grid time inside the stay: flip for real
                            flip(q);
                            forced_q = q; t_next = t2; pending = true;
                            continue;
                        }
                        tE[std::min((int)act.size() + dE, E_HIST - 1)] += dt2;
                        t = t2; flips += 2; ++events; ++repeats;
                        continue;
                    }
                    flip(q);                                         // it stays: the next event is any other one
                    excl_q = q;
                    Qtot = T.Q_static + active_rate();
                    t_next = t + dt2; pending = true;
                    continue;
                }
            } else {
                repeats += (q == last_q); last_q = (q == last_q) ? -1 : q;
            }
            flip(q);
        }
    }

    // Recomputes `nv`, the buckets and the violated-check list from `e` alone.
    bool self_check() const {
        std::vector<uint8_t> s2(code.M_check, 0);
        for (int q = 0; q < code.N; ++q) if (e[q]) for (int c : code.q_to_checks[q]) s2[c] ^= 1;
        if (s2 != s) return false;
        int n_act = 0;
        for (int c = 0; c < code.M_check; ++c) {
            n_act += s[c];
            if (s[c] ? (pos_act[c] < 0 || act[pos_act[c]] != c) : pos_act[c] != -1) return false;
        }
        if (n_act != (int)act.size()) return false;
        size_t in_buckets = 0, active = 0;
        for (int q = 0; q < code.N; ++q) {
            int v = 0;
            for (int c : code.q_to_checks[q]) v += s[c];
            if (v != qs[q].nv || qs[q].deg != T.deg[q]) return false;
            if (v) {
                ++active;
                const std::vector<int>& B = bucket[(int)T.deg[q] - 2 * v + T.maxdeg];
                if (qs[q].bpos < 0 || qs[q].bpos >= (int)B.size() || B[qs[q].bpos] != q) return false;
            }
        }
        for (const auto& B : bucket) in_buckets += B.size();
        return in_buckets == active;
    }
};
using CoreFast = CoreFastT<true>;
using CoreFastNoPairs = CoreFastT<false>;

// =========================================================================================
// Lockstep harness: all trajectories of a call advance one grid time at a time
// =========================================================================================
struct Decoders {
    FastDecoderUF uf, cool, hier, stage;
    BPOSDDecoder bp;
    std::vector<uint8_t> c_uf, c_cool, c_hier, c_stage, c_bp;
    explicit Decoders(const Code& c)
        : uf(c), cool(c), hier(c), stage(c), bp(c),
          c_uf(c.N, 0), c_cool(c.N, 0), c_hier(c.N, 0), c_stage(c.N, 0), c_bp(c.N, 0) {}
};

struct Rec {
    std::string bits[4];                 // uf, cool, hier, bposd
    bool crossed[4] = {false, false, false, false};
    char last[4] = {'C', 'C', 'C', 'C'};
    int64_t last_events = -1;
    bool alive = true;                   // false once the flip budget is spent
};

inline bool is_pass(char ch) { return ch == '1' || ch == '2'; }

// The readout of V19 at one grid time: same decoder calls in the same order, same characters.
template <class Core>
void snapshot(const Code& code, const Core& core, Decoders& D, Rec& r, bool verify_syn, std::atomic<int>& bad_syn) {
    bool err[4] = {false, false, false, false};
    const bool is_zero_syn = core.act.empty();
    bool cooled_zero = true;
    if (is_zero_syn) {
        const bool raw = code.has_logical_error_raw(core.e);
        err[0] = err[1] = err[2] = err[3] = raw;
    } else {
        D.uf.decode_uf(core.act, core.s, D.c_uf);
        err[0] = code.has_logical_error(core.e, D.c_uf);
        D.cool.decode_cool_uf(core.act, D.c_cool, cooled_zero);
        err[1] = code.has_logical_error(core.e, D.c_cool);
        D.hier.decode_hier_uf(core.act, D.stage, D.c_stage, D.c_hier);
        err[2] = code.has_logical_error(core.e, D.c_hier);
        D.bp.decode_bposd(core.act, core.s, D.c_bp);
        err[3] = code.has_logical_error(core.e, D.c_bp);
        if (verify_syn) {
            if (!code.check_syndrome_match(core.s, D.c_uf))   { std::cerr << "BAD_UF\n"; bad_syn.fetch_add(1); }
            if (!code.check_syndrome_match(core.s, D.c_cool)) { std::cerr << "BAD_COOL\n"; bad_syn.fetch_add(1); }
            if (!code.check_syndrome_match(core.s, D.c_hier)) { std::cerr << "BAD_HIER\n"; bad_syn.fetch_add(1); }
            if (!code.check_syndrome_match(core.s, D.c_bp))   { std::cerr << "BAD_BPOSD\n"; bad_syn.fetch_add(1); }
        }
    }
    for (int d = 0; d < 4; ++d) {
        if (err[d]) r.crossed[d] = true;
        if (!err[d]) r.last[d] = r.crossed[d] ? '1' : '2';
        else r.last[d] = is_zero_syn ? 'G' : ((cooled_zero && err[1]) ? 'Q' : '0');
    }
}

// `codes` holds one error type, or both of one code ("joint"). Trajectory j belongs to error type
// j % S and has trajectory index seed_offset + j / S, so each error type gets exactly the seeds
// of its own single call.
template <class Core, class Tables>
void run_lockstep(const char* label, const std::vector<const Code*>& codes, double beta, int num_trials, int seed_offset,
                  double log10_tmin, double log10_tmax, int num_grid, int64_t max_flips, int num_threads,
                  double p_stop, int k_stop, bool check_mode) {
    const auto wall0 = std::chrono::steady_clock::now();
    const int S = (int)codes.size();
    std::vector<std::unique_ptr<Tables>> tables;
    for (const Code* c : codes) tables.push_back(std::make_unique<Tables>(*c, beta));

    std::vector<double> t_grid(num_grid, 0.0);
    for (int g = 0; g < num_grid; ++g) {
        double lg = (num_grid == 1) ? log10_tmin
                                    : (log10_tmin + (log10_tmax - log10_tmin) * (double)g / (double)(num_grid - 1));
        t_grid[g] = std::pow(10.0, lg);
    }

    const int total = S * num_trials;
    std::vector<Rec> recs(total);
    for (auto& r : recs) for (auto& b : r.bits) b.assign(num_grid, 'C');
    std::vector<std::unique_ptr<Core>> cores(total);
    std::vector<std::atomic<int>> claim(total);        // the last grid index at which a thread took trajectory j
    for (auto& c : claim) c.store(-1);
    const int nt = std::max(1, std::min(num_threads, total));
    std::atomic<int> bad_syn{0}, bad_state{0};
    std::atomic<int64_t> ns_sim{0}, ns_dec{0};
    bool stop = false;                   // written only while every worker waits at the barrier
    int stopped_at = -1, consec = 0, round = 0;
    const double stop_level = p_stop * std::pow((double)num_trials, S);

    // The rule: for every decoder, the product over error types of the number of trajectories that
    // decode correctly is at most p_stop * trials^S. For one error type this is "at most
    // p_stop * trials"; for two it is the parsers' combined curve, p_X * p_Z <= p_stop.
    auto on_round = [&]() noexcept {
        const int g = round++;
        bool low = k_stop > 0;
        for (int d = 0; d < 4 && low; ++d) {
            double prod = 1.0;
            for (int sct = 0; sct < S; ++sct) {
                int pass = 0;
                for (int tr = 0; tr < num_trials; ++tr) pass += is_pass(recs[tr * S + sct].bits[d][g]);
                prod *= (double)pass;
            }
            if (prod > stop_level) low = false;
        }
        consec = low ? consec + 1 : 0;
        if (k_stop > 0 && consec >= k_stop && g < num_grid - 1) { stop = true; stopped_at = g; }
    };
    std::barrier sync(nt, on_round);

    auto worker = [&](int tid) {
        std::vector<std::unique_ptr<Decoders>> D(S);
        int64_t my_sim = 0, my_dec = 0;
        auto step = [&](int j, int g) {
            const int sct = j % S;
            const Code& code = *codes[sct];
            if (!cores[j]) {
                cores[j] = std::make_unique<Core>(code, *tables[sct]);
                cores[j]->reset(v19_seed(code, beta, seed_offset + j / S) ^ Core::SEED_SALT);
            }
            Rec& r = recs[j];
            if (!r.alive) return;
            Core& core = *cores[j];
            const auto c0 = std::chrono::steady_clock::now();
            const Status st = core.advance(t_grid[g], max_flips);
            const auto c1 = std::chrono::steady_clock::now();
            my_sim += std::chrono::duration_cast<std::chrono::nanoseconds>(c1 - c0).count();
            if (st == Status::CAPPED) { r.alive = false; return; }
            if (core.events != r.last_events) {      // nothing happened since the last grid time: same readout
                if (!D[sct]) D[sct] = std::make_unique<Decoders>(code);
                if (check_mode && !core.self_check()) bad_state.fetch_add(1);
                snapshot(code, core, *D[sct], r, check_mode, bad_syn);
                r.last_events = core.events;
                my_dec += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - c1).count();
            }
            for (int d = 0; d < 4; ++d) r.bits[d][g] = r.last[d];
        };
        for (int g = 0; g < num_grid; ++g) {
            // A thread first moves its own trajectories (tid, tid + nt, ...), then any that nobody
            // has taken at this grid time, so no thread idles while another has several left.
            // Which thread moves a trajectory has no effect on it.
            for (int sweep = 0; sweep < 2; ++sweep) {
                for (int j = sweep ? 0 : tid; j < total; j += sweep ? 1 : nt) {
                    int seen = claim[j].load(std::memory_order_relaxed);
                    if (seen == g || !claim[j].compare_exchange_strong(seen, g)) continue;
                    step(j, g);
                }
            }
            sync.arrive_and_wait();
            if (stop) break;
        }
        ns_sim.fetch_add(my_sim); ns_dec.fetch_add(my_dec);
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < nt; ++i) pool.emplace_back(worker, i);
    for (auto& th : pool) th.join();

    if (bad_syn.load() > 0 || bad_state.load() > 0) {
        std::cerr << "FATAL: bad_syn=" << bad_syn.load() << " bad_state=" << bad_state.load() << "\n";
        std::exit(1);
    }
    if (stopped_at >= 0) {
        for (auto& r : recs) {
            if (!r.alive) continue;
            for (auto& b : r.bits) for (int g = stopped_at + 1; g < num_grid; ++g) b[g] = 'S';
        }
    }

    double all_flips = 0.0;
    int64_t all_rpt = 0;
    std::string per_sector;
    for (int sct = 0; sct < S; ++sct) {
        const Code& code = *codes[sct];
        double mf = 0.0;
        int64_t ev = 0, nul = 0;
        int capped = 0;
        std::vector<double> tE(E_HIST, 0.0);
        for (int j = sct; j < total; j += S) {
            mf += (double)cores[j]->flips; ev += cores[j]->events; nul += cores[j]->nulls; all_rpt += cores[j]->repeats;
            capped += !recs[j].alive;
            for (int k = 0; k < E_HIST; ++k) tE[k] += cores[j]->tE[k];
        }
        all_flips += mf;
        char buf[64];
        std::snprintf(buf, sizeof buf, "%s%.4g", sct ? " + " : "", mf);
        per_sector += buf;
        mf /= num_trials;

        auto print_bits = [&](int d) {
            for (int tr = 0; tr < num_trials; ++tr) {
                if (tr) std::cout << ",";
                std::cout << recs[tr * S + sct].bits[d];
            }
        };
        std::cout << label << " beta=" << std::fixed << std::setprecision(5) << beta
                  << " N=" << code.N << " K=" << code.K
                  << " trials=" << num_trials << " seed_off=" << seed_offset
                  << " grid=" << std::fixed << std::setprecision(4) << log10_tmin << ":" << log10_tmax << ":" << num_grid
                  << " mean_flips=" << std::fixed << std::setprecision(1) << mf
                  << " capped=" << capped
                  << " bits_uf=";
        print_bits(0);
        std::cout << " bits_cool=";
        print_bits(1);
        std::cout << " bits_hier=";
        print_bits(2);
        std::cout << " bits_bposd=";
        print_bits(3);
        std::snprintf(buf, sizeof buf, "%.4g", p_stop);
        std::cout << " stop=" << buf << ":" << k_stop << " stopped_at=" << stopped_at;
        if (S > 1) std::cout << " joint=" << (sct + 1) << "/" << S;
        std::cout << " max_flips=" << max_flips << " events=" << ev << " nulls=" << nul << " tE=[";
        bool first = true;
        for (int k = 0; k < E_HIST; ++k) {
            if (tE[k] == 0.0) continue;
            std::snprintf(buf, sizeof buf, "%s[%d,%.7g]", first ? "" : ",", k, tE[k]);
            std::cout << buf;
            first = false;
        }
        std::cout << "]\n";
    }

    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    const double sim_s = 1e-9 * (double)ns_sim.load(), dec_s = 1e-9 * (double)ns_dec.load();
    std::fprintf(stderr, "%s wall=%.2fs threads=%d flips=%s stopped_at=%d | moving %.1f thread-s (%.0f ns per flip), "
                 "reading out %.1f thread-s | flips in immediate there-and-back pairs: %.3f\n",
                 label, wall, nt, per_sector.c_str(), stopped_at, sim_s, 1e9 * sim_s / std::max(1.0, all_flips), dec_s,
                 2.0 * (double)all_rpt / std::max(1.0, all_flips));
}

}  // namespace v32

int main(int argc, char** argv) {
    std::string kind = (argc >= 2) ? argv[1] : "";
    auto strip = [&](const char* suffix) {
        const size_t n = std::strlen(suffix);
        if (kind.size() <= n || kind.compare(kind.size() - n, n, suffix) != 0) return false;
        kind.erase(kind.size() - n);
        return true;
    };
    const bool check = strip("_selftest");
    const bool ours = check || strip("_readout");
    const bool joint = ours && strip("_joint");
    const int a = joint ? 4 : 3;                         // index of <beta>
    if (ours && (kind == "fast" || kind == "fast_nopair" || kind == "lockstep") && argc >= a + 8) {
        std::vector<Code> loaded;
        loaded.reserve(2);
        for (int i = 2; i < a; ++i) loaded.push_back(Code::load(argv[i]));
        std::vector<const Code*> codes;
        for (const Code& c : loaded) codes.push_back(&c);
        const double beta = std::stod(argv[a]);
        const int trials = std::stoi(argv[a + 1]), seed_off = std::stoi(argv[a + 2]);
        const double lg0 = std::stod(argv[a + 3]), lg1 = std::stod(argv[a + 4]);
        const int n_grid = std::stoi(argv[a + 5]);
        const int64_t max_flips = std::stoll(argv[a + 6]);
        const int threads = std::stoi(argv[a + 7]);
        const double p_stop = (argc > a + 8) ? std::stod(argv[a + 8]) : 0.5;
        const int k_stop = (argc > a + 9) ? std::stoi(argv[a + 9]) : 1;
        if (kind == "fast") {
            v32::run_lockstep<v32::CoreFast, v32::TablesFast>("FAST_READOUT", codes, beta, trials, seed_off, lg0, lg1, n_grid,
                                                              max_flips, threads, p_stop, k_stop, check);
        } else if (kind == "fast_nopair") {
            v32::run_lockstep<v32::CoreFastNoPairs, v32::TablesFast>("FAST_NOPAIR_READOUT", codes, beta, trials, seed_off, lg0,
                                                                     lg1, n_grid, max_flips, threads, p_stop, k_stop, check);
        } else {
            v32::run_lockstep<v32::CoreV19, v32::TablesV19>("LOCKSTEP_READOUT", codes, beta, trials, seed_off, lg0, lg1, n_grid,
                                                            max_flips, threads, p_stop, k_stop, check);
        }
        return 0;
    }
    return kmc_engine_v19_main(argc, argv);
}

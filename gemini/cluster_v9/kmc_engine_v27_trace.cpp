// kmc_engine_v27_trace.cpp
// Failure-path tracer for the V27 campaign.
//
// Reuses kmc_engine_v19_decoders.cpp verbatim (its `main` is renamed, as eval_coarse_uf.cpp does
// with the V17 engine) and adds one mode:
//
//   kmc_engine_v27 traced_readout <file.code> <beta> <trials> <seed_off> <log10 t0> <log10 t1>
//                                 <n_grid> <max_flips> [threads]
//
// It takes the arguments of `paired_readout` and runs the SAME trajectories: same seeds, same
// order of RNG calls, same four decoders at the same grid times. Everything up to and including
// `bits_bposd=` therefore equals the `paired_readout` line byte for byte once the leading word
// is changed (checked on the cluster against committed V26 lines). After it comes
// ` trace={"agg":{...},"traj":[...]}`: JSON without spaces, histograms summed over the task's
// trajectories in `agg` and one record per trajectory in `traj`.
//
// What is traced. E = number of violated checks (all couplings are 1). An EXCURSION is a maximal
// time interval with E > 0; it starts with a flip out of the zero-syndrome state and ends at the
// next return to it. Its net error is the set of qubits flipped an odd number of times since it
// started, so at its end that set is a stabilizer (a TRIVIAL excursion) or a logical operator
// (a LOGICAL excursion, the event the decoders report as `G`). For every excursion: peak E,
// peak and final net-error weight, flips taken and time spent at each E. A flip of a qubit none
// of whose checks is violated is counted as a NUCLEATION (so excursions <= nucleations).
// For the first `KEEP_DETAIL` logical excursions of a trajectory the record also holds the
// lowest E seen at each net-error weight, the net error and the violated checks when the peak E
// was first reached, and the final net error (the logical operator that was applied).
//
// Excursions only describe a code that keeps returning to zero syndrome. A code with cheap
// long-lived excitations does not, so two more records do not rely on them: `ML` lists, for each
// new running maximum of E (the first `OUT_MAXIMA` of them), the time it was first reached and
// the nucleations counted by then, and the `g*` arrays hold, at every grid time, E, the weight of
// the BP-OSD correction (-1 at zero syndrome) and the nucleations so far. With the `bits_*`
// strings these bracket the highest energy reached, and the number of nucleations spent, before
// a decoder first fails. Entries of grid times a capped trajectory never reached stay -1.
//
// All other modes are forwarded to the V19 `main` unchanged.
//
//   g++ -O3 -std=c++20 -pthread -march=x86-64 kmc_engine_v27_trace.cpp -o kmc_engine_v27

#define main kmc_engine_v19_main
#include "kmc_engine_v19_decoders.cpp"
#undef main

#include <cstdio>
#include <map>

namespace v27 {

constexpr int E_CLAMP = 1023;      // energies above this share the last histogram bin
constexpr int KEEP_DETAIL = 1;     // logical excursions per trajectory stored with supports
constexpr int DETAIL_TRAJ = 4;     // ... and written out for the first this-many trajectories of a task
constexpr int KEEP_TIMES = 4;      // logical excursions per trajectory whose end time is stored
constexpr int FLOOR_W = 400;       // lowest-energy-at-weight profile is kept for weights below this
constexpr size_t OUT_TIMES = 4, OUT_MAXIMA = 32, OUT_FLOOR = 120, SUPP_OUT = 300;  // output caps

struct Detail {
    double t0 = 0, t1 = 0;
    int64_t flips = 0;
    int e_peak = 0, w_peak = 0, w_end = 0, touched = 0;
    uint64_t lmask = 0;
    std::vector<int> floor_w, final_supp, peak_supp, peak_checks;
};

struct Traj {
    double t_total = 0, t_vac = 0, t_log = 0;
    int64_t flips = 0, n_exc = 0, n_nuc = 0, n_log = 0, flips_log = 0;
    bool capped = false, open_at_end = false;
    std::vector<double> time_E, time_E_log;
    std::vector<int64_t> peak_all, peak_log, flips_E_triv, flips_E_log;
    std::map<int, int64_t> wpeak_triv, wpeak_log, wend_triv, wend_log;
    std::vector<double> log_t1;
    std::vector<Detail> details;
    std::vector<int> max_E;            // running maxima of E ...
    std::vector<double> max_t;         // ... the time each was first reached ...
    std::vector<int64_t> max_nn;       // ... and the nucleations counted by then
    std::vector<int> g_E, g_C;         // per grid time: E and BP-OSD correction weight
    std::vector<int64_t> g_nn;         // ... and nucleations so far
};

inline void grow(std::vector<double>& v, int i) { if ((int)v.size() <= i) v.resize(i + 1, 0.0); }
inline void grow(std::vector<int64_t>& v, int i) { if ((int)v.size() <= i) v.resize(i + 1, 0); }

struct Json {
    std::string s;
    void num(double x) { char b[40]; std::snprintf(b, sizeof b, "%.7g", x); s += b; }
    void num(int64_t x) { s += std::to_string(x); }
    void num(int x) { s += std::to_string(x); }
    void key(const char* k) { s += '"'; s += k; s += "\":"; }
    template <class T> void sparse(const char* k, const std::vector<T>& v) {
        key(k); s += '[';
        bool first = true;
        for (size_t i = 0; i < v.size(); ++i) {
            if (v[i] == T(0)) continue;
            if (!first) s += ',';
            first = false;
            s += '['; num((int64_t)i); s += ','; num(v[i]); s += ']';
        }
        s += ']';
    }
    void sparse(const char* k, const std::map<int, int64_t>& m) {
        key(k); s += '[';
        bool first = true;
        for (const auto& [a, b] : m) {
            if (!first) s += ',';
            first = false;
            s += '['; num((int64_t)a); s += ','; num(b); s += ']';
        }
        s += ']';
    }
    template <class T> void list(const char* k, const std::vector<T>& v, size_t cap = SIZE_MAX) {
        key(k); s += '[';
        for (size_t i = 0; i < v.size() && i < cap; ++i) {
            if (i) s += ',';
            num(v[i]);
        }
        s += ']';
    }
};

void run_traced_readout(
    const Code& code, double beta, int num_trials, int seed_offset,
    double log10_tmin, double log10_tmax, int num_grid,
    int64_t max_flips, int num_threads
) {
    if (code.K > 64) { std::cerr << "traced_readout needs K <= 64\n"; std::exit(1); }
    int max_dE10 = 0;
    std::vector<int> deg10(code.N, 0);
    for (int q = 0; q < code.N; ++q) {
        int s = 0;
        for (int c : code.q_to_checks[q]) s += code.j_tenths[c];
        deg10[q] = s;
        max_dE10 = std::max(max_dE10, s);
    }
    int nb_tot = 2 * max_dE10 + 1;
    std::vector<double> rates(nb_tot, 0.0);
    for (int b = 0; b < nb_tot; ++b) {
        double dE = 0.1 * (double)(b - max_dE10);
        rates[b] = 1.0 / (1.0 + std::exp(beta * dE));
    }
    std::vector<uint64_t> q_log(code.N, 0ULL);
    for (int a = 0; a < code.K; ++a) for (int q : code.logicals[a]) q_log[q] ^= (1ULL << a);

    std::vector<double> t_grid(num_grid, 0.0);
    for (int g = 0; g < num_grid; ++g) {
        double lg = (num_grid == 1) ? log10_tmin
                                    : (log10_tmin + (log10_tmax - log10_tmin) * (double)g / (double)(num_grid - 1));
        t_grid[g] = std::pow(10.0, lg);
    }
    const double t_end = t_grid[num_grid - 1];

    std::vector<std::string> bits_uf(num_trials, std::string(num_grid, 'C'));
    std::vector<std::string> bits_cool(num_trials, std::string(num_grid, 'C'));
    std::vector<std::string> bits_hier(num_trials, std::string(num_grid, 'C'));
    std::vector<std::string> bits_bposd(num_trials, std::string(num_grid, 'C'));
    std::vector<int64_t> fl_counts(num_trials, 0);
    std::vector<Traj> traces(num_trials);
    std::atomic<int> next_tr{0}, capped{0};
    int nt = std::max(1, std::min(num_threads, num_trials));

    auto worker = [&](int) {
        FastDecoderUF uf_dec(code), cool_dec(code), hier_dec(code), hier_stage(code);
        BPOSDDecoder bposd_dec(code);
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        std::exponential_distribution<double> exp_d(1.0);

        std::vector<uint8_t> e(code.N, 0), in_dirty_e(code.N, 0), s(code.M_check, 0);
        std::vector<uint8_t> c_uf(code.N, 0), c_cool(code.N, 0), c_hier(code.N, 0), c_stage(code.N, 0), c_bp(code.N, 0);
        std::vector<int> q_b(code.N, 0), q_p(code.N, 0), act, pos_act(code.M_check, -1), dirty_e;
        std::vector<std::vector<int>> buckets(nb_tot);
        std::vector<double> Q_cum(nb_tot, 0.0);

        // tracer state (never touches the RNG or the dynamics)
        std::vector<uint8_t> mark(code.N, 0), was_touched(code.N, 0);
        std::vector<int> touched, floor_cur, peak_supp, peak_checks;
        std::vector<double> time_cur(E_CLAMP + 1, 0.0);
        std::vector<int64_t> flips_cur(E_CLAMP + 1, 0);

        auto set_b = [&](int q, int new_b) {
            int old_b = q_b[q];
            if (old_b == new_b) return;
            int p = q_p[q], lq = buckets[old_b].back();
            buckets[old_b][p] = lq; q_p[lq] = p; buckets[old_b].pop_back();
            q_b[q] = new_b; q_p[q] = (int)buckets[new_b].size(); buckets[new_b].push_back(q);
        };
        auto tog_c = [&](int c) {
            if (!s[c]) { s[c] = 1; pos_act[c] = (int)act.size(); act.push_back(c); }
            else {
                s[c] = 0; int p = pos_act[c], lc = act.back();
                act[p] = lc; pos_act[lc] = p; act.pop_back(); pos_act[c] = -1;
            }
        };

        while (true) {
            int tr = next_tr.fetch_add(1);
            if (tr >= num_trials) break;
            int g_tr = seed_offset + tr;
            std::mt19937_64 rng(887766551ULL + 104729ULL * (uint64_t)(g_tr + 1)
                                + (uint64_t)(beta * 1000) + (uint64_t)code.N * 97ULL
                                + (uint64_t)code.K * 1000003ULL + (uint64_t)code.M_stab * 37ULL);

            for (int q : dirty_e) { e[q] = 0; in_dirty_e[q] = 0; } dirty_e.clear();
            for (int c : act) { s[c] = 0; pos_act[c] = -1; } act.clear();
            for (auto& bk : buckets) bk.clear();
            for (int q = 0; q < code.N; ++q) {
                int rb = deg10[q] + max_dE10;
                q_b[q] = rb; q_p[q] = (int)buckets[rb].size(); buckets[rb].push_back(q);
            }

            Traj T;
            bool in_exc = false;
            uint64_t lmask = 0, lmask0 = 0;
            double exc_t0 = 0.0;
            int64_t exc_flips = 0;
            int e_peak = 0, e_hi = 0, w = 0, w_peak = 0, run_max = 0;
            T.g_E.assign(num_grid, -1); T.g_C.assign(num_grid, -1); T.g_nn.assign(num_grid, -1);
            for (int q : touched) { mark[q] = 0; was_touched[q] = 0; }
            touched.clear(); floor_cur.clear();
            std::fill(time_cur.begin(), time_cur.end(), 0.0);
            std::fill(flips_cur.begin(), flips_cur.end(), 0);

            double t = 0.0;
            int64_t flips = 0;
            int g = 0;
            bool cr_uf = false, cr_cool = false, cr_hier = false, cr_bp = false;
            std::string r_uf(num_grid, 'C'), r_cool(num_grid, 'C'), r_hier(num_grid, 'C'), r_bp(num_grid, 'C');

            while (g < num_grid && flips < max_flips) {
                double Qt = 0.0;
                for (int b = 0; b < nb_tot; ++b) { Qt += rates[b] * (double)buckets[b].size(); Q_cum[b] = Qt; }
                double dt = exp_d(rng) / Qt;
                double t_new = t + dt;

                {   // time spent in the current state, up to the end of the grid
                    double seg = std::min(t_new, t_end) - t;
                    if (seg > 0.0) {
                        int E = std::min((int)act.size(), E_CLAMP);
                        grow(T.time_E, E); T.time_E[E] += seg;
                        if (in_exc) time_cur[E] += seg; else T.t_vac += seg;
                        T.t_total += seg;
                    }
                }

                if (g < num_grid && t_grid[g] <= t_new) {
                    bool e_uf = false, e_cool = false, e_hier = false, e_bp = false;
                    bool is_zero_syn = act.empty();
                    bool cooled_zero = true;
                    if (is_zero_syn) {
                        bool raw = code.has_logical_error_raw(e);
                        e_uf = e_cool = e_hier = e_bp = raw;
                    } else {
                        uf_dec.decode_uf(act, s, c_uf);
                        e_uf = code.has_logical_error(e, c_uf);
                        cool_dec.decode_cool_uf(act, c_cool, cooled_zero);
                        e_cool = code.has_logical_error(e, c_cool);
                        hier_dec.decode_hier_uf(act, hier_stage, c_stage, c_hier);
                        e_hier = code.has_logical_error(e, c_hier);
                        bposd_dec.decode_bposd(act, s, c_bp);
                        e_bp = code.has_logical_error(e, c_bp);
                    }
                    if (e_uf) cr_uf = true;
                    if (e_cool) cr_cool = true;
                    if (e_hier) cr_hier = true;
                    if (e_bp) cr_bp = true;
                    auto fail_tag = [&]() -> char {
                        if (is_zero_syn) return 'G';
                        if (cooled_zero && e_cool) return 'Q';
                        return '0';
                    };
                    char ch_uf   = e_uf   ? fail_tag() : (cr_uf   ? '1' : '2');
                    char ch_cool = e_cool ? fail_tag() : (cr_cool ? '1' : '2');
                    char ch_hier = e_hier ? fail_tag() : (cr_hier ? '1' : '2');
                    char ch_bp   = e_bp   ? fail_tag() : (cr_bp   ? '1' : '2');
                    int corr_w = -1;
                    if (!is_zero_syn) { corr_w = 0; for (uint8_t x : c_bp) corr_w += x; }
                    while (g < num_grid && t_grid[g] <= t_new) {
                        r_uf[g] = ch_uf; r_cool[g] = ch_cool; r_hier[g] = ch_hier; r_bp[g] = ch_bp;
                        T.g_E[g] = (int)act.size(); T.g_C[g] = corr_w; T.g_nn[g] = T.n_nuc;
                        ++g;
                    }
                    if (g >= num_grid) { t = t_new; break; }
                }

                t = t_new;
                double r = uni(rng) * Qt;
                int cb = (int)(std::lower_bound(Q_cum.begin(), Q_cum.end(), r) - Q_cum.begin());
                if (cb >= nb_tot) cb = nb_tot - 1;
                while (buckets[cb].empty() && cb > 0) --cb;
                while (buckets[cb].empty() && cb < nb_tot - 1) ++cb;

                int q = buckets[cb][rng() % buckets[cb].size()];

                // ---- tracer: state before the flip ----
                int E_before = std::min((int)act.size(), E_CLAMP);
                if (q_b[q] == deg10[q] + max_dE10) ++T.n_nuc;
                if (!in_exc) {
                    in_exc = true; ++T.n_exc;
                    exc_t0 = t; exc_flips = 0; e_peak = 0; e_hi = 0; w = 0; w_peak = 0; lmask0 = lmask;
                }
                ++flips_cur[E_before];
                if (E_before > e_hi) e_hi = E_before;

                if (!in_dirty_e[q]) { in_dirty_e[q] = 1; dirty_e.push_back(q); }
                e[q] ^= 1; ++flips;
                for (int c : code.q_to_checks[q]) {
                    uint8_t was = s[c];
                    tog_c(c);
                    int db = (was ? +2 : -2) * code.j_tenths[c];
                    for (int q2 : code.checks[c]) set_b(q2, q_b[q2] + db);
                }

                // ---- tracer: state after the flip ----
                lmask ^= q_log[q];
                ++exc_flips;
                if (!mark[q]) { mark[q] = 1; ++w; if (!was_touched[q]) { was_touched[q] = 1; touched.push_back(q); } }
                else { mark[q] = 0; --w; }
                if (w > w_peak) w_peak = w;
                int E_after = (int)act.size();
                if (E_after > run_max) {
                    run_max = E_after;
                    T.max_E.push_back(E_after); T.max_t.push_back(t); T.max_nn.push_back(T.n_nuc);
                }
                if (w < FLOOR_W) {
                    if ((int)floor_cur.size() <= w) floor_cur.resize(w + 1, INT32_MAX);
                    if (E_after < floor_cur[w]) floor_cur[w] = E_after;
                }
                if (E_after > e_peak) {
                    e_peak = E_after;
                    if (std::min(E_after, E_CLAMP) > e_hi) e_hi = std::min(E_after, E_CLAMP);
                    if ((int)T.details.size() < KEEP_DETAIL) {
                        peak_supp.clear();
                        for (int q2 : touched) if (mark[q2]) peak_supp.push_back(q2);
                        peak_checks.assign(act.begin(), act.end());
                    }
                }
                if (E_after == 0) {
                    bool is_log = (lmask != lmask0);
                    int pk = std::min(e_peak, E_CLAMP);
                    grow(T.peak_all, pk); ++T.peak_all[pk];
                    if (is_log) {
                        ++T.n_log;
                        T.flips_log += exc_flips;
                        T.t_log += t - exc_t0;
                        grow(T.peak_log, pk); ++T.peak_log[pk];
                        ++T.wpeak_log[w_peak]; ++T.wend_log[w];
                        grow(T.flips_E_log, e_hi); grow(T.time_E_log, e_hi);
                        for (int i = 0; i <= e_hi; ++i) { T.flips_E_log[i] += flips_cur[i]; T.time_E_log[i] += time_cur[i]; }
                        if ((int)T.log_t1.size() < KEEP_TIMES) T.log_t1.push_back(t);
                        if ((int)T.details.size() < KEEP_DETAIL) {
                            Detail d;
                            d.t0 = exc_t0; d.t1 = t; d.flips = exc_flips;
                            d.e_peak = e_peak; d.w_peak = w_peak; d.w_end = w; d.touched = (int)touched.size();
                            d.lmask = lmask ^ lmask0;
                            d.floor_w = floor_cur;
                            for (int& x : d.floor_w) if (x == INT32_MAX) x = -1;
                            for (int q2 : touched) if (mark[q2]) d.final_supp.push_back(q2);
                            std::sort(d.final_supp.begin(), d.final_supp.end());
                            d.peak_supp = peak_supp; std::sort(d.peak_supp.begin(), d.peak_supp.end());
                            d.peak_checks = peak_checks; std::sort(d.peak_checks.begin(), d.peak_checks.end());
                            T.details.push_back(std::move(d));
                        }
                    } else {
                        ++T.wpeak_triv[w_peak]; ++T.wend_triv[w];
                        grow(T.flips_E_triv, e_hi);
                        for (int i = 0; i <= e_hi; ++i) T.flips_E_triv[i] += flips_cur[i];
                    }
                    for (int q2 : touched) { mark[q2] = 0; was_touched[q2] = 0; }
                    touched.clear(); floor_cur.clear();
                    for (int i = 0; i <= e_hi; ++i) { flips_cur[i] = 0; time_cur[i] = 0.0; }
                    in_exc = false;
                }
            }

            if (g < num_grid) { capped.fetch_add(1); T.capped = true; }
            T.open_at_end = in_exc;
            T.flips = flips;
            bits_uf[tr] = std::move(r_uf);
            bits_cool[tr] = std::move(r_cool);
            bits_hier[tr] = std::move(r_hier);
            bits_bposd[tr] = std::move(r_bp);
            fl_counts[tr] = flips;
            traces[tr] = std::move(T);
        }
    };

    std::vector<std::thread> pool;
    for (int i = 0; i < nt; ++i) pool.emplace_back(worker, i);
    for (auto& th : pool) th.join();

    double mf = 0.0;
    for (int i = 0; i < num_trials; ++i) mf += (double)fl_counts[i];
    mf /= num_trials;

    auto print_bits = [](const std::vector<std::string>& v) {
        for (size_t i = 0; i < v.size(); ++i) {
            if (i) std::cout << ",";
            std::cout << v[i];
        }
    };
    std::cout << "TRACED_READOUT beta=" << std::fixed << std::setprecision(5) << beta
              << " N=" << code.N << " K=" << code.K
              << " trials=" << num_trials << " seed_off=" << seed_offset
              << " grid=" << std::fixed << std::setprecision(4) << log10_tmin << ":" << log10_tmax << ":" << num_grid
              << " mean_flips=" << std::fixed << std::setprecision(1) << mf
              << " capped=" << capped.load()
              << " bits_uf=";
    print_bits(bits_uf);
    std::cout << " bits_cool=";
    print_bits(bits_cool);
    std::cout << " bits_hier=";
    print_bits(bits_hier);
    std::cout << " bits_bposd=";
    print_bits(bits_bposd);

    // Task-level histograms (summed over the task's trajectories) and per-trajectory records.
    Traj A;
    auto add_v = [](auto& dst, const auto& src) {
        if (dst.size() < src.size()) dst.resize(src.size(), 0);
        for (size_t i = 0; i < src.size(); ++i) dst[i] += src[i];
    };
    auto add_m = [](std::map<int, int64_t>& dst, const std::map<int, int64_t>& src) {
        for (const auto& [a, b] : src) dst[a] += b;
    };
    for (const Traj& T : traces) {
        add_v(A.time_E, T.time_E); add_v(A.time_E_log, T.time_E_log);
        add_v(A.peak_all, T.peak_all); add_v(A.flips_E_triv, T.flips_E_triv); add_v(A.flips_E_log, T.flips_E_log);
        add_m(A.wpeak_triv, T.wpeak_triv); add_m(A.wpeak_log, T.wpeak_log);
        add_m(A.wend_triv, T.wend_triv); add_m(A.wend_log, T.wend_log);
    }
    Json j;
    j.s += "{\"agg\":{";
    j.sparse("TE", A.time_E); j.s += ',';
    j.sparse("TL", A.time_E_log); j.s += ',';
    j.sparse("PK", A.peak_all); j.s += ',';
    j.sparse("FT", A.flips_E_triv); j.s += ',';
    j.sparse("FL", A.flips_E_log); j.s += ',';
    j.sparse("WPT", A.wpeak_triv); j.s += ',';
    j.sparse("WPL", A.wpeak_log); j.s += ',';
    j.sparse("WET", A.wend_triv); j.s += ',';
    j.sparse("WEL", A.wend_log);
    j.s += "},\"traj\":[";
    for (int i = 0; i < num_trials; ++i) {
        const Traj& T = traces[i];
        if (i) j.s += ',';
        j.s += '{';
        j.key("tt"); j.num(T.t_total); j.s += ',';
        j.key("tv"); j.num(T.t_vac); j.s += ',';
        j.key("tlog"); j.num(T.t_log); j.s += ',';
        j.key("fl"); j.num(T.flips); j.s += ',';
        j.key("fllog"); j.num(T.flips_log); j.s += ',';
        j.key("cap"); j.num((int64_t)T.capped); j.s += ',';
        j.key("open"); j.num((int64_t)T.open_at_end); j.s += ',';
        j.key("nx"); j.num(T.n_exc); j.s += ',';
        j.key("nn"); j.num(T.n_nuc); j.s += ',';
        j.key("nl"); j.num(T.n_log); j.s += ',';
        j.sparse("PL", T.peak_log); j.s += ',';
        j.list("t1", T.log_t1, OUT_TIMES); j.s += ',';
        j.list("mE", T.max_E, OUT_MAXIMA); j.s += ',';
        j.list("mt", T.max_t, OUT_MAXIMA); j.s += ',';
        j.list("mn", T.max_nn, OUT_MAXIMA); j.s += ',';
        j.list("gE", T.g_E); j.s += ',';
        j.list("gC", T.g_C); j.s += ',';
        j.list("gn", T.g_nn); j.s += ',';
        j.key("D"); j.s += '[';
        for (size_t d = 0; d < T.details.size() && i < DETAIL_TRAJ; ++d) {
            const Detail& D = T.details[d];
            if (d) j.s += ',';
            j.s += '{';
            j.key("t0"); j.num(D.t0); j.s += ',';
            j.key("t1"); j.num(D.t1); j.s += ',';
            j.key("nf"); j.num(D.flips); j.s += ',';
            j.key("pk"); j.num((int64_t)D.e_peak); j.s += ',';
            j.key("wp"); j.num((int64_t)D.w_peak); j.s += ',';
            j.key("we"); j.num((int64_t)D.w_end); j.s += ',';
            j.key("nt"); j.num((int64_t)D.touched); j.s += ',';
            j.key("lm"); j.num((int64_t)D.lmask); j.s += ',';
            j.list("fw", D.floor_w, OUT_FLOOR); j.s += ',';
            j.list("S", D.final_supp, SUPP_OUT); j.s += ',';
            j.list("P", D.peak_supp, SUPP_OUT); j.s += ',';
            j.list("C", D.peak_checks, SUPP_OUT);
            j.s += '}';
        }
        j.s += "]}";
    }
    j.s += "]}";
    std::cout << " trace=" << j.s << "\n";
}

}  // namespace v27

int main(int argc, char** argv) {
    if (argc >= 10 && std::string(argv[1]) == "traced_readout") {
        Code c = Code::load(argv[2]);
        int hw = std::max(1, (int)std::thread::hardware_concurrency());
        v27::run_traced_readout(
            c, std::stod(argv[3]), std::stoi(argv[4]), std::stoi(argv[5]),
            std::stod(argv[6]), std::stod(argv[7]), std::stoi(argv[8]),
            std::stoll(argv[9]), (argc >= 11) ? std::stoi(argv[10]) : hw
        );
        return 0;
    }
    return kmc_engine_v19_main(argc, argv);
}

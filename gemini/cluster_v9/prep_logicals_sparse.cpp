// prep_logicals_sparse.cpp
// Sparse replacement for `kmc_engine_v19 prep_logicals` for codes too large for its dense
// N x N elimination (N ~ 2.4e6). Works on both sectors of a CSS code at once:
//
//   prep_logicals_sparse <tag_X_err.raw> <out_X_err.code> <out_Z_err.code> [seed=1] [n_samples=16]
//
// The X_err .raw file holds `N M_check M_stab`, then H_Z (checks), then H_X (stabs).
//   1. Exact GF(2) ranks of H_X and H_Z by sparse lightest-row elimination with a dense
//      bit-matrix finish, so K = N - rank(H_X) - rank(H_Z) is computed, not assumed.
//   2. Uniformly random kernel vectors v_i in ker(H_X), w_j in ker(H_Z) by back-substitution
//      (every free column gets a random bit). Each is re-checked against the ORIGINAL rows.
//   3. Gram matrix G_ij = <v_i, w_j> mod 2. Rows of H_Z pair to zero with every w_j, and rows
//      of H_X with every v_i, so rank(G) <= K, and a K x K invertible minor certifies that the
//      chosen v's are independent modulo rowspace(H_Z) and the w's modulo rowspace(H_X).
//   4. Writes the two .code files in the engine's format: X_err gets the v's (they lie in
//      ker(stabs = H_X)), Z_err gets the w's. Check and stabilizer rows are emitted unchanged.
//
// The logical rows are dense (weight ~ N/2) representatives. The engine only tests whether
// any logical parity is odd, which depends on the span modulo the checks, not on the basis.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using Row = std::vector<int>;
static double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

struct Elim {
    int N = 0, M = 0, rank = 0, rank_sparse = 0, rank_dense = 0;
    std::vector<Row> frozen;                 // pivot rows in elimination order (sparse phase)
    std::vector<int> frozen_pc;              // their pivot columns
    std::vector<uint8_t> is_pivot;           // per column
    // dense tail (row echelon form)
    int d_nr = 0, d_nc = 0, d_words = 0;
    std::vector<int> d_cols;                 // local -> global column
    std::vector<uint64_t> d_mat;             // d_nr x d_words
    std::vector<std::pair<int, int>> d_piv;  // (row, local col) in elimination order

    void run(const std::vector<Row>& H, int n, const char* name, int dense_rows, int switch_w) {
        N = n; M = (int)H.size();
        double t0 = now_s();
        std::vector<Row> r_cols(M);
        std::vector<std::vector<int>> c_rows(N);
        std::vector<int> col_deg(N, 0);
        std::vector<uint8_t> elim(M, 0);
        is_pivot.assign(N, 0);
        const int MAXB = 1 << 14;
        std::vector<std::vector<int>> bkt(MAXB + 1);
        long long nnz = 0;
        for (int r = 0; r < M; ++r) {
            r_cols[r] = H[r];
            std::sort(r_cols[r].begin(), r_cols[r].end());
            for (int c : r_cols[r]) { c_rows[c].push_back(r); ++col_deg[c]; }
            bkt[std::min(MAXB, (int)r_cols[r].size())].push_back(r);
            nnz += (long long)r_cols[r].size();
        }
        int active = M, cur_b = 0;
        long long steps = 0, peak_nnz = nnz;
        Row merged;
        frozen.reserve(M); frozen_pc.reserve(M);
        while (active > 0) {
            int sel = -1;
            while (cur_b <= MAXB) {
                while (!bkt[cur_b].empty()) {
                    int r = bkt[cur_b].back(); bkt[cur_b].pop_back();
                    if (elim[r]) continue;
                    int b = std::min(MAXB, (int)r_cols[r].size());
                    if (b != cur_b) { bkt[b].push_back(r); if (b < cur_b) cur_b = b; continue; }
                    sel = r; break;
                }
                if (sel != -1) break;
                ++cur_b;
            }
            if (sel == -1) break;
            if (r_cols[sel].empty()) { elim[sel] = 1; --active; continue; }   // dependent row
            if (cur_b >= switch_w && active <= dense_rows) { bkt[cur_b].push_back(sel); break; }
            int pc = r_cols[sel][0], best = col_deg[pc];
            for (int c : r_cols[sel]) if (col_deg[c] < best) { best = col_deg[c]; pc = c; }
            elim[sel] = 1; --active; is_pivot[pc] = 1;
            for (int c : r_cols[sel]) --col_deg[c];
            nnz -= (long long)r_cols[sel].size();
            std::vector<int> targets = std::move(c_rows[pc]);
            c_rows[pc].clear();
            const Row& prow = r_cols[sel];
            for (int r2 : targets) {
                if (elim[r2]) continue;
                Row& tr = r_cols[r2];
                if (!std::binary_search(tr.begin(), tr.end(), pc)) continue;
                merged.clear();
                merged.reserve(tr.size() + prow.size());
                size_t i = 0, j = 0;
                while (i < tr.size() && j < prow.size()) {
                    if (tr[i] < prow[j]) merged.push_back(tr[i++]);
                    else if (prow[j] < tr[i]) { int c = prow[j++]; merged.push_back(c); ++col_deg[c]; c_rows[c].push_back(r2); }
                    else { --col_deg[tr[i]]; ++i; ++j; }
                }
                while (i < tr.size()) merged.push_back(tr[i++]);
                while (j < prow.size()) { int c = prow[j++]; merged.push_back(c); ++col_deg[c]; c_rows[c].push_back(r2); }
                nnz += (long long)merged.size() - (long long)tr.size();
                tr.swap(merged);
                int b2 = std::min(MAXB, (int)tr.size());
                bkt[b2].push_back(r2);
                if (b2 < cur_b) cur_b = b2;
            }
            frozen.push_back(std::move(r_cols[sel]));
            frozen_pc.push_back(pc);
            r_cols[sel].clear();
            ++rank_sparse;
            if (nnz > peak_nnz) peak_nnz = nnz;
            if ((++steps % 200000) == 0)
                fprintf(stderr, "  [%s] pivots=%lld active=%d min_w=%d nnz_active=%lld t=%.0fs\n",
                        name, steps, active, cur_b, nnz, now_s() - t0);
        }
        double t1 = now_s();
        // ---- dense finish on the remaining active rows ----
        std::vector<int> rem;
        for (int r = 0; r < M; ++r) if (!elim[r] && !r_cols[r].empty()) rem.push_back(r);
        d_nr = (int)rem.size();
        if (d_nr > 0) {
            std::vector<int> cmap(N, -1);
            for (int r : rem) for (int c : r_cols[r]) if (cmap[c] == -1) { cmap[c] = (int)d_cols.size(); d_cols.push_back(c); }
            d_nc = (int)d_cols.size();
            d_words = (d_nc + 63) / 64;
            fprintf(stderr, "  [%s] dense tail: %d rows x %d cols (%.2f GB), min_w=%d, nnz=%lld\n",
                    name, d_nr, d_nc, (double)d_nr * d_words * 8 / 1e9, cur_b, nnz);
            d_mat.assign((size_t)d_nr * d_words, 0ULL);
            for (int i = 0; i < d_nr; ++i) {
                uint64_t* row = &d_mat[(size_t)i * d_words];
                for (int c : r_cols[rem[i]]) { int l = cmap[c]; row[l >> 6] ^= (1ULL << (l & 63)); }
                Row().swap(r_cols[rem[i]]);
            }
            // order columns as given; plain echelon elimination
            std::vector<int> order(d_nr);
            for (int i = 0; i < d_nr; ++i) order[i] = i;     // order[k] = physical row at echelon position k
            int rk = 0;
            for (int c = 0; c < d_nc && rk < d_nr; ++c) {
                int w = c >> 6; uint64_t m = 1ULL << (c & 63);
                int selk = -1;
                for (int k = rk; k < d_nr; ++k) if (d_mat[(size_t)order[k] * d_words + w] & m) { selk = k; break; }
                if (selk == -1) continue;
                std::swap(order[selk], order[rk]);
                const uint64_t* prow = &d_mat[(size_t)order[rk] * d_words];
                for (int k = rk + 1; k < d_nr; ++k) {
                    uint64_t* row = &d_mat[(size_t)order[k] * d_words];
                    if (row[w] & m) for (int x = w; x < d_words; ++x) row[x] ^= prow[x];
                }
                d_piv.push_back({order[rk], c});
                is_pivot[d_cols[c]] = 1;
                ++rk;
            }
            rank_dense = rk;
        }
        rank = rank_sparse + rank_dense;
        fprintf(stderr, "[%s] M=%d N=%d rank=%d (sparse %d + dense %d) peak_nnz=%lld t_sparse=%.1fs t_dense=%.1fs\n",
                name, M, N, rank, rank_sparse, rank_dense, peak_nnz, t1 - t0, now_s() - t1);
    }

    // Uniformly random element of ker(H): random bits on all free columns, then back-substitute.
    std::vector<uint8_t> random_kernel(std::mt19937_64& rng) const {
        std::vector<uint8_t> x(N, 0);
        uint64_t buf = 0; int left = 0;
        for (int c = 0; c < N; ++c) {
            if (is_pivot[c]) continue;
            if (!left) { buf = rng(); left = 64; }
            x[c] = (uint8_t)(buf & 1ULL); buf >>= 1; --left;
        }
        if (d_nr > 0) {
            std::vector<uint64_t> xb(d_words, 0ULL);
            for (int l = 0; l < d_nc; ++l) if (x[d_cols[l]]) xb[l >> 6] |= (1ULL << (l & 63));
            for (int idx = (int)d_piv.size() - 1; idx >= 0; --idx) {
                int pr = d_piv[idx].first, pcl = d_piv[idx].second;
                const uint64_t* row = &d_mat[(size_t)pr * d_words];
                int par = 0;
                for (int w = pcl >> 6; w < d_words; ++w) par ^= __builtin_parityll(row[w] & xb[w]);
                // xb[pcl] is 0 here (pivot columns start at 0), so `par` is the parity over the other columns
                if (par) { xb[pcl >> 6] |= (1ULL << (pcl & 63)); x[d_cols[pcl]] = 1; }
            }
        }
        for (int idx = (int)frozen.size() - 1; idx >= 0; --idx) {
            int pc = frozen_pc[idx];
            uint8_t v = 0;
            for (int c : frozen[idx]) if (c != pc) v ^= x[c];
            x[pc] = v;
        }
        return x;
    }
};

static bool in_kernel(const std::vector<Row>& H, const std::vector<uint8_t>& x) {
    for (const auto& r : H) { uint8_t p = 0; for (int c : r) p ^= x[c]; if (p) return false; }
    return true;
}

static void write_code(const std::string& path, int N, const std::vector<Row>& checks, const std::vector<Row>& stabs,
                       const std::vector<std::vector<uint8_t>>& logs) {
    FILE* f = fopen(path.c_str(), "w");
    if (!f) { fprintf(stderr, "Cannot write %s\n", path.c_str()); std::exit(1); }
    std::vector<char> big(1 << 22);
    setvbuf(f, big.data(), _IOFBF, big.size());
    fprintf(f, "%d %zu %zu %zu\n", N, checks.size(), stabs.size(), logs.size());
    auto emit = [&](const Row& r) {
        fprintf(f, "%zu", r.size());
        for (int q : r) fprintf(f, " %d", q);
        fputc('\n', f);
    };
    for (const auto& r : checks) emit(r);
    for (const auto& r : stabs) emit(r);
    for (const auto& x : logs) {
        size_t w = 0;
        for (uint8_t b : x) w += b;
        fprintf(f, "%zu", w);
        for (int q = 0; q < N; ++q) if (x[q]) fprintf(f, " %d", q);
        fputc('\n', f);
    }
    fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <tag_X_err.raw> <out_X_err.code> <out_Z_err.code> [seed=1] [n_samples=16] [dense_rows=60000] [switch_w=48]\n", argv[0]);
        return 2;
    }
    uint64_t seed = (argc > 4) ? std::stoull(argv[4]) : 1ULL;
    int ns = (argc > 5) ? std::stoi(argv[5]) : 16;
    int dense_rows = (argc > 6) ? std::stoi(argv[6]) : 60000;
    int switch_w = (argc > 7) ? std::stoi(argv[7]) : 48;

    std::ifstream in(argv[1]);
    if (!in) { fprintf(stderr, "Cannot open %s\n", argv[1]); return 1; }
    int N, MZ, MX;
    in >> N >> MZ >> MX;
    std::vector<Row> HZ(MZ), HX(MX);
    for (auto* H : {&HZ, &HX})
        for (auto& r : *H) { int d; in >> d; r.resize(d); for (int j = 0; j < d; ++j) in >> r[j]; }
    if (!in) { fprintf(stderr, "Truncated raw file\n"); return 1; }
    fprintf(stderr, "Loaded N=%d M_Z=%d M_X=%d\n", N, MZ, MX);

    Elim EX, EZ;
    EX.run(HX, N, "H_X", dense_rows, switch_w);
    EZ.run(HZ, N, "H_Z", dense_rows, switch_w);
    int K = N - EX.rank - EZ.rank;

    std::mt19937_64 rng(0x9E3779B97F4A7C15ULL ^ (seed * 0xD1B54A32D192ED03ULL));
    std::vector<std::vector<uint8_t>> V, W;   // V in ker(H_X), W in ker(H_Z)
    for (int i = 0; i < ns; ++i) {
        V.push_back(EX.random_kernel(rng));
        if (!in_kernel(HX, V.back())) { fprintf(stderr, "FATAL: sample %d not in ker(H_X)\n", i); return 1; }
        W.push_back(EZ.random_kernel(rng));
        if (!in_kernel(HZ, W.back())) { fprintf(stderr, "FATAL: sample %d not in ker(H_Z)\n", i); return 1; }
    }
    // commutation H_X H_Z^T = 0 is implied if every row of H_Z lies in ker(H_X); check it directly
    {
        std::vector<uint8_t> mark(N, 0);
        std::vector<std::vector<int>> q2x(N);
        for (int i = 0; i < MX; ++i) for (int q : HX[i]) q2x[q].push_back(i);
        std::vector<uint8_t> par(MX, 0);
        std::vector<int> touched;
        long long bad = 0;
        for (const auto& r : HZ) {
            touched.clear();
            for (int q : r) for (int i : q2x[q]) { if (!par[i]) touched.push_back(i); par[i] ^= 1; }
            for (int i : touched) { if (par[i]) ++bad; par[i] = 0; }
        }
        if (bad) { fprintf(stderr, "FATAL: %lld anticommuting check pairs\n", bad); return 1; }
    }
    std::vector<uint32_t> G(ns, 0);           // G[i] bit j = <V_i, W_j>
    for (int i = 0; i < ns; ++i)
        for (int j = 0; j < ns; ++j) {
            uint8_t p = 0;
            for (int q = 0; q < N; ++q) p ^= (V[i][q] & W[j][q]);
            if (p) G[i] |= (1u << j);
        }
    // greedy independent rows, then independent columns within them
    std::vector<int> rows_sel, cols_sel;
    {
        std::vector<uint32_t> basis;
        for (int i = 0; i < ns; ++i) {
            uint32_t x = G[i];
            for (uint32_t b : basis) x = std::min(x, x ^ b);
            if (x) { basis.push_back(x); rows_sel.push_back(i); }
        }
        std::vector<uint32_t> cb;
        for (int j = 0; j < ns; ++j) {
            uint32_t col = 0;
            for (size_t k = 0; k < rows_sel.size(); ++k) if ((G[rows_sel[k]] >> j) & 1u) col |= (1u << k);
            uint32_t x = col;
            for (uint32_t b : cb) x = std::min(x, x ^ b);
            if (x) { cb.push_back(x); cols_sel.push_back(j); }
        }
    }
    int gram_rank = (int)rows_sel.size();
    printf("PREP_SPARSE N=%d M_X=%d M_Z=%d rank_X=%d rank_Z=%d K=%d gram_rank=%d samples=%d seed=%llu\n",
           N, MX, MZ, EX.rank, EZ.rank, K, gram_rank, ns, (unsigned long long)seed);
    if (K < 0 || gram_rank != K || (int)cols_sel.size() != K) {
        fprintf(stderr, "FATAL: gram_rank=%d (cols %zu) != K=%d\n", gram_rank, cols_sel.size(), K);
        return 1;
    }
    std::vector<std::vector<uint8_t>> Vs, Ws;
    for (int i : rows_sel) Vs.push_back(V[i]);
    for (int j : cols_sel) Ws.push_back(W[j]);
    write_code(argv[2], N, HZ, HX, Vs);   // X_err: checks H_Z, stabs H_X, logicals in ker(H_X)
    write_code(argv[3], N, HX, HZ, Ws);   // Z_err: checks H_X, stabs H_Z, logicals in ker(H_Z)
    return 0;
}

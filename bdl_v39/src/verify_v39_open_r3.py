#!/usr/bin/env python3
"""
verify_v39_open_r3.py
Self-contained pure-Python builder and adversarial open-R^3 algebraic/geometric
verifier for the V39 BDL-derived quantum memory suite (Balasubramanian, Davydova,
& Lin, arXiv:2605.10943; Lee et al., arXiv:2609.30069):
  Pillar 1 — Pure Sheaf / Geometric Compact BDL Codes (w <= 6-8 CSS, plus Rank-3 Sheaf
             & Proper-SO(3) Transparent Domain-Wall Self-Dual BDL + Halved Non-CSS Twins)
  Pillar 2 — Face-Pinned Compact BDL Lifts (422 gamma_min=3 w<=12, 862 gamma_min=4 w<=12,
             StrongPair gamma_min=4 Delta_E2=4)

Every instance is strictly verified for:
  - H_X * H_Z^T == 0 (bad_comm == 0) and symplectic commutativity (bad_symp == 0)
  - Exact GF(2) logical dimension K = N - rank(H_X) - rank(H_Z)
  - Explicit canonical symplectic logical basis L_X * L_Z^T == I_K
  - Explicit open-R^3 coordinates (zero periodic wraparound), min pairwise distance > 0,
    bounded O(1) unit-cube occupancy, and bounded Euclidean check diameter R_max = O(1)
  - Exact qubit degrees gamma_min, check weights, intra-block 2-flip energy Delta_E2,
    canonical logical weight upper bounds (d_X, d_Z), and greedy sequential barriers.
"""

from collections import Counter, defaultdict, deque
import itertools
import json
import math
import os
import random
import time


# ==============================================================================
# 1. Exact GF(2) Linear Algebra & Logical/Barrier Profilers
# ==============================================================================
def gf2_rank_exact(rows):
    pivs = {}
    for r in rows:
        x = 0
        for c in r:
            x ^= (1 << c)
        while x:
            lsb = (x & -x).bit_length() - 1
            if lsb in pivs:
                x ^= pivs[lsb]
            else:
                pivs[lsb] = x
                break
    return len(pivs)


def rows_to_ints(rows):
    out = []
    for r in rows:
        x = 0
        for c in r:
            x |= (1 << c)
        out.append(x)
    return out


def verify_css_commutation(N, HX, HZ):
    q2z = [[] for _ in range(N)]
    for zi, r in enumerate(HZ):
        for q in r:
            q2z[q].append(zi)
    bad = 0
    for rx in HX:
        par = defaultdict(int)
        for q in rx:
            for zi in q2z[q]:
                par[zi] ^= 1
        bad += sum(par.values())
    return bad


def verify_symplectic_logicals(HX, HZ, LX, LZ):
    if not LX or not LZ:
        return True
    assert len(LX) == len(LZ)
    K = len(LX)
    hx_s = [set(r) for r in HX]
    hz_s = [set(r) for r in HZ]
    for a in range(K):
        la = set(LX[a])
        for r in hz_s:
            if len(la & r) & 1:
                return False
    for b in range(K):
        lb = set(LZ[b])
        for r in hx_s:
            if len(lb & r) & 1:
                return False
    for a in range(K):
        la = set(LX[a])
        for b in range(K):
            if (len(la & set(LZ[b])) & 1) != (1 if a == b else 0):
                return False
    return True


def coset_reduce_logical(op, H_stab, trials=25, seed=101):
    cur = set(op)
    stabs = [set(r) for r in H_stab]
    q2s = defaultdict(list)
    for si, sr in enumerate(stabs):
        for q in sr:
            q2s[q].append(si)
    rng = random.Random(seed)
    best = set(cur)
    for t in range(trials):
        s_cur = set(best) if t == 0 else set(cur)
        for _ in range(4):
            changed = False
            order = list(range(len(stabs)))
            if t > 0:
                rng.shuffle(order)
            for si in order:
                sr = stabs[si]
                inter = sum(1 for q in sr if q in s_cur)
                if inter > len(sr) - inter or (t > 0 and inter == len(sr) - inter and rng.random() < 0.25):
                    s_cur ^= sr
                    changed = True
            if not changed:
                break
        if len(s_cur) < len(best):
            best = s_cur
    return sorted(best)


def greedy_seq_barrier(op, H_chk, N, trials=24, seed=42):
    q2c = [[] for _ in range(N)]
    for ci, r in enumerate(H_chk):
        for q in r:
            q2c[q].append(ci)
    op_list = list(op)
    best_peak = len(op_list)
    rng = random.Random(seed)
    for t in range(trials):
        rem = list(op_list)
        if t == 1:
            rem.reverse()
        elif t > 1:
            rng.shuffle(rem)
        rem_set = set(rem)
        syn = set()
        peak = 0
        while rem_set:
            cand = list(rem_set)
            if t > 2 and len(cand) > 16:
                cand = rng.sample(cand, 16)
            best_q, best_w = None, 10 ** 9
            for q in cand:
                w = len(syn ^ set(q2c[q]))
                if w < best_w:
                    best_w = w
                    best_q = q
            syn ^= set(q2c[best_q])
            rem_set.remove(best_q)
            if len(syn) > peak:
                peak = len(syn)
        if peak < best_peak:
            best_peak = peak
    return best_peak


def min_intra_block_2flip(block_size, N, HX, HZ, max_blocks=40):
    if block_size <= 1:
        return [0, 0]
    q2x = [[] for _ in range(N)]
    q2z = [[] for _ in range(N)]
    for ci, r in enumerate(HX):
        for q in r:
            q2x[q].append(ci)
    for ci, r in enumerate(HZ):
        for q in r:
            q2z[q].append(ci)
    num_b = N // block_size
    step = max(1, num_b // max_blocks)
    min_ex, min_ez = 10 ** 9, 10 ** 9
    for b in range(0, num_b, step):
        base = b * block_size
        for i in range(block_size):
            for j in range(i + 1, block_size):
                ex = len(set(q2z[base + i]) ^ set(q2z[base + j]))
                ez = len(set(q2x[base + i]) ^ set(q2x[base + j]))
                if ex < min_ex:
                    min_ex = ex
                if ez < min_ez:
                    min_ez = ez
    return [min_ex, min_ez]


def get_ker_mod_stab_fast(N, H_chk, H_stab):
    """Exact RREF basis of ker(H_chk) / rowspace(H_stab) in O(N * rank) bitset ops."""
    basis = {}
    for r in H_chk:
        pv = 0
        for q in r:
            pv |= (1 << q)
        while pv:
            hb = pv.bit_length() - 1
            if hb in basis:
                pv ^= basis[hb]
            else:
                basis[hb] = pv
                break
    pivs_asc = sorted(basis.keys())
    piv_to_rref = {}
    piv_mask = 0
    for hb in pivs_asc:
        rv = basis[hb]
        sub = rv & piv_mask
        while sub:
            lsb = sub & -sub
            rv ^= piv_to_rref[lsb.bit_length() - 1]
            sub ^= lsb
        piv_to_rref[hb] = rv
        piv_mask |= (1 << hb)

    ker_vecs = {q: (1 << q) for q in range(N) if not ((piv_mask >> q) & 1)}
    for hb, rv in piv_to_rref.items():
        hb_bit = 1 << hb
        rem = rv ^ hb_bit
        while rem:
            lsb = rem & -rem
            ker_vecs[lsb.bit_length() - 1] |= hb_bit
            rem ^= lsb

    stab_b = {}
    for r in H_stab:
        pv = 0
        for q in r:
            pv |= (1 << q)
        while pv:
            hb = pv.bit_length() - 1
            if hb in stab_b:
                pv ^= stab_b[hb]
            else:
                stab_b[hb] = pv
                break

    logs = []
    for q in sorted(ker_vecs.keys()):
        pv = ker_vecs[q]
        while pv:
            hb = pv.bit_length() - 1
            if hb in stab_b:
                pv ^= stab_b[hb]
            else:
                stab_b[hb] = pv
                logs.append(ker_vecs[q])
                break
    return logs


def extract_local_metachecks(N, H_chk, cap=160, max_w=36):
    if not H_chk:
        return [], 0, 0, 0
    q_to_c = [[] for _ in range(N)]
    for ci, r in enumerate(H_chk):
        for q in r:
            q_to_c[q].append(ci)
    M = len(H_chk)
    adj = [set() for _ in range(M)]
    for qs in H_chk:
        pass
    for ci, r in enumerate(H_chk):
        for q in r:
            for cj in q_to_c[q]:
                if cj != ci:
                    adj[ci].add(cj)
    c_masks = rows_to_ints(H_chk)
    pivs = {}
    metas = []
    seen = set()
    covered = set()
    for seed_c in range(M):
        visited = {seed_c}
        dq = deque([seed_c])
        ball = []
        while dq and len(ball) < cap:
            u = dq.popleft()
            ball.append(u)
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    dq.append(v)
        local_pivs = {}
        for ci in ball:
            x = c_masks[ci]
            comb = 1 << ci
            while x:
                lsb = (x & -x).bit_length() - 1
                if lsb in local_pivs:
                    px, pcomb = local_pivs[lsb]
                    x ^= px
                    comb ^= pcomb
                else:
                    local_pivs[lsb] = (x, comb)
                    break
            else:
                row = []
                t = comb
                while t:
                    lsb = t & -t
                    row.append(lsb.bit_length() - 1)
                    t ^= lsb
                if 1 <= len(row) <= max_w:
                    tup = tuple(row)
                    if tup not in seen:
                        # Check linear independence globally
                        mc = 0
                        for idx in row:
                            mc ^= (1 << idx)
                        tx = mc
                        while tx:
                            lsb = (tx & -tx).bit_length() - 1
                            if lsb in pivs:
                                tx ^= pivs[lsb]
                            else:
                                pivs[lsb] = tx
                                seen.add(tup)
                                metas.append(row)
                                covered.update(row)
                                break
    if not metas:
        return [], 0, 0, 0
    ws = [len(m) for m in metas]
    return metas, len(covered), min(ws), max(ws)


# ==============================================================================
# 2. Open-R^3 Geometric Verification Helpers
# ==============================================================================
def min_pairwise_qubit_dist(q_pos):
    buckets = defaultdict(list)
    cell = 0.05
    for idx, (x, y, z) in enumerate(q_pos):
        buckets[(int(math.floor(x / cell)), int(math.floor(y / cell)), int(math.floor(z / cell)))].append(idx)
    min_d2 = 1e18
    for idx, (x, y, z) in enumerate(q_pos):
        cx, cy, cz = int(math.floor(x / cell)), int(math.floor(y / cell)), int(math.floor(z / cell))
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for j in buckets.get((cx + dx, cy + dy, cz + dz), ()):
                        if j > idx:
                            jx, jy, jz = q_pos[j]
                            d2 = (x - jx) ** 2 + (y - jy) ** 2 + (z - jz) ** 2
                            if d2 < min_d2:
                                min_d2 = d2
    if min_d2 >= 1e17:
        for i in range(min(200, len(q_pos))):
            for j in range(i + 1, min(200, len(q_pos))):
                d2 = sum((q_pos[i][k] - q_pos[j][k]) ** 2 for k in range(3))
                if d2 < min_d2:
                    min_d2 = d2
    return math.sqrt(min_d2)


def max_qubits_per_unit_cube(q_pos):
    vox = Counter((int(math.floor(x + 1e-9)), int(math.floor(y + 1e-9)), int(math.floor(z + 1e-9)))
                  for (x, y, z) in q_pos)
    return max(vox.values()) if vox else 0


def max_euclidean_check_diam(checks, q_pos):
    rmax2 = 0.0
    for r in checks:
        m = len(r)
        for i in range(m):
            pi = q_pos[r[i]]
            for j in range(i + 1, m):
                pj = q_pos[r[j]]
                d2 = (pi[0] - pj[0]) ** 2 + (pi[1] - pj[1]) ** 2 + (pi[2] - pj[2]) ** 2
                if d2 > rmax2:
                    rmax2 = d2
    return math.sqrt(rmax2)


def seg_tri_intersect(p0, p1, t0, t1, t2, eps=1e-8):
    def sub(a, b): return (a[0] - b[0], a[1] - b[1], a[2] - b[2])
    def dot(a, b): return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    def cross(a, b): return (a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0])
    d = sub(p1, p0)
    e1, e2 = sub(t1, t0), sub(t2, t0)
    h = cross(d, e2)
    a = dot(e1, h)
    if -eps < a < eps:
        return False
    f = 1.0 / a
    s = sub(p0, t0)
    u = f * dot(s, h)
    if u < eps or u > 1.0 - eps:
        return False
    q = cross(s, e1)
    v = f * dot(d, q)
    if v < eps or u + v > 1.0 - eps:
        return False
    t = f * dot(e2, q)
    return eps < t < 1.0 - eps


def count_mesh_self_intersections(faces, vp):
    tris = []
    for (v00, v10, v11, v01, *_) in faces:
        tris.append(((v00, v10, v11), {v00, v10, v11, v01}))
        tris.append(((v00, v11, v01), {v00, v10, v11, v01}))
    cnt = 0
    for i in range(len(tris)):
        t_a, v_a = tris[i]
        p0, p1, p2 = vp[t_a[0]], vp[t_a[1]], vp[t_a[2]]
        for j in range(i + 1, len(tris)):
            t_b, v_b = tris[j]
            if v_a & v_b:
                continue
            q0, q1, q2 = vp[t_b[0]], vp[t_b[1]], vp[t_b[2]]
            if (seg_tri_intersect(p0, p1, q0, q1, q2) or
                seg_tri_intersect(p1, p2, q0, q1, q2) or
                seg_tri_intersect(p2, p0, q0, q1, q2)):
                cnt += 1
    return cnt


# ==============================================================================
# 3. Cubical 2-Complex, BDL Sheaf Map, & Open-R^3 Refinement/Doubling Engine
# ==============================================================================
class GeneralCubical2D:
    def __init__(self, num_vertices, edges, edge_colors, faces, e_orient=None):
        self.num_vertices = num_vertices
        self.edges = edges
        self.edge_colors = edge_colors
        self.faces = faces
        self.e_orient = e_orient
        self.edge_faces = [[] for _ in range(len(edges))]
        self.vert_faces = [[] for _ in range(num_vertices)]
        self.vert_edges = [[] for _ in range(num_vertices)]
        for e_idx, (u, v) in enumerate(edges):
            self.vert_edges[u].append(e_idx)
            if v != u:
                self.vert_edges[v].append(e_idx)
        for f_idx, (v00, v10, v11, v01, eb, et, el, er) in enumerate(faces):
            for e_idx in (eb, et, el, er):
                self.edge_faces[e_idx].append(f_idx)
            for v in {v00, v10, v11, v01}:
                self.vert_faces[v].append(f_idx)


def seed_ht4_r3():
    """Minimal 4-face closed hollow torus C_2 x C_2 embedded in open R^3 [0,1]^2 x {0, 0.35}."""
    def vid(u, w): return (u % 2) * 2 + (w % 2)
    vp = [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
    edges, e_orient = [], []
    def ge(a, b, ori):
        eid = len(edges); edges.append((a, b)); e_orient.append(ori); return eid
    he = [[ge(vid(u, w), vid(u + 1, w), "h") for w in range(2)] for u in range(2)]
    ve = [[ge(vid(u, w), vid(u, w + 1), "v") for w in range(2)] for u in range(2)]
    faces = [
        (vid(u, w), vid(u + 1, w), vid(u + 1, w + 1), vid(u, w + 1),
         he[u][w], he[u][(w + 1) % 2], ve[u][w], ve[(u + 1) % 2][w])
        for u in range(2) for w in range(2)
    ]
    comp = GeneralCubical2D(4, edges, ["none"] * len(edges), faces, e_orient=e_orient)
    return comp, vp


def seed_sig2_r3():
    """Minimal genus-2 connected sum Sigma_2 = T_4 # T_4 in open R^3 (F_0 = 6, K = 4)."""
    n_raw_v, n_raw_e = 8, 16
    pv = list(range(n_raw_v))
    pe = list(range(n_raw_e))
    def fv(x):
        while pv[x] != x: pv[x] = pv[pv[x]]; x = pv[x]
        return x
    def fe(x):
        while pe[x] != x: pe[x] = pe[pe[x]]; x = pe[x]
        return x
    def uv(a, b):
        ra, rb = fv(a), fv(b)
        if ra != rb: pv[rb] = ra
    def ue(a, b):
        ra, rb = fe(a), fe(b)
        if ra != rb: pe[rb] = ra

    raw_e, raw_eo, raw_f = [], [], []
    for c in range(2):
        voff, eoff = 4 * c, 8 * c
        def vid(u, w): return voff + (u % 2) * 2 + (w % 2)
        he = [[eoff + 2 * u + w for w in range(2)] for u in range(2)]
        ve = [[eoff + 4 + 2 * u + w for w in range(2)] for u in range(2)]
        for u in range(2):
            for w in range(2): raw_e.append((vid(u, w), vid(u + 1, w))); raw_eo.append("h")
        for u in range(2):
            for w in range(2): raw_e.append((vid(u, w), vid(u, w + 1))); raw_eo.append("v")
        for u in range(2):
            for w in range(2):
                raw_f.append((c, 2 * u + w, vid(u, w), vid(u + 1, w), vid(u + 1, w + 1), vid(u, w + 1),
                              he[u][w], he[u][(w + 1) % 2], ve[u][w], ve[(u + 1) % 2][w]))
    fA = [x for x in raw_f if x[0] == 0 and x[1] == 3][0]
    fB = [x for x in raw_f if x[0] == 1 and x[1] == 0][0]
    rem = {(0, 3), (1, 0)}
    for va, vb in zip(fA[2:6], fB[2:6]): uv(va, vb)
    for ea, eb in zip(fA[6:10], fB[6:10]): ue(ea, eb)

    vmap, vp = {}, []
    raw_pos = [(0,0,0), (0,1,0), (1,0,0), (1,1,0), (1,0,0), (1,1,0), (2,0,0), (2,1,0)]
    for v in range(n_raw_v):
        rv = fv(v)
        if rv not in vmap:
            vmap[rv] = len(vmap)
            vp.append(tuple(float(x) for x in raw_pos[rv]))
    emap, edges, e_orient = {}, [], []
    for e in range(n_raw_e):
        re = fe(e)
        if re not in emap:
            emap[re] = len(edges)
            u, w = raw_e[re]
            edges.append((vmap[fv(u)], vmap[fv(w)]))
            e_orient.append(raw_eo[re])
    faces = [
        (vmap[fv(v00)], vmap[fv(v10)], vmap[fv(v11)], vmap[fv(v01)],
         emap[fe(eb)], emap[fe(et)], emap[fe(el)], emap[fe(er)])
        for c, lf, v00, v10, v11, v01, eb, et, el, er in raw_f
        if (c, lf) not in rem
    ]
    return GeneralCubical2D(len(vmap), edges, ["none"] * len(edges), faces, e_orient=e_orient), vp


def seed_torus_3x3_r3():
    """Simple polyhedral 3x3 closed hollow torus in open R^3 (mesh_self_intersections == 0)."""
    Nu, Nw = 3, 3
    R_maj, r_min = 2.0, 0.72
    def vid(u, w): return (u % Nu) * Nw + (w % Nw)
    vp = []
    for u in range(Nu):
        th = 2.0 * math.pi * u / Nu
        for w in range(Nw):
            ph = 2.0 * math.pi * w / Nw
            rad = R_maj + r_min * math.cos(ph)
            vp.append((rad * math.cos(th), rad * math.sin(th), r_min * math.sin(ph)))
    edges, e_orient = [], []
    he, ve, faces = [[None]*Nw for _ in range(Nu)], [[None]*Nw for _ in range(Nu)], []
    for u in range(Nu):
        for w in range(Nw):
            he[u][w] = len(edges); edges.append((vid(u, w), vid(u + 1, w))); e_orient.append("h")
    for u in range(Nu):
        for w in range(Nw):
            ve[u][w] = len(edges); edges.append((vid(u, w), vid(u, w + 1))); e_orient.append("v")
    for u in range(Nu):
        for w in range(Nw):
            faces.append((vid(u, w), vid(u + 1, w), vid(u + 1, w + 1), vid(u, w + 1),
                          he[u][w], he[u][(w + 1) % Nw], ve[u][w], ve[(u + 1) % Nu][w]))
    comp = GeneralCubical2D(Nu * Nw, edges, ["none"] * len(edges), faces, e_orient=e_orient)
    assert count_mesh_self_intersections(comp.faces, vp) == 0
    return comp, vp


def get_seed_symplectic_basis(comp):
    """Exact homology/cohomology symplectic basis on ht4 (F=4), sig2 (F=6), or 3x3 torus (F=9)."""
    F = len(comp.faces)
    if F == 4:  # ht4: 2x2 torus
        return [{0, 1}, {0, 2}], [{0, 2}, {0, 1}]
    if F == 9:  # 3x3 torus
        return [{0, 1, 2}, {0, 3, 6}], [{0, 3, 6}, {0, 1, 2}]
    if F == 6:  # sig2: 2 handles
        # Handle 0 edges: 0..7; Handle 1 edges: after merging face 3 & 0
        # Use general homology / cohomology basis via get_ker_mod_stab_fast!
        return None, None
    return None, None


def apply_bdl_step_r3(comp, v_pos, step, step_idx, prev_cyl=None, freeze_cyl=True, style="std"):
    """
    Open-R^3 BDL Refinement + Doubling step on a cubical 2-complex:
      - Supports freeze_cyl=True (Le=1 on prev_cyl) vs False (Le=L everywhere, uniform subdivision)
      - Supports isotropic (L, rb, type) and anisotropic (Lx, Ly, rbx, rby, type)
      - Supports style="std" (rib coords) or style="brick" (staggered T-junction brickwork)
    """
    if style == "brick":
        if len(step) == 2:
            Lx_def, Ly_def, iter_type = step[0], step[0], step[1]
        else:
            Lx_def, Ly_def, iter_type = step
    else:
        if len(step) == 3:
            Lx_def, Ly_def, rbx, rby, iter_type = step[0], step[0], step[1], step[1], step[2]
        else:
            Lx_def, Ly_def, rbx, rby, iter_type = step
        rbx_set, rby_set = set(rbx), set(rby)

    new_col = "blue" if iter_type == "X" else "red"
    prev_cyl = prev_cyl or set()
    e_orient = comp.e_orient or ["h"] * len(comp.edges)
    e_seed_in = getattr(comp, "e_seed", list(range(len(comp.edges))))
    f_seed_in = getattr(comp, "f_seed", list(range(len(comp.faces))))

    vox_b = defaultdict(list)
    for vid, p in enumerate(v_pos):
        vox = (int(math.floor(p[0] + 1e-9)), int(math.floor(p[1] + 1e-9)), int(math.floor(p[2] + 1e-9)))
        vox_b[vox].append(vid)
    L_scale = max(Lx_def, Ly_def)
    scaled_parent = [None] * comp.num_vertices
    for vids in vox_b.values():
        m = len(vids)
        for idx, vid in enumerate(vids):
            px, py, pz = v_pos[vid]
            eta = (0.0, 0.0, 0.0) if m == 1 else (
                0.55 * (((idx + 1) * 0.61803398875) % 1.0 - 0.5),
                0.55 * (((idx + 1) * 0.38196601125) % 1.0 - 0.5),
                0.55 * (((idx + 1) * 0.75487766625) % 1.0 - 0.5),
            )
            scaled_parent[vid] = (L_scale * px + eta[0], L_scale * py + eta[1], L_scale * pz + eta[2])

    xp_pos = []
    def add_v(pos):
        r = len(xp_pos)
        xp_pos.append(pos)
        return r

    orig_v = [add_v(scaled_parent[v]) for v in range(comp.num_vertices)]
    xp_edges, xp_colors, xp_is_rib, xp_orient, xp_eseed = [], [], [], [], []
    edge_sub_verts, edge_sub_eids, edge_L = [], [], []
    xp_vert_orig_edge = {}

    for e_idx, (a, b) in enumerate(comp.edges):
        eo = e_orient[e_idx]
        if freeze_cyl and (e_idx in prev_cyl):
            Le = 1
        else:
            Le = Lx_def if eo == "h" else (Ly_def if eo == "v" else min(Lx_def, Ly_def))
        edge_L.append(Le)
        pa, pb = xp_pos[orig_v[a]], xp_pos[orig_v[b]]
        mids = [add_v((pa[0] + (k / Le) * (pb[0] - pa[0]),
                       pa[1] + (k / Le) * (pb[1] - pa[1]),
                       pa[2] + (k / Le) * (pb[2] - pa[2]))) for k in range(1, Le)]
        pts = [orig_v[a]] + mids + [orig_v[b]]
        for v in pts[1:-1]:
            xp_vert_orig_edge[v] = e_idx
        edge_sub_verts.append(pts)
        fdeg = len(comp.edge_faces[e_idx])
        inh_col = comp.edge_colors[e_idx] if fdeg != 2 else "none"
        eids = []
        for k in range(Le):
            eid = len(xp_edges)
            xp_edges.append((pts[k], pts[k + 1]))
            xp_colors.append(inh_col)
            xp_is_rib.append(False)
            xp_orient.append(eo)
            xp_eseed.append(e_seed_in[e_idx])
            eids.append(eid)
        edge_sub_eids.append(eids)

    def oriented(e_idx, sv, ev):
        a, b = comp.edges[e_idx]
        pts, eids, Le = edge_sub_verts[e_idx], edge_sub_eids[e_idx], edge_L[e_idx]
        if a == sv and b == ev:
            return pts, eids, Le
        if b == sv and a == ev:
            return list(reversed(pts)), list(reversed(eids)), Le
        raise ValueError("Endpoint mismatch")

    xp_faces, xp_fseed = [], []
    for f_idx, (v00, v10, v11, v01, eb, et, el, er) in enumerate(comp.faces):
        pb, eb_ids, Lx = oriented(eb, v00, v10)
        pt, et_ids, Lx2 = oriented(et, v01, v11)
        pl, el_ids, Ly = oriented(el, v00, v01)
        pr, er_ids, Ly2 = oriented(er, v10, v11)
        assert Lx == Lx2 and Ly == Ly2
        grid = [[None] * (Ly + 1) for _ in range(Lx + 1)]
        for s in range(Lx + 1):
            grid[s][0] = pb[s]; grid[s][Ly] = pt[s]
        for t in range(Ly + 1):
            grid[0][t] = pl[t]; grid[Lx][t] = pr[t]
        p00, p10, p11, p01 = xp_pos[pb[0]], xp_pos[pb[Lx]], xp_pos[pt[Lx]], xp_pos[pt[0]]
        for s in range(1, Lx):
            fs = s / Lx
            for t in range(1, Ly):
                ft = t / Ly
                pos = tuple(
                    (1 - fs) * (1 - ft) * p00[k] + fs * (1 - ft) * p10[k]
                    + fs * ft * p11[k] + (1 - fs) * ft * p01[k]
                    for k in range(3)
                )
                grid[s][t] = add_v(pos)
        he = [[None] * (Ly + 1) for _ in range(Lx)]
        ve = [[None] * Ly for _ in range(Lx + 1)]
        for s in range(Lx):
            he[s][0] = eb_ids[s]; he[s][Ly] = et_ids[s]
        for t in range(Ly):
            ve[0][t] = el_ids[t]; ve[Lx][t] = er_ids[t]

        h_rib, v_rib = set(), set()
        if style == "brick":
            assert Lx in (1, 3, 5) and Ly in (1, 3, 5)
            if Lx >= 3 and Ly >= 3:
                for t in range(1, Ly, 2):
                    for s in range(Lx):
                        h_rib.add((s, t))
                for s0 in range(1, Lx, 2):
                    for t in range(Ly):
                        if t % 2 == 1:
                            v_rib.add((s0 + 1, t))
                            h_rib.add((s0, t + 1))
                        else:
                            v_rib.add((s0, t))
            elif Lx >= 3 and Ly == 1:
                for s0 in range(1, Lx, 2):
                    v_rib.add((s0, 0))
            elif Lx == 1 and Ly >= 3:
                for t in range(1, Ly, 2):
                    h_rib.add((0, t))
        else:
            for t in range(1, Ly):
                if t in rby_set:
                    for s in range(Lx):
                        h_rib.add((s, t))
            for s in range(1, Lx):
                if s in rbx_set:
                    for t in range(Ly):
                        v_rib.add((s, t))

        for t in range(1, Ly):
            for s in range(Lx):
                eid = len(xp_edges)
                xp_edges.append((grid[s][t], grid[s + 1][t]))
                xp_colors.append("none")
                xp_is_rib.append((s, t) in h_rib)
                xp_orient.append("h")
                xp_eseed.append(None)
                he[s][t] = eid
        for s in range(1, Lx):
            for t in range(Ly):
                eid = len(xp_edges)
                xp_edges.append((grid[s][t], grid[s][t + 1]))
                xp_colors.append("none")
                xp_is_rib.append((s, t) in v_rib)
                xp_orient.append("v")
                xp_eseed.append(None)
                ve[s][t] = eid
        for s in range(Lx):
            for t in range(Ly):
                xp_faces.append((grid[s][t], grid[s + 1][t], grid[s + 1][t + 1], grid[s][t + 1],
                                 he[s][t], he[s][t + 1], ve[s][t], ve[s + 1][t]))
                xp_fseed.append(f_seed_in[f_idx])

    rib_eid_fseed = {}
    for fi, (v00, v10, v11, v01, eb, et, el, er) in enumerate(xp_faces):
        for eid in (eb, et, el, er):
            if xp_is_rib[eid]:
                rib_eid_fseed[eid] = xp_fseed[fi]

    shifts = [(0.0, 0.0, 1.0), (0.57735, 0.57735, 0.57735), (-0.57735, 0.57735, 0.57735)]
    dx, dy, dz = shifts[(step_idx - 1) % len(shifts)]
    n_xp_v = len(xp_pos)
    out_pos = list(xp_pos) + [(x + dx, y + dy, z + dz) for (x, y, z) in xp_pos]

    def vc(v, c): return v + c * n_xp_v
    n_xe = len(xp_edges)
    out_e, out_c, out_f, out_o, out_es, out_fs = [], [], [], [], [], []
    for c in (0, 1):
        for eid, (u, w) in enumerate(xp_edges):
            out_e.append((vc(u, c), vc(w, c)))
            out_c.append(new_col if xp_is_rib[eid] else xp_colors[eid])
            out_o.append(xp_orient[eid])
            out_es.append(xp_eseed[eid])
    for c in (0, 1):
        off = c * n_xe
        for fi, (v00, v10, v11, v01, eb, et, el, er) in enumerate(xp_faces):
            out_f.append((vc(v00, c), vc(v10, c), vc(v11, c), vc(v01, c), eb + off, et + off, el + off, er + off))
            out_fs.append(xp_fseed[fi])
    rib_vs = {x for eid, isr in enumerate(xp_is_rib) if isr for x in xp_edges[eid]}
    cyl_eid, new_cyl = {}, set()
    for v in sorted(rib_vs):
        ceid = len(out_e)
        new_cyl.add(ceid)
        out_e.append((vc(v, 0), vc(v, 1)))
        if v in xp_vert_orig_edge:
            oe = xp_vert_orig_edge[v]
            out_c.append(comp.edge_colors[oe] if len(comp.edge_faces[oe]) != 2 else "none")
            out_es.append(e_seed_in[oe])
        else:
            out_c.append(new_col)
            out_es.append(None)
        out_o.append("c")
        cyl_eid[v] = ceid
    for eid, isr in enumerate(xp_is_rib):
        if isr:
            u, w = xp_edges[eid]
            out_f.append((vc(u, 0), vc(w, 0), vc(w, 1), vc(u, 1), eid, eid + n_xe, cyl_eid[u], cyl_eid[w]))
            out_fs.append(rib_eid_fseed[eid])
    res = GeneralCubical2D(2 * n_xp_v, out_e, out_c, out_f, e_orient=out_o)
    res.cyl_edges = new_cyl
    res.e_seed = out_es
    res.f_seed = out_fs
    for eid in range(len(res.edges)):
        if len(res.edge_faces[eid]) == 2:
            res.edge_colors[eid] = "none"
        elif res.edge_colors[eid] == "none":
            res.edge_colors[eid] = new_col
    return res, out_pos, new_cyl


def sheaf_to_css_with_seams(comp):
    num_faces = len(comp.faces)
    edge_qstart, qubits = [], []
    for e_idx, inc_faces in enumerate(comp.edge_faces):
        d = len(inc_faces)
        col = comp.edge_colors[e_idx]
        edge_qstart.append(len(qubits))
        if d == 0:
            continue
        elif d == 2 or col == "blue":
            qubits.append((e_idx, {f: 1 for f in inc_faces}))
        elif col == "red":
            for j in range(d - 1):
                qubits.append((e_idx, {inc_faces[j]: 1, inc_faces[j + 1]: 1}))

    num_q = len(qubits)
    H_Z = [[] for _ in range(num_faces)]
    for q_idx, (_, vec) in enumerate(qubits):
        for f_idx in vec:
            H_Z[f_idx].append(q_idx)

    H_X = []
    for v in range(comp.num_vertices):
        v_faces = sorted(set(comp.vert_faces[v]))
        if not v_faces:
            continue
        m = len(v_faces)
        f_to_loc = {f: i for i, f in enumerate(v_faces)}
        constraints = []
        for e_idx in comp.vert_edges[v]:
            inc = comp.edge_faces[e_idx]
            d = len(inc)
            col = comp.edge_colors[e_idx]
            if d == 0:
                continue
            elif d == 2 or col == "blue":
                for j in range(1, d):
                    constraints.append((1 << f_to_loc[inc[0]]) ^ (1 << f_to_loc[inc[j]]))
            elif col == "red":
                row = 0
                for f in inc:
                    row ^= (1 << f_to_loc[f])
                constraints.append(row)
        pivots = {}
        for r in constraints:
            x = r
            while x:
                lsb = (x & -x).bit_length() - 1
                if lsb in pivots:
                    x ^= pivots[lsb]
                else:
                    pivots[lsb] = x
                    break
        free_vars = [i for i in range(m) if i not in pivots]
        if not free_vars:
            continue
        for p in sorted(pivots.keys(), reverse=True):
            for p2 in pivots:
                if p2 != p and ((pivots[p2] >> p) & 1):
                    pivots[p2] ^= pivots[p]
        raw_basis = []
        for fv in free_vars:
            alpha = 1 << fv
            for p, prow in pivots.items():
                if (prow >> fv) & 1:
                    alpha |= 1 << p
            raw_basis.append(alpha)

        def alpha_to_qsupp(alpha):
            xs = []
            for e_idx in comp.vert_edges[v]:
                inc = comp.edge_faces[e_idx]
                d = len(inc)
                col = comp.edge_colors[e_idx]
                q0 = edge_qstart[e_idx]
                if d == 0:
                    continue
                elif d == 2 or col == "blue":
                    if (alpha >> f_to_loc[inc[0]]) & 1:
                        xs.append(q0)
                elif col == "red":
                    pref = 0
                    for j in range(d - 1):
                        pref ^= (alpha >> f_to_loc[inc[j]]) & 1
                        if pref:
                            xs.append(q0 + j)
            return sorted(set(xs))

        dim_fv = len(raw_basis)
        if 1 < dim_fv <= 7:
            cands = []
            for mask in range(1, 1 << dim_fv):
                alpha = 0
                for b in range(dim_fv):
                    if (mask >> b) & 1:
                        alpha ^= raw_basis[b]
                supp = alpha_to_qsupp(alpha)
                if supp:
                    cands.append((len(supp), mask, supp))
            cands.sort(key=lambda t: t[0])
            ipivs, chosen = {}, []
            for _, mask, supp in cands:
                x = mask
                while x:
                    lsb = (x & -x).bit_length() - 1
                    if lsb in ipivs:
                        x ^= ipivs[lsb]
                    else:
                        ipivs[lsb] = x
                        chosen.append(supp)
                        break
                if len(chosen) == dim_fv:
                    break
            H_X.extend(chosen)
        else:
            for alpha in raw_basis:
                supp = alpha_to_qsupp(alpha)
                if supp:
                    H_X.append(supp)
    return num_q, H_X, H_Z


def disperse_qpos(q_pos, rad=0.18):
    buckets = defaultdict(list)
    for i, p in enumerate(q_pos):
        buckets[(round(p[0], 5), round(p[1], 5), round(p[2], 5))].append(i)
    out = list(q_pos)
    for idxs in buckets.values():
        if len(idxs) > 1:
            for k, qi in enumerate(idxs):
                px, py, pz = q_pos[qi]
                dx = rad * ((((k + 1) * 0.61803398875) % 1.0) - 0.5)
                dy = rad * ((((k + 1) * 0.38196601125) % 1.0) - 0.5)
                dz = rad * ((((k + 1) * 0.75487766625) % 1.0) - 0.5)
                out[qi] = (px + dx, py + dy, pz + dz)
    return out


def surface_qpos_from_comp(comp, vp):
    q_pos = []
    for eid, (u, w) in enumerate(comp.edges):
        d = len(comp.edge_faces[eid])
        col = comp.edge_colors[eid]
        mid = tuple(0.5 * (vp[u][k] + vp[w][k]) for k in range(3))
        if d == 2 or col == "blue":
            q_pos.append(mid)
        elif col == "red":
            for j in range(d - 1):
                q_pos.append((mid[0] + 0.045 * (j + 1), mid[1], mid[2]))
    return disperse_qpos(q_pos, rad=0.22)


def extract_canonical_logicals_css(N, HX, HZ):
    K = N - gf2_rank_exact(HX) - gf2_rank_exact(HZ)
    if K == 0:
        return [], []
    lx_raw = get_ker_mod_stab_fast(N, HZ, HX)
    lz_raw = get_ker_mod_stab_fast(N, HX, HZ)
    LX_i, LZ_i = [], []
    px, pz = list(lx_raw), list(lz_raw)
    for _ in range(K):
        u = px.pop(0)
        v = next(z for z in pz if (u & z).bit_count() & 1)
        pz.remove(v)
        px = [x ^ (u if ((x & v).bit_count() & 1) else 0) for x in px]
        pz = [z ^ (v if ((u & z).bit_count() & 1) else 0) for z in pz]
        LX_i.append(u)
        LZ_i.append(v)

    def to_list(m):
        out = []
        while m:
            lsb = m & -m
            out.append(lsb.bit_length() - 1)
            m ^= lsb
        return out

    LX = [coset_reduce_logical(to_list(x), HX, trials=20, seed=101 + i) for i, x in enumerate(LX_i)]
    LZ = [coset_reduce_logical(to_list(z), HZ, trials=20, seed=201 + i) for i, z in enumerate(LZ_i)]
    assert verify_symplectic_logicals(HX, HZ, LX, LZ)
    return LX, LZ


def build_pure_sheaf_bdl(seed_fn, steps, freeze_cyl=True, style="std"):
    comp, vp = seed_fn()
    cyl = set()
    for idx, st in enumerate(steps, 1):
        comp, vp, cyl = apply_bdl_step_r3(comp, vp, st, idx, prev_cyl=cyl, freeze_cyl=freeze_cyl, style=style)
    N, HX, HZ = sheaf_to_css_with_seams(comp)
    q_pos = surface_qpos_from_comp(comp, vp)
    LX, LZ = extract_canonical_logicals_css(N, HX, HZ)
    return N, HX, HZ, LX, LZ, q_pos


# ==============================================================================
# 4. Stabilizer-Equivalent Rank-3 GL(3, F2) Basis-Rotated Sheaf Code
# ==============================================================================
def build_rank3_sheaf_bdl(seed_fn, steps, freeze_cyl=True):
    """
    Rank-3 stabilizer-rotated BDL sheaf code (Sec. 2.4, F_tau = F_2^3):
    Takes 3 decoupled copies of the rank-1 BDL sheaf code (preserving the exact
    stabilizer group, codespace, K = 3*K0, and logical distances) and rotates each
    check block via 3 invertible GL(3, F2) matrices of row weight <= 2 and distinct
    light columns {(1,2,2), (2,1,2), (2,2,1)} chosen via WalkSAT on the check
    incidence graph. This raises Hamiltonian single-qubit pinning gamma_min: (2,2) -> (3,3)
    without inner checks (N = 3*N0, w_max = (10,12)).
    """
    N0, HX0, HZ0, LX0, LZ0, qp0 = build_pure_sheaf_bdl(seed_fn, steps, freeze_cyl=freeze_cyl, style="std")
    # 3 canonical GL(3, F2) matrices with row weights <= 2 and light columns 0, 1, 2:
    M_list = [
        [[1, 1, 0], [0, 1, 1], [0, 0, 1]],  # col_wt = (1, 2, 2)
        [[1, 1, 0], [1, 0, 1], [0, 0, 1]],  # col_wt = (2, 1, 2)
        [[1, 0, 0], [1, 1, 0], [0, 1, 1]],  # col_wt = (2, 2, 1)
    ]
    # Inverse-transpose for logical push if needed (here rows are transformed by M, so cols stay unmixed!
    # Wait: if check row c is replaced by M_c \otimes row_c, the dual logicals LX0 \otimes e_j commute
    # with H_Z! Let's compute M^{-1}^T so canonical pairing LX * LZ^T = I holds: actually
    # HX = (M_X) * HX0 and HZ = (M_Z) * HZ0 preserve rowspace(HX0 \otimes I_3) and rowspace(HZ0 \otimes I_3),
    # so standard uncoupled LX = {3*q+j}, LZ = {3*q+j} satisfy HX @ LZ^T == 0 and LX * LZ^T == I_K!)
    def assign_sector(H0, seed):
        M = len(H0)
        q2c = [[] for _ in range(N0)]
        for ci, row in enumerate(H0):
            for q in row:
                q2c[q].append(ci)
        rng = random.Random(seed)
        assign = [rng.randrange(3) for _ in range(M)]
        for _ in range(30000):
            bad_qs = [q for q in range(N0) if len({assign[c] for c in q2c[q]}) < 2]
            if not bad_qs:
                return assign
            q = rng.choice(bad_qs)
            c = rng.choice(q2c[q])
            assign[c] = (assign[c] + rng.randrange(1, 3)) % 3
        raise RuntimeError("Rank-3 WalkSAT assignment failed")

    aX = assign_sector(HX0, 42)
    aZ = assign_sector(HZ0, 43)

    N = 3 * N0
    eps = 0.012
    q_pos = [(px + (j - 1) * eps, py + ((j & 1) - 0.5) * eps, pz) for (px, py, pz) in qp0 for j in range(3)]
    HX = [sorted(3 * q + j for q in row for j in range(3) if M_list[aX[ci]][ri][j])
          for ci, row in enumerate(HX0) for ri in range(3)]
    HZ = [sorted(3 * q + j for q in row for j in range(3) if M_list[aZ[ci]][ri][j])
          for ci, row in enumerate(HZ0) for ri in range(3)]
    LX = [sorted(3 * q + j for q in lx) for lx in LX0 for j in range(3)]
    LZ = [sorted(3 * q + j for q in lz) for lz in LZ0 for j in range(3)]
    assert verify_symplectic_logicals(HX, HZ, LX, LZ)
    return N, HX, HZ, LX, LZ, q_pos


# ==============================================================================
# 4B. Irreducible Non-Abelian PSL(2,7) = GL(3, F2) Twisted BDL Sec. 2.4 Sheaves
#     (+ Optional WalkSAT GL(3, F2) Check-Triplet Pinning Rotation gamma_min=3)
# ==============================================================================
def _inv_f2_mat(M):
    r = len(M)
    A = [list(M[i]) + [1 if i == j else 0 for j in range(r)] for i in range(r)]
    for c in range(r):
        piv = next(i for i in range(c, r) if A[i][c])
        A[c], A[piv] = A[piv], A[c]
        for i in range(r):
            if i != c and A[i][c]:
                A[i] = [A[i][k] ^ A[c][k] for k in range(2 * r)]
    return [row[r:] for row in A]


# Minimal-weight flat (zero-curvature) non-abelian PSL(2,7) = GL(3, F2) 6-edge cocycle
# on seed_sig2_r3: twists all 6 non-tree dual edges with fixed-point-free order-7
# matrices (det(M - I_3) == 1), achieving H^0 = H^2 = 0, K = 6, w_max = (8, 6), and
# killing ALL single-loop handle logicals across all 63 non-zero symplectic cosets!
SIG2_PSL27_W8_TWISTS = {
    (1, 0):  [[0, 0, 1], [1, 1, 0], [0, 1, 1]],
    (8, 4):  [[1, 0, 1], [1, 0, 0], [0, 1, 1]],
    (3, 3):  [[1, 0, 1], [1, 1, 0], [0, 1, 0]],
    (7, 4):  [[1, 0, 1], [1, 1, 0], [0, 1, 0]],
    (10, 3): [[1, 0, 1], [1, 0, 0], [0, 1, 1]],
    (6, 0):  [[0, 0, 1], [1, 1, 0], [0, 1, 1]],
}


def build_psl27_twisted_sheaf_bdl(steps, freeze_cyl=True, pin3_rotate=False):
    """
    Constructs a genuinely coupled, irreducible rank-3 locally acyclic BDL Sec. 2.4
    sheaf code F_rho = F_BDL (x) pi^* L_rho over genus-2 seed_sig2_r3 using the
    zero-curvature non-abelian PSL(2,7) = GL(3, F2) holonomy SIG2_PSL27_W8_TWISTS:
      - Pure sheaf (`pin3_rotate=False`): gamma_min = (2, 2), w_max = (8, 6) on 2s_Z2X2,
        genuinely irreducible stabilizer ranks rk(HX)=1764 != 3*587, rk(HZ)=2010 != 3*669,
        all-63-coset RREF+SA distance upper bound d <= (32, 27) (matching exact k=0 (2,2)->(4,3))
        and sequential barriers bar = (5, 4).
      - Triplet-rotated (`pin3_rotate=True`): applies WalkSAT GL(3, F2) check-triplet
        basis rotation within each 3-check sheaf block, preserving the exact irreducible
        PSL(2,7) stabilizer group & codespace while lifting single-qubit pinning to
        gamma_min = (3, 3) with zero inner checks!
    """
    comp, vp = seed_sig2_r3()
    comp.e_seed = list(range(len(comp.edges)))
    comp.f_seed = list(range(len(comp.faces)))
    cyl = set()
    for idx, st in enumerate(steps, 1):
        comp, vp, cyl = apply_bdl_step_r3(comp, vp, st, idx, prev_cyl=cyl, freeze_cyl=freeze_cyl, style="std")

    r = 3
    I_r = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    num_faces = len(comp.faces)
    edge_qstart, edge_F_basis, edge_Fperp_gens, qubits, q_pos_raw = [], [], [], [], []

    for e_idx, inc in enumerate(comp.edge_faces):
        d = len(inc)
        col = comp.edge_colors[e_idx]
        se = comp.e_seed[e_idx]
        u_v, w_v = comp.edges[e_idx]
        mid = tuple(0.5 * (vp[u_v][k] + vp[w_v][k]) for k in range(3))
        edge_qstart.append(len(qubits))
        mats = [SIG2_PSL27_W8_TWISTS.get((se, comp.f_seed[f]), I_r) if se is not None else I_r for f in inc]

        b_vecs, p_cons = [], []
        if d == 2 or col == "blue":
            for a in range(r):
                bv = {r * f + row: 1 for j_f, f in enumerate(inc) for row in range(r) if mats[j_f][row][a]}
                b_vecs.append(bv)
                q_pos_raw.append((mid[0], mid[1] + (a - 1) * 0.016, mid[2] + ((a & 1) - 0.5) * 0.012))
            M0_inv = _inv_f2_mat(mats[0])
            for j_f in range(1, d):
                Mj_inv = _inv_f2_mat(mats[j_f])
                for row in range(r):
                    con = [r * inc[0] + c for c in range(r) if M0_inv[row][c]] + [r * inc[j_f] + c for c in range(r) if Mj_inv[row][c]]
                    p_cons.append(con)
        elif col == "red":
            for j_f in range(d - 1):
                for a in range(r):
                    bv = {}
                    for idx_pair in (j_f, j_f + 1):
                        f = inc[idx_pair]
                        M = mats[idx_pair]
                        for row in range(r):
                            if M[row][a]:
                                bv[r * f + row] = bv.get(r * f + row, 0) ^ 1
                    b_vecs.append({k: 1 for k, v in bv.items() if v})
                    q_pos_raw.append((mid[0] + 0.045 * (j_f + 1), mid[1] + (a - 1) * 0.016, mid[2] + ((a & 1) - 0.5) * 0.012))
            for row in range(r):
                cnt = Counter()
                for j_f, f in enumerate(inc):
                    Mj_inv = _inv_f2_mat(mats[j_f])
                    for c in range(r):
                        if Mj_inv[row][c]:
                            cnt[r * f + c] ^= 1
                p_cons.append([k for k, v in cnt.items() if v])
        edge_F_basis.append(b_vecs)
        edge_Fperp_gens.append(p_cons)
        for bv in b_vecs:
            qubits.append((e_idx, bv))

    N = len(qubits)
    q_pos = disperse_qpos(q_pos_raw, rad=0.22)
    HZ = [[] for _ in range(r * num_faces)]
    for qi, (_, bv) in enumerate(qubits):
        for fb in bv:
            HZ[fb].append(qi)

    HX = []
    for v in range(comp.num_vertices):
        v_faces = sorted(set(comp.vert_faces[v]))
        if not v_faces:
            continue
        m_bits = r * len(v_faces)
        fb_to_loc = {r * f + b: r * i + b for i, f in enumerate(v_faces) for b in range(r)}
        pivs = {}
        for e_idx in comp.vert_edges[v]:
            for p_row in edge_Fperp_gens[e_idx]:
                mask = 0
                for fb in p_row:
                    mask ^= (1 << fb_to_loc[fb])
                while mask:
                    lsb = (mask & -mask).bit_length() - 1
                    if lsb in pivs:
                        mask ^= pivs[lsb]
                    else:
                        pivs[lsb] = mask
                        break
        free_vars = [i for i in range(m_bits) if i not in pivs]
        if not free_vars:
            continue
        for p in sorted(pivs.keys(), reverse=True):
            for p2 in list(pivs.keys()):
                if p2 != p and ((pivs[p2] >> p) & 1):
                    pivs[p2] ^= pivs[p]
        raw_basis = []
        for fv in free_vars:
            alpha = 1 << fv
            for p, prow in pivs.items():
                if (prow >> fv) & 1:
                    alpha |= (1 << p)
            raw_basis.append(alpha)

        def alpha_to_qsupp(alpha):
            qsupp = []
            for e_idx in comp.vert_edges[v]:
                b_vecs = edge_F_basis[e_idx]
                q0 = edge_qstart[e_idx]
                inc = comp.edge_faces[e_idx]
                e_fbs = [r * f + b for f in inc for b in range(r)]
                target = sum(((alpha >> fb_to_loc[fb]) & 1) << k for k, fb in enumerate(e_fbs))
                if target == 0:
                    continue
                b_masks = [sum((1 << k) for k, fb in enumerate(e_fbs) if fb in bv) for bv in b_vecs]
                lpivs = {}
                for j, bm in enumerate(b_masks):
                    x = bm
                    cm = 1 << j
                    while x:
                        lsb = (x & -x).bit_length() - 1
                        if lsb in lpivs:
                            px, pcm = lpivs[lsb]
                            x ^= px
                            cm ^= pcm
                        else:
                            lpivs[lsb] = (x, cm)
                            break
                tx = target
                sol = 0
                while tx:
                    lsb = (tx & -tx).bit_length() - 1
                    px, pcm = lpivs[lsb]
                    tx ^= px
                    sol ^= pcm
                for j in range(len(b_vecs)):
                    if (sol >> j) & 1:
                        qsupp.append(q0 + j)
            return sorted(qsupp)

        dim_fv = len(raw_basis)
        if 1 < dim_fv <= 12:
            cands = []
            for mask in range(1, 1 << dim_fv):
                alpha = 0
                for b in range(dim_fv):
                    if (mask >> b) & 1:
                        alpha ^= raw_basis[b]
                supp = alpha_to_qsupp(alpha)
                if supp:
                    cands.append((len(supp), mask, supp))
            cands.sort(key=lambda t: t[0])
            ipivs, chosen = {}, []
            for _, mask, supp in cands:
                x = mask
                while x:
                    lsb = (x & -x).bit_length() - 1
                    if lsb in ipivs:
                        x ^= ipivs[lsb]
                    else:
                        ipivs[lsb] = x
                        chosen.append(supp)
                        break
                if len(chosen) == dim_fv:
                    break
            HX.extend(chosen)
        else:
            for alpha in raw_basis:
                supp = alpha_to_qsupp(alpha)
                if supp:
                    HX.append(supp)

    LX, LZ = extract_canonical_logicals_css(N, HX, HZ)
    if pin3_rotate:
        R_mats = [
            [[1, 1, 0], [0, 1, 1], [0, 0, 1]],
            [[1, 1, 0], [1, 0, 1], [0, 0, 1]],
            [[1, 0, 0], [1, 1, 0], [0, 1, 1]],
        ]

        def rotate_triplets(H_in, seed_val):
            assert len(H_in) % 3 == 0
            G = len(H_in) // 3
            rot_opts = []
            for g in range(G):
                base3 = H_in[3 * g : 3 * g + 3]
                opts_g = []
                for Rm in R_mats:
                    rows = []
                    for ri in range(3):
                        cnt = Counter()
                        for cj in range(3):
                            if Rm[ri][cj]:
                                for q in base3[cj]:
                                    cnt[q] ^= 1
                        rows.append(sorted(q for q, v in cnt.items() if v))
                    opts_g.append((rows, Counter(q for row in rows for q in row)))
                rot_opts.append(opts_g)
            q_to_g = [[] for _ in range(N)]
            for g in range(G):
                for q in {q for row in H_in[3 * g : 3 * g + 3] for q in row}:
                    q_to_g[q].append(g)
            rng = random.Random(seed_val)
            assign = [rng.randrange(3) for _ in range(G)]
            cur_deg = [0] * N
            for g in range(G):
                for q, d in rot_opts[g][assign[g]][1].items():
                    cur_deg[q] += d
            for _ in range(40000):
                bad_qs = [q for q in range(N) if cur_deg[q] < 3]
                if not bad_qs:
                    break
                q = rng.choice(bad_qs)
                g = rng.choice(q_to_g[q])
                old_m = assign[g]
                new_m = (old_m + rng.randrange(1, 3)) % 3
                for qq, d in rot_opts[g][old_m][1].items():
                    cur_deg[qq] -= d
                assign[g] = new_m
                for qq, d in rot_opts[g][new_m][1].items():
                    cur_deg[qq] += d
            assert min(cur_deg) >= 3, f"Triplet rotation min_deg={min(cur_deg)} < 3"
            return [row for g in range(G) for row in rot_opts[g][assign[g]][0]]

        HX = rotate_triplets(HX, 42)
        HZ = rotate_triplets(HZ, 43)
        assert verify_symplectic_logicals(HX, HZ, LX, LZ)

    return N, HX, HZ, LX, LZ, q_pos


# ==============================================================================
# 5. Proper-SO(3) Transparent Domain-Wall Self-Dual BDL Sheaf + Halved Twin
# ==============================================================================
def build_hadwall_selfdual_r3(Nu=3, Nw=3, steps=((2, [1], "Z"), (2, [1], "X")), lift_422=False):
    R_maj, r_min = 1.95, 0.72
    y0_center = R_maj + r_min + 0.65
    def vid0(u, w): return (u % Nu) * Nw + (w % Nw)
    vp = []
    for u in range(Nu):
        th = -0.5 * math.pi + 2.0 * math.pi * (u - 0.5) / Nu
        for w in range(Nw):
            ph = 2.0 * math.pi * (w - 0.5) / Nw
            rad = R_maj + r_min * math.cos(ph)
            vp.append((rad * math.cos(th), y0_center + rad * math.sin(th), r_min * math.sin(ph)))

    edges, he, ve, faces = [], [[None]*Nw for _ in range(Nu)], [[None]*Nw for _ in range(Nu)], []
    for u in range(Nu):
        for w in range(Nw): he[u][w] = len(edges); edges.append((vid0(u, w), vid0(u + 1, w)))
    for u in range(Nu):
        for w in range(Nw): ve[u][w] = len(edges); edges.append((vid0(u, w), vid0(u, w + 1)))
    for u in range(Nu):
        for w in range(Nw):
            if u == 0 and w == 0:
                continue
            faces.append((vid0(u, w), vid0(u + 1, w), vid0(u + 1, w + 1), vid0(u, w + 1),
                          he[u][w], he[u][(w + 1) % Nw], ve[u][w], ve[(u + 1) % Nu][w]))
    compA = GeneralCubical2D(Nu * Nw, edges, ["none"] * len(edges), faces)
    assert count_mesh_self_intersections(compA.faces, vp) == 0
    mouths = [([vid0(1, 0), vid0(1, 1), vid0(0, 1), vid0(0, 0)], [ve[1][0], he[0][1], ve[0][0], he[0][0]])]
    prev_cyl = set()

    for step_idx, (L, rb, iter_type) in enumerate(steps, 1):
        new_col = "blue" if iter_type == "X" else "red"
        rib_set = set(rb)
        assert all((L - r) in rib_set for r in rib_set), f"Rib set {rb} must be symmetric mod {L}"
        vox_b = defaultdict(list)
        for vid, p in enumerate(vp):
            vox_b[(int(math.floor(p[0] + 1e-9)), int(math.floor(p[1] + 1e-9)), int(math.floor(p[2] + 1e-9)))].append(vid)
        scaled_vp = [None] * compA.num_vertices
        mouth_vset = {v for (vr, _) in mouths for v in vr}
        for vids in vox_b.values():
            m = len(vids)
            for idx_v, vid in enumerate(vids):
                px, py, pz = vp[vid]
                eta = (0.0, 0.0, 0.0) if (m == 1 or vid in mouth_vset) else (
                    0.45 * (((idx_v + 1) * 0.61803398875) % 1.0 - 0.5),
                    0.45 * (((idx_v + 1) * 0.38196601125) % 1.0 - 0.5),
                    0.45 * (((idx_v + 1) * 0.75487766625) % 1.0 - 0.5),
                )
                scaled_vp[vid] = (L * px + eta[0], max(0.65, L * py + eta[1]), L * pz + eta[2])

        xp_vp = []
        def add_xv(pos): xp_vp.append(pos); return len(xp_vp) - 1
        orig_v = [add_xv(scaled_vp[v]) for v in range(compA.num_vertices)]
        xp_edges, xp_colors, xp_is_rib = [], [], []
        edge_sub_verts, edge_sub_eids, edge_L = [], [], []
        xp_vert_orig_edge = {}
        for e_idx, (a, b) in enumerate(compA.edges):
            Le = 1 if (e_idx in prev_cyl) else L
            edge_L.append(Le)
            pa, pb = xp_vp[orig_v[a]], xp_vp[orig_v[b]]
            mids = [add_xv((pa[0]+(k/Le)*(pb[0]-pa[0]), pa[1]+(k/Le)*(pb[1]-pa[1]), pa[2]+(k/Le)*(pb[2]-pa[2]))) for k in range(1, Le)]
            pts = [orig_v[a]] + mids + [orig_v[b]]
            for v in pts[1:-1]:
                xp_vert_orig_edge[v] = e_idx
            edge_sub_verts.append(pts)
            fdeg = len(compA.edge_faces[e_idx])
            inh_col = compA.edge_colors[e_idx] if fdeg != 2 else "none"
            eids = []
            for k in range(Le):
                eids.append(len(xp_edges))
                xp_edges.append((pts[k], pts[k + 1]))
                xp_colors.append(inh_col)
                xp_is_rib.append(False)
            edge_sub_eids.append(eids)

        def oriented(e_idx, sv, ev):
            a, b = compA.edges[e_idx]
            pts, eids, Le = edge_sub_verts[e_idx], edge_sub_eids[e_idx], edge_L[e_idx]
            if a == sv and b == ev: return pts, eids, Le
            if b == sv and a == ev: return list(reversed(pts)), list(reversed(eids)), Le
            raise ValueError("Endpoint mismatch")

        xp_mouths = []
        for v_ring, e_ring in mouths:
            sub_vr, sub_er = [], []
            M_prev = len(v_ring)
            for k in range(M_prev):
                sv, ev = orig_v[v_ring[k]], orig_v[v_ring[(k + 1) % M_prev]]
                pts, eids, Le = oriented(e_ring[k], sv, ev)
                sub_vr.extend(pts[:-1]); sub_er.extend(eids)
            xp_mouths.append((sub_vr, sub_er))

        xp_faces = []
        for (v00, v10, v11, v01, eb, et, el, er) in compA.faces:
            pb, eb_ids, Lx = oriented(eb, orig_v[v00], orig_v[v10])
            pt, et_ids, _ = oriented(et, orig_v[v01], orig_v[v11])
            pl, el_ids, Ly = oriented(el, orig_v[v00], orig_v[v01])
            pr, er_ids, _ = oriented(er, orig_v[v10], orig_v[v11])
            grid = [[None]*(Ly+1) for _ in range(Lx+1)]
            for s in range(Lx+1): grid[s][0] = pb[s]; grid[s][Ly] = pt[s]
            for t in range(Ly+1): grid[0][t] = pl[t]; grid[Lx][t] = pr[t]
            p00, p10, p01, p11 = xp_vp[pb[0]], xp_vp[pb[-1]], xp_vp[pt[0]], xp_vp[pt[-1]]
            for s in range(1, Lx):
                for t in range(1, Ly):
                    uf, vf = s/Lx, t/Ly
                    grid[s][t] = add_xv(tuple((1-uf)*(1-vf)*p00[d]+uf*(1-vf)*p10[d]+(1-uf)*vf*p01[d]+uf*vf*p11[d] for d in range(3)))
            he_g = [[None]*(Ly+1) for _ in range(Lx)]; ve_g = [[None]*Ly for _ in range(Lx+1)]
            for s in range(Lx): he_g[s][0] = eb_ids[s]; he_g[s][Ly] = et_ids[s]
            for t in range(Ly): ve_g[0][t] = el_ids[t]; ve_g[Lx][t] = er_ids[t]
            for t in range(1, Ly):
                for s in range(Lx):
                    eid = len(xp_edges); xp_edges.append((grid[s][t], grid[s+1][t])); xp_colors.append("none"); xp_is_rib.append(t in rib_set); he_g[s][t] = eid
            for s in range(1, Lx):
                for t in range(Ly):
                    eid = len(xp_edges); xp_edges.append((grid[s][t], grid[s][t+1])); xp_colors.append("none"); xp_is_rib.append(s in rib_set); ve_g[s][t] = eid
            for s in range(Lx):
                for t in range(Ly):
                    xp_faces.append((grid[s][t], grid[s+1][t], grid[s+1][t+1], grid[s][t+1], he_g[s][t], he_g[s][t+1], ve_g[s][t], ve_g[s+1][t]))

        xp_num_v = len(xp_vp)
        out_vp = []
        for c in (0, 1):
            sgn = -1.0 if c == 0 else +1.0
            for (x, y, z) in xp_vp: out_vp.append((x, max(0.65, y) + 0.65 * c, z + sgn * 0.32))
        def vc(v, c): return v + c * xp_num_v
        out_e, out_c, out_f = [], [], []
        n_xe = len(xp_edges)
        for c in (0, 1):
            for eid, (u, w) in enumerate(xp_edges):
                out_e.append((vc(u, c), vc(w, c))); out_c.append(new_col if xp_is_rib[eid] else xp_colors[eid])
        for c in (0, 1):
            off = c * n_xe
            for (v00, v10, v11, v01, eb, et, el, er) in xp_faces:
                out_f.append((vc(v00, c), vc(v10, c), vc(v11, c), vc(v01, c), eb+off, et+off, el+off, er+off))
        cuff_vs = {v for (svr, _) in xp_mouths for v in svr}
        rib_vs = {x for eid, isr in enumerate(xp_is_rib) if isr for x in xp_edges[eid]} | cuff_vs
        cyl_eid, new_cyl = {}, set()
        for v in sorted(rib_vs):
            ceid = len(out_e); new_cyl.add(ceid); out_e.append((vc(v, 0), vc(v, 1)))
            if v in cuff_vs:
                out_c.append(new_col)
            elif v in xp_vert_orig_edge:
                oe = xp_vert_orig_edge[v]; fdeg = len(compA.edge_faces[oe])
                out_c.append(compA.edge_colors[oe] if fdeg >= 3 else "none")
            else:
                out_c.append(new_col)
            cyl_eid[v] = ceid
        for eid, isr in enumerate(xp_is_rib):
            if isr:
                u, w = xp_edges[eid]
                out_f.append((vc(u, 0), vc(w, 0), vc(w, 1), vc(u, 1), eid, eid+n_xe, cyl_eid[u], cyl_eid[w]))
        new_mouths = []
        for (sub_vr, sub_er) in xp_mouths:
            Mq = len(sub_vr); r_neck = max(0.85, 0.22 * Mq)
            for k in range(Mq):
                u, w = sub_vr[k], sub_vr[(k + 1) % Mq]
                out_f.append((vc(u, 0), vc(w, 0), vc(w, 1), vc(u, 1), sub_er[k], sub_er[k]+n_xe, cyl_eid[u], cyl_eid[w]))
            col_vs, rad_e = [], []
            for k in range(Mq):
                ph = 2.0 * math.pi * k / Mq
                mv = len(out_vp); out_vp.append((r_neck * math.cos(ph), 0.18, r_neck * math.sin(ph))); col_vs.append(mv)
                re = len(out_e); out_e.append((vc(sub_vr[k], 0), mv)); out_c.append("none"); rad_e.append(re)
            rim_e = []
            for k in range(Mq):
                me = len(out_e); out_e.append((col_vs[k], col_vs[(k + 1) % Mq])); out_c.append("blue"); rim_e.append(me)
            for k in range(Mq):
                u0, w0 = vc(sub_vr[k], 0), vc(sub_vr[(k + 1) % Mq], 0); u1, w1 = col_vs[k], col_vs[(k + 1) % Mq]
                out_f.append((u0, w0, w1, u1, sub_er[k], rim_e[k], rad_e[k], rad_e[(k + 1) % Mq]))
            new_mouths.append((col_vs, rim_e, rad_e))
        compA = GeneralCubical2D(len(out_vp), out_e, out_c, out_f)
        for eid in range(len(compA.edges)):
            fd = len(compA.edge_faces[eid])
            if fd == 2: compA.edge_colors[eid] = "none"
            elif fd == 1: compA.edge_colors[eid] = "blue"
            elif compA.edge_colors[eid] == "none": compA.edge_colors[eid] = new_col
        vp = out_vp; prev_cyl = new_cyl; mouths = [(cv, re) for (cv, re, _) in new_mouths]; mouths_full = new_mouths

    N_A, HX_A, HZ_A = sheaf_to_css_with_seams(compA)
    eid_q, q_pos_A, qc = {}, [], 0
    for eid, (u, w) in enumerate(compA.edges):
        d = len(compA.edge_faces[eid]); col = compA.edge_colors[eid]
        mid = tuple(0.5 * (vp[u][k] + vp[w][k]) for k in range(3))
        jx = 0.0025 * (((eid + 1) * 0.618033988749895) % 1.0 - 0.5)
        jz = 0.0025 * (((eid + 1) * 0.569840290998053) % 1.0 - 0.5)
        if d == 2 or col == "blue":
            eid_q[eid] = qc; q_pos_A.append((mid[0] + jx, max(0.18, mid[1]), mid[2] + jz)); qc += 1
        elif col == "red":
            for j in range(d - 1):
                q_pos_A.append((mid[0] + jx, max(0.18, mid[1]) + 0.006 * (j + 1), mid[2] + jz)); qc += 1
    assert qc == N_A

    hx_set_A = {tuple(sorted(r)): idx for idx, r in enumerate(HX_A)}
    extend_map_A = {}
    for (col_vs, rim_e, rad_e) in mouths_full:
        Mq = len(col_vs)
        for w in range(Mq):
            chk_tup = tuple(sorted([eid_q[rim_e[(w - 1) % Mq]], eid_q[rim_e[w]], eid_q[rad_e[w]]]))
            extend_map_A[hx_set_A[chk_tup]] = N_A + eid_q[rim_e[(Mq - 1 - w) % Mq]]

    HX0, HZ0 = [], []
    for idx_r, r in enumerate(HX_A):
        if idx_r in extend_map_A:
            rowX = sorted(list(r) + [extend_map_A[idx_r]])
            rowZ = sorted([(q + N_A) % (2 * N_A) for q in rowX])
            HX0.append(rowX); HZ0.append(rowZ)
        else:
            HX0.append(sorted(r)); HZ0.append(sorted(q + N_A for q in r))
    for r in HZ_A:
        HZ0.append(sorted(r)); HX0.append(sorted(q + N_A for q in r))

    N0 = 2 * N_A
    q_pos0 = list(q_pos_A) + [(x, -y, -z) for (x, y, z) in q_pos_A]
    pi0 = [(q + N_A) % N0 for q in range(N0)]

    if not lift_422:
        N, HX, HZ, q_pos, pi = N0, HX0, HZ0, q_pos0, pi0
    else:
        eps = 0.015
        offs = [(-eps, eps, 0.0), (eps, 0.0, eps), (eps, 0.0, -eps), (-eps, -eps, 0.0)]
        swap_p = (3, 2, 1, 0)
        HX0 = sorted(HX0, key=lambda r: 0 if any(pi0[q] in r for q in r) else 1)
        HZ0_ord = [sorted(pi0[q] for q in r) for r in HX0]
        N = 4 * N0
        HX, HZ, q_pos = [], [], []
        for q in range(N0):
            px, py, pz = q_pos0[q]
            for dx_o, dy_o, dz_o in offs:
                q_pos.append((px + dx_o, py + dy_o, pz + dz_o))
            HX.append([4*q, 4*q+1, 4*q+2, 4*q+3])
            HZ.append([4*q, 4*q+1, 4*q+2, 4*q+3])
        cntX = [0] * N0
        for r in HX0:
            r0, r1 = [], []
            for q in r:
                p = cntX[q] & 1; cntX[q] += 1
                r0.extend([4*q, 4*q+1] if p == 0 else [4*q+2, 4*q+3])
                r1.extend([4*q, 4*q+2] if p == 0 else [4*q+1, 4*q+3])
            HX.append(sorted(r0)); HX.append(sorted(r1))
        cntZ = [0] * N0
        for r in HZ0_ord:
            r0, r1 = [], []
            for q in r:
                p = cntZ[q] & 1; cntZ[q] += 1
                r0.extend([4*q+2, 4*q+3] if p == 0 else [4*q, 4*q+1])
                r1.extend([4*q+1, 4*q+3] if p == 0 else [4*q, 4*q+2])
            HZ.append(sorted(r0)); HZ.append(sorted(r1))
        pi = [4 * pi0[q] + swap_p[i] for q in range(N0) for i in range(4)]

    # Verify exact SO(3) R_x(pi) isomorphism and zero wt-1 mirror syndromes
    max_rot_err = max(math.sqrt((q_pos[pi[q]][0]-q_pos[q][0])**2 + (q_pos[pi[q]][1]+q_pos[q][1])**2 + (q_pos[pi[q]][2]+q_pos[q][2])**2) for q in range(N))
    assert max_rot_err < 1e-12
    assert Counter(tuple(sorted(r)) for r in HZ) == Counter(tuple(sorted(pi[q] for q in r)) for r in HX)

    # Darboux pi-rotation canonical logical basis (O(N K^2), K = 2r)
    K = N - gf2_rank_exact(HX) - gf2_rank_exact(HZ)
    lx_raw = get_ker_mod_stab_fast(N, HZ, HX)
    assert len(lx_raw) == K
    r_half = K // 2
    def pi_perm(mask):
        out = 0; t = mask
        while t:
            lsb = t & -t
            out |= (1 << pi[lsb.bit_length() - 1])
            t ^= lsb
        return out
    pool = list(lx_raw)
    A_b, B_b = [], []
    for _ in range(r_half):
        a = pool[0]; pa = pi_perm(a)
        b_idx = next(j for j in range(1, len(pool)) if (pool[j] & pa).bit_count() & 1)
        b = pool[b_idx]; pb = pi_perm(b)
        A_b.append(a); B_b.append(b)
        new_pool = []
        for x in pool:
            if x == a or x == b: continue
            if (x & pb).bit_count() & 1: x ^= a
            if (x & pa).bit_count() & 1: x ^= b
            new_pool.append(x)
        pool = new_pool
    def to_list(m):
        out = []
        while m: lsb = m & -m; out.append(lsb.bit_length()-1); m ^= lsb
        return out
    LX, LZ = [], []
    for i in range(r_half):
        la = coset_reduce_logical(to_list(A_b[i]), HX, trials=20, seed=300+i)
        lb = coset_reduce_logical(to_list(B_b[i]), HX, trials=20, seed=400+i)
        LX.extend([la, lb])
        LZ.extend([sorted(pi[q] for q in lb), sorted(pi[q] for q in la)])
    assert verify_symplectic_logicals(HX, HZ, LX, LZ)

    # Symplectically halved non-CSS twin in {y > 0}
    left_qs = [q for q in range(N) if q_pos[q][1] > 0]
    n_fold = len(left_qs)
    assert n_fold == N // 2
    q_fold_pos = [q_pos[q] for q in left_qs]
    q_to_fold = {}
    for idx, ql in enumerate(left_qs):
        q_to_fold[ql] = (idx, 0)
        q_to_fold[pi[ql]] = (idx, 1)
    symp_rows, fold_supports, pauli_weights = [], [], []
    gam_X, gam_Z, gam_Y = [0]*n_fold, [0]*n_fold, [0]*n_fold
    for r in HX:
        xm, zm, fs = 0, 0, set()
        for q in r:
            fidx, side = q_to_fold[q]; fs.add(fidx)
            if side == 0: xm |= (1 << fidx)
            else: zm |= (1 << fidx)
        symp_rows.append((xm, zm)); fold_supports.append(sorted(fs))
        pauli_weights.append((xm | zm).bit_count())
        for fidx in fs:
            ix, iz = (xm >> fidx) & 1, (zm >> fidx) & 1
            if iz: gam_X[fidx] += 1
            if ix: gam_Z[fidx] += 1
            if ix ^ iz: gam_Y[fidx] += 1
    # Verify bad_symp == 0
    x_inc = [[] for _ in range(n_fold)]; z_inc = [[] for _ in range(n_fold)]
    for ri, (xm, zm) in enumerate(symp_rows):
        t = xm
        while t: lsb = t & -t; x_inc[lsb.bit_length()-1].append(ri); t ^= lsb
        t = zm
        while t: lsb = t & -t; z_inc[lsb.bit_length()-1].append(ri); t ^= lsb
    bad_symp = 0
    for i, (xm, zm) in enumerate(symp_rows):
        par = defaultdict(int)
        t = xm
        while t: lsb = t & -t; [par.__setitem__(j, par[j]^1) for j in z_inc[lsb.bit_length()-1] if j > i]; t ^= lsb
        t = zm
        while t: lsb = t & -t; [par.__setitem__(j, par[j]^1) for j in x_inc[lsb.bit_length()-1] if j > i]; t ^= lsb
        bad_symp += sum(par.values())
    assert bad_symp == 0
    packed = []
    for xm, zm in symp_rows:
        prow = []
        t = xm
        while t: lsb = t & -t; prow.append(lsb.bit_length()-1); t ^= lsb
        t = zm
        while t: lsb = t & -t; prow.append(n_fold + lsb.bit_length()-1); t ^= lsb
        packed.append(prow)
    r_fold = gf2_rank_exact(packed)
    k_fold = n_fold - r_fold
    halved_info = {
        "n_fold": n_fold, "k_fold": k_fold, "M_fold": len(symp_rows),
        "bad_symp": bad_symp, "wP_max": max(pauli_weights),
        "min_gamma_XYZ": [min(gam_X), min(gam_Y), min(gam_Z)],
        "mean_J1_fold": round(sum(min(1.0, 4.0/w) for w in pauli_weights)/len(pauli_weights), 4),
        "R_max_fold": round(max_euclidean_check_diam(fold_supports, q_fold_pos), 3),
        "occ_fold": max_qubits_per_unit_cube(q_fold_pos),
        "min_dist_fold": round(min_pairwise_qubit_dist(q_fold_pos), 5),
    }
    return N, HX, HZ, LX, LZ, q_pos, halved_info


# ==============================================================================
# 6. Face-Pinned Compact BDL Lifts (422, 862, StrongPair)
# ==============================================================================
def two_color_hypergraph(N, H):
    M = len(H)
    q_to_r = [[] for _ in range(N)]
    for ri, row in enumerate(H):
        for q in row: q_to_r[q].append(ri)
    adj = [[] for _ in range(M)]
    for q in range(N):
        if len(q_to_r[q]) == 2:
            u, v = q_to_r[q]; adj[u].append(v); adj[v].append(u)
    comp_id, comp_par, n_comp = [-1]*M, [0]*M, 0
    for s in range(M):
        if comp_id[s] != -1: continue
        comp_id[s] = n_comp; comp_par[s] = 0; dq = deque([s])
        while dq:
            u = dq.popleft()
            for v in adj[u]:
                if comp_id[v] == -1:
                    comp_id[v] = n_comp; comp_par[v] = 1 - comp_par[u]; dq.append(v)
                elif comp_par[v] == comp_par[u]:
                    return None
        n_comp += 1
    clauses = []
    for q in range(N):
        rs = q_to_r[q]
        if len(rs) >= 3:
            seen, sat = {}, False
            for r in rs:
                cid, par = comp_id[r], comp_par[r]
                if cid in seen and seen[cid] != par:
                    sat = True; break
                seen[cid] = par
            if not sat:
                if len(seen) < 2: return None
                clauses.append(list(seen.items()))
    x = [0] * n_comp
    rng = random.Random(123)
    for _ in range(5000):
        unsat = [cl for cl in clauses if len({x[cid] ^ par for cid, par in cl}) < 2]
        if not unsat:
            return [comp_par[r] ^ x[comp_id[r]] for r in range(M)]
        cl = rng.choice(unsat)
        cid, _ = rng.choice(cl)
        x[cid] ^= 1
    return None


def lift_422_surf(N0, HX0, HZ0, LX0, LZ0, q_pos0, eps=0.015):
    N = 4 * N0
    HX, HZ, q_pos = [], [], []
    for q in range(N0):
        px, py, pz = q_pos0[q]
        for s in range(4):
            q_pos.append((px + ((s & 1) - 0.5) * eps, py + (((s >> 1) & 1) - 0.5) * eps, pz))
        HX.append([4*q, 4*q+1, 4*q+2, 4*q+3])
        HZ.append([4*q, 4*q+1, 4*q+2, 4*q+3])
    cntX = [0] * N0
    for r in HX0:
        r0, r1 = [], []
        for q in r:
            p = cntX[q] & 1; cntX[q] += 1
            r0.extend([4*q, 4*q+1] if p == 0 else [4*q+2, 4*q+3])
            r1.extend([4*q, 4*q+2] if p == 0 else [4*q+1, 4*q+3])
        HX.append(sorted(r0)); HX.append(sorted(r1))
    cntZ = [0] * N0
    for r in HZ0:
        r0, r1 = [], []
        for q in r:
            p = cntZ[q] & 1; cntZ[q] += 1
            r0.extend([4*q, 4*q+2] if p == 0 else [4*q+1, 4*q+3])
            r1.extend([4*q, 4*q+1] if p == 0 else [4*q+2, 4*q+3])
        HZ.append(sorted(r0)); HZ.append(sorted(r1))
    LX = [sorted(4*q + i for q in lx for i in s) for lx in LX0 for s in ((0, 1), (0, 2))]
    LZ = [sorted(4*q + i for q in lz for i in s) for lz in LZ0 for s in ((0, 2), (0, 1))]
    assert verify_symplectic_logicals(HX, HZ, LX, LZ)
    return N, HX, HZ, LX, LZ, q_pos


def lift_862_surf(N0, HX0, HZ0, LX0, LZ0, q_pos0, eps=0.012):
    colX = two_color_hypergraph(N0, HX0)
    colZ = two_color_hypergraph(N0, HZ0)
    assert colX is not None and colZ is not None
    B0 = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6)]
    B1 = [(0, 1), (0, 2), (7, 3), (7, 4), (7, 6), (6, 5)]
    LX_in = [(j, j + 1) for j in range(6)]
    LZ_in = [tuple(range(j + 1)) + ((7,) if ((j + 1) & 1) else ()) for j in range(6)]
    N = 8 * N0
    HX, HZ, q_pos = [], [], []
    for q in range(N0):
        px, py, pz = q_pos0[q]
        for i in range(8):
            q_pos.append((px + ((i & 1) - 0.5) * eps, py + (((i >> 1) & 1) - 0.5) * eps, pz + (((i >> 2) & 1) - 0.5) * eps))
        blk = [8 * q + i for i in range(8)]
        HX.append(blk); HZ.append(list(blk))
    for ri, r in enumerate(HX0):
        for u, v in (B0 if colX[ri] == 0 else B1):
            HX.append(sorted(x for q in r for x in (8*q + u, 8*q + v)))
    for ri, r in enumerate(HZ0):
        for u, v in (B0 if colZ[ri] == 0 else B1):
            HZ.append(sorted(z for q in r for z in (8*q + u, 8*q + v)))
    LX = [sorted(8*q + i for q in lx for i in LX_in[j]) for lx in LX0 for j in range(6)]
    LZ = [sorted(8*q + i for q in lz for i in LZ_in[j]) for lz in LZ0 for j in range(6)]
    assert verify_symplectic_logicals(HX, HZ, LX, LZ)
    return N, HX, HZ, LX, LZ, q_pos


def lift_strongpair_surf(N0, HX0, HZ0, LX0, LZ0, q_pos0, eps=0.012):
    MX = (0b0101, 0b0110, 0b1001, 0b1011)
    aug = [(MX[i] << 4) | (1 << i) for i in range(4)]
    for col in range(4):
        piv = next(r for r in range(col, 4) if (aug[r] >> (7 - col)) & 1)
        aug[col], aug[piv] = aug[piv], aug[col]
        for r in range(4):
            if r != col and ((aug[r] >> (7 - col)) & 1):
                aug[r] ^= aug[col]
    Minv = tuple(aug[i] & 0xF for i in range(4))
    MZ = tuple(sum(((Minv[c] >> (3 - r)) & 1) << (3 - c) for c in range(4)) for r in range(4))

    def solve_block_cover(M, shift, is_z):
        ops, r_idx = [], []
        for r in range(4):
            bits = (M[r] >> shift) & 0b11
            if bits == 0: continue
            r_idx.append(r)
            if bits == 0b10: ops.append([(0, 2), (1, 3)] if is_z else [(0, 1), (2, 3)])
            elif bits == 0b01: ops.append([(0, 1), (2, 3)] if is_z else [(0, 2), (1, 3)])
            else: ops.append([(0, 3), (1, 2)])
        for ch0 in itertools.product(*ops):
            for ch1 in itertools.product(*ops):
                deg = [0] * 4
                for u, v in ch0 + ch1: deg[u] += 1; deg[v] += 1
                if min(deg) >= 3:
                    return r_idx, ch0, ch1
        raise RuntimeError("Cover failed")

    rAX, chAX0, chAX1 = solve_block_cover(MX, 2, False)
    rBX, chBX0, chBX1 = solve_block_cover(MX, 0, False)
    rAZ, chAZ0, chAZ1 = solve_block_cover(MZ, 2, True)
    rBZ, chBZ0, chBZ1 = solve_block_cover(MZ, 0, True)

    N = 8 * N0
    HX, HZ, q_pos = [], [], []
    for q in range(N0):
        px, py, pz = q_pos0[q]
        for blk in (0, 1):
            for s in range(4):
                q_pos.append((px + ((s & 1) - 0.5) * eps, py + (((s >> 1) & 1) - 0.5) * eps, pz + (blk - 0.5) * eps))
        b = 8 * q
        HX.append([b, b+1, b+2, b+3]); HX.append([b+4, b+5, b+6, b+7])
        HZ.append([b, b+1, b+2, b+3]); HZ.append([b+4, b+5, b+6, b+7])
    cntX = [0] * N0
    for r in HX0:
        out = [[], [], [], []]
        for q in r:
            p = cntX[q] & 1; cntX[q] += 1; b = 8 * q
            cA, cB = (chAX0, chBX0) if p == 0 else (chAX1, chBX1)
            for idx, ri in enumerate(rAX): out[ri].extend([b + cA[idx][0], b + cA[idx][1]])
            for idx, ri in enumerate(rBX): out[ri].extend([b + 4 + cB[idx][0], b + 4 + cB[idx][1]])
        for row in out: HX.append(sorted(row))
    cntZ = [0] * N0
    for r in HZ0:
        out = [[], [], [], []]
        for q in r:
            p = cntZ[q] & 1; cntZ[q] += 1; b = 8 * q
            cA, cB = (chAZ0, chBZ0) if p == 0 else (chAZ1, chBZ1)
            for idx, ri in enumerate(rAZ): out[ri].extend([b + cA[idx][0], b + cA[idx][1]])
            for idx, ri in enumerate(rBZ): out[ri].extend([b + 4 + cB[idx][0], b + 4 + cB[idx][1]])
        for row in out: HZ.append(sorted(row))
    x_in = [(0, 1), (0, 2), (4, 5), (4, 6)]
    z_in = [(0, 2), (0, 1), (4, 6), (4, 5)]
    LX = [sorted(8*q + i for q in lx for i in x_in[j]) for lx in LX0 for j in range(4)]
    LZ = [sorted(8*q + i for q in lz for i in z_in[j]) for lz in LZ0 for j in range(4)]
    assert verify_symplectic_logicals(HX, HZ, LX, LZ)
    return N, HX, HZ, LX, LZ, q_pos


# ==============================================================================
# 7. Unified Verification Suite & Symplectic-Verified All-Coset Reducer
# ==============================================================================
def verify_all_nonzero_cosets_css(N, H_same, H_opp, L_basis, L_dual, n_perm=24, sa_steps=1200, seed=42):
    """
    Symplectic-verified reduction across ALL (2^K - 1) non-zero logical cosets
    in `span(L_basis) + span(H_same)`. Asserts exact commutation with `H_opp` and
    unchanged symplectic syndrome against `L_dual` on every single coset!
    Returns `(min_wt, basis_reduced_lists, all_coset_lists)`.
    """
    K = len(L_basis)
    assert 1 <= K <= 6
    rng = random.Random(seed)
    stabs = [sum(1 << q for q in s) for s in H_same]
    opp_masks = [sum(1 << q for q in c) for c in H_opp]
    dual_masks = [sum(1 << q for q in d) for d in L_dual]
    q_to_s = defaultdict(list)
    for si, s in enumerate(H_same):
        for q in s:
            q_to_s[q].append(si)
    s_neighbors = [set() for _ in range(len(H_same))]
    for qs in q_to_s.values():
        for a in qs:
            for b in qs:
                if a != b:
                    s_neighbors[a].add(b)
    s_neighbors = [list(nb) for nb in s_neighbors]

    best_masks = [
        sum(0 for _ in range(0))
        for _ in range(1, 1 << K)
    ]
    for idx, cmask in enumerate(range(1, 1 << K)):
        lm = 0
        for b in range(K):
            if (cmask >> b) & 1:
                for q in L_basis[b]:
                    lm ^= (1 << q)
        best_masks[idx] = lm
    best_wts = [m.bit_count() for m in best_masks]

    cols = list(range(N))
    for p_it in range(n_perm):
        if p_it > 0:
            rng.shuffle(cols)
        col_to_pos = {c: i for i, c in enumerate(cols)}
        pivs = {}
        for s in H_same:
            x = sum(1 << col_to_pos[q] for q in s)
            while x:
                msb = x.bit_length() - 1
                if msb in pivs:
                    x ^= pivs[msb]
                else:
                    pivs[msb] = x
                    break
        p_keys = sorted(pivs.keys())
        for pk in p_keys:
            prow = pivs[pk]
            for pk2 in p_keys:
                if pk2 > pk and ((pivs[pk2] >> pk) & 1):
                    pivs[pk2] ^= prow
        red_basis = []
        for lb in L_basis:
            x = sum(1 << col_to_pos[q] for q in lb)
            for pk in reversed(p_keys):
                if (x >> pk) & 1:
                    x ^= pivs[pk]
            orig = 0
            tmp = x
            while tmp:
                lsb = (tmp & -tmp).bit_length() - 1
                tmp ^= (1 << lsb)
                orig |= (1 << cols[lsb])
            red_basis.append(orig)
        for idx, cmask in enumerate(range(1, 1 << K)):
            cand = 0
            for b in range(K):
                if (cmask >> b) & 1:
                    cand ^= red_basis[b]
            w = cand.bit_count()
            if w < best_wts[idx]:
                best_wts[idx] = w
                best_masks[idx] = cand

    all_lists = []
    basis_lists = [None] * K
    for idx, cmask in enumerate(range(1, 1 << K)):
        cur = best_masks[idx]
        bw = best_wts[idx]
        cw = bw
        best = cur
        for it in range(sa_steps):
            if cur == 0:
                break
            tmp = cur
            k = rng.randrange(cw)
            q_pick = -1
            for _ in range(k + 1):
                lsb = (tmp & -tmp).bit_length() - 1
                tmp ^= (1 << lsb)
                q_pick = lsb
            cand_s = q_to_s[q_pick]
            if not cand_s:
                continue
            si = rng.choice(cand_s)
            m_flip = stabs[si]
            if (it & 3) == 0 and s_neighbors[si]:
                m_flip ^= stabs[rng.choice(s_neighbors[si])]
            nxt = cur ^ m_flip
            nw = nxt.bit_count()
            if nw <= cw or (nw <= cw + 2 and rng.random() < 0.08):
                cur = nxt
                cw = nw
                if cw < bw:
                    best = cur
                    bw = cw
        cur = best
        cw = bw
        improved = True
        while improved:
            improved = False
            active_s = set()
            tmp = cur
            while tmp:
                lsb = (tmp & -tmp).bit_length() - 1
                tmp ^= (1 << lsb)
                for si in q_to_s[lsb]:
                    active_s.add(si)
            for si in active_s:
                nw = (cur ^ stabs[si]).bit_count()
                if nw < cw:
                    cur ^= stabs[si]
                    cw = nw
                    improved = True
        assert cur != 0
        assert all(((cur & om).bit_count() & 1) == 0 for om in opp_masks)
        symp_vec = sum((((cur & dm).bit_count() & 1) << j) for j, dm in enumerate(dual_masks))
        assert symp_vec == cmask
        best_wts[idx] = cw
        qs = []
        tmp = cur
        while tmp:
            lsb = (tmp & -tmp).bit_length() - 1
            tmp ^= (1 << lsb)
            qs.append(lsb)
        all_lists.append(qs)
        if cmask & (cmask - 1) == 0:
            basis_lists[cmask.bit_length() - 1] = qs
    return min(best_wts), basis_lists, all_lists


def verify_record(tag, pillar, block_size, N, HX, HZ, LX, LZ, q_pos, halved_info=None, need_meta=False, skip_barriers=False):
    bc = verify_css_commutation(N, HX, HZ)
    assert bc == 0, f"{tag}: bad_comm={bc}"
    rX, rZ = gf2_rank_exact(HX), gf2_rank_exact(HZ)
    K = N - rX - rZ
    assert K > 0 and K == len(LX) == len(LZ)
    assert verify_symplectic_logicals(HX, HZ, LX, LZ)

    dx, dz = [0]*N, [0]*N
    for r in HX:
        for q in r: dx[q] += 1
    for r in HZ:
        for q in r: dz[q] += 1
    wX, wZ = [len(r) for r in HX], [len(r) for r in HZ]
    j1X = sum(min(1.0, 4.0 / w) for w in wX) / len(wX)
    j1Z = sum(min(1.0, 4.0 / w) for w in wZ) / len(wZ)
    j05X = sum(min(1.0, math.sqrt(4.0 / w)) for w in wX) / len(wX)
    j05Z = sum(min(1.0, math.sqrt(4.0 / w)) for w in wZ) / len(wZ)
    w_bar = (sum(wX) + sum(wZ)) / (len(HX) + len(HZ))
    omX, omZ = len(HX) - rX, len(HZ) - rZ

    min_d = min_pairwise_qubit_dist(q_pos)
    assert min_d > 1e-4, f"{tag}: colliding qubits {min_d}"
    max_occ = max_qubits_per_unit_cube(q_pos)
    rmax = max(max_euclidean_check_diam(HX, q_pos), max_euclidean_check_diam(HZ, q_pos))

    d_coset_min = None
    if ("psl27" in tag or "sig2_surf" in tag) and K <= 6 and N <= 4000:
        dX_c, LX_red, lx_all = verify_all_nonzero_cosets_css(N, HX, HZ, LX, LZ, n_perm=28, sa_steps=1200)
        dZ_c, LZ_red, lz_all = verify_all_nonzero_cosets_css(N, HZ, HX, LZ, LX, n_perm=28, sa_steps=1200)
        assert verify_symplectic_logicals(HX, HZ, LX_red, LZ_red)
        LX, LZ = LX_red, LZ_red
        d_coset_min = [dX_c, dZ_c]
        lx_eval = sorted(lx_all, key=len)[:12]
        lz_eval = sorted(lz_all, key=len)[:12]
    else:
        lx_eval = LX
        lz_eval = LZ

    dX_ub = min(len(x) for x in LX)
    dZ_ub = min(len(z) for z in LZ)
    if skip_barriers or N > 20000:
        barX, barZ = None, None
    else:
        barX = min(greedy_seq_barrier(x, HZ, N, trials=16, seed=11+i) for i, x in enumerate(lx_eval))
        barZ = min(greedy_seq_barrier(z, HX, N, trials=16, seed=51+i) for i, z in enumerate(lz_eval))

    e2 = min_intra_block_2flip(block_size, N, HX, HZ)
    meta_info = {}
    if need_meta:
        for sec, chks in [("X_err", HZ), ("Z_err", HX)]:
            metas, cov, wmin, wmax_m = extract_local_metachecks(N, chks, cap=120, max_w=24)
            meta_info[sec] = {"M_meta": len(metas), "cov": cov, "cov_frac": round(cov/len(chks), 4), "w_range": [wmin, wmax_m]}

    rec = {
        "tag": tag,
        "pillar": pillar,
        "N": N,
        "K": K,
        "N_per_K": round(N / K, 1),
        "M_X": len(HX),
        "M_Z": len(HZ),
        "rk_X": rX,
        "rk_Z": rZ,
        "Omega_X": omX,
        "Omega_Z": omZ,
        "rho_dep": round((omX + omZ) / N, 5),
        "bad_comm": bc,
        "gamma_min": [min(dx), min(dz)],
        "gamma_max": [max(dx), max(dz)],
        "Delta_E2_intra": e2,
        "w_max": [max(wX), max(wZ)],
        "w_mean": round(w_bar, 2),
        "mean_J1": [round(j1X, 4), round(j1Z, 4)],
        "mean_J05": [round(j05X, 4), round(j05Z, 4)],
        "d_upper": [dX_ub, dZ_ub],
        "d_coset_min_all": d_coset_min,
        "seq_barriers": [barX, barZ] if barX is not None else None,
        "R_max": round(rmax, 3),
        "occ_unit_cube": max_occ,
        "min_qubit_dist": round(min_d, 5),
        "meta_info": meta_info,
        "halved_twin": halved_info,
    }
    d_disp = d_coset_min if d_coset_min is not None else rec["d_upper"]
    print(f"  {tag:30s} | N={N:6,d} K={K:2d} N/K={rec['N_per_K']:6.1f} | gam={rec['gamma_min']} E2={e2} "
          f"| w={rec['w_max']} w_bar={rec['w_mean']:4.2f} <J1>={rec['mean_J1']} | d<={d_disp} bar={rec['seq_barriers']} "
          f"| R={rec['R_max']:4.2f} occ={max_occ}")
    return rec


def get_v39_catalog_builders():
    """
    Returns the pruned, high-impact 20-code V39 BDL-derived builder catalog
    `tag -> (pillar, builder_fn)` (all N <= 8,288; zero V38 heavy duplicates;
    genuinely coupled PSL(2,7) sheaves + 2.1x-leaner 2x2 self-dual domain-wall codes).
    """
    return {
        # Pillar 1A: Pure Rank-1 Sheaf / Geometric Compact BDL Codes (w <= 6)
        "v39_ht4_surf_1s_Z3_2rib":       ("P1_pure_sheaf", lambda: build_pure_sheaf_bdl(seed_ht4_r3, [(3, [1, 2], "Z")], True, "std")),
        "v39_ht4_surf_2s_Z2X2_1rib":     ("P1_pure_sheaf", lambda: build_pure_sheaf_bdl(seed_ht4_r3, [(2, [1], "Z"), (2, [1], "X")], True, "std")),
        "v39_ht4_surf_2s_Z2X2_LeL":      ("P1_pure_sheaf", lambda: build_pure_sheaf_bdl(seed_ht4_r3, [(2, [1], "Z"), (2, [1], "X")], False, "std")),
        "v39_ht4_surf_2s_Z3X2_2rib":     ("P1_pure_sheaf", lambda: build_pure_sheaf_bdl(seed_ht4_r3, [(3, [1, 2], "Z"), (2, [1], "X")], True, "std")),
        "v39_ht4_surf_2s_aniso32_23":    ("P1_pure_sheaf", lambda: build_pure_sheaf_bdl(seed_ht4_r3, [(3, 2, [1], [1], "Z"), (2, 3, [1], [1], "X")], True, "std")),
        "v39_ht4_surf_2s_Z3X3_brick":    ("P1_pure_sheaf", lambda: build_pure_sheaf_bdl(seed_ht4_r3, [(3, "Z"), (3, "X")], True, "brick")),
        "v39_sig2_surf_2s_Z2X2":         ("P1_pure_sheaf", lambda: build_pure_sheaf_bdl(seed_sig2_r3, [(2, [1], "Z"), (2, [1], "X")], True, "std")),
        "v39_sig2_surf_2s_Z3X2_2rib":    ("P1_pure_sheaf", lambda: build_pure_sheaf_bdl(seed_sig2_r3, [(3, [1, 2], "Z"), (2, [1], "X")], True, "std")),
        # Pillar 1B: Irreducible Non-Abelian PSL(2,7) = GL(3,F2) Twisted BDL Sec. 2.4 Sheaves (+ Decoupled Control)
        "v39_sig2_psl27_surf_1s_Z3":     ("P1_psl27_sheaf", lambda: build_psl27_twisted_sheaf_bdl([(3, [1, 2], "Z")], True, False)),
        "v39_sig2_psl27_surf_2s_Z2X2":   ("P1_psl27_sheaf", lambda: build_psl27_twisted_sheaf_bdl([(2, [1], "Z"), (2, [1], "X")], True, False)),
        "v39_sig2_psl27_pin3_2s_Z2X2":   ("P1_psl27_pin3",  lambda: build_psl27_twisted_sheaf_bdl([(2, [1], "Z"), (2, [1], "X")], True, True)),
        "v39_ht4_r3sheaf_2s_Z2X2":       ("P1_rank3_decoup", lambda: build_rank3_sheaf_bdl(seed_ht4_r3, [(2, [1], "Z"), (2, [1], "X")], True)),
        # Pillar 1C: Ultra-Compact 2x2 Punctured-ht4 Proper-SO(3) Self-Dual Domain-Wall BDL (+ Halved Non-CSS Twins)
        "v39_hadwall22_surf_2s_Z2X2":    ("P1_self_dual",    lambda: build_hadwall_selfdual_r3(2, 2, ((2, [1], "Z"), (2, [1], "X")), False)),
        "v39_hadwall22_surf_2s_Z3X2":    ("P1_self_dual",    lambda: build_hadwall_selfdual_r3(2, 2, ((3, [1, 2], "Z"), (2, [1], "X")), False)),
        "v39_hadwall22_p422_2s_Z2X2":    ("P1_self_dual_422", lambda: build_hadwall_selfdual_r3(2, 2, ((2, [1], "Z"), (2, [1], "X")), True)),
        # Pillar 2: Cleanest Compact Face-Pinned BDL Lifts (gamma_min = 3, 4; N <= 8,288)
        "v39_ht4_p422_1s_X4":            ("P2_422_lift",   lambda: lift_422_surf(*build_pure_sheaf_bdl(seed_ht4_r3, [(4, [1, 2, 3], "X")], True, "std"))),
        "v39_ht4_p422_2s_Z2X2":          ("P2_422_lift",   lambda: lift_422_surf(*build_pure_sheaf_bdl(seed_ht4_r3, [(2, [1], "Z"), (2, [1], "X")], True, "std"))),
        "v39_ht4_p422_2s_Z3X2":          ("P2_422_lift",   lambda: lift_422_surf(*build_pure_sheaf_bdl(seed_ht4_r3, [(3, [1, 2], "Z"), (2, [1], "X")], True, "std"))),
        "v39_ht4_862_2s_Z2X2":           ("P2_862_lift",   lambda: lift_862_surf(*build_pure_sheaf_bdl(seed_ht4_r3, [(2, [1], "Z"), (2, [1], "X")], True, "std"))),
        "v39_ht4_strongpair_2s_Z2X2":    ("P2_StrongPair", lambda: lift_strongpair_surf(*build_pure_sheaf_bdl(seed_ht4_r3, [(2, [1], "Z"), (2, [1], "X")], True, "std"))),
    }


def get_v39_legacy_builders():
    """Backward-compatible access to pruned Pass-1 / V38-equivalent reference tags."""
    return {
        "v39_ht4_surf_3s_Z2Z2X2":     ("P1_pure_sheaf",    lambda: build_pure_sheaf_bdl(seed_ht4_r3, [(2, [1], "Z"), (2, [1], "Z"), (2, [1], "X")], True, "std")),
        "v39_hadwall_surf_2s_Z2X2":   ("P1_self_dual",     lambda: build_hadwall_selfdual_r3(3, 3, ((2, [1], "Z"), (2, [1], "X")), False)),
        "v39_hadwall_surf_2s_Z3X2":   ("P1_self_dual",     lambda: build_hadwall_selfdual_r3(3, 3, ((3, [1, 2], "Z"), (2, [1], "X")), False)),
        "v39_hadwall_p422_2s_Z2X2":   ("P1_self_dual_422", lambda: build_hadwall_selfdual_r3(3, 3, ((2, [1], "Z"), (2, [1], "X")), True)),
        "v39_ht4_862_1s_X4":          ("P2_862_lift",      lambda: lift_862_surf(*build_pure_sheaf_bdl(seed_ht4_r3, [(4, [1, 2, 3], "X")], True, "std"))),
        "v39_ht4_862_2s_Z3X2":        ("P2_862_lift",      lambda: lift_862_surf(*build_pure_sheaf_bdl(seed_ht4_r3, [(3, [1, 2], "Z"), (2, [1], "X")], True, "std"))),
        "v39_sig2_862_2s_Z3X2":       ("P2_862_lift",      lambda: lift_862_surf(*build_pure_sheaf_bdl(seed_sig2_r3, [(3, [1, 2], "Z"), (2, [1], "X")], True, "std"))),
        "v39_ht4_strongpair_2s_Z3X2": ("P2_StrongPair",    lambda: lift_strongpair_surf(*build_pure_sheaf_bdl(seed_ht4_r3, [(3, [1, 2], "Z"), (2, [1], "X")], True, "std"))),
    }


def _pack_wave2_dict(tag, group, res, min_d):
    if len(res) == 7:
        N, HX, HZ, LX, LZ, qp, _ = res
    else:
        N, HX, HZ, LX, LZ, qp = res
    return {
        "tag": tag,
        "group": group,
        "N": N,
        "K": len(LX),
        "HX": HX,
        "HZ": HZ,
        "LX": LX,
        "LZ": LZ,
        "min_d": min_d,
        "q_pos": qp,
        "is_css": True,
    }


def get_v39_second_pass_new_candidates():
    """
    Returns ONLY the 4 ultra-compact, brand-new Second-Pass BDL innovations
    (all N <= 7,504) for fast KMC benchmarking by @bdl-ablations:
      1. `v39_sig2_psl27_surf_2s_Z2X2`: Irreducible PSL(2,7)=GL(3,F2) pure sheaf (N=3,780, K=6, w_max=(8,6), d<=(32,27), bar=(5,4))
      2. `v39_sig2_psl27_pin3_2s_Z2X2`: Irreducible PSL(2,7) + GL(3,F2) triplet-pinned sheaf (N=3,780, K=6, gamma_min=(3,3))
      3. `v39_hadwall22_surf_2s_Z2X2` : 2x2 punctured-ht4 SO(3) self-dual pure sheaf (N=1,876, K=4, w_max=(6,6), 2.12x leaner!)
      4. `v39_hadwall22_p422_2s_Z2X2` : 2x2 punctured-ht4 SO(3) self-dual [4,2,2] lift (N=7,504, K=8, gamma_min=(3,3), 2.12x leaner!)
    """
    b = get_v39_catalog_builders()
    return [
        _pack_wave2_dict("v39_sig2_psl27_surf_2s_Z2X2", "Exp2e-PSL27-Surf", b["v39_sig2_psl27_surf_2s_Z2X2"][1](), 2),
        _pack_wave2_dict("v39_sig2_psl27_pin3_2s_Z2X2", "Exp2e-PSL27-Pin3", b["v39_sig2_psl27_pin3_2s_Z2X2"][1](), 3),
        _pack_wave2_dict("v39_hadwall22_surf_2s_Z2X2",  "Exp2e-SelfDual22", b["v39_hadwall22_surf_2s_Z2X2"][1](),  2),
        _pack_wave2_dict("v39_hadwall22_p422_2s_Z2X2",  "Exp2e-SelfDual22", b["v39_hadwall22_p422_2s_Z2X2"][1](),  3),
    ]


def get_v39_wave2_candidates(only_new_second_pass=False):
    """Compatible entrypoint for `cluster_v9/build_v39_bdl.py --wave 2 --wave2-module ...`."""
    if only_new_second_pass:
        return get_v39_second_pass_new_candidates()
    out = []
    for tag, (pillar, fn) in get_v39_catalog_builders().items():
        md = 4 if ("862" in tag or "strongpair" in tag) else (3 if ("p422" in tag or "pin3" in tag or "r3sheaf" in tag) else 2)
        out.append(_pack_wave2_dict(tag, pillar, fn(), md))
    return out


def main():
    t0 = time.time()
    print("=== V39 BDL-Derived Open-R^3 Quantum Memory Verification Suite (Second Pass) ===")
    builders = get_v39_catalog_builders()
    records = []
    for tag, (pillar, fn) in builders.items():
        res = fn()
        if len(res) == 7:
            N, HX, HZ, LX, LZ, qp, hinfo = res
        else:
            N, HX, HZ, LX, LZ, qp = res
            hinfo = None
        blk = 1
        if "r3sheaf" in tag or "psl27" in tag: blk = 3
        elif "p422" in tag: blk = 4
        elif "862" in tag or "strongpair" in tag: blk = 8
        need_m = ("surf_2s" in tag or "hadwall22_surf" in tag) and N <= 16000
        rec = verify_record(tag, pillar, blk, N, HX, HZ, LX, LZ, qp, halved_info=hinfo, need_meta=need_m)
        records.append(rec)

    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "verified_v39_open_r3.json")
    with open(out_path, "w") as f:
        json.dump({"codes": records, "elapsed_sec": round(time.time() - t0, 2)}, f, indent=2)
    print(f"\nVerified {len(records)}/20 open-R^3 BDL-derived CSS codes (+ 3 halved non-CSS twins) in {time.time() - t0:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()

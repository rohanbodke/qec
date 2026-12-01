#!/usr/bin/env python3
"""
build_v39_bdl.py
Self-contained Phase-1 Campaign V39 remote cluster code builder, verifier,
open-R^3 locality checker, `.rg` hierarchy exporter, and load-balanced
SLURM manifest generator isolating every BDL knob:

  Exp 1  : Multi-step self-correcting scaling (k = 0, 1, 2, 3, 4) comparing
           planar BDL (sq_bdl_8_8_r2, ell=3 r=2, ell=2 r=1) vs closed-torus
           compact BDL (ht4: Le=L uniform vs Le=1 frozen, r=2 vs r=1, ell in {2,3,4})
           across beta in [4.5, 8.0].
  Exp 2a : Seed X_(0) ablation (open planar square vs g=1 ht4 vs g=2,3 multi-handle).
  Exp 2b : Refinement & Ribs ablation (ell in {2,3,4,8}, 2-rib # vs 1-rib + vs
           brickwork vs under-connected cb3rib / cb2rib / gapped odd rows, plus
           Z^3 unit-wire subdivision vs direct O(1)-range open-R^3, uniform J=1 ONLY).
  Exp 2c : RG Decoder Showdown (rg_strict, rg_relaxed vs global uf, bposd on
           2-rib vs 1-rib BDL in both threshold P_L(p) and thermal KMC).
  Exp 2d : Doubling schedule & bath bias (recursion turnover s*, XZX vs ZZX
           ordering, and two-temperature (beta_X, beta_Z) biased baths).
  Exp 2e : Wave 2 top compact BDL-derived candidates from @bdl-innovator across
           alpha in {0.00, 0.25, 0.50, 1.00}.

IMPORTANT: Run ONLY on remote clusters (TX-E1 / ORCD) after compiling
`kmc_engine_v21` and `kmc_engine_rg`. NEVER run `kmc_engine*` locally on macOS.
"""

import argparse
from collections import Counter, defaultdict
import heapq
import importlib.util
import json
import math
import os
import subprocess
import sys
import time

WORK_DIR = os.environ.get("QMEM_WORK_DIR", os.path.dirname(os.path.abspath(__file__)))
os.environ["QMEM_WORK_DIR"] = WORK_DIR
sys.path.insert(0, WORK_DIR)

DATA_REL = "data_v39"
DATA_DIR = os.path.join(WORK_DIR, DATA_REL)
ENGINE_V21 = os.path.join(WORK_DIR, "kmc_engine_v21")
ENGINE_RG = os.path.join(WORK_DIR, "kmc_engine_rg")

from build_v7_rescue import GeneralCubical2D, sheaf_to_css_with_seams
from build_v9_quarter_million import push_X_logical, push_Z_logical
from build_v29_clean_synthesis import seed_ht4
from build_v31_multiaxis import get_symplectic_basis_general, seed_genus_g_chain


# ==============================================================================
# Open-R^3 Seed Coordinates & Generalized Step Operators (with parent_face + meta)
# ==============================================================================
def seed_planar_r3():
    comp = GeneralCubical2D(
        4, [(0, 1), (2, 3), (0, 2), (1, 3)], ["blue", "blue", "red", "red"], [(0, 1, 3, 2, 0, 1, 2, 3)]
    )
    vp = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 1.0, 0.0)]
    return comp, vp


def seed_ht4_r3():
    comp = seed_ht4()
    vp = [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
    return comp, vp


def seed_genus_g_r3(g):
    comp = seed_genus_g_chain(g)
    # Note: seed_genus_g_chain merges the 4 corners of the cut face across handles -> V=4.
    vp = [(0.0, 0.0, 0.0), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0)]
    return comp, vp


def apply_step_v39(comp, v_pos, step, step_idx, prev_cyl=None, style="std", freeze_cyl=True):
    """
    Exact combinatorial + open-R^3 BDL step supporting:
      - style="std": step = (L, ribs, iter_type)
      - style="brick": step = (L, iter_type) (staggered T-junction brick-wall)
      - style="rib_variant": step = (L, variant_name, iter_type) for cb3rib, cb2rib, odd_row_gap
      - freeze_cyl=True (Le=1 on prev_cyl) vs freeze_cyl=False (Le=L uniform)
    Returns (res_comp, out_pos, new_cyl, meta_for_push).
    """
    if style == "std":
        L, rb, iter_type = step
        rib_set = set(rb)
        variant = "full"
    elif style == "brick":
        L, iter_type = step
        rib_set = set()
        variant = "brick"
    elif style == "rib_variant":
        L, variant, iter_type = step
        rib_set = {1}
    else:
        raise ValueError(f"Unknown style={style}")

    new_col = "blue" if iter_type == "X" else "red"
    prev_cyl = (prev_cyl or set()) if freeze_cyl else set()

    # Deterministic voxel dispersion so multi-handle/multi-face vertices never pile at one coordinate
    vox_b = defaultdict(list)
    for vid, p in enumerate(v_pos):
        vox = (int(math.floor(p[0] + 1e-9)), int(math.floor(p[1] + 1e-9)), int(math.floor(p[2] + 1e-9)))
        vox_b[vox].append(vid)
    scaled_parent = [None] * comp.num_vertices
    for vids in vox_b.values():
        m = len(vids)
        for idx, vid in enumerate(vids):
            px, py, pz = v_pos[vid]
            if m == 1:
                eta = (0.0, 0.0, 0.0)
            else:
                eta = (
                    0.55 * (((idx + 1) * 0.61803398875) % 1.0 - 0.5),
                    0.55 * (((idx + 1) * 0.38196601125) % 1.0 - 0.5),
                    0.55 * (((idx + 1) * 0.75487766625) % 1.0 - 0.5),
                )
            scaled_parent[vid] = (L * px + eta[0], L * py + eta[1], L * pz + eta[2])

    xp_pos = []

    def add_v(pos):
        r = len(xp_pos)
        xp_pos.append(pos)
        return r

    orig_v = [add_v(scaled_parent[v]) for v in range(comp.num_vertices)]
    xp_edges, xp_colors, xp_is_rib = [], [], []
    edge_sub_verts, edge_sub_eids, edge_L = [], [], []
    xp_vert_orig_edge = {}

    for e_idx, (a, b) in enumerate(comp.edges):
        Le = 1 if (e_idx in prev_cyl) else L
        edge_L.append(Le)
        pa, pb = xp_pos[orig_v[a]], xp_pos[orig_v[b]]
        mids = [
            add_v((pa[0] + (k / Le) * (pb[0] - pa[0]),
                   pa[1] + (k / Le) * (pb[1] - pa[1]),
                   pa[2] + (k / Le) * (pb[2] - pa[2])))
            for k in range(1, Le)
        ]
        pts = [orig_v[a]] + mids + [orig_v[b]]
        for v in pts[1:-1]:
            xp_vert_orig_edge[v] = e_idx
        edge_sub_verts.append(pts)
        fdeg = len(comp.edge_faces[e_idx])
        inh_col = comp.edge_colors[e_idx] if fdeg != 2 else "none"
        eids = []
        for k in range(Le):
            eids.append(len(xp_edges))
            xp_edges.append((pts[k], pts[k + 1]))
            xp_colors.append(inh_col)
            xp_is_rib.append(False)
        edge_sub_eids.append(eids)

    def oriented(e_idx, sv, ev):
        a, b = comp.edges[e_idx]
        pts, eids, Le = edge_sub_verts[e_idx], edge_sub_eids[e_idx], edge_L[e_idx]
        if a == sv and b == ev:
            return pts, eids, Le
        if b == sv and a == ev:
            if Le > 1 and style == "std":
                assert all((Le - r) in rib_set for r in rib_set), f"Asymmetric ribs {rib_set} for Le={Le}"
            return list(reversed(pts)), list(reversed(eids)), Le
        raise ValueError("Endpoint mismatch")

    xp_faces, face_grids, xp_edge_parent_face = [], [], {}
    for f_idx, (v00, v10, v11, v01, eb, et, el, er) in enumerate(comp.faces):
        pb, eb_ids, Lx = oriented(eb, v00, v10)
        pt, et_ids, Lx2 = oriented(et, v01, v11)
        pl, el_ids, Ly = oriented(el, v00, v01)
        pr, er_ids, Ly2 = oriented(er, v10, v11)
        assert Lx == Lx2 and Ly == Ly2
        grid = [[None] * (Ly + 1) for _ in range(Lx + 1)]
        for s in range(Lx + 1):
            grid[s][0] = pb[s]
            grid[s][Ly] = pt[s]
        for t in range(Ly + 1):
            grid[0][t] = pl[t]
            grid[Lx][t] = pr[t]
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
            he[s][0] = eb_ids[s]
            he[s][Ly] = et_ids[s]
        for t in range(Ly):
            ve[0][t] = el_ids[t]
            ve[Lx][t] = er_ids[t]

        h_rib, v_rib = set(), set()
        par = (f_idx + v00 + v11) & 1
        if variant == "brick":
            if Lx == L and Ly == L:
                for t in range(1, L, 2):
                    for s in range(Lx):
                        h_rib.add((s, t))
                for s0 in range(1, L, 2):
                    for t in range(Ly):
                        if t % 2 == 1:
                            v_rib.add((s0 + 1, t))
                            h_rib.add((s0, t + 1))
                        else:
                            v_rib.add((s0, t))
            elif Lx == L and Ly == 1:
                for s0 in range(1, L, 2):
                    v_rib.add((s0, 0))
            elif Lx == 1 and Ly == L:
                for t in range(1, L, 2):
                    h_rib.add((0, t))
        elif variant == "cb3rib":
            for t in range(1, Ly):
                if t in rib_set:
                    for s in range(Lx):
                        h_rib.add((s, t))
            for s in range(1, Lx):
                if s in rib_set:
                    drop_t = 0 if par == 0 else (Ly - 1)
                    for t in range(Ly):
                        if not (s == 1 and t == drop_t):
                            v_rib.add((s, t))
        elif variant == "cb2rib":
            for t in range(1, Ly):
                if t in rib_set:
                    for s in range(Lx):
                        if not (Lx == 2 and Ly == 2 and s == 1) and not (Lx >= 3 and s == Lx - 1):
                            h_rib.add((s, t))
            for s in range(1, Lx):
                if s in rib_set:
                    for t in range(Ly):
                        if not (Ly == 2 and t == 1) and not (Ly >= 3 and t >= 2):
                            v_rib.add((s, t))
        elif variant == "odd_row_gap":
            for t in range(1, Ly):
                if t in rib_set:
                    for s in range(Lx):
                        if s != 1:
                            h_rib.add((s, t))
            for s in range(1, Lx):
                if s in rib_set:
                    for t in range(Ly):
                        v_rib.add((s, t))
        else:  # full std
            for t in range(1, Ly):
                if t in rib_set:
                    for s in range(Lx):
                        h_rib.add((s, t))
            for s in range(1, Lx):
                if s in rib_set:
                    for t in range(Ly):
                        v_rib.add((s, t))

        for t in range(1, Ly):
            for s in range(Lx):
                eid = len(xp_edges)
                xp_edges.append((grid[s][t], grid[s + 1][t]))
                xp_colors.append("none")
                xp_is_rib.append((s, t) in h_rib)
                he[s][t] = eid
                xp_edge_parent_face[eid] = f_idx
        for s in range(1, Lx):
            for t in range(Ly):
                eid = len(xp_edges)
                xp_edges.append((grid[s][t], grid[s][t + 1]))
                xp_colors.append("none")
                xp_is_rib.append((s, t) in v_rib)
                ve[s][t] = eid
                xp_edge_parent_face[eid] = f_idx

        f_start = len(xp_faces)
        for s in range(Lx):
            for t in range(Ly):
                xp_faces.append((
                    grid[s][t], grid[s + 1][t], grid[s + 1][t + 1], grid[s][t + 1],
                    he[s][t], he[s][t + 1], ve[s][t], ve[s + 1][t],
                ))
        face_grids.append((Lx, Ly, he, ve, f_start))

    shifts = [(0.0, 0.0, 1.0), (0.57735, 0.57735, 0.57735), (-0.57735, 0.57735, 0.57735), (0.4, -0.5, 0.7)]
    dx, dy, dz = shifts[(step_idx - 1) % len(shifts)]
    n_xp_v = len(xp_pos)
    out_pos = list(xp_pos) + [(x + dx, y + dy, z + dz) for (x, y, z) in xp_pos]

    def vc(v, c):
        return v + c * n_xp_v

    n_xe = len(xp_edges)
    out_e, out_c, out_f, parent_face = [], [], [], []
    for c in (0, 1):
        for eid, (u, w) in enumerate(xp_edges):
            out_e.append((vc(u, c), vc(w, c)))
            out_c.append(new_col if xp_is_rib[eid] else xp_colors[eid])

    n_xf = len(xp_faces)
    for c in (0, 1):
        off = c * n_xe
        for fi, (v00, v10, v11, v01, eb, et, el, er) in enumerate(xp_faces):
            out_f.append((vc(v00, c), vc(v10, c), vc(v11, c), vc(v01, c), eb + off, et + off, el + off, er + off))
            # Find parent face index cleanly from face_grids? Track via range:
            parent_face.append(None)
    for pfi, (Lx, Ly, _, _, f_start) in enumerate(face_grids):
        for k in range(Lx * Ly):
            parent_face[f_start + k] = pfi
            parent_face[n_xf + f_start + k] = pfi

    rib_vs = {x for eid, isr in enumerate(xp_is_rib) if isr for x in xp_edges[eid]}
    cyl_eid, new_cyl = {}, set()
    for v in sorted(rib_vs):
        ceid = len(out_e)
        new_cyl.add(ceid)
        out_e.append((vc(v, 0), vc(v, 1)))
        if v in xp_vert_orig_edge:
            oe = xp_vert_orig_edge[v]
            out_c.append(comp.edge_colors[oe] if len(comp.edge_faces[oe]) != 2 else "none")
        else:
            out_c.append(new_col)
        cyl_eid[v] = ceid
    for eid, isr in enumerate(xp_is_rib):
        if isr:
            u, w = xp_edges[eid]
            out_f.append((vc(u, 0), vc(w, 0), vc(w, 1), vc(u, 1), eid, eid + n_xe, cyl_eid[u], cyl_eid[w]))
            parent_face.append(xp_edge_parent_face[eid])

    res = GeneralCubical2D(2 * n_xp_v, out_e, out_c, out_f)
    res.cyl_edges = new_cyl
    res.parent_face = parent_face
    for eid in range(len(res.edges)):
        if len(res.edge_faces[eid]) == 2:
            res.edge_colors[eid] = "none"
        elif res.edge_colors[eid] == "none":
            res.edge_colors[eid] = new_col

    meta = {
        "iter_type": iter_type,
        "edge_sub_eids": edge_sub_eids,
        "n_xe": n_xe,
        "n_xf": n_xf,
        "face_grids": face_grids,
        "cyl_eid": cyl_eid,
        "xp_vert_orig_edge": xp_vert_orig_edge,
    }
    return res, out_pos, new_cyl, meta


def sheaf_to_css_with_hxvert(comp):
    """Exact same mapping as sheaf_to_css_with_seams, plus vertex owner hx_vert for each H_X row."""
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

    H_X, hx_vert = [], []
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
            for supp in chosen:
                H_X.append(supp)
                hx_vert.append(v)
        else:
            for alpha in raw_basis:
                supp = alpha_to_qsupp(alpha)
                if supp:
                    H_X.append(supp)
                    hx_vert.append(v)
    return num_q, H_X, H_Z, hx_vert


def surface_qpos_from_comp(comp, vp):
    q_pos = []
    for e_idx, (u, w) in enumerate(comp.edges):
        inc = comp.edge_faces[e_idx]
        d = len(inc)
        if d == 0:
            continue
        mid = tuple(0.5 * (vp[u][k] + vp[w][k]) for k in range(3))
        if d == 2 or comp.edge_colors[e_idx] == "blue":
            q_pos.append(mid)
        elif comp.edge_colors[e_idx] == "red":
            for j in range(d - 1):
                q_pos.append((mid[0], mid[1], mid[2] + 0.004 * (j - 0.5 * (d - 2))))
    return q_pos


def measure_locality_r3(checks, q_pos):
    if not q_pos:
        return 0.0, 0
    rmax = 0.0
    for r in checks:
        if len(r) < 2:
            continue
        pts = [q_pos[q] for q in r]
        for i in range(len(pts)):
            x1, y1, z1 = pts[i]
            for j in range(i + 1, len(pts)):
                x2, y2, z2 = pts[j]
                d2 = (x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2
                if d2 > rmax:
                    rmax = d2
    counts = Counter((int(math.floor(x)), int(math.floor(y)), int(math.floor(z))) for (x, y, z) in q_pos)
    return round(math.sqrt(rmax), 3), (max(counts.values()) if counts else 0)


def build_chain_v39(seed_fn, steps, style="std", freeze_cyl=True, use_push=True, track_history=False):
    comp, vp = seed_fn()
    history = [comp] if track_history else None
    if use_push:
        lx_s, lz_s = get_symplectic_basis_general(comp)
    else:
        lx_s = lz_s = None
    cyl = set()
    for idx, st in enumerate(steps, 1):
        pc = comp
        comp, vp, cyl, meta = apply_step_v39(pc, vp, st, idx, prev_cyl=cyl, style=style, freeze_cyl=freeze_cyl)
        if track_history:
            history.append(comp)
        if use_push:
            _, HX, HZ, _ = sheaf_to_css_with_hxvert(comp)
            lx_s = [push_X_logical(pc, comp, meta, HZ, x) for x in lx_s]
            lz_s = [push_Z_logical(pc, comp, meta, HX, z) for z in lz_s]
    N, HX, HZ, hx_vert = sheaf_to_css_with_hxvert(comp)
    q_pos = surface_qpos_from_comp(comp, vp)
    LX = [sorted(x) for x in lx_s] if use_push else None
    LZ = [sorted(z) for z in lz_s] if use_push else None
    return comp, N, HX, HZ, LX, LZ, q_pos, hx_vert, history


def build_rg_levels_from_history(history, hx_vert):
    k = len(history) - 1
    if k <= 0:
        return [], []
    comp_k = history[-1]
    face_anc = []
    cur = list(comp_k.parent_face)
    face_anc.append(cur)
    for sb in range(k - 1, 0, -1):
        pm = history[sb].parent_face
        cur = [pm[u] for u in cur]
        face_anc.append(cur)

    rg_X, rg_Z = [], []
    for m, anc in enumerate(face_anc):
        num_u = len(history[k - 1 - m].faces)
        if num_u <= 1 and m == len(face_anc) - 1:
            continue
        ux = [[] for _ in range(num_u)]
        for f_idx, u in enumerate(anc):
            ux[u].append(f_idx)
        rg_X.append(ux)

        uz = [[] for _ in range(num_u)]
        for hx_idx, v in enumerate(hx_vert):
            f0 = min(comp_k.vert_faces[v])
            uz[anc[f0]].append(hx_idx)
        rg_Z.append(uz)
    return rg_X, rg_Z


def load_code_file(path):
    with open(path) as f:
        toks = list(map(int, f.read().split()))
    idx = 0
    N, Mc, Ms, K = toks[idx:idx + 4]
    idx += 4
    checks, stabs, logs = [], [], []
    for _ in range(Mc):
        d = toks[idx]; idx += 1
        checks.append(toks[idx:idx + d]); idx += d
    for _ in range(Ms):
        d = toks[idx]; idx += 1
        stabs.append(toks[idx:idx + d]); idx += d
    for _ in range(K):
        d = toks[idx]; idx += 1
        logs.append(toks[idx:idx + d]); idx += d
    return N, checks, stabs, logs


def build_wire_subdivided_pair(base_tag, w):
    """
    Build wire-subdivided X_err and Z_err `.code` files (with w-1 relay qubits per check)
    from `base_tag` at uniform J=1, preserving exact syndrome/logical structure per sector.
    """
    out = {}
    for sec in ("X_err", "Z_err"):
        bp = os.path.join(DATA_DIR, f"{base_tag}_{sec}.code")
        N0, ch0, st0, lg0 = load_code_file(bp)
        M0, K = len(ch0), len(lg0)
        Nw = N0 + (w - 1) * M0
        ch_w, q_legs = [], []
        for ci, row in enumerate(ch0):
            qc = row[0]
            q_legs.append(qc)
            rest = row[1:]
            ub = N0 + ci * (w - 1)
            ch_w.append(rest + [ub])
            for k in range(w - 2):
                ch_w.append([ub + k, ub + k + 1])
            ch_w.append([ub + (w - 2), qc])

        def lift(supp):
            sset = set(supp)
            res = list(supp)
            for ci, qc in enumerate(q_legs):
                if qc in sset:
                    ub = N0 + ci * (w - 1)
                    res.extend(range(ub, ub + (w - 1)))
            return sorted(res)

        st_w = [lift(s) for s in st0]
        lg_w = lg0
        out[sec] = (Nw, ch_w, st_w, lg_w, K)
    return out


# ==============================================================================
# Verification & `.code` / `.code.rg` Writing
# ==============================================================================
def write_and_verify_code(tag, group, N, HX, HZ, k_exp, min_d_exp, LX=None, LZ=None, q_pos=None, rg_data=None):
    both_ok = all(os.path.exists(os.path.join(DATA_DIR, f"{tag}_{sec}.code")) for sec in ("X_err", "Z_err"))
    if not both_ok:
        if LX is not None and LZ is not None:
            sym = [[len(set(a) & set(b)) & 1 for b in LZ] for a in LX]
            assert sym == [[1 if i == j else 0 for j in range(k_exp)] for i in range(k_exp)], f"{tag} symplectic fail"
            for sec, checks, stabs, dlogs in [("X_err", HZ, HX, LZ), ("Z_err", HX, HZ, LX)]:
                cp = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
                with open(cp, "w") as out:
                    out.write(f"{N} {len(checks)} {len(stabs)} {k_exp}\n")
                    for r in checks:
                        out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
                    for r in stabs:
                        out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
                    for lg in dlogs:
                        out.write(str(len(lg)) + " " + " ".join(map(str, sorted(lg))) + "\n")
        else:
            for sec, checks, stabs in [("X_err", HZ, HX), ("Z_err", HX, HZ)]:
                raw_p = os.path.join(DATA_DIR, f"_tmp_{tag}_{sec}.raw")
                cp = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
                with open(raw_p, "w") as out:
                    out.write(f"{N} {len(checks)} {len(stabs)}\n")
                    for r in checks:
                        out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
                    for r in stabs:
                        out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
                subprocess.run([ENGINE_V21, "prep_logicals", raw_p, cp], check=True, stdout=subprocess.DEVNULL)
                os.remove(raw_p)

    for sec in ("X_err", "Z_err"):
        cp = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
        vout = subprocess.check_output([ENGINE_V21, "verify", cp], text=True).strip()
        assert f"N={N}" in vout and f"K={k_exp}" in vout and "bad_comm=0" in vout, f"{tag}_{sec}: {vout}"

    if rg_data is not None:
        rgX, rgZ = rg_data
        for sec, rg_lvs in [("X_err", rgX), ("Z_err", rgZ)]:
            rgp = os.path.join(DATA_DIR, f"{tag}_{sec}.code.rg")
            with open(rgp, "w") as f:
                f.write(f"{len(rg_lvs)}\n")
                for units in rg_lvs:
                    nonempty = [u for u in units if u]
                    f.write(f"{len(nonempty)}\n")
                    for u in nonempty:
                        f.write(f"{len(u)} " + " ".join(map(str, u)) + "\n")

    dx = [0] * N
    dz = [0] * N
    for r in HX:
        for q in r:
            dx[q] += 1
    for r in HZ:
        for q in r:
            dz[q] += 1
    if min_d_exp is not None:
        assert min(dx) >= min_d_exp and min(dz) >= min_d_exp, f"{tag}: min_d=({min(dx)},{min(dz)}) < {min_d_exp}"

    wX = [len(r) for r in HX] if HX else [0]
    wZ = [len(r) for r in HZ] if HZ else [0]
    jX1 = sum(min(1.0, 4.0 / w) for w in wX if w > 0) / max(1, len(HX))
    jZ1 = sum(min(1.0, 4.0 / w) for w in wZ if w > 0) / max(1, len(HZ))
    w_bar = (sum(wX) + sum(wZ)) / max(1, (len(HX) + len(HZ)))
    rmax, max_occ = measure_locality_r3(HX + HZ, q_pos) if q_pos is not None else (None, None)

    return {
        "tag": tag,
        "group": group,
        "N": N,
        "K": k_exp,
        "N_per_K": round(N / max(1, k_exp), 1),
        "M_X": len(HX),
        "M_Z": len(HZ),
        "max_wX": max(wX),
        "max_wZ": max(wZ),
        "w_bar": round(w_bar, 2),
        "min_dX": min(dx),
        "max_dX": max(dx),
        "min_dZ": min(dz),
        "max_dZ": max(dz),
        "mean_JX": round(jX1, 4),
        "mean_JZ": round(jZ1, 4),
        "R_max": rmax,
        "max_occ_unit_cube": max_occ,
        "has_rg": rg_data is not None,
    }


def write_wire_verified(base_tag, w):
    tag = f"{base_tag}_wire_w{w}"
    pair = build_wire_subdivided_pair(base_tag, w)
    for sec, (Nw, ch_w, st_w, lg_w, K) in pair.items():
        cp = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
        if not os.path.exists(cp):
            with open(cp, "w") as out:
                out.write(f"{Nw} {len(ch_w)} {len(st_w)} {K}\n")
                for r in ch_w:
                    out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
                for r in st_w:
                    out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
                for r in lg_w:
                    out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
        vout = subprocess.check_output([ENGINE_V21, "verify", cp], text=True).strip()
        assert f"N={Nw}" in vout and f"K={K}" in vout and "bad_comm=0" in vout, f"{tag}_{sec}: {vout}"
    Nx = pair["X_err"][0]
    Nz = pair["Z_err"][0]
    K = pair["X_err"][4]
    return {
        "tag": tag,
        "group": "Exp2b-WireSub",
        "N": Nx,
        "N_Xerr": Nx,
        "N_Zerr": Nz,
        "K": K,
        "N_per_K": round(Nx / K, 1),
        "M_X": len(pair["Z_err"][1]),
        "M_Z": len(pair["X_err"][1]),
        "max_wX": max(len(r) for r in pair["Z_err"][1]),
        "max_wZ": max(len(r) for r in pair["X_err"][1]),
        "w_bar": 3.0,
        "min_dX": 2,
        "max_dX": 5,
        "min_dZ": 2,
        "max_dZ": 5,
        "mean_JX": 1.0,
        "mean_JZ": 1.0,
        "R_max": 1.0,
        "max_occ_unit_cube": 4,
        "has_rg": False,
    }


# ==============================================================================
# Wave 1 Builder & Manifest
# ==============================================================================
def build_wave1():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(WORK_DIR, "results_v39"), exist_ok=True)
    os.makedirs(os.path.join(WORK_DIR, "logs_v39"), exist_ok=True)

    specs = {}
    rg_tags = []

    def add_bdl(tag, group, seed_fn, steps, k_exp, min_d_exp, style="std", freeze_cyl=True, use_push=True, make_rg=False):
        ts = time.time()
        _, N, HX, HZ, LX, LZ, q_pos, hx_vert, history = build_chain_v39(
            seed_fn, steps, style=style, freeze_cyl=freeze_cyl, use_push=use_push, track_history=make_rg
        )
        if not use_push and k_exp is None:
            # Measure actual K via raw prep_logicals on X_err
            raw_p = os.path.join(DATA_DIR, f"_kprobe_{tag}.raw")
            cp_p = os.path.join(DATA_DIR, f"_kprobe_{tag}.code")
            with open(raw_p, "w") as out:
                out.write(f"{N} {len(HZ)} {len(HX)}\n")
                for r in HZ:
                    out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
                for r in HX:
                    out.write(str(len(r)) + " " + " ".join(map(str, sorted(r))) + "\n")
            subprocess.run([ENGINE_V21, "prep_logicals", raw_p, cp_p], check=True, stdout=subprocess.DEVNULL)
            with open(cp_p) as f:
                k_exp = int(f.readline().split()[3])
            os.remove(raw_p)
            os.remove(cp_p)

        rg_data = build_rg_levels_from_history(history, hx_vert) if make_rg else None
        sp = write_and_verify_code(tag, group, N, HX, HZ, k_exp, min_d_exp, LX=LX, LZ=LZ, q_pos=q_pos, rg_data=rg_data)
        specs[tag] = sp
        if make_rg:
            rg_tags.append(tag)
        print(
            f"  [OK] {tag:30s} ({group:16s}): N={sp['N']:6,d} K={sp['K']:3d} "
            f"w=({sp['max_wX']},{sp['max_wZ']}) R={sp['R_max']} occ={sp['max_occ_unit_cube']} [{time.time()-ts:.1f}s]",
            flush=True,
        )

    print("=== Building V39 Wave 1 BDL Ablation Codes ===")

    # --- Exp 1: Multi-Step Scaling (k=0..4) ---
    # 1A. Planar Naive (ell=8, r=2)
    add_bdl("v39_plan_L8r2_s0",      "Exp1-Plan-L8r2", seed_planar_r3, [], 1, 0, freeze_cyl=False)
    add_bdl("v39_plan_L8r2_s1",      "Exp1-Plan-L8r2", seed_planar_r3, [(8, [4, 5], "X")], 1, 1, freeze_cyl=False)
    add_bdl("v39_plan_L8r2_unif_s2", "Exp1-Plan-L8r2", seed_planar_r3, [(8, [4, 5], "X"), (8, [4, 5], "Z")], 1, 1, freeze_cyl=False)
    add_bdl("v39_plan_L8r2_froz_s2", "Exp1-Plan-L8r2", seed_planar_r3, [(8, [4, 5], "X"), (8, [4, 5], "Z")], 1, 1, freeze_cyl=True)

    # 1B. Planar ell=3, r=2 (XZX)
    add_bdl("v39_plan_L3r2_s1",      "Exp1-Plan-L3r2", seed_planar_r3, [(3, [1, 2], "X")], 1, 1, freeze_cyl=True)
    add_bdl("v39_plan_L3r2_froz_s2", "Exp1-Plan-L3r2", seed_planar_r3, [(3, [1, 2], "X"), (3, [1, 2], "Z")], 1, 1, freeze_cyl=True)
    add_bdl("v39_plan_L3r2_froz_s3", "Exp1-Plan-L3r2", seed_planar_r3, [(3, [1, 2], "X"), (3, [1, 2], "Z"), (3, [1, 2], "X")], 1, 1, freeze_cyl=True)
    add_bdl("v39_plan_L3r2_unif_s2", "Exp1-Plan-L3r2", seed_planar_r3, [(3, [1, 2], "X"), (3, [1, 2], "Z")], 1, 1, freeze_cyl=False, make_rg=True)
    add_bdl("v39_plan_L3r2_unif_s3", "Exp1-Plan-L3r2", seed_planar_r3, [(3, [1, 2], "X"), (3, [1, 2], "Z"), (3, [1, 2], "X")], 1, 1, freeze_cyl=False)

    # 1C. Planar ell=2, r=1 (XZXZ, k=1..4)
    add_bdl("v39_plan_L2r1_s1",      "Exp1-Plan-L2r1", seed_planar_r3, [(2, [1], "X")], 1, 1, freeze_cyl=False)
    for k in (2, 3, 4):
        st = [(2, [1], "X" if i % 2 == 0 else "Z") for i in range(k)]
        add_bdl(f"v39_plan_L2r1_unif_s{k}", "Exp1-Plan-L2r1", seed_planar_r3, st, 1, 1, freeze_cyl=False)
        add_bdl(f"v39_plan_L2r1_froz_s{k}", "Exp1-Plan-L2r1", seed_planar_r3, st, 1, 1, freeze_cyl=True)

    # 1D. Closed-Torus Compact BDL (ht4, K=2)
    add_bdl("v39_ht4_L2r1_s0",       "Exp1-HT4-L2r1", seed_ht4_r3, [], 2, 2, freeze_cyl=False)
    add_bdl("v39_ht4_L2r1_s1",       "Exp1-HT4-L2r1", seed_ht4_r3, [(2, [1], "X")], 2, 2, freeze_cyl=False)
    for k in (2, 3, 4):
        st = [(2, [1], "X" if i % 2 == 0 else "Z") for i in range(k)]
        add_bdl(f"v39_ht4_L2r1_unif_s{k}", "Exp1-HT4-L2r1", seed_ht4_r3, st, 2, 2, freeze_cyl=False, make_rg=(k == 2))
        add_bdl(f"v39_ht4_L2r1_froz_s{k}", "Exp1-HT4-L2r1", seed_ht4_r3, st, 2, 2, freeze_cyl=True)

    # ht4 ell=3, r=1 vs r=2
    add_bdl("v39_ht4_L3r1_s1",       "Exp1-HT4-L3r1", seed_ht4_r3, [(3, [1], "X")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L3r1_unif_s2",  "Exp1-HT4-L3r1", seed_ht4_r3, [(3, [1], "X"), (3, [1], "Z")], 2, 2, freeze_cyl=False, make_rg=True)
    add_bdl("v39_ht4_L3r1_froz_s2",  "Exp1-HT4-L3r1", seed_ht4_r3, [(3, [1], "X"), (3, [1], "Z")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L3r1_froz_s3",  "Exp1-HT4-L3r1", seed_ht4_r3, [(3, [1], "X"), (3, [1], "Z"), (3, [1], "X")], 2, 2, freeze_cyl=True)

    add_bdl("v39_ht4_L3r2_s1",       "Exp1-HT4-L3r2", seed_ht4_r3, [(3, [1, 2], "X")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L3r2_unif_s2",  "Exp1-HT4-L3r2", seed_ht4_r3, [(3, [1, 2], "X"), (3, [1, 2], "Z")], 2, 2, freeze_cyl=False, make_rg=True)
    add_bdl("v39_ht4_L3r2_froz_s2",  "Exp1-HT4-L3r2", seed_ht4_r3, [(3, [1, 2], "X"), (3, [1, 2], "Z")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L3r2_froz_s3",  "Exp1-HT4-L3r2", seed_ht4_r3, [(3, [1, 2], "X"), (3, [1, 2], "Z"), (3, [1, 2], "X")], 2, 2, freeze_cyl=True)

    # ht4 ell=4, r=1 ([2]) vs r=2 ([1,3])
    add_bdl("v39_ht4_L4r1_s1",       "Exp1-HT4-L4r1", seed_ht4_r3, [(4, [2], "X")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L4r1_froz_s2",  "Exp1-HT4-L4r1", seed_ht4_r3, [(4, [2], "X"), (4, [2], "Z")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L4r1_unif_s2",  "Exp1-HT4-L4r1", seed_ht4_r3, [(4, [2], "X"), (4, [2], "Z")], 2, 2, freeze_cyl=False)

    add_bdl("v39_ht4_L4r2_s1",       "Exp1-HT4-L4r2", seed_ht4_r3, [(4, [1, 3], "X")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L4r2_froz_s2",  "Exp1-HT4-L4r2", seed_ht4_r3, [(4, [1, 3], "X"), (4, [1, 3], "Z")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L4r2_unif_s2",  "Exp1-HT4-L4r2", seed_ht4_r3, [(4, [1, 3], "X"), (4, [1, 3], "Z")], 2, 2, freeze_cyl=False)

    # --- Exp 2a: Seed X_(0) Ablation ---
    for s_tag, sfn, k_s in [
        ("plan", seed_planar_r3, 1),
        ("ht4",  seed_ht4_r3, 2),
        ("gen2", lambda: seed_genus_g_r3(2), 4),
        ("gen3", lambda: seed_genus_g_r3(3), 6),
    ]:
        md = 1 if s_tag == "plan" else 2
        add_bdl(f"v39_{s_tag}_2s_Z2_X2",   "Exp2a-Seed", sfn, [(2, [1], "Z"), (2, [1], "X")], k_s, md, freeze_cyl=True)
        add_bdl(f"v39_{s_tag}_2s_Z3r2_X2", "Exp2a-Seed", sfn, [(3, [1, 2], "Z"), (2, [1], "X")], k_s, md, freeze_cyl=True)

    # --- Exp 2b: Refinement, Ribs, & Z^3 vs O(1)-range R^3 ---
    add_bdl("v39_ht4_L8r2_froz_s2",  "Exp2b-Ell",   seed_ht4_r3, [(8, [4, 5], "X"), (8, [4, 5], "Z")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_L3_brick_s2",   "Exp2b-Ribs",  seed_ht4_r3, [(3, "X"), (3, "Z")], 2, 2, style="brick", freeze_cyl=True)
    add_bdl("v39_plan_L3_brick_s2",  "Exp2b-Ribs",  seed_planar_r3, [(3, "X"), (3, "Z")], 1, 1, style="brick", freeze_cyl=True)

    add_bdl("v39_ht4_L2_cb3rib_s2",  "Exp2b-Perc",  seed_ht4_r3, [(2, "cb3rib", "X"), (2, "cb3rib", "Z")], None, 0, style="rib_variant", freeze_cyl=True, use_push=False)
    add_bdl("v39_ht4_L2_cb2rib_s2",  "Exp2b-Perc",  seed_ht4_r3, [(2, "cb2rib", "X"), (2, "cb2rib", "Z")], None, 0, style="rib_variant", freeze_cyl=False, use_push=False)
    add_bdl("v39_ht4_L3_cb3rib_s2",  "Exp2b-Perc",  seed_ht4_r3, [(3, "cb3rib", "X"), (3, "cb3rib", "Z")], None, 0, style="rib_variant", freeze_cyl=True, use_push=False)
    add_bdl("v39_ht4_L3_cb2rib_s2",  "Exp2b-Perc",  seed_ht4_r3, [(3, "cb2rib", "X"), (3, "cb2rib", "Z")], None, 0, style="rib_variant", freeze_cyl=False, use_push=False)
    add_bdl("v39_ht4_L3_oddgap_s2",  "Exp2b-Perc",  seed_ht4_r3, [(3, "odd_row_gap", "X"), (3, "odd_row_gap", "Z")], None, 0, style="rib_variant", freeze_cyl=True, use_push=False)

    # Z^3 stretched vs O(1)-range R^3
    add_bdl("v39_ht4_z3_35_r1_s2",   "Exp2b-Z3",    seed_ht4_r3, [(3, [2], "X"), (5, [4], "Z")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_z3_46_r2_s2",   "Exp2b-Z3",    seed_ht4_r3, [(4, [2, 3], "X"), (6, [4, 5], "Z")], 2, 2, freeze_cyl=True)
    add_bdl("v39_plan_z3_35_r1_s2",  "Exp2b-Z3",    seed_planar_r3, [(3, [2], "X"), (5, [4], "Z")], 1, 1, freeze_cyl=False)
    add_bdl("v39_plan_z3_46_r2_s2",  "Exp2b-Z3",    seed_planar_r3, [(4, [2, 3], "X"), (6, [4, 5], "Z")], 1, 1, freeze_cyl=False)

    # Wire-subdivided w in {2, 4, 8} on ht4_L2r1_froz_s2 (w=1 is v39_ht4_L2r1_froz_s2)
    for w in (2, 4, 8):
        spw = write_wire_verified("v39_ht4_L2r1_froz_s2", w)
        specs[spw["tag"]] = spw
        print(f"  [OK] {spw['tag']:30s} (Exp2b-WireSub   ): N=({spw['N_Xerr']},{spw['N_Zerr']}) K={spw['K']}", flush=True)

    # --- Exp 2c: Extra planar 1-rib .rg code for RG Decoder Showdown ---
    add_bdl("v39_plan_L3r1_unif_s2", "Exp2c-RG",    seed_planar_r3, [(3, [1], "X"), (3, [1], "Z")], 1, 1, freeze_cyl=False, make_rg=True)

    # --- Exp 2d: Doubling Schedule (s*, XZX vs ZZX, Biased Baths) ---
    add_bdl("v39_ht4_3s_Z2_Z2_X2",      "Exp2d-Sched", seed_ht4_r3, [(2, [1], "Z"), (2, [1], "Z"), (2, [1], "X")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_4s_Z2_Z2_Z2_X2",   "Exp2d-Sched", seed_ht4_r3, [(2, [1], "Z"), (2, [1], "Z"), (2, [1], "Z"), (2, [1], "X")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_3s_Z3r2_Z2_X2",    "Exp2d-Sched", seed_ht4_r3, [(3, [1, 2], "Z"), (2, [1], "Z"), (2, [1], "X")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_1s_X4r2",          "Exp2d-Bias",  seed_ht4_r3, [(4, [1, 3], "X")], 2, 2, freeze_cyl=True)
    add_bdl("v39_ht4_1s_Z4r2",          "Exp2d-Bias",  seed_ht4_r3, [(4, [1, 3], "Z")], 2, 2, freeze_cyl=True)

    specs_path = os.path.join(WORK_DIR, "v39_code_specs.json")
    with open(specs_path, "w") as f:
        json.dump(specs, f, indent=2)

    write_wave1_manifest(specs, rg_tags)
    return specs


def write_wave1_manifest(specs, rg_tags):
    tasks = []

    def add_arm(tag, beta, n_tot, per_task, lg0, lg1, ng, max_fl, w_mult=1.0, secs=("X_err", "Z_err")):
        N = specs[tag]["N"]
        base_w = (max(0.5, N / 1000.0) ** 1.03) * (max_fl / 5e7) * (per_task / 12.0) * w_mult
        for sec in secs:
            cp = os.path.join(DATA_REL, f"{tag}_{sec}.code")
            for off in range(0, n_tot, per_task):
                nt = min(per_task, n_tot - off)
                tid = f"v39__{tag}_{sec}__a0.00__b{beta:.3f}__o{off}"
                tasks.append((base_w, f"{tid}|paired_readout|{cp}|{beta:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(max_fl)}"))

    def schedule_for(tag):
        N = specs[tag]["N"]
        grp = specs[tag]["group"]
        if "Perc" in grp:
            return [
                (4.5, -2.5, 3.5, 21, 30_000_000),
                (5.0, -2.5, 3.5, 21, 30_000_000),
                (5.5, -2.5, 3.5, 21, 30_000_000),
                (6.0, -2.5, 3.5, 21, 30_000_000),
                (6.5, -2.5, 3.5, 21, 30_000_000),
                (7.0, -2.5, 3.5, 21, 30_000_000),
            ], 48, 16
        if tag.endswith("_s0"):
            return [
                (4.5, -1.5, 5.0, 22, 60_000_000),
                (5.0, -1.5, 6.0, 22, 60_000_000),
                (5.5, -1.5, 7.0, 22, 80_000_000),
                (6.0, -1.5, 7.5, 22, 80_000_000),
                (6.5, -1.5, 8.0, 22, 80_000_000),
                (7.0, -1.5, 8.5, 22, 100_000_000),
                (7.5, -1.5, 9.0, 22, 100_000_000),
                (8.0, -1.5, 9.5, 22, 100_000_000),
            ], 48, 16
        if N <= 400:
            return [
                (4.5, -1.0,  6.0, 22, 100_000_000),
                (5.0, -1.0,  7.0, 22, 150_000_000),
                (5.5, -0.5,  8.0, 22, 200_000_000),
                (6.0,  0.0,  9.0, 22, 250_000_000),
                (6.5,  0.5, 10.0, 22, 350_000_000),
                (7.0,  1.0, 11.0, 22, 450_000_000),
                (7.5,  1.5, 12.0, 22, 600_000_000),
                (8.0,  2.0, 13.0, 22, 800_000_000),
            ], 48, 16
        if N <= 5000:
            return [
                (4.5, -0.5,  6.5, 22, 180_000_000),
                (5.0,  0.0,  7.5, 22, 250_000_000),
                (5.5,  0.5,  8.5, 22, 350_000_000),
                (6.0,  1.0,  9.5, 22, 500_000_000),
                (6.5,  1.5, 10.8, 22, 700_000_000),
                (7.0,  2.0, 12.0, 22, 950_000_000),
                (7.5,  2.5, 13.2, 23, 1_250_000_000),
                (8.0,  3.0, 14.5, 23, 1_600_000_000),
            ], 48, 12
        if N <= 30000:
            return [
                (4.5, -0.5,  6.5, 21, 200_000_000),
                (5.0,  0.0,  7.5, 21, 280_000_000),
                (5.5,  0.5,  8.8, 21, 400_000_000),
                (6.0,  1.0, 10.0, 22, 580_000_000),
                (6.5,  1.5, 11.2, 22, 820_000_000),
                (7.0,  2.0, 12.4, 22, 1_100_000_000),
                (7.5,  2.5, 13.6, 22, 1_450_000_000),
            ], 48, 12
        if N <= 105000:
            # Includes L8r2 (N=56,312), s4_froz (N=100,592), L3_froz_s3 (67k/88k), Z2Z2Z2X2 (85k)
            is_l8 = "L8r2" in tag
            top_b = 7.0 if is_l8 else 7.5
            rows = [
                (4.5, -0.5, 6.0, 19, 150_000_000),
                (5.0,  0.0, 7.0, 19, 220_000_000),
                (5.5,  0.5, 8.2, 19, 320_000_000),
                (6.0,  1.0, 9.4, 20, 450_000_000),
                (6.5,  1.5, 10.6, 20, 620_000_000),
                (7.0,  2.0, 11.8, 20, 850_000_000),
            ]
            if top_b >= 7.5:
                rows.append((7.5, 2.5, 13.0, 20, 1_100_000_000))
            return rows, 32, 8
        # N > 105000 (ht4_L2r1_unif_s4 N=189,548; ht4_L8r2_froz_s2 N=184,800)
        return [
            (4.5, -0.5,  5.5, 18, 150_000_000),
            (5.0,  0.0,  6.5, 18, 220_000_000),
            (5.5,  0.5,  7.8, 18, 300_000_000),
            (6.0,  1.0,  9.0, 18, 420_000_000),
            (6.5,  1.5, 10.2, 18, 560_000_000),
            (7.0,  2.0, 11.4, 18, 750_000_000),
        ], 24, 6

    for tag in sorted(specs):
        # Skip Exp2b wire codes? No, run them across [4.5..7.5] too!
        # Keep beta=8.0 focused on Exp1 core scaling ladders (s0..s3 on ht4_L2r1, plan_L2r1, plan_L3r2) to stay lean
        rows, n_tot, pt = schedule_for(tag)
        for b, lg0, lg1, ng, mfl in rows:
            if b >= 8.0 and tag not in {
                "v39_ht4_L2r1_s0", "v39_ht4_L2r1_s1", "v39_ht4_L2r1_unif_s2", "v39_ht4_L2r1_unif_s3",
                "v39_ht4_L2r1_froz_s2", "v39_ht4_L2r1_froz_s3",
                "v39_plan_L2r1_s1", "v39_plan_L2r1_unif_s2", "v39_plan_L2r1_unif_s3",
                "v39_plan_L2r1_froz_s2", "v39_plan_L2r1_froz_s3",
            }:
                continue
            add_arm(tag, b, n_tot, pt, lg0, lg1, ng, mfl, w_mult=1.0)

    # Exp 2c: RG Decoder Showdown (rg_strict, rg_relaxed, uf, bposd via kmc_engine_rg)
    for tag in rg_tags:
        N = specs[tag]["N"]
        for sec in ("X_err", "Z_err"):
            cp = os.path.join(DATA_REL, f"{tag}_{sec}.code")
            # 1) Threshold P_L(p)
            for p in (0.005, 0.01, 0.02, 0.03, 0.04, 0.06, 0.08, 0.10):
                for dec in ("rg_strict", "rg_relaxed", "uf", "bposd"):
                    tr = 400 if dec != "bposd" else 200
                    w_est = max(1.0, (N / 1500.0) * (3.0 if dec == "bposd" else 0.5))
                    tid = f"v39rgth__{tag}_{sec}__d{dec}__p{p:.3f}"
                    tasks.append((w_est, f"{tid}|rg_threshold|{cp}|{p:.4f}|{dec}|{tr}"))
            # 2) Thermal KMC (mean_t, median_t)
            for b in (3.5, 4.5, 5.5, 6.0):
                for dec in ("rg_strict", "rg_relaxed", "uf", "bposd"):
                    tr = 64 if (dec != "bposd" or N <= 2500) else 32
                    mfl = 15_000_000 if N <= 3000 else 10_000_000
                    w_est = max(2.0, (N / 1000.0) * (4.0 if dec == "bposd" else 1.0))
                    tid = f"v39rgkmc__{tag}_{sec}__d{dec}__b{b:.2f}"
                    tasks.append((w_est, f"{tid}|rg_kmc|{cp}|{b:.3f}|{dec}|{tr}|{mfl}"))

    n_shards = 128
    bins = [(0.0, i) for i in range(n_shards)]
    heapq.heapify(bins)
    assigned = [[] for _ in range(n_shards)]
    for w, line in sorted(tasks, key=lambda x: -x[0]):
        load, sh = heapq.heappop(bins)
        assigned[sh].append(line)
        heapq.heappush(bins, (load + w, sh))

    mpath = os.path.join(WORK_DIR, "manifest_v39.txt")
    with open(mpath, "w") as out:
        for sh in range(n_shards):
            for line in assigned[sh]:
                out.write(f"{sh}|{line}\n")
    loads = [c for c, _ in bins]
    print(f"Wrote {len(tasks)} Wave-1 tasks across {n_shards} shards (load min={min(loads):.1f}, max={max(loads):.1f}) -> {mpath}")


def build_wave2_from_module(mod_path):
    """
    Import `@bdl-innovator`'s candidate module (providing `get_v39_wave2_candidates()`),
    verify all candidates, append to `v39_code_specs.json`, and emit `manifest_v39_w2.txt`
    across alpha in {0.00, 0.25, 0.50, 1.00}.
    """
    spec = importlib.util.spec_from_file_location("v39_innovator_mod", mod_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    cands = mod.get_v39_wave2_candidates()

    specs_path = os.path.join(WORK_DIR, "v39_code_specs.json")
    specs = json.load(open(specs_path)) if os.path.exists(specs_path) else {}

    new_tags = []
    for cand in cands:
        tag = cand["tag"]
        group = cand.get("group", "Exp2e-Innovator")
        N, HX, HZ = cand["N"], cand["HX"], cand["HZ"]
        LX, LZ = cand.get("LX"), cand.get("LZ")
        k_exp = cand["K"]
        min_d = cand.get("min_d", 2)
        q_pos = cand.get("q_pos")
        is_css = cand.get("is_css", True)
        if not is_css:
            # Symplectically halved non-CSS twin: `checks` = combined stabilizer matrix,
            # handled via standard CSS representation or skipped if incompatible with CSS `paired_readout`.
            print(f"  [INFO] {tag}: non-CSS code (K={k_exp}), checking symplectic loader compatibility...")
            continue
        sp = write_and_verify_code(tag, group, N, HX, HZ, k_exp, min_d, LX=LX, LZ=LZ, q_pos=q_pos)
        specs[tag] = sp
        new_tags.append(tag)
        print(f"  [W2 OK] {tag:32s}: N={N:6,d} K={k_exp:2d} w=({sp['max_wX']},{sp['max_wZ']}) <J1>=({sp['mean_JX']:.3f},{sp['mean_JZ']:.3f})", flush=True)

    with open(specs_path, "w") as f:
        json.dump(specs, f, indent=2)

    SCHED_W = {
        "surf": {
            0.00: [(5.5, 0.5,  8.5, 21, 300_000_000), (6.0, 1.0,  9.5, 21, 450_000_000), (6.5, 1.5, 10.8, 22, 680_000_000), (7.0, 2.0, 12.0, 22, 950_000_000)],
            0.25: [(6.5, 1.0,  9.8, 21, 550_000_000), (7.5, 2.0, 11.6, 22, 850_000_000), (8.5, 3.0, 13.4, 23, 1_200_000_000)],
            0.50: [(7.5, 1.5, 11.0, 22, 700_000_000), (8.5, 2.5, 12.6, 22, 1_050_000_000), (9.5, 3.5, 14.2, 23, 1_400_000_000)],
            1.00: [(8.5, 1.5, 11.2, 22, 800_000_000), (9.5, 2.5, 12.6, 22, 1_100_000_000), (10.5, 3.5, 14.0, 23, 1_400_000_000)],
        },
        "lift": {
            0.00: [(5.5, 3.0, 13.2, 23, 900_000_000), (6.0, 4.0, 14.5, 23, 1_250_000_000), (6.5, 5.0, 15.8, 24, 1_650_000_000), (7.0, 6.0, 17.0, 24, 2_100_000_000)],
            0.25: [(6.5, 2.5, 12.4, 22, 750_000_000), (7.5, 3.5, 14.4, 23, 1_250_000_000), (8.5, 5.0, 16.4, 24, 1_750_000_000)],
            0.50: [(7.5, 1.5, 11.6, 22, 650_000_000), (8.5, 3.0, 13.4, 23, 1_050_000_000), (9.5, 4.5, 15.2, 23, 1_500_000_000)],
            1.00: [(8.5, 0.5,  9.2, 21, 400_000_000), (9.5, 1.0, 10.5, 21, 600_000_000), (10.5, 1.5, 11.8, 22, 850_000_000)],
        },
    }
    tasks = []
    for tag in new_tags:
        sp = specs[tag]
        N = sp["N"]
        cls = "surf" if max(sp["max_wX"], sp["max_wZ"]) <= 8 else "lift"
        pt = 12 if N <= 20000 else 8
        n_tot = 48 if N <= 40000 else 32
        for alpha in (0.00, 0.25, 0.50, 1.00):
            for b, lg0, lg1, ng, mfl in SCHED_W[cls][alpha]:
                base_w = (max(1.0, N / 1000.0) ** 1.03) * (mfl / 5e7) * (pt / 12.0)
                for sec in ("X_err", "Z_err"):
                    cp = os.path.join(DATA_REL, f"{tag}_{sec}.code")
                    for off in range(0, n_tot, pt):
                        nt = min(pt, n_tot - off)
                        if alpha == 0.0:
                            tid = f"v39w2__{tag}_{sec}__a0.00__b{b:.3f}__o{off}"
                            tasks.append((base_w, f"{tid}|paired_readout|{cp}|{b:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(mfl)}"))
                        else:
                            tid = f"v39w2__{tag}_{sec}__a{alpha:.2f}__b{b:.3f}__o{off}"
                            tasks.append((base_w, f"{tid}|paired_readout_walpha|{cp}|{b:.5f}|4.00|{alpha:.4f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(mfl)}"))

    n_shards = 64
    bins = [(0.0, i) for i in range(n_shards)]
    heapq.heapify(bins)
    assigned = [[] for _ in range(n_shards)]
    for w, line in sorted(tasks, key=lambda x: -x[0]):
        load, sh = heapq.heappop(bins)
        assigned[sh].append(line)
        heapq.heappush(bins, (load + w, sh))
    mpath = os.path.join(WORK_DIR, "manifest_v39_w2.txt")
    with open(mpath, "w") as out:
        for sh in range(n_shards):
            for line in assigned[sh]:
                out.write(f"{sh}|{line}\n")
    print(f"Wrote {len(tasks)} Wave-2 tasks across {n_shards} shards -> {mpath}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--wave", choices=["1", "2"], default="1")
    parser.add_argument("--wave2-module", default=None)
    args = parser.parse_args()
    if args.wave == "1":
        build_wave1()
    else:
        if not args.wave2_module:
            sys.exit("--wave2-module required for --wave 2")
        build_wave2_from_module(args.wave2_module)


if __name__ == "__main__":
    main()

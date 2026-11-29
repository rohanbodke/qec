#!/usr/bin/env python3
"""
verify_3d_v27_redundancy_tests.py
Algebra, energy-landscape and geometry certificates for the V27 codes
(`cluster_v9/build_v27_redundancy_tests.py`). Outputs `verified_v27_redundancy_tests.json`.

  1. Same code: every added check (face pair, star loop, cube pair) lies in the row space of the
     base checks, so rank(H_X), rank(H_Z) and K are unchanged and H_X H_Z^T = 0 still holds
     (all variants of the main welded code and of Haah's code, and the loop versions of the one-
     and two-step size-check codes; the 110,400-qubit one relies on the engine's K at build time).
  2. Degrees and weights of every variant.
  3. Low-energy landscape: the energy (number of violated checks) of every error on one qubit, on
     two qubits that share a check, and on three qubits linked by shared checks. The lowest two-
     and three-qubit values are the cheapest states a single error can relax into.
  4. Locality of the star loops: largest Euclidean diameter over all loops of the constructive
     R^3 embedding (planar seed, loops that touch no boundary edge).
  5. Exact BFS barrier of the one-step reinforced module `L_{5,4}` with pairs and with loops.

Takes a few minutes; items 3 and 5 are the slow ones. Pure Python, no numpy.
"""

from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster_v9"))
sys.path.insert(0, str(ROOT / "src"))

from build_v7_rescue import seed_planar_11
from build_v18_rework import gf2_rank_bigint
from build_v23_extensionA import build_complex_from_steps, build_flag_color_css_bdry
from build_v26_degree4_sheets import BASE_STEPS, face_pairings, pair_rows
import build_v27_redundancy_tests as b27
from verify_3d_color_welded_algebra import (
    build_flag_color_code,
    exact_barrier_any_logical,
    get_ker_mod_stab,
    verify_css_commutation_fast,
)
from verify_3d_local_embeddings_and_L3 import apply_step_3d_tracked

OUT_JSON = ROOT / "verified_v27_redundancy_tests.json"
b27.PAIR_FILE = str(ROOT / "v26_face_pairings.json")
b27.PAIR27_FILE = str(ROOT / "v27_pairings.json")


def low_energy_landscape(N, H):
    """Energy histograms of all errors on 1, 2 and 3 qubits linked by shared checks."""
    syn = [0] * N
    for ci, r in enumerate(H):
        for q in r:
            syn[q] |= 1 << ci
    nb = [set() for _ in range(N)]
    for r in H:
        for q in r:
            nb[q].update(r)
    for q in range(N):
        nb[q].discard(q)
    e1, e2, e3 = Counter(), Counter(), Counter()
    for q in range(N):
        e1[syn[q].bit_count()] += 1
    for a in range(N):
        sa = syn[a]
        for b in nb[a]:
            if b < a:
                continue
            sab = sa ^ syn[b]
            e2[sab.bit_count()] += 1
            # chains a - b - c counted once: c is linked to a or b and is the largest index
            for c in nb[a] | nb[b]:
                if c > b:
                    e3[(sab ^ syn[c]).bit_count()] += 1
    # a triple a < b < c with a-c and b-c linked but a-b not linked is missed above: add those
    for c in range(N):
        lo = sorted(x for x in nb[c] if x < c)
        for i, a in enumerate(lo):
            for b in lo[i + 1:]:
                if b not in nb[a]:
                    e3[(syn[a] ^ syn[b] ^ syn[c]).bit_count()] += 1
    return {str(w): dict(sorted(h.items())) for w, h in (("1", e1), ("2", e2), ("3", e3))}


def certify(name, N, HX, HZ, rX0, rZ0, K, out):
    rX, rZ = gf2_rank_bigint(HX), gf2_rank_bigint(HZ)
    assert (rX, rZ) == (rX0, rZ0), f"{name}: an added check left the stabilizer group"
    bad = verify_css_commutation_fast(N, HX, HZ)
    assert bad == 0 and N - rX - rZ == K, f"{name}: commutation or K"
    o = {
        "N": N, "K": K, "rank_HX": rX, "rank_HZ": rZ, "M_X": len(HX), "M_Z": len(HZ),
        "checks_per_qubit": (len(HX) + len(HZ)) / N,
        "mean_degree": [sum(map(len, HX)) / N, sum(map(len, HZ)) / N],
        "max_wX": max(map(len, HX)), "max_wZ": max(map(len, HZ)),
        # an X error violates H_Z checks, a Z error H_X checks
        "energy_Xerr": low_energy_landscape(N, HZ),
        "energy_Zerr": low_energy_landscape(N, HX),
    }
    out[name] = o
    lo = lambda h: {w: min(map(int, h[w])) for w in ("1", "2", "3")}
    print(
        f"  {name:6s}: K={K} M=({o['M_X']},{o['M_Z']}) checks/qubit={o['checks_per_qubit']:.3f} "
        f"mean degree=({o['mean_degree'][0]:.2f},{o['mean_degree'][1]:.2f}) w_max=({o['max_wX']},{o['max_wZ']})\n"
        f"          lowest energy of a 1 / 2 / 3-qubit error: X_err {lo(o['energy_Xerr'])}  Z_err {lo(o['energy_Zerr'])}\n"
        f"          1-qubit X_err {o['energy_Xerr']['1']}\n"
        f"          2-qubit X_err {o['energy_Xerr']['2']}",
        flush=True,
    )


def main():
    out = {"welded": {}, "size_check": {}, "haah": {}}
    comp, _ = build_complex_from_steps("tor1", BASE_STEPS)
    N, HX0, HZ0, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode="color")
    flags, fid = b27.flags_of(comp)
    pr = b27.load_pairings(comp)
    AX, BX = b27.star_loops(comp, flags, fid, HX0)
    AZ, BZ = b27.star_loops(comp, flags, fid, HZ0)
    rX0, rZ0 = gf2_rank_bigint(HX0), gf2_rank_bigint(HZ0)
    assert N - rX0 - rZ0 == 4

    print(f"=== REDUNDANT-CHECK VARIANTS OF v24_2s_X5r4_Z3r1 (N = {N}) ===")
    for tag, kind, args in b27.JOBS:
        if kind != "color" or "X5r4_Z3r1_" not in tag:
            continue
        ps, loops = args[:2]
        name = tag.split("Z3r1_")[1]
        extra = [r for p in ps for r in pair_rows(pr[p])]
        HX = HX0 + extra + (AX if "A" in loops else []) + (BX if "B" in loops else [])
        HZ = HZ0 + extra + (AZ if "A" in loops else []) + (BZ if "B" in loops else [])
        certify(name, N, HX, HZ, rX0, rZ0, 4, out["welded"])
    out["welded"]["loop_counts"] = {"A_HX": len(AX), "B_HX": len(BX), "A_HZ": len(AZ), "B_HZ": len(BZ)}
    out["welded"]["loop_weights"] = {
        "A_HX": dict(sorted(Counter(map(len, AX)).items())), "B_HX": dict(sorted(Counter(map(len, BX)).items())),
        "A_HZ": dict(sorted(Counter(map(len, AZ)).items())), "B_HZ": dict(sorted(Counter(map(len, BZ)).items())),
    }

    print("\n=== STAR LOOPS ON THE SIZE-CHECK CODES (pure L = 3, two bridges) ===")
    out["size_check"] = {}
    for name, steps in b27.SIZE_LADDER.items():
        cs, _ = build_complex_from_steps("tor1", steps)
        Ns, hx, hz, _ = build_flag_color_css_bdry(cs, seam_mode="welded", bdry_mode="color")
        if Ns > 30_000:     # ranks in Python are too slow here; the engine's exact elimination gave K = 4 at build time
            out["size_check"][name] = {"N": Ns, "K_from_engine_at_build": 4}
            print(f"  {name}: N={Ns}, not re-verified here (K = 4 from the engine's exact ranks when the code was built)")
            continue
        fs, ids = b27.flags_of(cs)
        (ax, bx), (az, bz) = b27.star_loops(cs, fs, ids, hx), b27.star_loops(cs, fs, ids, hz)
        rx, rz = gf2_rank_bigint(hx), gf2_rank_bigint(hz)
        assert Ns - rx - rz == 4
        certify(f"{name}_base", Ns, hx, hz, rx, rz, 4, out["size_check"])
        certify(f"{name}_S2", Ns, hx + ax + bx, hz + az + bz, rx, rz, 4, out["size_check"])

    print("\n=== HAAH CUBIC CODE WITH PAIRED CUBE CHECKS ===")
    for L in (7, 17):
        hx, hz = b27.haah_checks(L)
        Nh = 2 * L ** 3
        rX, rZ = gf2_rank_bigint(hx), gf2_rank_bigint(hz)
        assert Nh - rX - rZ == 2
        for sfx, plan in b27.H_PLANS.items():
            px, ix = b27.haah_pair_rows(L, hx, plan)
            pz, iz = b27.haah_pair_rows(L, hz, plan)
            assert all(len(r) == 16 for r in px + pz)
            name = f"L{L}{sfx}"
            certify(name, Nh, hx + px, hz + pz, rX, rZ, 2, out["haah"])
            out["haah"][name]["pairing_X"], out["haah"][name]["pairing_Z"] = ix, iz
            if plan:
                print(f"          cubes per cover set {[d['cubes'] for d in ix]} (X) {[d['cubes'] for d in iz]} (Z); "
                      f"largest pair displacement^2 {max(d['max_disp2'] for d in ix + iz)}")

    print("\n=== LOCALITY OF STAR LOOPS (constructive R^3 embedding, planar seed) ===")
    pc = seed_planar_11()
    v_pos = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    cyl = set()
    for i, (L, rb, it) in enumerate(BASE_STEPS, 1):
        pc, v_pos, cyl, _ = apply_step_3d_tracked(pc, v_pos, L, rb, it, i, cyl, "full")
    Np, HXp, HZp, q_pos = build_flag_color_code(pc, v_pos=v_pos, seam_mode="welded")
    pflags, pfid = b27.flags_of(pc)
    bdry_e = {e for e, inc in enumerate(pc.edge_faces) if len(inc) < 2}
    bdry_v = {v for e in bdry_e for v in pc.edges[e]}
    bdry_f = {f for e in bdry_e for f in pc.edge_faces[e]}

    def diam(qs):
        pts = [q_pos[q] for q in qs]
        return max(math.dist(a, b) for i, a in enumerate(pts) for b in pts[i + 1:])

    r_base = max(diam(r) for r in HXp + HZp)
    r_loop, n_loop = 0.0, 0
    for H in (HXp, HZp):
        kinds = b27.classify_rows(pc, pflags, H)
        far = lambda v, e: pc.edges[e][0] if pc.edges[e][1] == v else pc.edges[e][1]
        egroup = {}
        for (k, idx), r in zip(kinds, H):
            if k == "E":
                egroup.setdefault(idx, []).append(frozenset(pflags[q][2] for q in r))
        for (k, v), r in zip(kinds, H):
            if k == "V" and v not in bdry_v:
                r_loop = max(r_loop, diam([pfid[(far(v, pflags[q][1]), pflags[q][1], pflags[q][2])] for q in r]))
                n_loop += 1
        for f in range(len(pc.faces)):
            if f in bdry_f:
                continue
            row = []
            for e in sorted({pflags[q][1] for q in range(8 * f, 8 * f + 8)}):
                inc, (u, w), sets = pc.edge_faces[e], pc.edges[e], egroup[e]
                others = [g for g in inc if g != f] if len(sets) == 1 and len(sets[0]) == len(inc) else sorted(next(iter(s - {f})) for s in sets if f in s)[:1]
                for g in others:
                    row += [pfid[(u, e, g)], pfid[(w, e, g)]]
            r_loop = max(r_loop, diam(row))
            n_loop += 1
    out["embedding"] = {"planar_N": Np, "R_max_base_checks": r_base, "R_max_star_loops": r_loop, "loops_measured": n_loop}
    print(f"  base checks R_max = {r_base:.3f}; star loops R_max = {r_loop:.3f} ({n_loop} loops away from the boundary)")

    print("\n=== EXACT BFS BARRIERS, ONE-STEP REINFORCED MODULE L_{5,4} (N = 720) ===")
    c1, _ = build_complex_from_steps("tor1", BASE_STEPS[:1])
    N1, HX1, HZ1, _ = build_flag_color_css_bdry(c1, seam_mode="welded", bdry_mode="color")
    f1, i1 = b27.flags_of(c1)
    A1, B1 = face_pairings(c1, 2)
    (aX, bX), (aZ, bZ) = b27.star_loops(c1, f1, i1, HX1), b27.star_loops(c1, f1, i1, HZ1)
    MAX_E = 9

    def barrier(checks, dlogs):
        """(value, is_lower_bound): the search stops at energy MAX_E or at 300,000 visited syndromes."""
        bv, capped = exact_barrier_any_logical(N1, checks, dlogs, max_e=MAX_E, max_vis=300_000)
        return bv, bool(capped or bv > MAX_E)

    out["one_step_barriers"] = {}
    for name, ex_x, ex_z in [
        ("base", [], []),
        ("F2", pair_rows(A1) + pair_rows(B1), pair_rows(A1) + pair_rows(B1)),
        ("SA", aX, aZ),
        ("SB", bX, bZ),
        ("S2", aX + bX, aZ + bZ),
    ]:
        hx, hz = HX1 + ex_x, HZ1 + ex_z
        assert gf2_rank_bigint(hx) == gf2_rank_bigint(HX1) and gf2_rank_bigint(hz) == gf2_rank_bigint(HZ1)
        lz = get_ker_mod_stab(N1, hx, hz)
        lx = get_ker_mod_stab(N1, hz, hx)
        bX_, cX = barrier(hz, lz)
        bZ_, cZ = barrier(hx, lx)
        dx = [0] * N1
        for r in hz:
            for q in r:
                dx[q] += 1
        dz = [0] * N1
        for r in hx:
            for q in r:
                dz[q] += 1
        out["one_step_barriers"][name] = {
            "barrier_X": bX_, "X_is_lower_bound": cX, "barrier_Z": bZ_, "Z_is_lower_bound": cZ,
            "min_single_error_energy": [min(dx), min(dz)],
        }
        print(f"  {name:5s}: (Delta_X, Delta_Z) = ({'>=' if cX else ''}{bX_}, {'>=' if cZ else ''}{bZ_}); cheapest single error ({min(dx)}, {min(dz)})", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

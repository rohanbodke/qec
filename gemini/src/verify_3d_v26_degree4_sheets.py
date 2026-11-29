#!/usr/bin/env python3
"""
verify_3d_v26_degree4_sheets.py
Algebra, energy-landscape and geometry certificates for the V26 face-paired welded 4.8.8
color codes (`cluster_v9/build_v26_degree4_sheets.py`). Outputs `verified_v26_degree4_sheets.json`.

  1. Same code: every added face-pair check lies in the row space of the base checks, so
     rank(H_X), rank(H_Z) and K = 4 are unchanged and H_X H_Z^T = 0 still holds.
  2. Degrees and weights: one pairing raises the degree of every qubit by exactly one.
  3. Low-energy landscape: energy of every single-qubit error and of every two-qubit error on
     qubits sharing at least two checks (the adjacent-pair "dimer" states of the earlier campaigns).
  4. Locality: largest Euclidean diameter of a face-pair check, over ALL adjacent face pairs of the
     constructive R^3 embedding (planar seed), hence a bound for any pairing.
  5. Exact BFS barrier of the one-step reinforced module `L_{5,4}` with and without a pairing.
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
from build_v26_degree4_sheets import BASE_STEPS, face_adjacency, face_pairings, pair_rows
from verify_3d_color_welded_algebra import (
    build_flag_color_code,
    exact_barrier_any_logical,
    get_ker_mod_stab,
    verify_css_commutation_fast,
)
from verify_3d_extensionA_and_regimes import count_dimer_traps
from verify_3d_local_embeddings_and_L3 import apply_step_3d_tracked

OUT_JSON = ROOT / "verified_v26_degree4_sheets.json"
PAIR_FILE = ROOT / "v26_face_pairings.json"
VARIANTS = {
    "base": ((), ()),
    "F1": (("A",), ("A",)),
    "F1b": (("B",), ("B",)),
    "F1z": (("A",), ()),
    "F2": (("A", "B"), ("A", "B")),
}


def degrees(N, H):
    d = [0] * N
    for r in H:
        for q in r:
            d[q] += 1
    return d


def main():
    out = {}
    comp, L_blk = build_complex_from_steps("tor1", BASE_STEPS)
    N, HX0, HZ0, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode="color")
    F = len(comp.faces)
    with open(PAIR_FILE) as f:
        pr = json.load(f)["v24_2s_X5r4_Z3r1"]
    adj = face_adjacency(comp)
    for name in ("A", "B"):
        assert sorted(x for p in pr[name] for x in p) == list(range(F))
        assert all(b in adj[a] for a, b in pr[name])
    assert not ({tuple(p) for p in pr["A"]} & {tuple(p) for p in pr["B"]})
    rX0, rZ0 = gf2_rank_bigint(HX0), gf2_rank_bigint(HZ0)
    assert N - rX0 - rZ0 == 4

    print(f"=== FACE-PAIRED VARIANTS OF v24_2s_X5r4_Z3r1 (N = {N}, F = {F}) ===")
    for name, (px, pz) in VARIANTS.items():
        HX = HX0 + [r for p in px for r in pair_rows(pr[p])]
        HZ = HZ0 + [r for p in pz for r in pair_rows(pr[p])]
        rX, rZ = gf2_rank_bigint(HX), gf2_rank_bigint(HZ)
        assert (rX, rZ) == (rX0, rZ0), f"{name}: an added check left the stabilizer group"
        bad = verify_css_commutation_fast(N, HX, HZ)
        assert bad == 0, f"{name}: {bad} anticommuting pairs"
        dx, dz = degrees(N, HX), degrees(N, HZ)
        # A single X error violates the H_Z checks on that qubit, a single Z error the H_X checks.
        out[name] = {
            "N": N,
            "K": N - rX - rZ,
            "rank_HX": rX,
            "rank_HZ": rZ,
            "M_X": len(HX),
            "M_Z": len(HZ),
            "checks_per_qubit": (len(HX) + len(HZ)) / N,
            "max_wX": max(map(len, HX)),
            "max_wZ": max(map(len, HZ)),
            "single_error_energy_Xerr": dict(sorted(Counter(dz).items())),
            "single_error_energy_Zerr": dict(sorted(Counter(dx).items())),
            "pair_error_energy_Xerr": count_dimer_traps(N, HZ),
            "pair_error_energy_Zerr": count_dimer_traps(N, HX),
        }
        o = out[name]
        print(
            f"  {name:5s}: K={o['K']} M=({o['M_X']},{o['M_Z']}) checks/qubit={o['checks_per_qubit']:.3f} "
            f"w_max=({o['max_wX']},{o['max_wZ']})\n"
            f"         single-error energy  X_err {o['single_error_energy_Xerr']}  Z_err {o['single_error_energy_Zerr']}\n"
            f"         adjacent-pair energy X_err {o['pair_error_energy_Xerr']}\n"
            f"                              Z_err {o['pair_error_energy_Zerr']}",
            flush=True,
        )

    print("\n=== LOCALITY OF FACE-PAIR CHECKS (constructive R^3 embedding, planar seed) ===")
    pc = seed_planar_11()
    v_pos = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    cyl = set()
    for i, (L, rb, it) in enumerate(BASE_STEPS, 1):
        pc, v_pos, cyl, _ = apply_step_3d_tracked(pc, v_pos, L, rb, it, i, cyl, "full")
    Np, HXp, HZp, q_pos = build_flag_color_code(pc, v_pos=v_pos, seam_mode="welded")
    Fp = len(pc.faces)
    assert Np == 8 * Fp and all(HXp[f] == list(range(8 * f, 8 * f + 8)) for f in range(Fp))

    def diam(qs):
        pts = [q_pos[q] for q in qs]
        return max(math.dist(a, b) for i, a in enumerate(pts) for b in pts[i + 1:])

    r_base = max(diam(r) for r in HXp + HZp)
    padj = face_adjacency(pc)
    r_pair = max(diam(list(range(8 * a, 8 * a + 8)) + list(range(8 * b, 8 * b + 8))) for a in range(Fp) for b in padj[a] if a < b)
    out["embedding"] = {"planar_N": Np, "R_max_base_checks": r_base, "R_max_any_face_pair_check": r_pair}
    print(f"  base checks R_max = {r_base:.3f}; any adjacent face-pair check R_max = {r_pair:.3f} ({sum(len(v) for v in padj.values()) // 2} pairs)")

    print("\n=== EXACT BFS BARRIERS, ONE-STEP REINFORCED MODULE L_{5,4} (N = 720) ===")
    c1, _ = build_complex_from_steps("tor1", BASE_STEPS[:1])
    N1, HX1, HZ1, _ = build_flag_color_css_bdry(c1, seam_mode="welded", bdry_mode="color")
    A1, B1 = face_pairings(c1, 2)
    out["one_step_barriers"] = {}
    for name, ps in [("base", []), ("F1", [A1]), ("F2", [A1, B1])]:
        extra = [r for p in ps for r in pair_rows(p)]
        hx, hz = HX1 + extra, HZ1 + extra
        lz = get_ker_mod_stab(N1, hx, hz)
        lx = get_ker_mod_stab(N1, hz, hx)
        bX, cX = exact_barrier_any_logical(N1, hz, lz, max_e=7, max_vis=300_000)
        bZ, cZ = exact_barrier_any_logical(N1, hx, lx, max_e=7, max_vis=300_000)
        out["one_step_barriers"][name] = {"barrier_X": bX, "X_is_lower_bound": cX, "barrier_Z": bZ, "Z_is_lower_bound": cZ}
        print(f"  {name:5s}: (Delta_X, Delta_Z) = ({'>=' if cX else ''}{bX}, {'>=' if cZ else ''}{bZ})", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

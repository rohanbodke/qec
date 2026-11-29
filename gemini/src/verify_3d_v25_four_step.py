#!/usr/bin/env python3
"""
verify_3d_v25_four_step.py
Geometry and duality certificates for the V25 four-step welded 4.8.8 color codes
(pure L = 3, two bridges per step). Outputs `verified_v25_four_step.json`.

  1. X <-> Z duality: swapping X and Z in the step order returns the same torus code with
     H_X and H_Z exchanged (checked exactly on every order of 1 to 3 steps), so the sixteen
     four-step orders reduce to the eight classes that were simulated.
  2. Constructive R^3 embedding of each of the eight four-step orders on the planar seed (the
     same convention as `verify_3d_color_welded_algebra.eval_geometry_R3`): largest Euclidean
     check diameter R_max, peak and mean qubits per occupied unit cube, and check weights.

Exact ranks (K = 4) for the 2,391,168-qubit torus codes are computed at build time by
`cluster_v9/prep_logicals_sparse.cpp` and stored in `v25_code_specs.json`.
"""

import itertools
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster_v9"))
sys.path.insert(0, str(ROOT / "src"))

from build_v23_extensionA import build_complex_from_steps, build_flag_color_css_bdry
from verify_3d_color_welded_algebra import eval_geometry_R3

OUT_JSON = ROOT / "verified_v25_four_step.json"
SEQS = ["XZXZ", "ZXXZ", "XXXZ", "XXZX", "XXZZ", "XZXX", "XZZZ", "XXXX"]
DUAL = str.maketrans("XZ", "ZX")


def steps_of(seq):
    return [(3, [1, 2], c) for c in seq]


def torus_code(seq):
    comp, _ = build_complex_from_steps("tor1", steps_of(seq))
    N, HX, HZ, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode="color")
    return N, sorted(map(tuple, HX)), sorted(map(tuple, HZ))


def main():
    out = {"duality": {}, "embedding": {}}

    print("=== X <-> Z DUALITY (exact, torus seed, 1-3 steps) ===")
    for depth in (1, 2, 3):
        for seq in ("".join(p) for p in itertools.product("XZ", repeat=depth)):
            dual = seq.translate(DUAL)
            if seq > dual:
                continue
            Na, HXa, HZa = torus_code(seq)
            Nb, HXb, HZb = torus_code(dual)
            ok = (Na == Nb) and (HXa == HZb) and (HZa == HXb)
            out["duality"][f"{seq}|{dual}"] = {"N": Na, "exact": ok}
            print(f"  {seq:4s} <-> {dual:4s}: N={Na:7,d} dual_exact={ok}")
            assert ok, f"duality fails for {seq}"
    classes = {min(s, s.translate(DUAL)) for s in ("".join(p) for p in itertools.product("XZ", repeat=4))}
    assert classes == {min(s, s.translate(DUAL)) for s in SEQS} and len(classes) == 8
    out["four_step_classes"] = sorted(SEQS)

    print("\n=== CONSTRUCTIVE R^3 EMBEDDING OF THE EIGHT FOUR-STEP ORDERS (planar seed) ===")
    for seq in SEQS:
        emb = eval_geometry_R3(steps_of(seq))
        emb["dim_F"] = math.log(emb["planar_F"]) / math.log(emb["planar_L_blk"])
        out["embedding"][seq] = emb
        print(
            f"  {seq}: N={emb['planar_N']:9,d} F={emb['planar_F']:7,d} L_blk={emb['planar_L_blk']} "
            f"dimF={emb['dim_F']:.3f} R_max={emb['R_max']:.3f} "
            f"rho_max={emb['rho_max_per_unit_cube']} rho_mean={emb['mean_qubits_per_occupied_cube']:.2f}",
            flush=True,
        )
    out["R_max_all_orders"] = max(e["R_max"] for e in out["embedding"].values())
    out["rho_max_all_orders"] = max(e["rho_max_per_unit_cube"] for e in out["embedding"].values())

    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

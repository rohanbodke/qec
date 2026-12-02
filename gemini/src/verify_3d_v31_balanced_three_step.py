#!/usr/bin/env python3
"""
verify_3d_v31_balanced_three_step.py
Algebra, energy-landscape and geometry certificates for the V31 codes
(`cluster_v9/build_v31_balanced_three_step.py`): the star loops of V27 on the four three-step torus
weldings `<A>_<B>_Z3r2` with A, B in {X3r1, X3r2}, and on the two-step and one-step weldings below
them. Outputs `verified_v31_balanced_three_step.json`.

The checks are those of `verify_3d_v29_three_step.py`, whose routines are imported:
  1. Same code: every loop is a product of base checks near it; H_X H_Z^T = 0; ranks computed here
     up to 30,000 qubits, above that the exact ranks `prep_logicals_sparse` returned at build time
     (`v31_code_specs.json`).
  2. Checks per qubit, mean check degree, largest check weight, loop counts and loop weights.
  3. Lowest energy of an error on one, two and three linked qubits.
  4. Locality in the constructive R^3 embedding (planar seed): largest diameter of a base check and
     of a loop, and qubits per unit cube.

Needs numpy. A code name as argument does that code only and writes
`verified_v31_<name>.part.json`; `merge` joins the parts.
"""

from collections import Counter
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "cluster_v9"))
sys.path.insert(0, str(ROOT / "src"))

from build_v18_rework import gf2_rank_bigint
from build_v23_extensionA import build_complex_from_steps, build_flag_color_css_bdry
import build_v27_redundancy_tests as b27
from build_v31_balanced_three_step import LADDER, N_EXPECT
from verify_3d_color_welded_algebra import eval_geometry_R3
from verify_3d_v28_welding_scan import loop_range
from verify_3d_v29_three_step import certify, loops_in_row_space

OUT_JSON = ROOT / "verified_v31_balanced_three_step.json"
SPECS = ROOT / "v31_code_specs.json"
PY_RANK_MAX_N = 30_000


def main():
    only = sys.argv[1:]
    if only == ["merge"]:
        out = {}
        for name in LADDER:
            part = ROOT / f"verified_v31_{name}.part.json"
            with open(part) as f:
                out.update(json.load(f))
            part.unlink()
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Merged {len(out)} codes into {OUT_JSON}")
        return
    with open(SPECS) as f:
        specs = json.load(f)
    out = {}
    for name, steps in LADDER.items():
        if only and name not in only:
            continue
        print(f"=== {name}: steps {steps} ===", flush=True)
        comp, L_blk = build_complex_from_steps("tor1", steps)
        N, HX0, HZ0, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode="color")
        assert N == N_EXPECT[name]
        flags, fid = b27.flags_of(comp)
        AX, BX = b27.star_loops(comp, flags, fid, HX0)
        AZ, BZ = b27.star_loops(comp, flags, fid, HZ0)
        sb, sl = specs[f"v31_{name}_base"], specs[f"v31_{name}_S2"]
        assert (sb["M_X"], sb["M_Z"], sl["M_X"], sl["M_Z"]) == (len(HX0), len(HZ0), len(HX0 + AX + BX), len(HZ0 + AZ + BZ))
        assert (sb["rank_HX"], sb["rank_HZ"]) == (sl["rank_HX"], sl["rank_HZ"]), "the build found different ranks with loops"
        if N <= PY_RANK_MAX_N:
            ranks, rank_source = (gf2_rank_bigint(HX0), gf2_rank_bigint(HZ0)), "computed here"
            assert ranks == (sb["rank_HX"], sb["rank_HZ"]), f"{name}: ranks differ from the build"
            assert (gf2_rank_bigint(HX0 + AX + BX), gf2_rank_bigint(HZ0 + AZ + BZ)) == ranks, f"{name}: a loop left the stabilizer group"
        else:
            ranks, rank_source = (sb["rank_HX"], sb["rank_HZ"]), "prep_logicals_sparse at build time (v31_code_specs.json)"
        assert N - ranks[0] - ranks[1] == 4, f"{name}: K = {N - ranks[0] - ranks[1]}"
        o = out[name] = {"steps": [list(s) for s in steps], "F": len(comp.faces), "L_blk": L_blk,
                         "dim_F": math.log(len(comp.faces)) / math.log(L_blk), "rank_source": rank_source}
        prod = {"HX": loops_in_row_space(N, HX0, AX + BX), "HZ": loops_in_row_space(N, HZ0, AZ + BZ)}
        o["loops_are_products_of_base_checks"] = {
            k: {"loops": n, "most_base_checks_in_one_product": v[0], "search_radius_hops": v[1]}
            for (k, v), n in zip(prod.items(), (len(AX + BX), len(AZ + BZ)))}
        print(f"  every loop is a product of at most {max(v[0] for v in prod.values())} base checks "
              f"within {max(v[1] for v in prod.values())} step(s) of it; ranks ({ranks[0]}, {ranks[1]}) {rank_source}", flush=True)
        certify("base", N, HX0, HZ0, ranks, 4, o)
        certify("S2", N, HX0 + AX + BX, HZ0 + AZ + BZ, ranks, 4, o)
        o["loop_counts"] = {"A_HX": len(AX), "B_HX": len(BX), "A_HZ": len(AZ), "B_HZ": len(BZ)}
        o["loop_weights"] = {
            "A_HX": dict(sorted(Counter(map(len, AX)).items())), "B_HX": dict(sorted(Counter(map(len, BX)).items())),
            "A_HZ": dict(sorted(Counter(map(len, AZ)).items())), "B_HZ": dict(sorted(Counter(map(len, BZ)).items())),
        }
        Np, r_base, r_loop, n_loop = loop_range(steps)
        geo = eval_geometry_R3(steps)
        assert geo["planar_N"] == Np and abs(geo["R_max"] - r_base) < 1e-9
        o["embedding"] = {"planar_N": Np, "R_max_base_checks": r_base, "R_max_star_loops": r_loop, "loops_measured": n_loop,
                          "rho_max_per_unit_cube": geo["rho_max_per_unit_cube"],
                          "mean_qubits_per_occupied_cube": geo["mean_qubits_per_occupied_cube"]}
        print(f"  planar N = {Np}: base checks R_max = {r_base:.3f}; star loops R_max = {r_loop:.3f} "
              f"({n_loop} loops away from the boundary); qubits per unit cube: peak {geo['rho_max_per_unit_cube']}, "
              f"mean {geo['mean_qubits_per_occupied_cube']:.2f}", flush=True)
        if only:        # one file per code, so that the codes can be verified side by side
            with open(ROOT / f"verified_v31_{name}.part.json", "w") as f:
                json.dump({name: o}, f)
    if not only:
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

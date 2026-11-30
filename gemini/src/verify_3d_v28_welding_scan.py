#!/usr/bin/env python3
"""
verify_3d_v28_welding_scan.py
Algebra, energy-landscape and geometry certificates for the V28 codes
(`cluster_v9/build_v28_welding_scan.py`): the star loops of V27 on fifteen two-step torus
weldings. Outputs `verified_v28_welding_scan.json`.

For every welding, unmodified (`base`) and with both loop families (`S2`):
  1. Same code: every loop lies in the row space of the base checks, so rank(H_X), rank(H_Z) and
     K = 4 are unchanged and H_X H_Z^T = 0 still holds.
  2. Checks per qubit, mean check degree, largest check weight, loop counts and loop weights.
  3. Low-energy landscape: the lowest energy (number of violated checks) of an error on one qubit,
     on two qubits that share a check, and on three qubits linked by shared checks.
  4. Locality: largest Euclidean diameter of a base check and of a loop in the constructive R^3
     embedding (planar seed, loops that touch no boundary edge), for the twelve weldings whose
     steps `apply_step_3d_tracked` covers. The three staggered-junction weldings are not embedded
     here, so no range is reported for their loops.

Pure Python, no numpy; about a quarter of an hour.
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
import build_v27_redundancy_tests as b27
import build_v28_welding_scan as b28
from verify_3d_color_welded_algebra import build_flag_color_code
from verify_3d_local_embeddings_and_L3 import apply_step_3d_tracked
from verify_3d_v27_redundancy_tests import certify

OUT_JSON = ROOT / "verified_v28_welding_scan.json"


def loop_range(steps):
    """(planar N, R_max of the base checks, R_max of the loops, loops measured) for plain steps."""
    pc = seed_planar_11()
    v_pos = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)]
    cyl = set()
    for i, (L, rb, it) in enumerate(steps, 1):
        pc, v_pos, cyl, _ = apply_step_3d_tracked(pc, v_pos, L, rb, it, i, cyl, "full")
    Np, HXp, HZp, q_pos = build_flag_color_code(pc, v_pos=v_pos, seam_mode="welded")
    flags, fid = b27.flags_of(pc)
    bdry_e = {e for e, inc in enumerate(pc.edge_faces) if len(inc) < 2}
    bdry_v = {v for e in bdry_e for v in pc.edges[e]}
    bdry_f = {f for e in bdry_e for f in pc.edge_faces[e]}

    def diam(qs):
        pts = [q_pos[q] for q in qs]
        return max(math.dist(a, b) for i, a in enumerate(pts) for b in pts[i + 1:])

    r_base = max(diam(r) for r in HXp + HZp)
    r_loop, n_loop = 0.0, 0
    for H in (HXp, HZp):
        kinds = b27.classify_rows(pc, flags, H)
        far = lambda v, e: pc.edges[e][0] if pc.edges[e][1] == v else pc.edges[e][1]
        egroup = {}
        for (k, idx), r in zip(kinds, H):
            if k == "E":
                egroup.setdefault(idx, []).append(frozenset(flags[q][2] for q in r))
        for (k, v), r in zip(kinds, H):
            if k == "V" and v not in bdry_v:
                r_loop = max(r_loop, diam([fid[(far(v, flags[q][1]), flags[q][1], flags[q][2])] for q in r]))
                n_loop += 1
        for f in range(len(pc.faces)):
            if f in bdry_f:
                continue
            row = []
            for e in sorted({flags[q][1] for q in range(8 * f, 8 * f + 8)}):
                inc, (u, w), sets = pc.edge_faces[e], pc.edges[e], egroup[e]
                others = ([g for g in inc if g != f] if len(sets) == 1 and len(sets[0]) == len(inc)
                          else sorted(next(iter(s - {f})) for s in sets if f in s)[:1])
                for g in others:
                    row += [fid[(u, e, g)], fid[(w, e, g)]]
            r_loop = max(r_loop, diam(row))
            n_loop += 1
    return Np, r_base, r_loop, n_loop


def main():
    """No argument: every welding, one after the other. Welding names: only those, one
    `verified_v28_<name>.part.json` each (to run them side by side). `merge`: join the parts."""
    only = sys.argv[1:]
    if only == ["merge"]:
        out = {}
        for name in b28.WELDINGS:
            part = ROOT / f"verified_v28_{name}.part.json"
            with open(part) as f:
                out.update(json.load(f))
            part.unlink()
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Merged {len(out)} weldings into {OUT_JSON}")
        return
    out = {}
    for name, steps in b28.WELDINGS.items():
        if only and name not in only:
            continue
        print(f"=== {name}: steps {steps} ===", flush=True)
        comp, L_blk = build_complex_from_steps("tor1", steps)
        N, HX0, HZ0, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode="color")
        prior = b28.PRIOR.get(name)
        assert prior is None or prior[1] == N, f"{name}: N = {N}, {prior}"
        flags, fid = b27.flags_of(comp)
        AX, BX = b27.star_loops(comp, flags, fid, HX0)
        AZ, BZ = b27.star_loops(comp, flags, fid, HZ0)
        rX0, rZ0 = gf2_rank_bigint(HX0), gf2_rank_bigint(HZ0)
        assert N - rX0 - rZ0 == 4, f"{name}: K = {N - rX0 - rZ0}"
        o = out[name] = {"steps": [list(s) for s in steps], "prior_tag": prior[0] if prior else None,
                         "F": len(comp.faces), "L_blk": L_blk, "dim_F": math.log(len(comp.faces)) / math.log(L_blk)}
        certify("base", N, HX0, HZ0, rX0, rZ0, 4, o)
        certify("S2", N, HX0 + AX + BX, HZ0 + AZ + BZ, rX0, rZ0, 4, o)
        o["loop_counts"] = {"A_HX": len(AX), "B_HX": len(BX), "A_HZ": len(AZ), "B_HZ": len(BZ)}
        o["loop_weights"] = {
            "A_HX": dict(sorted(Counter(map(len, AX)).items())), "B_HX": dict(sorted(Counter(map(len, BX)).items())),
            "A_HZ": dict(sorted(Counter(map(len, AZ)).items())), "B_HZ": dict(sorted(Counter(map(len, BZ)).items())),
        }
        if all(isinstance(s[1], list) for s in steps):
            Np, r_base, r_loop, n_loop = loop_range(steps)
            o["embedding"] = {"planar_N": Np, "R_max_base_checks": r_base, "R_max_star_loops": r_loop, "loops_measured": n_loop}
            print(f"  planar N = {Np}: base checks R_max = {r_base:.3f}; star loops R_max = {r_loop:.3f} "
                  f"({n_loop} loops away from the boundary)", flush=True)
        else:
            o["embedding"] = None
            print("  staggered junctions: not embedded here", flush=True)
        if only:        # one file per welding, so that weldings can be verified side by side
            with open(ROOT / f"verified_v28_{name}.part.json", "w") as f:
                json.dump({name: o}, f)
    if not only:
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

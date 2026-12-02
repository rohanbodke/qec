#!/usr/bin/env python3
"""
verify_3d_v29_three_step.py
Algebra, energy-landscape and geometry certificates for the V29 codes
(`cluster_v9/build_v29_three_step.py`): the star loops of V27 on the one-, two- and three-step
torus weldings `X4r3`, `X4r3_Z3r2`, `X4r3_X4r3_Z3r2`. Outputs `verified_v29_three_step.json`.

For every code, unmodified (`base`) and with both loop families (`S2`):
  1. Same code: every loop is written as a product of base checks by a local elimination (the base
     checks within two steps of the loop), so rank(H_X), rank(H_Z), K and the commutation of the
     base code carry over. H_X H_Z^T = 0 is also checked directly. The ranks are computed here for
     the two smaller codes; the 345,600-qubit code is beyond the Python elimination, and its exact
     ranks are those `prep_logicals_sparse` returned at build time (`v29_code_specs.json`).
  2. Checks per qubit, mean check degree, largest check weight, loop counts and loop weights.
  3. Low-energy landscape: the lowest energy (number of violated checks) of an error on one qubit,
     on two qubits that share a check, and on three qubits linked by shared checks. Same count as
     `verify_3d_v27_redundancy_tests.low_energy_landscape`, with syndromes held as sets.
  4. Locality in the constructive R^3 embedding (planar seed): largest Euclidean diameter of a base
     check and of a loop that touches no boundary edge, and qubits per unit cube.

Needs numpy (through the imported verifiers). The three-step code takes most of the time; a code
name as argument does that code only and writes `verified_v29_<name>.part.json`, `merge` joins
the parts.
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
from build_v29_three_step import LADDER, N_EXPECT
from verify_3d_color_welded_algebra import eval_geometry_R3, verify_css_commutation_fast
from verify_3d_v28_welding_scan import loop_range

OUT_JSON = ROOT / "verified_v29_three_step.json"
SPECS = ROOT / "v29_code_specs.json"
PY_RANK_MAX_N = 30_000


def low_energy_landscape(N, H):
    """Energy histograms of all errors on 1, 2 and 3 qubits linked by shared checks."""
    syn = [[] for _ in range(N)]
    for ci, r in enumerate(H):
        for q in r:
            syn[q].append(ci)
    syn = [frozenset(s) for s in syn]
    nb = [set() for _ in range(N)]
    for r in H:
        for q in r:
            nb[q].update(r)
    for q in range(N):
        nb[q].discard(q)
    e1, e2, e3 = Counter(), Counter(), Counter()
    for q in range(N):
        e1[len(syn[q])] += 1
    for a in range(N):
        sa, na = syn[a], nb[a]
        for b in na:
            if b < a:
                continue
            sab = sa ^ syn[b]
            e2[len(sab)] += 1
            # chains a - b - c counted once: c is linked to a or b and is the largest index
            for c in na | nb[b]:
                if c > b:
                    e3[len(sab ^ syn[c])] += 1
    # a triple a < b < c with a-c and b-c linked but a-b not linked is missed above: add those
    for c in range(N):
        lo = sorted(x for x in nb[c] if x < c)
        for i, a in enumerate(lo):
            na, sac = nb[a], syn[a] ^ syn[c]
            for b in lo[i + 1:]:
                if b not in na:
                    e3[len(sac ^ syn[b])] += 1
    return {str(w): dict(sorted(h.items())) for w, h in (("1", e1), ("2", e2), ("3", e3))}


def loops_in_row_space(N, H0, loops):
    """Writes every loop as a product of base checks near it. Returns the largest number of base
    checks one loop needed and the largest neighbourhood (hops) that had to be searched."""
    q_rows = [[] for _ in range(N)]
    for i, r in enumerate(H0):
        for q in r:
            q_rows[q].append(i)
    most, hops_max = 0, 0
    for loop in loops:
        qs, rows, used = set(loop), set(), None
        for hops in (1, 2, 3, 4):
            rows = {i for q in qs for i in q_rows[q]}
            qs |= {q for i in rows for q in H0[i]}
            # eliminate over GF(2); bit positions = the qubits seen so far, tags record the rows used
            pos = {q: k for k, q in enumerate(sorted(qs))}
            basis = {}
            for j, i in enumerate(sorted(rows)):
                v, tag = sum(1 << pos[q] for q in H0[i]), 1 << j
                while v:
                    p = v.bit_length() - 1
                    if p not in basis:
                        basis[p] = (v, tag)
                        break
                    v, tag = v ^ basis[p][0], tag ^ basis[p][1]
            v, tag = sum(1 << pos[q] for q in loop), 0
            while v:
                p = v.bit_length() - 1
                if p not in basis:
                    break
                v, tag = v ^ basis[p][0], tag ^ basis[p][1]
            if v == 0:
                used = tag.bit_count()
                hops_max = max(hops_max, hops)
                break
        assert used is not None, "a loop is not a product of the base checks within four steps of it"
        most = max(most, used)
    return most, hops_max


def certify(name, N, HX, HZ, ranks, K, out):
    bad = verify_css_commutation_fast(N, HX, HZ)
    assert bad == 0, f"{name}: commutation"
    o = {
        "N": N, "K": K, "rank_HX": ranks[0], "rank_HZ": ranks[1], "M_X": len(HX), "M_Z": len(HZ),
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
    only = sys.argv[1:]
    if only == ["merge"]:
        out = {}
        for name in LADDER:
            part = ROOT / f"verified_v29_{name}.part.json"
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
        sb, sl = specs[f"v29_{name}_base"], specs[f"v29_{name}_S2"]
        assert (sb["M_X"], sb["M_Z"], sl["M_X"], sl["M_Z"]) == (len(HX0), len(HZ0), len(HX0 + AX + BX), len(HZ0 + AZ + BZ))
        assert (sb["rank_HX"], sb["rank_HZ"]) == (sl["rank_HX"], sl["rank_HZ"]), "the build found different ranks with loops"
        if N <= PY_RANK_MAX_N:
            ranks, rank_source = (gf2_rank_bigint(HX0), gf2_rank_bigint(HZ0)), "computed here"
            assert ranks == (sb["rank_HX"], sb["rank_HZ"]), f"{name}: ranks differ from the build"
            assert (gf2_rank_bigint(HX0 + AX + BX), gf2_rank_bigint(HZ0 + AZ + BZ)) == ranks, f"{name}: a loop left the stabilizer group"
        else:
            ranks, rank_source = (sb["rank_HX"], sb["rank_HZ"]), "prep_logicals_sparse at build time (v29_code_specs.json)"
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
            with open(ROOT / f"verified_v29_{name}.part.json", "w") as f:
                json.dump({name: o}, f)
    if not only:
        with open(OUT_JSON, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

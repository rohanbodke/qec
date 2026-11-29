#!/usr/bin/env python3
"""
build_v26_degree4_sheets.py
Builds and verifies the V26 raised-sheet-degree campaign and emits `manifest_v26.txt`,
`v26_code_specs.json` and (on first use) `v26_face_pairings.json`.

Idea. Every qubit of a welded 4.8.8 flag color code sits in exactly one face check, so the
face checks partition the qubits. Pair up neighboring faces by a perfect matching of the
face-adjacency graph and add, for every matched pair (f, f'), the product F_f F_f' as one more
check (weight 16, the two faces' flags). Each matching then raises the check degree of EVERY
qubit by exactly one. The added checks are products of existing stabilizers, so the code space,
K and the logical operators are untouched; only the Hamiltonian (and the syndrome the decoders
see) gains terms. Under the unit-coupling convention of the paper this is extra energy per
error, bought with 0.0625 more checks per qubit per sector for each matching.

Codes (all on the reinforced two-step torus code `v24_2s_X5r4_Z3r1`, N = 11,840, K = 4):
  v26_2s_X5r4_Z3r1_base  no extra checks (same code as V24; run here only at beta = 4.0)
  v26_2s_X5r4_Z3r1_F1    pairing A in H_X and H_Z            -> minimum degree 4
  v26_2s_X5r4_Z3r1_F1b   pairing B in H_X and H_Z            -> minimum degree 4 (checks that the
                                                                 arbitrary pairing does not matter)
  v26_2s_X5r4_Z3r1_F1z   pairing A in H_X only (H_X detects Z errors, the limiting sector)
  v26_2s_X5r4_Z3r1_F2    pairings A and B in H_X and H_Z     -> minimum degree 5
  v26_haah_L17           Haah's Cubic Code 1, N = 9,826, K = 2 (same construction as V20), run at
                         the temperatures V20 lacks for a same-size comparison

The pairings are edge-disjoint perfect matchings from networkx; they are written to
`v26_face_pairings.json` and re-read from it afterwards, so the codes can be rebuilt exactly
whatever a later networkx would return.

Ran on MIT ORCD (Engaging), one manifest line per Slurm array element. From the work directory
(default `~/orcd/scratch/qmem_v26`, holding `kmc_engine_v19`, `v26_face_pairings.json` and this
file under `src/`), with Python >= 3.10:
  python3.12 src/build_v26_degree4_sheets.py            # build missing codes, write specs + manifest
  sbatch src/slurm_worker_v26.sh
"""

from collections import defaultdict
import itertools
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.environ.get("QMEM_WORK_DIR", os.path.expanduser("~/orcd/scratch/qmem_v26"))
DATA_DIR = os.path.join(WORK_DIR, "data_v26")
ENGINE = os.path.join(WORK_DIR, "kmc_engine_v19")
PAIR_FILE = os.environ.get("QMEM_PAIR_FILE", os.path.join(os.path.dirname(HERE), "v26_face_pairings.json"))
sys.path.insert(0, WORK_DIR)
sys.path.insert(0, HERE)

from build_v18_rework import gf2_rank_bigint
from build_v23_extensionA import build_complex_from_steps, build_flag_color_css_bdry

BASE_STEPS = [(5, [1, 2, 3, 4], "X"), (3, [1], "Z")]
N_PAIRINGS = 2


def face_adjacency(comp):
    adj = defaultdict(set)
    for inc in comp.edge_faces:
        for a in inc:
            for b in inc:
                if a != b:
                    adj[a].add(b)
    return adj


def face_pairings(comp, n_pairings):
    """`n_pairings` edge-disjoint perfect matchings of the face-adjacency graph."""
    import networkx as nx

    F = len(comp.faces)
    adj = face_adjacency(comp)
    G = nx.Graph()
    G.add_nodes_from(range(F))
    G.add_edges_from((a, b) for a in range(F) for b in sorted(adj[a]) if a < b)
    out = []
    for _ in range(n_pairings):
        M = sorted(tuple(sorted(p)) for p in nx.max_weight_matching(G, maxcardinality=True))
        assert 2 * len(M) == F, "no perfect matching of the face graph"
        out.append([list(p) for p in M])
        G.remove_edges_from(M)
    return out


def load_or_make_pairings(comp):
    key = "v24_2s_X5r4_Z3r1"
    if os.path.exists(PAIR_FILE):
        with open(PAIR_FILE) as f:
            data = json.load(f)
    else:
        data = {}
    if key not in data:
        A, B = face_pairings(comp, N_PAIRINGS)
        data[key] = {"A": A, "B": B}
        with open(PAIR_FILE, "w") as f:
            json.dump(data, f)
    pr = data[key]
    F = len(comp.faces)
    adj = face_adjacency(comp)
    seen = set()
    for name in ("A", "B"):
        assert sorted(x for p in pr[name] for x in p) == list(range(F)), f"pairing {name} is not perfect"
        for a, b in pr[name]:
            assert b in adj[a], f"pairing {name}: faces {a},{b} do not share an edge"
            assert (a, b) not in seen, "pairings share a pair"
            seen.add((a, b))
    return pr


def pair_rows(pairing):
    """Product of two face checks: the 8 + 8 flag qubits of the two faces."""
    return [list(range(8 * a, 8 * a + 8)) + list(range(8 * b, 8 * b + 8)) for a, b in pairing]


def write_code(tag, N, HX, HZ, k_exp):
    for sec, checks, stabs in [("X_err", HZ, HX), ("Z_err", HX, HZ)]:
        raw_p = os.path.join(DATA_DIR, f"{tag}_{sec}.raw")
        cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
        with open(raw_p, "w") as out:
            out.write(f"{N} {len(checks)} {len(stabs)}\n")
            for r in checks:
                out.write(str(len(r)) + " " + " ".join(map(str, r)) + "\n")
            for r in stabs:
                out.write(str(len(r)) + " " + " ".join(map(str, r)) + "\n")
        subprocess.run([ENGINE, "prep_logicals", raw_p, cpath], check=True, stdout=subprocess.DEVNULL)
        os.remove(raw_p)
        vout = subprocess.check_output([ENGINE, "verify", cpath], text=True).strip()
        assert f"K={k_exp}" in vout and "bad_comm=0" in vout, f"{tag}_{sec}: {vout}"
        subprocess.run(
            [ENGINE, "self_test", cpath, "4.5", "2", "1", "1.0", "2.0", "2", "50000", "2"],
            check=True,
            stdout=subprocess.DEVNULL,
        )


def spec_of(tag, family, N, HX, HZ, K, extra):
    dx = [0] * N
    for r in HX:
        for q in r:
            dx[q] += 1
    dz = [0] * N
    for r in HZ:
        for q in r:
            dz[q] += 1
    info = {
        "tag": tag,
        "family": family,
        "N": N,
        "M_X": len(HX),
        "M_Z": len(HZ),
        "rank_HX": gf2_rank_bigint(HX),
        "rank_HZ": gf2_rank_bigint(HZ),
        "K": K,
        "checks_per_qubit": (len(HX) + len(HZ)) / N,
        "max_wX": max(len(r) for r in HX),
        "max_wZ": max(len(r) for r in HZ),
        "mean_wX": sum(len(r) for r in HX) / len(HX),
        "mean_wZ": sum(len(r) for r in HZ) / len(HZ),
        "min_dX": min(dx),
        "max_dX": max(dx),
        "mean_dX": sum(dx) / N,
        "min_dZ": min(dz),
        "max_dZ": max(dz),
        "mean_dZ": sum(dz) / N,
    }
    assert N - info["rank_HX"] - info["rank_HZ"] == K, f"{tag}: K mismatch"
    info.update(extra)
    return info


def build_color_job(tag, pair_x, pair_z, comp_cache={}):
    """`pair_x` / `pair_z`: names of the pairings whose face-pair checks are added to H_X / H_Z."""
    if "comp" not in comp_cache:
        comp, L_blk = build_complex_from_steps("tor1", BASE_STEPS)
        N, HX, HZ, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode="color")
        F = len(comp.faces)
        assert all(HX[f] == list(range(8 * f, 8 * f + 8)) and HZ[f] == HX[f] for f in range(F)), "face rows moved"
        comp_cache.update(comp=comp, L_blk=L_blk, N=N, HX=HX, HZ=HZ, pr=load_or_make_pairings(comp))
    c = comp_cache
    HX = c["HX"] + [r for name in pair_x for r in pair_rows(c["pr"][name])]
    HZ = c["HZ"] + [r for name in pair_z for r in pair_rows(c["pr"][name])]
    write_code(tag, c["N"], HX, HZ, 4)
    F = len(c["comp"].faces)
    return tag, spec_of(tag, "welded_488_face_paired", c["N"], HX, HZ, 4, {
        "base": "v24_2s_X5r4_Z3r1",
        "F": F,
        "L_blk": c["L_blk"],
        "dim_F": math.log(F) / math.log(c["L_blk"]),
        "pairings_HX": list(pair_x),
        "pairings_HZ": list(pair_z),
        "extra_checks_HX": len(HX) - len(c["HX"]),
        "extra_checks_HZ": len(HZ) - len(c["HZ"]),
    })


def build_haah_job(tag, L):
    def qid(x, y, z, s):
        return 2 * (((x % L) * L + (y % L)) * L + (z % L)) + s

    hx, hz = [], []
    for x, y, z in itertools.product(range(L), repeat=3):
        hx.append(sorted([
            qid(x, y, z, 0), qid(x + 1, y + 1, z, 0), qid(x + 1, y, z + 1, 0), qid(x, y + 1, z + 1, 0),
            qid(x, y, z, 1), qid(x + 1, y, z, 1), qid(x, y + 1, z, 1), qid(x, y, z + 1, 1),
        ]))
        hz.append(sorted([
            qid(x + 1, y + 1, z + 1, 0), qid(x + 1, y + 1, z, 0), qid(x + 1, y, z + 1, 0), qid(x, y + 1, z + 1, 0),
            qid(x + 1, y + 1, z + 1, 1), qid(x, y, z + 1, 1), qid(x, y + 1, z, 1), qid(x + 1, y, z, 1),
        ]))
    N = 2 * L ** 3
    write_code(tag, N, hx, hz, 2)
    return tag, spec_of(tag, "haah_3d", N, hx, hz, 2, {"L": L})


# Thermal arms: (beta, n_tot, per_task, log10 t0, log10 t1, n_grid, max_flips); grids placed from
# 16-trajectory pilots. The base code's beta = 4.5 ... 7.0 arms are in the V24 / V24b logs.
ARMS = {
    "v26_2s_X5r4_Z3r1_base": [
        (4.0, 64, 16, 1.00,  5.00, 17,  60_000_000),
    ],
    "v26_2s_X5r4_Z3r1_F1": [
        (4.0, 64, 16, 2.00,  6.50, 19,  60_000_000),
        (4.5, 64, 16, 3.00,  7.50, 19,  60_000_000),
        (5.0, 64, 16, 4.00,  8.50, 19, 100_000_000),
        (5.5, 64, 16, 5.25,  9.75, 19, 150_000_000),
        (6.0, 64, 16, 7.00, 11.50, 19, 300_000_000),
        (6.5, 64, 16, 9.00, 13.25, 18, 300_000_000),
    ],
    "v26_2s_X5r4_Z3r1_F1b": [
        (5.0, 64, 16, 4.00,  8.50, 19, 100_000_000),
        (5.5, 64, 16, 5.25,  9.75, 19, 150_000_000),
    ],
    "v26_2s_X5r4_Z3r1_F1z": [
        (5.0, 64, 16, 2.50,  7.00, 19,  60_000_000),
        (5.5, 64, 16, 3.75,  8.25, 19,  80_000_000),
    ],
    "v26_2s_X5r4_Z3r1_F2": [
        (4.0, 64, 16, 4.00,  8.50, 19, 100_000_000),
        (4.5, 64, 16, 5.25,  9.75, 19, 150_000_000),
        (5.0, 64, 16, 6.25, 10.75, 19, 150_000_000),
        (5.5, 64, 16, 7.50, 12.00, 19, 300_000_000),
    ],
    # Haah L = 17 at the temperatures V20 lacks (its beta = 4.0 arm is in the V20 log)
    "v26_haah_L17": [
        (4.5, 64, 16, 5.50,  9.00, 15,   600_000_000),
        (5.0, 32, 16, 8.50, 12.25, 16, 1_000_000_000),
    ],
}


def write_manifest(specs):
    tasks = []
    for tag in ARMS:
        for (beta, n_tot, per_task, lg0, lg1, ng, max_fl) in ARMS[tag]:
            for sec in ("X_err", "Z_err"):
                cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
                assert os.path.exists(cpath), f"Missing {cpath}"
                for off in range(0, n_tot, per_task):
                    nt = min(per_task, n_tot - off)
                    tid = f"{tag}_{sec}__b{beta:.2f}__o{off}"
                    tasks.append(f"{len(tasks)}|{tid}|paired_readout|{cpath}|{beta:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(max_fl)}")
    mpath = os.path.join(WORK_DIR, "manifest_v26.txt")
    with open(mpath, "w") as out:
        out.write("\n".join(tasks) + "\n")
    print(f"Wrote {len(tasks)} tasks (array indices 0-{len(tasks) - 1}) to {mpath}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    spath = os.path.join(WORK_DIR, "v26_code_specs.json")
    specs = {}
    if os.path.exists(spath):
        with open(spath) as f:
            specs = json.load(f)

    jobs = [
        ("v26_2s_X5r4_Z3r1_base", "color", (), ()),
        ("v26_2s_X5r4_Z3r1_F1",   "color", ("A",), ("A",)),
        ("v26_2s_X5r4_Z3r1_F1b",  "color", ("B",), ("B",)),
        ("v26_2s_X5r4_Z3r1_F1z",  "color", ("A",), ()),
        ("v26_2s_X5r4_Z3r1_F2",   "color", ("A", "B"), ("A", "B")),
        ("v26_haah_L17",          "haah", 17, None),
    ]
    if "manifest" not in sys.argv[1:]:
        for tag, kind, a, b in jobs:
            if tag in specs and all(os.path.exists(os.path.join(DATA_DIR, f"{tag}_{s}.code")) for s in ("X_err", "Z_err")):
                continue
            tag, info = build_color_job(tag, a, b) if kind == "color" else build_haah_job(tag, a)
            specs[tag] = info
            print(
                f"  [BUILD] {tag:24s}: N={info['N']:6,d} K={info['K']} M=({info['M_X']},{info['M_Z']}) "
                f"d_min=({info['min_dX']},{info['min_dZ']}) d_max=({info['max_dX']},{info['max_dZ']}) "
                f"w_max=({info['max_wX']},{info['max_wZ']}) checks/qubit={info['checks_per_qubit']:.3f}",
                flush=True,
            )
            with open(spath, "w") as f:
                json.dump(specs, f, indent=2)

    write_manifest(specs)


if __name__ == "__main__":
    main()

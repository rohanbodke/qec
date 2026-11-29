#!/usr/bin/env python3
"""
build_v25_four_step.py
Builds and verifies the V25 four-step campaign on MIT ORCD (Engaging) and emits the
SLURM manifest `manifest_v25.txt` + `v25_code_specs.json`.

Question: does lifetime keep rising with one more welding step? The V24b record holder is the
pure-L=3 three-step `(X, X, Z)` welded 4.8.8 color code `v24b_3s_X2_X2_Z2` (N = 110,400). Every
pure-L=3, two-bridge, four-step torus code lives on the same 298,896-face complex
(N = 2,391,168, K = 4); only the X/Z order of the four steps differs. Swapping X <-> Z in the
order gives the same code with H_X and H_Z exchanged, so the 16 orders fall into 8 classes.
To avoid picking a fourth step after seeing data, ALL 8 classes are built and run:

  XZXZ  alternating (the BDL template; same rule as the 2-step `v22_cc2s_R3`, depth doubled)
  ZXXZ  the 3-step record with one coarser Z step in front (dual of the surface-code XZZX)
  XXXZ  the 3-step record with one coarser X step in front
  XXZX  the 3-step record with one finer X step appended
  XXZZ, XZXX, XZZZ, XXXX  the remaining classes

N = 2.39e6 is too large for the engine's dense `prep_logicals`, so logical operators and the
exact ranks (hence K) come from `prep_logicals_sparse.cpp`; the engine's `verify` and 2-trial
`self_test` gates are unchanged.

Usage (from the work directory, Python >= 3.10):
  python3.12 src/build_v25_four_step.py            # build missing codes, write specs + manifest
  python3.12 src/build_v25_four_step.py manifest   # only rewrite the manifest from ARMS
"""

import heapq
import json
import math
import os
import subprocess
import sys

WORK_DIR = os.environ.get("QMEM_WORK_DIR", os.path.expanduser("~/orcd/scratch/qmem_v25"))
DATA_DIR = os.path.join(WORK_DIR, "data_v25")
ENGINE = os.path.join(WORK_DIR, "kmc_engine_v19")
PREP = os.path.join(WORK_DIR, "prep_logicals_sparse")
sys.path.insert(0, WORK_DIR)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from build_v23_extensionA import build_complex_from_steps, build_flag_color_css_bdry

SEQS = ["XZXZ", "ZXXZ", "XXXZ", "XXZX", "XXZZ", "XZXX", "XZZZ", "XXXX"]
N_SHARDS = 128


def steps_of(seq):
    return [(3, [1, 2], c) for c in seq]


def build_code_job(job):
    tag, seed_kind, steps, k_exp = job
    comp, L_blk = build_complex_from_steps(seed_kind, steps)
    bdry_mode = "css_dual" if seed_kind == "planar" else "color"
    N, HX, HZ, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode=bdry_mode)

    raw_p = os.path.join(DATA_DIR, f"{tag}_X_err.raw")
    cx = os.path.join(DATA_DIR, f"{tag}_X_err.code")
    cz = os.path.join(DATA_DIR, f"{tag}_Z_err.code")
    with open(raw_p, "w") as out:
        out.write(f"{N} {len(HZ)} {len(HX)}\n")
        for r in HZ:
            out.write(str(len(r)) + " " + " ".join(map(str, r)) + "\n")
        for r in HX:
            out.write(str(len(r)) + " " + " ".join(map(str, r)) + "\n")
    pout = subprocess.check_output([PREP, raw_p, cx, cz], text=True, stderr=subprocess.DEVNULL).strip()
    os.remove(raw_p)
    kv = dict(tok.split("=", 1) for tok in pout.split()[1:])
    assert int(kv["N"]) == N and int(kv["M_X"]) == len(HX) and int(kv["M_Z"]) == len(HZ), pout
    rX, rZ = int(kv["rank_X"]), int(kv["rank_Z"])
    assert N - rX - rZ == k_exp and int(kv["K"]) == k_exp and int(kv["gram_rank"]) == k_exp, f"{tag}: {pout}"

    for sec, cpath in [("X_err", cx), ("Z_err", cz)]:
        vout = subprocess.check_output([ENGINE, "verify", cpath], text=True).strip()
        assert f"K={k_exp}" in vout and "bad_comm=0" in vout, f"{tag}_{sec}: {vout}"
        subprocess.run(
            [ENGINE, "self_test", cpath, "4.5", "2", "1", "1.0", "2.0", "2", "50000", "2"],
            check=True,
            stdout=subprocess.DEVNULL,
        )

    F = len(comp.faces)
    dz = [0] * N
    for r in HZ:
        for q in r:
            dz[q] += 1
    dx = [0] * N
    for r in HX:
        for q in r:
            dx[q] += 1
    if seed_kind == "tor1":
        assert min(dx) == 3 and min(dz) == 3, f"{tag}: min_deg=({min(dx)},{min(dz)}) != 3"
    d4_edges = sum(1 for inc in comp.edge_faces if len(inc) >= 4)

    return tag, {
        "tag": tag,
        "seed_kind": seed_kind,
        "step_order": "".join(s[2] for s in steps),
        "N": N,
        "F": F,
        "M_X": len(HX),
        "M_Z": len(HZ),
        "rank_HX": rX,
        "rank_HZ": rZ,
        "K": k_exp,
        "L_blk": L_blk,
        "dim_F": (math.log(F) / math.log(L_blk)) if L_blk > 1 else 0.0,
        "d4_edge_count": d4_edges,
        "max_edge_deg": max(len(inc) for inc in comp.edge_faces),
        "max_wX": max(len(r) for r in HX),
        "max_wZ": max(len(r) for r in HZ),
        "mean_wX": sum(len(r) for r in HX) / len(HX),
        "mean_wZ": sum(len(r) for r in HZ) / len(HZ),
        "min_dX": min(dx),
        "max_dX": max(dx),
        "min_dZ": min(dz),
        "max_dZ": max(dz),
        "gamma_X_b65": sum(1.0 / (1.0 + math.exp(6.5 * d)) for d in dz if d > 0),
        "gamma_Z_b65": sum(1.0 / (1.0 + math.exp(6.5 * d)) for d in dx if d > 0),
    }


# Thermal arms per code: (beta, n_tot, per_task, log10 t0, log10 t1, n_grid, max_flips).
# Both sectors of an arm share one grid. Grids and flip budgets were placed from 16-trajectory
# pilots: each grid ends about one decade past the pilot's t_0.80 of the limiting sector, because
# far beyond that the failed sector is so disordered that the decoders run out of memory.
# (Trajectories do not depend on the grid, so the pilot offsets are simply re-run here.)
ARMS = {
    "v25_4s_XZXZ": [
        (5.5, 64, 8, 1.50, 5.25, 16, 100_000_000),
        (6.0, 64, 8, 2.25, 6.00, 16, 150_000_000),
        (6.5, 64, 8, 3.25, 7.00, 16, 400_000_000),
    ],
    "v25_4s_ZXXZ": [
        (5.5, 64, 8, 2.00, 5.75, 16, 150_000_000),
        (6.0, 64, 8, 3.00, 6.75, 16, 400_000_000),
        (6.5, 64, 8, 4.50, 8.25, 16, 1_500_000_000),
    ],
    "v25_4s_XXXZ": [
        (5.5, 64, 8, 2.75, 6.50, 16, 600_000_000),
        (6.0, 64, 8, 4.25, 8.00, 16, 2_000_000_000),
        (6.5, 64, 8, 5.75, 9.50, 16, 6_000_000_000),
    ],
    "v25_4s_XXZX": [
        (5.5, 64, 8, 1.25, 5.00, 16, 100_000_000),
        (6.0, 64, 8, 1.75, 5.50, 16, 100_000_000),
        (6.5, 64, 8, 2.75, 6.50, 16, 150_000_000),
    ],
    "v25_4s_XXZZ": [
        (5.5, 64, 8, 1.00, 4.75, 16, 50_000_000),
        (6.0, 64, 8, 1.50, 5.25, 16, 50_000_000),
        (6.5, 64, 8, 2.00, 5.75, 16, 50_000_000),
    ],
    "v25_4s_XZXX": [
        (5.5, 64, 8, 0.75, 4.50, 16, 50_000_000),
        (6.0, 64, 8, 1.25, 5.00, 16, 50_000_000),
        (6.5, 64, 8, 1.75, 5.50, 16, 50_000_000),
    ],
    # XXXX has no Z step, so its X_err sector is unprotected and its decoding is memory hungry even
    # near t_0.80: these tasks hold 4 trajectories and ran with 4 threads and 100 GB.
    "v25_4s_XXXX": [
        (5.5, 64, 4, 0.50, 4.00, 15, 1_000_000),
        (6.0, 64, 4, 1.00, 4.50, 15, 1_000_000),
        (6.5, 64, 4, 1.50, 5.00, 15, 1_000_000),
    ],
    "v25_4s_XZZZ": [
        (5.5, 64, 8, 0.75, 4.50, 16, 50_000_000),
        (6.0, 64, 8, 1.25, 5.00, 16, 50_000_000),
        (6.5, 64, 8, 1.75, 5.50, 16, 50_000_000),
    ],
}


def write_manifest(specs):
    tasks = []
    for tag in sorted(ARMS):
        N = specs[tag]["N"]
        for (beta, n_tot, per_task, lg0, lg1, ng, max_fl) in ARMS[tag]:
            base_w = (max(1.0, N / 1000.0) ** 1.05) * (max_fl / 4e7) * (per_task / 16.0)
            for sec in ("X_err", "Z_err"):
                cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
                assert os.path.exists(cpath), f"Missing {cpath}"
                for off in range(0, n_tot, per_task):
                    nt = min(per_task, n_tot - off)
                    tid = f"{tag}_{sec}__b{beta:.2f}__o{off}"
                    tasks.append(
                        (base_w, f"{tid}|paired_readout|{cpath}|{beta:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(max_fl)}")
                    )
    bins = [(0.0, i) for i in range(N_SHARDS)]
    heapq.heapify(bins)
    assigned = [[] for _ in range(N_SHARDS)]
    for w, line in sorted(tasks, key=lambda x: -x[0]):
        load, sh = heapq.heappop(bins)
        assigned[sh].append(line)
        heapq.heappush(bins, (load + w, sh))
    mpath = os.path.join(WORK_DIR, "manifest_v25.txt")
    with open(mpath, "w") as out:
        for sh in range(N_SHARDS):
            for line in assigned[sh]:
                out.write(f"{sh}|{line}\n")
    print(f"Wrote {len(tasks)} tasks across {N_SHARDS} shards to {mpath}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(os.path.join(WORK_DIR, "results_v25"), exist_ok=True)
    os.makedirs(os.path.join(WORK_DIR, "logs_v25"), exist_ok=True)
    spath = os.path.join(WORK_DIR, "v25_code_specs.json")
    specs = {}
    if os.path.exists(spath):
        with open(spath) as f:
            specs = json.load(f)

    if "manifest" not in sys.argv[1:]:
        for seq in SEQS:
            tag = f"v25_4s_{seq}"
            if tag in specs and all(
                os.path.exists(os.path.join(DATA_DIR, f"{tag}_{sec}.code")) for sec in ("X_err", "Z_err")
            ):
                continue
            tag, info = build_code_job((tag, "tor1", steps_of(seq), 4))
            specs[tag] = info
            print(
                f"  [BUILD] {tag:14s}: N={info['N']:9,d} K={info['K']} rank=({info['rank_HX']},{info['rank_HZ']}) "
                f"L={info['L_blk']:2d} dimF={info['dim_F']:.3f} d_min=({info['min_dX']},{info['min_dZ']}) "
                f"w_max=({info['max_wX']},{info['max_wZ']})",
                flush=True,
            )
            with open(spath, "w") as f:
                json.dump(specs, f, indent=2)

    write_manifest(specs)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
build_v28_welding_scan.py
Builds and verifies the V28 codes and emits `manifest_v28.txt` and `v28_code_specs.json`.

V27 put the star loops (`S2`: both loop families, see `build_v27_redundancy_tests.py`) on one
two-step welding, `X5r4_Z3r1`, which V24 had picked for the code without loops at beta = 6.5.
Nothing said that choice is still right once the loops are there. V28 puts the same loops on a
set of two-step torus weldings fixed before any of them was run:

  - the full grid of four first steps (X at L = 3 with one or two bridges, L = 4 with three,
    L = 5 with four) and three second steps (Z at L = 2 with one bridge, L = 3 with one or two):
    twelve weldings, nine of them built unmodified in V22 / V24 and three new (`X3r1_Z2r1`,
    `X4r3_Z2r1`, `X5r4_Z2r1`);
  - the three staggered-junction (`jog1`) two-step weldings of V23 / V24.

Every welding is built unmodified (`base`) and with both loop families (`S2`), and run at
beta = 3.0, 3.25, 3.5 with 64 + 64 trajectories. `X5r4_Z3r1_S2` is not re-run (V27 has it at these
temperatures); its unmodified code is run at beta = 3.25 only, the one point V27 lacks.
`X3r2_Z3r2` is the code V27 called `2s_X2_Z2`: its arms at beta = 3.0 and 3.5 use V27's grids,
so their first 32 trajectories per sector must reproduce the V27 lines, which `parse_v28` checks.

Grids are wide and the same for every welding (no pilots, so no welding's grid was tuned on its
own data); flip budgets scale with N.

Ran on MIT ORCD (Engaging). From the work directory (default `~/orcd/scratch/qmem_v28`, holding
`kmc_engine_v27`, `v26_face_pairings.json`, `v27_pairings.json` and the builders under `src/`),
with Python >= 3.10:
  python3.12 src/build_v28_welding_scan.py            # build missing codes, write specs + manifest
  sbatch src/slurm_worker_v28.sh
"""

import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.environ.get("QMEM_WORK_DIR", os.path.expanduser("~/orcd/scratch/qmem_v28"))
DATA_DIR = os.path.join(WORK_DIR, "data_v28")
ENGINE = os.path.join(WORK_DIR, "kmc_engine_v27")
sys.path.insert(0, WORK_DIR)
sys.path.insert(0, HERE)

import build_v27_redundancy_tests as b27

# `build_color_job` and `write_code` read these from the V27 module
b27.WORK_DIR, b27.DATA_DIR, b27.ENGINE = WORK_DIR, DATA_DIR, ENGINE

# ------------------------------------------------------------------------------------------
# Weldings
# ------------------------------------------------------------------------------------------
FIRST = {"X3r1": (3, [1], "X"), "X3r2": (3, [1, 2], "X"), "X4r3": (4, [1, 2, 3], "X"), "X5r4": (5, [1, 2, 3, 4], "X")}
SECOND = {"Z2r1": (2, [1], "Z"), "Z3r1": (3, [1], "Z"), "Z3r2": (3, [1, 2], "Z")}
GRID = {f"{a}_{b}": [FIRST[a], SECOND[b]] for a in FIRST for b in SECOND}
STAGGERED = {
    "X3jog1_Z3jog1": [(3, "jog1", "X"), (3, "jog1", "Z")],
    "X3r2_Z3jog1": [(3, "r2", "X"), (3, "jog1", "Z")],
    "X4r3_Z3jog1": [(4, [1, 2, 3], "X"), (3, "jog1", "Z")],
}
WELDINGS = {**GRID, **STAGGERED}

# The same step lists in earlier campaigns (tag of the unmodified code, its N). The three weldings
# missing here are new.
PRIOR = {
    "X3r1_Z3r1": ("v22_cc2s_C3", 3792), "X3r2_Z3r1": ("v22_cc2s_RX3", 4128), "X3r1_Z3r2": ("v22_cc2s_RZ3", 4704),
    "X3r2_Z3r2": ("v22_cc2s_R3", 5088), "X3r2_Z2r1": ("v22_cc2s_mix32", 2208),
    "X4r3_Z3r1": ("v24_2s_X4r3_Z3r1", 7488), "X4r3_Z3r2": ("v24_2s_X4r3_Z3r2", 9216),
    "X5r4_Z3r1": ("v24_2s_X5r4_Z3r1", 11840), "X5r4_Z3r2": ("v24_2s_X5r4_Z3r2", 14560),
    "X3jog1_Z3jog1": ("v23_disp_2s_L3", 3992), "X3r2_Z3jog1": ("v23_disp_2s_RX3", 4272),
    "X4r3_Z3jog1": ("v24_2s_X4r3_Z3jog1", 7744),
}
V27_HAS_S2 = "X5r4_Z3r1"          # measured in V27 at beta = 3.0, 3.25, 3.5 (64 + 64)

JOBS = [(f"v28_2s_{name}_{var}", name, loops) for name in WELDINGS for var, loops in (("base", ""), ("S2", "AB"))]

# ------------------------------------------------------------------------------------------
# Arms
# ------------------------------------------------------------------------------------------
T, P = "traced_readout", "paired_readout"
BETAS = (3.0, 3.25, 3.5)
# beta: (log10 t0, log10 t1, flip budget at N = 5,088). The beta = 3.0 and 3.5 grids are those of
# `v27_2s_X2_Z2_S2`. Its tasks used 2.1e8 - 2.4e8 and 1.3e9 - 1.6e9 flips per trajectory against
# budgets of 5e8 and 2e9 and none was capped, so the larger beta = 3.5 budget here (headroom for
# weldings with more low-degree qubits) leaves those trajectories unchanged.
S2_ARM = {3.0: (2.0, 11.0, 5.0e8), 3.25: (2.5, 12.0, 1.5e9), 3.5: (3.0, 13.0, 3.0e9)}
# The beta = 3.0 row is the V27 arm of `v27_2s_X2_Z2_base`.
BASE_ARM = {3.0: (-1.0, 4.0, 1.0e8), 3.25: (-1.0, 4.5, 1.0e8), 3.5: (-1.0, 4.5, 1.0e8)}
N_REF = 5088


def budget(c, N):
    """Flip budget proportional to N, two significant figures (exactly `c` at N = 5,088)."""
    return float(f"{c * N / N_REF:.2g}")


def arm_rows(tag, N):
    """(beta, lg0, lg1, n_grid, max_flips, [(seed_off, trials, mode)]): 4 grid points per decade,
    16 trajectories per task; the first task of a loop arm is traced."""
    name = tag[len("v28_2s_"):].rsplit("_", 1)[0]
    rows = []
    for beta in BETAS:
        if tag.endswith("_S2"):
            if name == V27_HAS_S2:
                continue
            lg0, lg1, c = S2_ARM[beta]
            fl, modes = budget(c, N), [T, P, P, P]
        else:
            if name == V27_HAS_S2 and beta != 3.25:
                continue
            (lg0, lg1, fl), modes = BASE_ARM[beta], [P, P, P, P]
        rows.append((beta, lg0, lg1, round(4 * (lg1 - lg0)) + 1, fl, [(16 * i, 16, m) for i, m in enumerate(modes)]))
    return rows


def write_manifest(specs):
    """Loop tasks get one array index each; the unmodified-code tasks of one welding (seconds each)
    share an index, which `slurm_worker_v28.sh` runs one after the other."""
    lines, idx = [], 0
    for want_loops in (True, False):
        for tag, name, loops in JOBS:
            if bool(loops) != want_loops:
                continue
            n_before = len(lines)
            for (beta, lg0, lg1, ng, max_fl, shards) in arm_rows(tag, specs[tag]["N"]):
                for sec in ("X_err", "Z_err"):
                    cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
                    assert os.path.exists(cpath), f"Missing {cpath}"
                    for (off, nt, mode) in shards:
                        tid = f"{tag}_{sec}__b{beta:.2f}__o{off}"
                        lines.append(f"{idx}|{tid}|{mode}|{cpath}|{beta:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(max_fl)}")
                        if want_loops:
                            idx += 1
            if not want_loops and len(lines) > n_before:
                idx += 1
    assert len({ln.split("|")[1] for ln in lines}) == len(lines), "duplicate task id"
    mpath = os.path.join(WORK_DIR, "manifest_v28.txt")
    with open(mpath, "w") as out:
        out.write("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} tasks (array indices 0-{idx - 1}) to {mpath}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    spath = os.path.join(WORK_DIR, "v28_code_specs.json")
    specs = {}
    if os.path.exists(spath):
        with open(spath) as f:
            specs = json.load(f)
    only = [a for a in sys.argv[1:] if a != "manifest"]
    if "manifest" not in sys.argv[1:]:
        for tag, name, loops in JOBS:
            if only and name not in only:
                continue
            if tag in specs and all(os.path.exists(os.path.join(DATA_DIR, f"{tag}_{s}.code")) for s in ("X_err", "Z_err")):
                continue
            prior_tag, prior_N = PRIOR.get(name, (name, None))
            # K = 4 is asserted against the engine's exact ranks inside `build_color_job`
            tag, info = b27.build_color_job(tag, (), loops, WELDINGS[name], prior_tag)
            assert prior_N in (None, info["N"]), f"{tag}: N = {info['N']}, but {prior_tag} has {prior_N}"
            info["welding"], info["new_welding"] = name, name not in PRIOR
            specs[tag] = info
            print(
                f"  [BUILD] {tag:28s}: N={info['N']:6,d} K={info['K']} M=({info['M_X']},{info['M_Z']}) "
                f"d_min=({info['min_dX']},{info['min_dZ']}) d_mean=({info['mean_dX']:.3f},{info['mean_dZ']:.3f}) "
                f"d_max=({info['max_dX']},{info['max_dZ']}) w_max=({info['max_wX']},{info['max_wZ']}) "
                f"checks/qubit={info['checks_per_qubit']:.3f}",
                flush=True,
            )
            # one file per code as well, so that several builds can run side by side
            with open(os.path.join(DATA_DIR, f"{tag}.spec.json"), "w") as f:
                json.dump(info, f)
    for tag, _, _ in JOBS:           # merge the per-code files (parallel builds do not share `specs`)
        p = os.path.join(DATA_DIR, f"{tag}.spec.json")
        if os.path.exists(p):
            with open(p) as f:
                specs[tag] = json.load(f)
    specs = {tag: specs[tag] for tag, _, _ in JOBS if tag in specs}
    with open(spath, "w") as f:
        json.dump(specs, f, indent=2)
    if len(specs) == len(JOBS):
        write_manifest(specs)
    else:
        print(f"{len(specs)}/{len(JOBS)} codes built; manifest not written")


if __name__ == "__main__":
    main()

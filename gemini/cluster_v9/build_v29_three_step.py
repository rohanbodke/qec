#!/usr/bin/env python3
"""
build_v29_three_step.py
Builds and verifies the V29 codes and emits `manifest_v29.txt` and `v29_code_specs.json`.

V28 scanned two-step weldings with the star loops of V27 (`S2`: both loop families, see
`build_v27_redundancy_tests.py`). The only loop code with three welding steps so far is the
pure-L = 3 one of the V27 size check (`3s_X2_X2_Z2`, 32 + 32 trajectories). V29 asks whether a
third step raises the lifetime of the best L >= 3 welding of the V28 scan, `X4r3_Z3r2`. One
three-step code was chosen before anything ran: the same welding with its X step repeated at the
coarse scale, the (X, X, Z) order of V24b / V25 and of the V27 size check.

  1s_X4r3             448 qubits      (X4r3)
  2s_X4r3_Z3r2        9,216 qubits    (X4r3, Z3r2)          = `v28_2s_X4r3_Z3r2`
  3s_X4r3_X4r3_Z3r2   345,600 qubits  (X4r3, X4r3, Z3r2)

Each is built unmodified (`base`) and with both loop families (`S2`) and run at beta = 2.5, 2.75,
3.0, 3.25 with 64 + 64 trajectories. The two-step arms at beta = 3.0 and 3.25 are V28's and are
not re-run, except the first loop task of each sector at beta = 3.0, which must reproduce the V28
line (`parse_v29` checks it).

The three-step codes are too large for the engine's dense `prep_logicals`, so their ranks and
logical operators come from `prep_logicals_sparse` (as in V25). On the two-step codes both tools
are run and the engine has to give the same output for both sets of `.code` files.

Time grids are the same for the three sizes (the beta = 3.0 and 3.25 rows are V28's) and were
fixed before any task ran. Flip budgets: generous for the small codes; for the three-step loop
code they set the horizon instead (about 1e8, 1e9, 1e10, 1e11 at the four temperatures, from the
flip rate of the two-step V28 tasks), which is 1.5 to 2 decades above the two-step lifetime.

Ran on MIT ORCD (Engaging). From the work directory (default `~/orcd/scratch/qmem_v29`, holding
`kmc_engine_v27`, `prep_logicals_sparse`, `v26_face_pairings.json`, `v27_pairings.json` and the
builders under `src/`), with Python >= 3.10:
  python3.12 src/build_v29_three_step.py [name ...]   # build missing codes, write specs + manifest
  sbatch src/slurm_worker_v29.sh
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.environ.get("QMEM_WORK_DIR", os.path.expanduser("~/orcd/scratch/qmem_v29"))
DATA_DIR = os.path.join(WORK_DIR, "data_v29")
ENGINE = os.path.join(WORK_DIR, "kmc_engine_v27")
PREP = os.path.join(WORK_DIR, "prep_logicals_sparse")
sys.path.insert(0, WORK_DIR)
sys.path.insert(0, HERE)

import build_v27_redundancy_tests as b27

# `build_color_job` reads these from the V27 module
b27.WORK_DIR, b27.DATA_DIR, b27.ENGINE = WORK_DIR, DATA_DIR, ENGINE

# ------------------------------------------------------------------------------------------
# Codes
# ------------------------------------------------------------------------------------------
X4R3, Z3R2 = (4, [1, 2, 3], "X"), (3, [1, 2], "Z")
LADDER = {"1s_X4r3": [X4R3], "2s_X4r3_Z3r2": [X4R3, Z3R2], "3s_X4r3_X4r3_Z3r2": [X4R3, X4R3, Z3R2]}
N_EXPECT = {"1s_X4r3": 448, "2s_X4r3_Z3r2": 9216, "3s_X4r3_X4r3_Z3r2": 345600}
V28_TWIN = "2s_X4r3_Z3r2"         # `v28_2s_X4r3_Z3r2_{base,S2}`: measured in V28 at beta = 3.0, 3.25, 3.5
JOBS = [(f"v29_{name}_{var}", name, loops) for name in LADDER for var, loops in (("base", ""), ("S2", "AB"))]

DENSE_MAX_N = 30_000              # above this the engine's dense `prep_logicals` is not used
SPARSE_INFO = {}                  # tag -> what `prep_logicals_sparse` reported


# ------------------------------------------------------------------------------------------
# Writing `.code` files
# ------------------------------------------------------------------------------------------
def run_sparse_prep(tag, N, HX, HZ, k_exp, stem):
    """Writes `<stem>_{X,Z}_err.code` with `prep_logicals_sparse` and returns its exact ranks."""
    raw_p = os.path.join(DATA_DIR, f"{stem}_X_err.raw")
    cx, cz = (os.path.join(DATA_DIR, f"{stem}_{s}.code") for s in ("X_err", "Z_err"))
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
    return {"rank_HX": rX, "rank_HZ": rZ}


# Hot enough that trajectories fail inside the grid, so the logical rows decide most bits.
SAME_SPAN_ARGS = {"": ["2.0", "8", "0", "-1.0", "2.0", "13", "50000000", "4"],
                  "AB": ["1.9", "8", "0", "0.0", "4.0", "17", "50000000", "4"]}


def write_code(tag, N, HX, HZ, k_exp):
    """
    Up to `DENSE_MAX_N` qubits: the V27 routine (engine `prep_logicals`, `verify`, two self-tests).
    On the two-step codes the sparse tool is run as well and must give the same ranks and, through
    the engine, the same readout. Above: the sparse tool only, with the same `verify` and self-tests.
    """
    loops = "AB" if tag.endswith("_S2") else ""
    if N <= DENSE_MAX_N:
        dense_write_code(tag, N, HX, HZ, k_exp)
        if V28_TWIN in tag:
            stem = f"{tag}_sparsechk"
            info = run_sparse_prep(tag, N, HX, HZ, k_exp, stem)
            same = True
            for sec in ("X_err", "Z_err"):
                outs = [subprocess.check_output([ENGINE, "paired_readout", os.path.join(DATA_DIR, f"{s}_{sec}.code")]
                                                + SAME_SPAN_ARGS[loops], text=True).strip().splitlines()[-1]
                        for s in (tag, stem)]
                bits = outs[0].split("bits_bposd=")[1].split()[0]
                assert any(c in bits for c in "0GQ"), f"{tag}_{sec}: the check run never fails"
                same &= outs[0] == outs[1]
                os.remove(os.path.join(DATA_DIR, f"{stem}_{sec}.code"))
            assert same, f"{tag}: dense and sparse logical operators give different readouts"
            SPARSE_INFO[tag] = {"prep": "dense", "sparse_rank_HX": info["rank_HX"], "sparse_rank_HZ": info["rank_HZ"],
                                "sparse_prep_same_readout": True}
        return
    info = run_sparse_prep(tag, N, HX, HZ, k_exp, tag)
    for sec in ("X_err", "Z_err"):
        cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
        vout = subprocess.check_output([ENGINE, "verify", cpath], text=True).strip()
        assert f"K={k_exp}" in vout and "bad_comm=0" in vout, f"{tag}_{sec}: {vout}"
        for args in (["4.5", "2", "1", "1.0", "2.0", "2", "50000", "2"], ["1.5", "2", "1", "-1.0", "0.5", "4", "200000", "2"]):
            subprocess.run([ENGINE, "self_test", cpath] + args, check=True, stdout=subprocess.DEVNULL)
    SPARSE_INFO[tag] = dict(info, prep="sparse")


dense_write_code = b27.write_code
b27.write_code = write_code

# ------------------------------------------------------------------------------------------
# Arms
# ------------------------------------------------------------------------------------------
T, P = "traced_readout", "paired_readout"
BETAS = (2.5, 2.75, 3.0, 3.25)
V28_BETAS = (3.0, 3.25)           # the two-step arms V28 already has (64 + 64)
# beta: (log10 t0, log10 t1). The beta = 3.0 and 3.25 rows are V28's.
S2_GRID = {2.5: (1.0, 9.0), 2.75: (1.5, 10.0), 3.0: (2.0, 11.0), 3.25: (2.5, 12.0)}
BASE_GRID = {2.5: (-1.0, 3.5), 2.75: (-1.0, 4.0), 3.0: (-1.0, 4.0), 3.25: (-1.0, 4.5)}
# Flip budgets per trajectory. The V28 tasks of `X4r3_Z3r2_S2` used 3.5e8 flips to reach t = 1e11 at
# beta = 3.0 and 8.7e8 to reach 1e12 at 3.25, i.e. 3.8e-7 and 9.4e-8 flips per qubit and unit time,
# a factor 4.0 per 0.25 in beta. Two steps: three times what the grid end needs by that rate at the
# new temperatures, V28's own budgets at the old ones. Three steps: the budget is the horizon.
S2_FLIPS = {
    "1s_X4r3": {b: 3.0e8 for b in BETAS},
    "2s_X4r3_Z3r2": {2.5: 1.8e8, 2.75: 4.5e8, 3.0: 9.1e8, 3.25: 2.7e9},
    "3s_X4r3_X4r3_Z3r2": {2.5: 2.5e8, 2.75: 6.0e8, 3.0: 1.5e9, 3.25: 4.0e9},
}
BASE_FLIPS = {"1s_X4r3": 1.0e8, "2s_X4r3_Z3r2": 1.0e8, "3s_X4r3_X4r3_Z3r2": 3.0e8}


def arm_rows(tag):
    """(beta, lg0, lg1, n_grid, max_flips, [(seed_off, trials, mode)]): 4 grid points per decade,
    16 trajectories per task; the first task of a loop arm is traced."""
    name, var = tag[len("v29_"):].rsplit("_", 1)
    rows = []
    for beta in BETAS:
        if var == "S2":
            (lg0, lg1), fl = S2_GRID[beta], S2_FLIPS[name][beta]
            shards = [(16 * i, 16, m) for i, m in enumerate([T, P, P, P])]
            if name == V28_TWIN and beta in V28_BETAS:
                shards = shards[:1] if beta == 3.0 else []       # the reproduction check
        else:
            (lg0, lg1), fl = BASE_GRID[beta], BASE_FLIPS[name]
            shards = [(16 * i, 16, P) for i in range(4)]
            if name == V28_TWIN and beta in V28_BETAS:
                shards = []
        if shards:
            rows.append((beta, lg0, lg1, round(4 * (lg1 - lg0)) + 1, fl, shards))
    return rows


def write_manifest():
    """Loop tasks get one array index each, the three-step ones first (they need the memory and the
    time); the unmodified-code tasks of one code share an index, which the worker runs in turn."""
    lines, idx = [], 0
    order = sorted(JOBS, key=lambda j: (not j[2], -N_EXPECT[j[1]]))
    for tag, name, loops in order:
        n_before = len(lines)
        for (beta, lg0, lg1, ng, max_fl, shards) in arm_rows(tag):
            for sec in ("X_err", "Z_err"):
                cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
                assert os.path.exists(cpath), f"Missing {cpath}"
                for (off, nt, mode) in shards:
                    tid = f"{tag}_{sec}__b{beta:.2f}__o{off}"
                    lines.append(f"{idx}|{tid}|{mode}|{cpath}|{beta:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(max_fl)}")
                    if loops:
                        idx += 1
        if not loops and len(lines) > n_before:
            idx += 1
    assert len({ln.split("|")[1] for ln in lines}) == len(lines), "duplicate task id"
    mpath = os.path.join(WORK_DIR, "manifest_v29.txt")
    with open(mpath, "w") as out:
        out.write("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} tasks (array indices 0-{idx - 1}) to {mpath}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    spath = os.path.join(WORK_DIR, "v29_code_specs.json")
    args = sys.argv[1:]
    only = [a for a in args if a != "manifest"]
    if "manifest" not in args:
        for tag, name, loops in JOBS:
            if only and name not in only and tag not in only:
                continue
            if all(os.path.exists(os.path.join(DATA_DIR, f"{tag}{sfx}")) for sfx in ("_X_err.code", "_Z_err.code", ".spec.json")):
                continue
            # K = 4 is asserted against exact ranks inside `write_code` (engine or sparse tool)
            tag, info = b27.build_color_job(tag, (), loops, LADDER[name], name)
            assert info["N"] == N_EXPECT[name], f"{tag}: N = {info['N']}"
            info.update(SPARSE_INFO.get(tag, {"prep": "dense"}))
            if "sparse_rank_HX" in info:        # two-step codes: Python, engine and sparse tool agree
                assert (info["sparse_rank_HX"], info["sparse_rank_HZ"]) == (info["rank_HX"], info["rank_HZ"]), f"{tag}: ranks differ"
            info["steps_n"] = len(LADDER[name])
            print(
                f"  [BUILD] {tag:30s}: N={info['N']:7,d} K={info['K']} M=({info['M_X']},{info['M_Z']}) "
                f"rank=({info.get('rank_HX')},{info.get('rank_HZ')}) prep={info['prep']} "
                f"d_min=({info['min_dX']},{info['min_dZ']}) d_mean=({info['mean_dX']:.3f},{info['mean_dZ']:.3f}) "
                f"d_max=({info['max_dX']},{info['max_dZ']}) w_max=({info['max_wX']},{info['max_wZ']}) "
                f"checks/qubit={info['checks_per_qubit']:.3f}",
                flush=True,
            )
            # one file per code, so that the builds can run side by side
            with open(os.path.join(DATA_DIR, f"{tag}.spec.json"), "w") as f:
                json.dump(info, f)
    specs = {}
    for tag, _, _ in JOBS:
        p = os.path.join(DATA_DIR, f"{tag}.spec.json")
        if os.path.exists(p):
            with open(p) as f:
                specs[tag] = json.load(f)
    with open(spath, "w") as f:
        json.dump(specs, f, indent=2)
    if len(specs) == len(JOBS):
        write_manifest()
    else:
        print(f"{len(specs)}/{len(JOBS)} codes built; manifest not written")


if __name__ == "__main__":
    main()

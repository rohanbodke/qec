#!/usr/bin/env python3
"""
build_v31_balanced_three_step.py
Builds and verifies the V31 codes and emits `manifest_v31.txt` and `v31_code_specs.json`.

V29 added a third step to the best two-step welding by repeating its X-type step
(`X4r3_X4r3_Z3r2`, 345,600 qubits). That code is lopsided where it matters: at beta = 3.0 and 3.25
its X-error lifetime is 0.082 and at most 0.012 of its Z-error lifetime, and the third step gained
nothing there. V31 does not extend a two-step code; it asks which three steps are balanced.

What the earlier campaigns fix (V25 for the order, V27-V29 for the numbers):
  * the last (finest) step protects its error type strongly, and every coarser step of the other
    type adds to the other one, so the order is (X, X, Z): two coarse X-type steps for Z errors,
    one fine Z-type step for X errors;
  * the fine step is `Z3r2`, the strongest `L = 3` step, and the coarse steps are at `L = 3`
    too, the smallest scale factor of the family: X errors lose lifetime with every coarse step
    (a factor 14 at beta = 3.0 for an `L = 3` step, 17 for an `L = 4` step with 1.7 times the
    qubits);
  * what is left to choose is the number of bridges of the two X-type steps. Two bridges each
    (`X3r2_X3r2_Z3r2`, the V27 size check) is X-limited by a factor 5 at beta = 3.0; one bridge
    costs Z errors a factor 11 to 17 at two steps.

So V31 runs the 2 x 2 grid of coarse pairs, fixed before any task ran:

  3s_X3r1_X3r1_Z3r2    93,696 qubits     expected Z-limited
  3s_X3r1_X3r2_Z3r2   100,992            expected near balance
  3s_X3r2_X3r1_Z3r2   102,720            expected near balance   <- the candidate named in advance
  3s_X3r2_X3r2_Z3r2   110,400            X-limited (V27: `3s_X2_X2_Z2`, 32 + 32 at beta = 3.0, 3.5)

with the codes below them, obtained by dropping the coarsest step:

  2s_X3r1_Z3r2 (4,704), 2s_X3r2_Z3r2 (5,088)     V28 has both at beta = 3.0, 3.25 (64 + 64)
  1s_X3r1 (192), 1s_X3r2 (240)

each unmodified (`base`) and with both loop families (`S2`), at beta = 2.5, 2.75, 3.0, 3.25 with
64 + 64 trajectories. The two-step arms at beta = 3.0 and 3.25 are V28's and are not re-run, except
the first loop task of each sector at beta = 3.0, which must reproduce the V28 line; the two-bridge
three-step loop code at beta = 3.0 repeats V27's two tasks per sector in the same way.

Codes above 30,000 qubits get their ranks and logical operators from `prep_logicals_sparse`; on
the two-step codes both tools are run and the engine has to give the same output for both.

Time grids are V29's (one per temperature, the same for every code). Flip budgets: generous for
the one- and two-step codes; for the three-step loop codes they are proportional to N and set the
horizon, with the V27 budget of the two-bridge code at beta = 3.0 (1e9 flips at 110,400 qubits)
as the reference and V29's ratios between temperatures.

Ran on MIT ORCD (Engaging). From the work directory (default `~/orcd/scratch/qmem_v31`, holding
`kmc_engine_v27`, `prep_logicals_sparse`, `v26_face_pairings.json`, `v27_pairings.json` and the
builders under `src/`), with Python >= 3.10:
  python3.12 src/build_v31_balanced_three_step.py [name ...]   # build missing codes, write specs
  python3.12 src/build_v31_balanced_three_step.py manifest     # write manifest_v31.txt
  sbatch src/slurm_worker_v31.sh
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.environ.get("QMEM_WORK_DIR", os.path.expanduser("~/orcd/scratch/qmem_v31"))
DATA_DIR = os.path.join(WORK_DIR, "data_v31")
ENGINE = os.path.join(WORK_DIR, "kmc_engine_v27")
PREP = os.path.join(WORK_DIR, "prep_logicals_sparse")
sys.path.insert(0, WORK_DIR)
sys.path.insert(0, HERE)

import build_v29_three_step as b29

b27 = b29.b27
# `build_color_job`, the dense `write_code` and `run_sparse_prep` read these from their modules
b27.WORK_DIR, b27.DATA_DIR, b27.ENGINE = WORK_DIR, DATA_DIR, ENGINE
b29.WORK_DIR, b29.DATA_DIR, b29.ENGINE, b29.PREP = WORK_DIR, DATA_DIR, ENGINE, PREP

# ------------------------------------------------------------------------------------------
# Codes
# ------------------------------------------------------------------------------------------
X = {"X3r1": (3, [1], "X"), "X3r2": (3, [1, 2], "X")}
Z3R2 = (3, [1, 2], "Z")
LADDER = {f"1s_{b}": [X[b]] for b in X}
LADDER.update({f"2s_{b}_Z3r2": [X[b], Z3R2] for b in X})
LADDER.update({f"3s_{a}_{b}_Z3r2": [X[a], X[b], Z3R2] for a in X for b in X})
N_EXPECT = {"1s_X3r1": 192, "1s_X3r2": 240, "2s_X3r1_Z3r2": 4704, "2s_X3r2_Z3r2": 5088,
            "3s_X3r1_X3r1_Z3r2": 93696, "3s_X3r1_X3r2_Z3r2": 100992,
            "3s_X3r2_X3r1_Z3r2": 102720, "3s_X3r2_X3r2_Z3r2": 110400}
CANDIDATE = "3s_X3r2_X3r1_Z3r2"   # named before any task ran
V27_TWIN = "3s_X3r2_X3r2_Z3r2"    # `v27_3s_X2_X2_Z2_{base,S2}`
JOBS = [(f"v31_{name}_{var}", name, loops) for name in LADDER for var, loops in (("base", ""), ("S2", "AB"))]
SPARSE_INFO = {}
# Hot enough that trajectories of both error types fail inside the grid, so the logical rows decide
# most bits (V29's beta = 1.9 is too cold for the X errors of these two-step loop codes).
SAME_SPAN_ARGS = {"": b29.SAME_SPAN_ARGS[""], "AB": ["1.5", "8", "0", "0.0", "4.0", "17", "50000000", "4"]}


def n_steps(name):
    return int(name[0])


def write_code(tag, N, HX, HZ, k_exp):
    """
    Up to 30,000 qubits: the V27 routine (engine `prep_logicals`, `verify`, two self-tests). On the
    two-step codes the sparse tool is run as well and must give the same ranks and, through the
    engine, the same readout. Above: the sparse tool only, with the same `verify` and self-tests.
    """
    loops = "AB" if tag.endswith("_S2") else ""
    if N <= b29.DENSE_MAX_N:
        b29.dense_write_code(tag, N, HX, HZ, k_exp)
        if "_2s_" in tag:
            stem = f"{tag}_sparsechk"
            info = b29.run_sparse_prep(tag, N, HX, HZ, k_exp, stem)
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
    info = b29.run_sparse_prep(tag, N, HX, HZ, k_exp, tag)
    for sec in ("X_err", "Z_err"):
        cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
        vout = subprocess.check_output([ENGINE, "verify", cpath], text=True).strip()
        assert f"K={k_exp}" in vout and "bad_comm=0" in vout, f"{tag}_{sec}: {vout}"
        for args in (["4.5", "2", "1", "1.0", "2.0", "2", "50000", "2"], ["1.5", "2", "1", "-1.0", "0.5", "4", "200000", "2"]):
            subprocess.run([ENGINE, "self_test", cpath] + args, check=True, stdout=subprocess.DEVNULL)
    SPARSE_INFO[tag] = dict(info, prep="sparse")


b27.write_code = write_code

# ------------------------------------------------------------------------------------------
# Arms
# ------------------------------------------------------------------------------------------
T, P = "traced_readout", "paired_readout"
BETAS = (2.5, 2.75, 3.0, 3.25)
V28_BETAS = (3.0, 3.25)           # the two-step arms V28 already has (64 + 64)
# beta: (log10 t0, log10 t1): V29's grids (the beta = 3.0 and 3.25 rows are V28's)
S2_GRID = {2.5: (1.0, 9.0), 2.75: (1.5, 10.0), 3.0: (2.0, 11.0), 3.25: (2.5, 12.0)}
BASE_GRID = {2.5: (-1.0, 3.5), 2.75: (-1.0, 4.0), 3.0: (-1.0, 4.0), 3.25: (-1.0, 4.5)}
# Flip budgets per trajectory at the reference size, scaled in proportion to N (two significant figures).
#   two steps (N_ref = 5,088): V29's budgets for `X4r3_Z3r2` at beta = 2.5 and 2.75 per qubit; V28's
#     own budgets at beta = 3.0 and 3.25, so that the repeated tasks are V28's tasks;
#   three steps (N_ref = 110,400): V27's budget of `3s_X2_X2_Z2_S2` at beta = 3.0, and V29's ratios
#     between temperatures (1 : 2.4 : 6 : 16). The budget is the horizon.
S2_FLIPS_REF = {
    1: (240, {b: 3.0e8 for b in BETAS}),
    2: (5088, {2.5: 1.0e8, 2.75: 2.5e8, 3.0: 5.0e8, 3.25: 1.5e9}),
    3: (110400, {2.5: 1.7e8, 2.75: 4.0e8, 3.0: 1.0e9, 3.25: 2.7e9}),
}
BASE_FLIPS = {1: 1.0e8, 2: 1.0e8, 3: 3.0e8}


def budget(name, beta):
    n_ref, table = S2_FLIPS_REF[n_steps(name)]
    if n_steps(name) == 1:
        return table[beta]
    return float(f"{table[beta] * N_EXPECT[name] / n_ref:.2g}")


def arm_rows(tag):
    """(beta, lg0, lg1, n_grid, max_flips, [(seed_off, trials, mode)]): 4 grid points per decade,
    16 trajectories per task; the first task of a loop arm is traced."""
    name, var = tag[len("v31_"):].rsplit("_", 1)
    rows = []
    for beta in BETAS:
        twin = n_steps(name) == 2 and beta in V28_BETAS
        if var == "S2":
            (lg0, lg1), fl = S2_GRID[beta], budget(name, beta)
            shards = [(16 * i, 16, m) for i, m in enumerate([T, P, P, P])]
            if twin:
                shards = shards[:1] if beta == 3.0 else []       # the reproduction check
        else:
            (lg0, lg1), fl = BASE_GRID[beta], BASE_FLIPS[n_steps(name)]
            shards = [] if twin else [(16 * i, 16, P) for i in range(4)]
        if shards:
            rows.append((beta, lg0, lg1, round(4 * (lg1 - lg0)) + 1, fl, shards))
    return rows


def write_manifest():
    """Three-step loop tasks get one array index each, the candidate first; the loop tasks of a
    one- or two-step code share one index per temperature and sector, and the unmodified-code tasks
    one index per code. The worker runs the lines of an index in turn."""
    lines, idx = [], 0
    order = sorted(JOBS, key=lambda j: (not j[2], -n_steps(j[1]), j[1] != CANDIDATE, j[1]))
    for tag, name, loops in order:
        n_before = len(lines)
        for (beta, lg0, lg1, ng, max_fl, shards) in arm_rows(tag):
            for sec in ("X_err", "Z_err"):
                cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
                assert os.path.exists(cpath), f"Missing {cpath}"
                for (off, nt, mode) in shards:
                    tid = f"{tag}_{sec}__b{beta:.2f}__o{off}"
                    lines.append(f"{idx}|{tid}|{mode}|{cpath}|{beta:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(max_fl)}")
                    if loops and n_steps(name) == 3:
                        idx += 1
                if loops and n_steps(name) < 3:
                    idx += 1
        if not loops and len(lines) > n_before:
            idx += 1
    assert len({ln.split("|")[1] for ln in lines}) == len(lines), "duplicate task id"
    mpath = os.path.join(WORK_DIR, "manifest_v31.txt")
    with open(mpath, "w") as out:
        out.write("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} tasks (array indices 0-{idx - 1}) to {mpath}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    spath = os.path.join(WORK_DIR, "v31_code_specs.json")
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
            info["steps_n"] = n_steps(name)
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
    if "manifest" in args:
        assert len(specs) == len(JOBS), f"{len(specs)}/{len(JOBS)} codes built"
        write_manifest()
    else:
        print(f"{len(specs)}/{len(JOBS)} codes built")


if __name__ == "__main__":
    main()

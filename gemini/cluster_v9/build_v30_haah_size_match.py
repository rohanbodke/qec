#!/usr/bin/env python3
"""
build_v30_haah_size_match.py
Builds and verifies the V30 codes and emits `manifest_v30.txt` and `v30_code_specs.json`.

V29 measured the star-loop code on three welding steps (`X4r3_X4r3_Z3r2`, 345,600 qubits). The
largest Haah code measured so far has L = 17 (9,826 qubits), the size of the two-step welding, so
the three-step code had no benchmark of its own size. V30 runs Haah's Cubic Code at L = 55
(332,750 qubits, 3.7% below 345,600): the nearest L with K = 2 (L = 56 is even and has more
logical qubits; L = 57 is 7% above). Four variants, the plans of V27 (`build_v27_redundancy_tests`):

  haah_L55        unmodified                  1.00 checks per qubit, mean check degree 4
  haah_L55_H2c    two cover sets paired       1.26 and 6.1
  haah_L55_H3c    three cover sets paired     1.39 and 7.2
  haah_L55_H4c    four cover sets paired      1.53 and 8.2

at V29's temperatures (beta = 2.5, 2.75, 3.0, 3.25) and on V29's time grids (the loop-code grid
for the three paired variants, the unmodified-code grid for the plain code), 64 + 64 trajectories.
L, the variants, the temperatures and the grids were fixed before any task ran.

What limits these runs is the decoder, not the dynamics. Soon after a Haah code of this size
fails, its syndrome is dense, the decoders' clusters grow to the whole lattice, and the engine is
killed for memory or would run for days (three pilots, 4 trajectories of X errors each, with flip
budgets rising by factors of 4: `pilot_v30/` in the work directory; the pilot lines are not part of
the result). A trajectory therefore has to stop soon after it fails, and the only handle is its
flip budget. So every L = 55 trajectory is its own engine call (one trajectory, one thread: the
RNG depends on the global trajectory index only, so the trajectory is the one a 16-trajectory call
would produce), and the worker tries the budgets of a ladder from the top (`LADDER`) until one
call ends within its memory and its time limit. A smaller budget only turns the end of the bit
string into `C`, which the parsers count as failure, so whatever rung a trajectory ends on, the
recovery curve is a lower bound on the uncapped one, and the lifetime is a lower bound wherever
capped trajectories are needed for the crossing (status `lower_bound_flip_cap`, as everywhere).
The rung used is written next to each result line (`#cap <task id> max_flips=... attempt=...`);
re-running the engine with that budget reproduces the line.

The L = 55 codes are far beyond the engine's dense `prep_logicals`, so their ranks and logical
operators come from `prep_logicals_sparse` (as for the three-step code of V29). The same four
variants are also built at L = 17 with the dense V27 routine (files identical to V27's), where the
sparse tool has to give the same ranks and, through the engine, the same readout; and the first
task of the plain, `H2c` and `H4c` arms of V27 at beta = 3.0 is repeated under a V30 id, which
must reproduce the V27 line (`parse_v30` checks it).

Ran on MIT ORCD (Engaging). From the work directory (default `~/orcd/scratch/qmem_v30`, holding
`kmc_engine_v27`, `prep_logicals_sparse` and the builders under `src/`), with Python >= 3.10:
  python3.12 src/build_v30_haah_size_match.py [tag ...]   # build missing codes, write specs
  python3.12 src/build_v30_haah_size_match.py pilot       # write manifest_v30_pilot.txt (first pilot)
  python3.12 src/build_v30_haah_size_match.py manifest    # write manifest_v30.txt
  sbatch src/slurm_worker_v30.sh
"""

import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.environ.get("QMEM_WORK_DIR", os.path.expanduser("~/orcd/scratch/qmem_v30"))
DATA_DIR = os.path.join(WORK_DIR, "data_v30")
ENGINE = os.path.join(WORK_DIR, "kmc_engine_v27")
PREP = os.path.join(WORK_DIR, "prep_logicals_sparse")
sys.path.insert(0, WORK_DIR)
sys.path.insert(0, HERE)

import build_v27_redundancy_tests as b27

# `build_haah_job` and `write_code` read these from the V27 module
b27.WORK_DIR, b27.DATA_DIR, b27.ENGINE = WORK_DIR, DATA_DIR, ENGINE

# ------------------------------------------------------------------------------------------
# Codes
# ------------------------------------------------------------------------------------------
L_BIG, L_REF = 55, 17
N_BIG, N_REF = 2 * L_BIG ** 3, 2 * L_REF ** 3
VARIANTS = ("", "_H2c", "_H3c", "_H4c")
JOBS = [(f"v30_haah_L{L}{sfx}", L, sfx) for L in (L_BIG, L_REF) for sfx in VARIANTS]
SPARSE_INFO = {}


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
    pout = subprocess.check_output([PREP, raw_p, cx, cz], text=True).strip()   # progress goes to stderr
    os.remove(raw_p)
    kv = dict(tok.split("=", 1) for tok in pout.split()[1:])
    assert int(kv["N"]) == N and int(kv["M_X"]) == len(HX) and int(kv["M_Z"]) == len(HZ), pout
    rX, rZ = int(kv["rank_X"]), int(kv["rank_Z"])
    assert N - rX - rZ == k_exp and int(kv["K"]) == k_exp and int(kv["gram_rank"]) == k_exp, f"{tag}: {pout}"
    return {"rank_HX": rX, "rank_HZ": rZ}


def haah_matrices(L, plan):
    hx, hz = b27.haah_checks(L)
    px, ix = b27.haah_pair_rows(L, hx, plan)
    pz, iz = b27.haah_pair_rows(L, hz, plan)
    return hx + px, hz + pz, ix, iz


def build_big(tag, L, plan):
    """L = 55: the V27 construction, with the sparse tool in place of the engine's dense elimination
    and without the Python ranks (`spec_of(..., ranks=False)`); K = 2 is asserted on the exact ranks."""
    N = 2 * L ** 3
    HX, HZ, ix, iz = haah_matrices(L, plan)
    n_layers = sum(n for _, n in plan)
    ranks = run_sparse_prep(tag, N, HX, HZ, 2, tag)
    for sec in ("X_err", "Z_err"):
        cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
        vout = subprocess.check_output([ENGINE, "verify", cpath], text=True).strip()
        assert "K=2" in vout and "bad_comm=0" in vout, f"{tag}_{sec}: {vout}"
        for args in (["4.5", "2", "1", "1.0", "2.0", "2", "50000", "2"], ["1.5", "2", "1", "-1.0", "0.5", "4", "200000", "2"]):
            subprocess.run([ENGINE, "self_test", cpath] + args, check=True, stdout=subprocess.DEVNULL)
    info = b27.spec_of(tag, "haah_3d_paired" if plan else "haah_3d", N, HX, HZ, 2,
                       {"L": L, "plan": [list(p) for p in plan], "pair_layers": n_layers, "pairing_X": ix, "pairing_Z": iz},
                       ranks=False)
    info.update(ranks, prep="sparse")
    info = b27.add_degree_hist(info, N, HX, HZ)
    assert info["min_dX"] >= 4 + n_layers and info["min_dZ"] >= 4 + n_layers, "a qubit is not covered"
    return tag, info


# Hot enough that trajectories fail inside the grid, so the logical rows decide most bits. Keyed by
# the number of paired cover sets: four sets survive t = 1e3 at beta = 1.7, so that code runs hotter.
SAME_SPAN_ARGS = {0: ["2.0", "8", "0", "-1.0", "2.0", "13", "50000000", "4"],
                  2: ["1.7", "8", "0", "-1.0", "3.0", "17", "50000000", "4"],
                  3: ["1.7", "8", "0", "-1.0", "3.0", "17", "50000000", "4"],
                  4: ["1.3", "8", "0", "-1.0", "3.0", "17", "50000000", "4"]}


def build_ref(tag, L, plan):
    """L = 17: the V27 routine unchanged (dense elimination, Python ranks), then the sparse tool on
    the same matrices: same ranks, and the engine gives the same readout for both sets of logicals."""
    tag, info = b27.build_haah_job(tag, L, plan)
    N = 2 * L ** 3
    HX, HZ, _, _ = haah_matrices(L, plan)
    stem = f"{tag}_sparsechk"
    sp = run_sparse_prep(tag, N, HX, HZ, 2, stem)
    assert (sp["rank_HX"], sp["rank_HZ"]) == (info["rank_HX"], info["rank_HZ"]), f"{tag}: ranks differ"
    same = True
    for sec in ("X_err", "Z_err"):
        outs = [subprocess.check_output([ENGINE, "paired_readout", os.path.join(DATA_DIR, f"{s}_{sec}.code")]
                                        + SAME_SPAN_ARGS[len(plan)], text=True).strip().splitlines()[-1]
                for s in (tag, stem)]
        bits = outs[0].split("bits_bposd=")[1].split()[0]
        assert any(c in bits for c in "0GQ") and "2" in bits, f"{tag}_{sec}: the check run does not bracket a failure ({bits})"
        same &= outs[0] == outs[1]
        os.remove(os.path.join(DATA_DIR, f"{stem}_{sec}.code"))
    assert same, f"{tag}: dense and sparse logical operators give different readouts"
    info.update(prep="dense", sparse_rank_HX=sp["rank_HX"], sparse_rank_HZ=sp["rank_HZ"], sparse_prep_same_readout=True)
    return tag, info


# ------------------------------------------------------------------------------------------
# Arms
# ------------------------------------------------------------------------------------------
T, P = "traced_readout", "paired_readout"
BETAS = (2.5, 2.75, 3.0, 3.25)
# beta: (log10 t0, log10 t1): V29's grids (`S2_GRID` for the paired variants, `BASE_GRID` for the plain code)
PAIRED_GRID = {2.5: (1.0, 9.0), 2.75: (1.5, 10.0), 3.0: (2.0, 11.0), 3.25: (2.5, 12.0)}
PLAIN_GRID = {2.5: (-1.0, 3.5), 2.75: (-1.0, 4.0), 3.0: (-1.0, 4.0), 3.25: (-1.0, 4.5)}
PILOT_FLIPS = 1.0e8               # first pilot: per trajectory, 4 trajectories, X errors only


def rungs(top, n, div):
    return [top / div ** i for i in range(n)]


# Flip budgets per trajectory, tried from the left until an engine call ends (see the docstring).
# Every top rung is above the largest budget the pilots completed with 7.5 GB per trajectory:
#   plain  2.5e5 at every beta (all four trajectories fail at beta = 2.5); 1e6 only at beta = 3.25
#   H2c    5e5 (beta = 2.5), 2e6 (2.75 and 3.0), 8e6 (3.25); four times more was killed
#   H3c    2e6 (2.5), 8e6 (2.75); at 3.0 and 3.25 the pilot's 1e8 was no limit (no failure)
#   H4c    no failure anywhere: the grid end was reached at beta >= 2.75 with under 4e7 flips,
#          and at beta = 2.5 1e8 flips reached t = 3e8 of 1e9
# Where the budget, not a failure, ends the trajectory (H3c at beta = 3.0 and 3.25) the rungs go
# down by 2, elsewhere by 4.
LADDER = {
    "": {b: rungs(1.0e6, 5, 4) for b in BETAS},
    "_H2c": {2.5: rungs(8.0e6, 6, 4), 2.75: rungs(8.0e6, 6, 4), 3.0: rungs(8.0e6, 6, 4), 3.25: rungs(3.2e7, 6, 4)},
    "_H3c": {2.5: rungs(3.2e7, 6, 4), 2.75: rungs(3.2e7, 6, 4), 3.0: rungs(1.6e9, 8, 2), 3.25: rungs(1.6e9, 8, 2)},
    "_H4c": {2.5: rungs(6.0e8, 5, 4), 2.75: rungs(1.0e8, 5, 4), 3.0: rungs(1.0e8, 5, 4), 3.25: rungs(1.0e8, 5, 4)},
}

# First task of three V27 arms, repeated: (variant, V27 arm) -> same arguments, V30 id.
REPRO = {"": (3.0, 1.00, 4.50, 1.0e8), "_H2c": (3.0, 4.00, 7.50, 1.5e8), "_H4c": (3.0, 11.00, 14.00, 3.0e8)}


def grid_n(lg0, lg1):
    return round(4 * (lg1 - lg0)) + 1       # 4 grid points per decade


def task_line(idx, tag, sec, beta, off, nt, mode, lg0, lg1, caps):
    """`caps` is one flip budget or a ladder of them. Mode `ladder` is not an engine mode: the
    worker turns such a line into `nt` one-trajectory `paired_readout` calls."""
    cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
    assert os.path.exists(cpath), f"Missing {cpath}"
    tid = f"{tag}_{sec}__b{beta:.2f}__o{off}"
    caps = ",".join(str(int(c)) for c in (caps if isinstance(caps, list) else [caps]))
    return f"{idx}|{tid}|{mode}|{cpath}|{beta:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{grid_n(lg0, lg1)}|{caps}"


def write_pilot():
    lines = []
    for sfx in VARIANTS[1:]:
        for beta in BETAS:
            lg0, lg1 = PAIRED_GRID[beta]
            lines.append(task_line(len(lines), f"v30_haah_L{L_BIG}{sfx}", "X_err", beta, 0, 4, P, lg0, lg1, PILOT_FLIPS))
    mpath = os.path.join(WORK_DIR, "manifest_v30_pilot.txt")
    with open(mpath, "w") as out:
        out.write("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} pilot tasks to {mpath}")


def write_manifest():
    """One line per batch of 16 trajectories. `H3c` and `H2c` get one array index per batch (the
    costliest first); `H4c` and the plain code one index per temperature and sector (their four
    batches run one after another); the repeated V27 tasks share the last index."""
    lines, idx = [], 0
    for sfx in ("_H3c", "_H2c"):
        tag = f"v30_haah_L{L_BIG}{sfx}"
        for beta in reversed(BETAS):
            lg0, lg1 = PAIRED_GRID[beta]
            for sec in ("X_err", "Z_err"):
                for i in range(4):
                    lines.append(task_line(idx, tag, sec, beta, 16 * i, 16, "ladder", lg0, lg1, LADDER[sfx][beta]))
                    idx += 1
    for sfx in ("_H4c", ""):
        tag = f"v30_haah_L{L_BIG}{sfx}"
        for beta in reversed(BETAS):
            lg0, lg1 = (PAIRED_GRID if sfx else PLAIN_GRID)[beta]
            for sec in ("X_err", "Z_err"):
                for i in range(4):
                    lines.append(task_line(idx, tag, sec, beta, 16 * i, 16, "ladder", lg0, lg1, LADDER[sfx][beta]))
                idx += 1
    for sfx, (beta, lg0, lg1, max_fl) in REPRO.items():
        for sec in ("X_err", "Z_err"):
            lines.append(task_line(idx, f"v30_haah_L{L_REF}{sfx}", sec, beta, 0, 16, T, lg0, lg1, max_fl))
    idx += 1
    assert len({ln.split("|")[1] for ln in lines}) == len(lines), "duplicate task id"
    mpath = os.path.join(WORK_DIR, "manifest_v30.txt")
    with open(mpath, "w") as out:
        out.write("\n".join(lines) + "\n")
    print(f"Wrote {len(lines)} tasks (array indices 0-{idx - 1}) to {mpath}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    spath = os.path.join(WORK_DIR, "v30_code_specs.json")
    args = sys.argv[1:]
    if args == ["pilot"]:
        return write_pilot()
    only = [a for a in args if a != "manifest"]
    if "manifest" not in args:
        for tag, L, sfx in JOBS:
            if only and tag not in only:
                continue
            if all(os.path.exists(os.path.join(DATA_DIR, f"{tag}{s}")) for s in ("_X_err.code", "_Z_err.code", ".spec.json")):
                continue
            plan = b27.H_PLANS[sfx]
            tag, info = build_big(tag, L, plan) if L > L_REF else build_ref(tag, L, plan)
            assert info["N"] == 2 * L ** 3 and info["K"] == 2
            print(
                f"  [BUILD] {tag:22s}: N={info['N']:7,d} K={info['K']} M=({info['M_X']},{info['M_Z']}) "
                f"rank=({info['rank_HX']},{info['rank_HZ']}) prep={info['prep']} "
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

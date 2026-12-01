#!/usr/bin/env python3
"""
run_shard_v39.py
Runs a single shard `sh` from `manifest_v39.txt` (or explicit task list) using
`./kmc_engine_v21` (for paired_readout / paired_readout_walpha / iid_readout)
or `./kmc_engine_rg` (cluster_pkg/kmc_engine.cpp for rg_strict / rg_relaxed decoder tests).
Skips any task whose atomic output file already exists and is non-empty.
"""

import os
import subprocess
import sys


def main():
    if len(sys.argv) < 3:
        sys.exit("Usage: run_shard_v39.py <workdir> <shard_id|tasks> [threads] [tid_csv] [manifest_name]")
    workdir = sys.argv[1]
    mode_arg = sys.argv[2]
    threads = sys.argv[3] if len(sys.argv) >= 4 else "12"
    manifest_name = sys.argv[5] if len(sys.argv) >= 6 else "manifest_v39.txt"

    engine_v21 = os.path.join(workdir, "kmc_engine_v21")
    engine_rg = os.path.join(workdir, "kmc_engine_rg")
    mpath = os.path.join(workdir, manifest_name)
    res_dir = os.path.join(workdir, "results_v39")
    os.makedirs(res_dir, exist_ok=True)

    if mode_arg == "tasks":
        want_tids = set(sys.argv[4].split(","))
        tasks = []
        with open(mpath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if parts[1] in want_tids:
                    tasks.append(parts[1:])
        shard_out = None
    else:
        sh_id = int(mode_arg)
        shard_out = os.path.join(res_dir, f"shard_{sh_id}.txt")
        tasks = []
        with open(mpath, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split("|")
                if int(parts[0]) == sh_id:
                    tasks.append(parts[1:])

    lines_out = []
    for fields in tasks:
        tid, mode = fields[0], fields[1]
        args = fields[2:]
        tfile = os.path.join(res_dir, f"task_{tid}.txt")
        if os.path.exists(tfile) and os.path.getsize(tfile) > 0:
            with open(tfile, "r") as tf:
                txt = tf.read().strip()
            if txt:
                lines_out.append(txt)
                continue
        if mode in ("rg_threshold", "rg_kmc"):
            eng_mode = "threshold" if mode == "rg_threshold" else "kmc"
            cmd = [engine_rg, eng_mode] + args + [threads]
        else:
            cmd = [engine_v21, mode] + args + [threads]
        out = subprocess.check_output(cmd, text=True, cwd=workdir).strip()
        rec = f"TASK_ID={tid} MODE={mode} " + " ".join(out.splitlines())
        tmp_tf = tfile + f".tmp.{os.getpid()}"
        with open(tmp_tf, "w") as tf:
            tf.write(rec + "\n")
        os.replace(tmp_tf, tfile)
        lines_out.append(rec)

    if shard_out is not None:
        tmp_sh = shard_out + f".tmp.{os.getpid()}"
        with open(tmp_sh, "w") as sf:
            for ln in lines_out:
                sf.write(ln + "\n")
        os.replace(tmp_sh, shard_out)
        print(f"Shard {mode_arg} finished ({len(lines_out)} tasks)", flush=True)
    else:
        print(f"Task batch finished ({len(lines_out)} tasks)", flush=True)


if __name__ == "__main__":
    main()

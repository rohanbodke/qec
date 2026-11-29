#!/usr/bin/env python3
"""
parse_v26_degree4_sheets.py
Zero-trust parser and 10,000-draw bootstrap analyzer for Campaign V26: the reinforced two-step
welded 4.8.8 color code `v24_2s_X5r4_Z3r1` with face-pair checks added (minimum check degree
4 and 5), compared at matched beta with the unmodified code (V24 / V24b logs) and with Haah's
Cubic Code (V20 logs plus the new L = 17 arms). Outputs `parsed_v26_degree4_sheets.json`.
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from parse_v21_3d_local import (
    DECS,
    eval_thermal_arm,
    indep_ratio,
    parse_kv,
)
from parse_v24_degree3_balanced import load_ref_arms

V26_RAW = ROOT / "cluster_v26_results.txt"
V26_SPECS = ROOT / "v26_code_specs.json"
OUT_JSON = ROOT / "parsed_v26_degree4_sheets.json"

PFX = "v26_2s_X5r4_Z3r1_"
BASE_V24 = "v24_2s_X5r4_Z3r1"
BASE_V24B = "v24b_ref_2s_X5r4_Z3r1"
BETAS = ("4.00", "4.25", "4.50", "5.00", "5.50", "6.00", "6.50", "7.00")


def fmt_t(d, key="t_80"):
    st = d[f"{key}_status"]
    pre = {"measured": "", "upper_bound_grid_start": "<="}.get(st, ">=")
    return f"{pre}{d[key]:.2e}"


def main():
    with open(V26_SPECS) as f:
        specs = json.load(f)

    th_trajs = defaultdict(dict)
    th_grids = {}
    th_betas = {}
    errors = []
    with open(V26_RAW) as f:
        for raw in f:
            line = raw.strip()
            if not line or "|" not in line:
                continue
            tid, body = [x.strip() for x in line.split("|", 1)]
            if body.startswith("ERROR") or body == "TIMEOUT":
                errors.append((tid, body))
                continue
            if body.startswith("PAIRED_READOUT"):
                m = re.match(r"^(v26_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$", tid)
                if not m:
                    errors.append((tid, "UNPARSED_TH"))
                    continue
                tag, sec, b_s, off_s = m.groups()
                off = int(off_s)
                kv = parse_kv(body)
                akey = f"{tag}__b{b_s}"
                if th_grids.setdefault(akey, kv["grid"]) != kv["grid"]:
                    errors.append((tid, "GRID_MISMATCH"))
                    continue
                th_betas[akey] = float(b_s)
                split_d = {d: kv[f"bits_{d}"].split(",") for d in DECS}
                for i in range(len(split_d["uf"])):
                    th_trajs[(akey, sec)][off + i] = {d: split_d[d][i] for d in DECS}

    print(f"Loaded V26 raised-degree results (errors={len(errors)})")
    for e in errors[:10]:
        print("  ERR:", e)

    rng = np.random.default_rng(2026112830)
    arms = {}
    for akey in sorted(th_grids.keys()):
        tag, _ = akey.split("__b", 1)
        xm = th_trajs.get((akey, "X_err"), {})
        zm = th_trajs.get((akey, "Z_err"), {})
        if not xm or not zm:
            continue
        ev = eval_thermal_arm(xm, zm, th_grids[akey], rng, B=10000)
        sp = specs[tag]
        ev["tag"] = tag
        ev["N"] = sp["N"]
        ev["K"] = sp["K"]
        ev["min_degree"] = [sp["min_dX"], sp["min_dZ"]]
        ev["checks_per_qubit"] = sp["checks_per_qubit"]
        ev["beta"] = th_betas[akey]
        arms[akey] = ev
        bp = ev["decoders"]["bposd"]
        print(
            f"  {akey:34s}: N={sp['N']:6,d} n=({ev['n_X']},{ev['n_Z']}) pre=({ev['capped_pre_t80_X']},{ev['capped_pre_t80_Z']}) "
            f"| UF={fmt_t(ev['decoders']['uf']):>10s} | BP Q={fmt_t(bp):>10s} [{bp['t_80_ci95'][0]:.2e}, {bp['t_80_ci95'][1]:.2e}] "
            f"X={fmt_t(bp, 't_80_X'):>10s} Z={fmt_t(bp, 't_80_Z'):>10s}"
        )

    # Reference arms re-evaluated from the committed raw logs with the same estimator
    refs = {}
    refs.update(load_ref_arms(
        ROOT / "cluster_v24_results.txt", r"^(v24_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$",
        {f"{BASE_V24}__b{b}" for b in BETAS}, 2026112831,
    ))
    refs.update(load_ref_arms(
        ROOT / "cluster_v24b_results.txt", r"^(v24b_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$",
        {f"{BASE_V24B}__b7.00"}, 2026112832,
    ))
    refs.update(load_ref_arms(
        ROOT / "cluster_v20_results.txt", r"^v20__(v20_haah_L\d+)_(X_err|Z_err)__br([0-9.]+)__b[0-9.]+__o(\d+)$",
        {f"v20_haah_L{L}__b{b}" for L in (7, 17) for b in BETAS}, 2026112833,
    ))
    all_arms = dict(arms)
    all_arms.update(refs)

    def arm_of(kind, b):
        """Arm key for a code family at beta string `b`, or None."""
        if kind == "base":
            cands = [f"{PFX}base__b{b}", f"{BASE_V24}__b{b}", f"{BASE_V24B}__b{b}"]
        elif kind == "haah7":
            cands = [f"v20_haah_L7__b{b}"]
        elif kind == "haah17":
            cands = [f"v26_haah_L17__b{b}", f"v20_haah_L17__b{b}"]
        else:
            cands = [f"{PFX}{kind}__b{b}"]
        return next((k for k in cands if k in all_arms), None)

    kinds = ["base", "F1z", "F1", "F1b", "F2", "haah17", "haah7"]
    print("\n=== BP-OSD t_0.80 BY CODE AND BETA (>= / <= mark bounds) ===")
    print("  beta   " + "".join(f"{k:>12s}" for k in kinds))
    table = {}
    for b in BETAS:
        row = {}
        for k in kinds:
            a = arm_of(k, b)
            if a:
                bp = all_arms[a]["decoders"]["bposd"]
                row[k] = {"arm": a, "t_80": bp["t_80"], "status": bp["t_80_status"], "ci95": bp["t_80_ci95"],
                          "t_80_X": bp["t_80_X"], "t_80_X_status": bp["t_80_X_status"],
                          "t_80_Z": bp["t_80_Z"], "t_80_Z_status": bp["t_80_Z_status"]}
        if row:
            table[b] = row
            print(f"  {b}   " + "".join(f"{fmt_t(all_arms[row[k]['arm']]['decoders']['bposd']) if k in row else '--':>12s}" for k in kinds))

    print("\n=== RATIOS AT MATCHED BETA (BP-OSD, independent bootstrap) ===")
    contrasts = {}
    pairs = [("F1", "base"), ("F1b", "F1"), ("F1z", "base"), ("F2", "base"), ("F2", "F1"),
             ("F1", "haah7"), ("F2", "haah7"), ("F1", "haah17"), ("F2", "haah17"), ("base", "haah17"), ("base", "haah7")]
    for num, den in pairs:
        for b in BETAS:
            kn, kd = arm_of(num, b), arm_of(den, b)
            if not kn or not kd:
                continue
            sn, sd = (all_arms[k]["decoders"]["bposd"]["t_80_status"] for k in (kn, kd))
            cname = f"{num}_vs_{den}_b{b}"
            contrasts[cname] = {
                "bposd": indep_ratio(all_arms[kn], all_arms[kd], "bposd"),
                "uf": indep_ratio(all_arms[kn], all_arms[kd], "uf"),
                "numerator": kn, "denominator": kd, "numerator_status": sn, "denominator_status": sd,
            }
            rb = contrasts[cname]["bposd"]
            note = "" if sn == sd == "measured" else f"  ({sn} / {sd})"
            print(f"  [{cname:22s}]: {rb['ratio']:10.4g}x [{rb['ci95'][0]:.4g}, {rb['ci95'][1]:.4g}]{note}")

    # Which base temperature gives the same lifetime? Log-linear interpolation of the base curve.
    print("\n=== BASE-CODE TEMPERATURE WITH THE SAME LIFETIME (measured arms only) ===")
    base_pts = sorted(
        (float(b), table[b]["base"]["t_80"]) for b in table if "base" in table[b] and table[b]["base"]["status"] == "measured"
    )
    equiv = {}
    for k in ("F1", "F1b", "F2"):
        for b in table:
            if k not in table[b] or table[b][k]["status"] != "measured":
                continue
            t = table[b][k]["t_80"]
            for (b0, t0), (b1, t1) in zip(base_pts, base_pts[1:]):
                if t0 <= t <= t1:
                    be = b0 + (b1 - b0) * math.log(t / t0) / math.log(t1 / t0)
                    equiv[f"{k}_b{b}"] = {"beta": float(b), "base_beta_same_lifetime": be, "cooling_factor": be / float(b)}
                    print(f"  {k:4s} at beta={b}: same lifetime as the base code at beta={be:.2f} (x{be / float(b):.3f})")
                    break

    print("\n=== ARRHENIUS SLOPES d ln t_0.80 / d beta BETWEEN ADJACENT MEASURED BETAS ===")
    slopes = {}
    for k in kinds:
        pts = sorted((float(b), table[b][k]["t_80"]) for b in table if k in table[b] and table[b][k]["status"] == "measured")
        for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
            s = math.log(t1 / t0) / (b1 - b0)
            slopes[f"{k}_b{b0:.2f}_b{b1:.2f}"] = s
            print(f"  {k:7s} b={b0:.2f}->{b1:.2f}: {s:.2f}")

    clean = lambda v: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
    with open(OUT_JSON, "w") as f:
        json.dump({
            "errors": errors,
            "specs": specs,
            "arms": {k: clean(v) for k, v in arms.items()},
            "reference_arms": {k: clean(v) for k, v in refs.items()},
            "table_bposd": table,
            "contrasts": contrasts,
            "base_temperature_equivalent": equiv,
            "arrhenius_slopes": slopes,
        }, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

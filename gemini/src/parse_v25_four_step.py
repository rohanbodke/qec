#!/usr/bin/env python3
"""
parse_v25_four_step.py
Zero-trust parser and 10,000-draw bootstrap analyzer for Campaign V25: all eight X<->Z classes
of pure-L=3, two-bridge, four-step welded 4.8.8 color codes (N = 2,391,168, K = 4), compared
at matched beta with the shallower codes that follow the same step rule.
Outputs `parsed_v25_four_step.json`.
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

V25_RAW = ROOT / "cluster_v25_results.txt"
V25_SPECS = ROOT / "v25_code_specs.json"
OUT_JSON = ROOT / "parsed_v25_four_step.json"

# Shallower codes on the same pure-L=3, two-bridge torus family (step order -> committed tag)
REF_RECORD_3S = "v24b_3s_X2_X2_Z2"   # (X, X, Z), N = 110,400
REF_ALT_2S = "v22_cc2s_R3"           # (X, Z),    N = 5,088
REF_ALT_3S = "v22_cc3s_R3X3r2"       # (X, Z, X), N = 110,400
REF_1S = "v22_cc1s_L3r2"             # (X),       N = 240
REF_ORDERS = {REF_1S: "X", REF_ALT_2S: "XZ", REF_ALT_3S: "XZX", REF_RECORD_3S: "XXZ"}
REF_N = {REF_1S: 240, REF_ALT_2S: 5088, REF_ALT_3S: 110400, REF_RECORD_3S: 110400}


def protection_pattern(order, sector):
    """Coarse-to-fine string of P/U: an X step protects the Z_err sector, a Z step the X_err sector."""
    guard = "X" if sector == "Z" else "Z"
    return "".join("P" if c == guard else "U" for c in order)


def fmt_t(d, key="t_80"):
    st = d[f"{key}_status"]
    pre = {"measured": "", "upper_bound_grid_start": "<="}.get(st, ">=")
    return f"{pre}{d[key]:.2e}"


def main():
    with open(V25_SPECS) as f:
        specs = json.load(f)

    th_trajs = defaultdict(dict)
    th_grids = {}
    th_betas = {}
    errors = []

    with open(V25_RAW) as f:
        for raw in f:
            line = raw.strip()
            if not line or "|" not in line:
                continue
            tid, body = [x.strip() for x in line.split("|", 1)]
            if body.startswith("ERROR") or body == "TIMEOUT":
                errors.append((tid, body))
                continue
            if body.startswith("PAIRED_READOUT"):
                m = re.match(r"^(v25_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$", tid)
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

    print(f"Loaded V25 four-step results (errors={len(errors)})")
    for e in errors[:10]:
        print("  ERR:", e)

    rng = np.random.default_rng(2026112826)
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
        ev["step_order"] = sp["step_order"]
        ev["N"] = sp["N"]
        ev["K"] = sp["K"]
        ev["L_blk"] = sp["L_blk"]
        ev["dim_F"] = sp["dim_F"]
        ev["beta"] = th_betas[akey]
        arms[akey] = ev

        u = ev["decoders"]["uf"]
        bp = ev["decoders"]["bposd"]
        print(
            f"  {akey:22s}: N={sp['N']:9,d} b={ev['beta']:.2f} n=({ev['n_X']},{ev['n_Z']}) "
            f"pre=({ev['capped_pre_t80_X']},{ev['capped_pre_t80_Z']}) | UF={fmt_t(u):>10s} "
            f"| BP Q={fmt_t(bp):>10s} [{bp['t_80_ci95'][0]:.2e}, {bp['t_80_ci95'][1]:.2e}] "
            f"X={fmt_t(bp, 't_80_X'):>10s} Z={fmt_t(bp, 't_80_Z'):>10s}"
        )

    betas = sorted({f"{b:.2f}" for b in th_betas.values()})
    v24b_refs = load_ref_arms(
        ROOT / "cluster_v24b_results.txt",
        r"^(v24b_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$",
        {f"{REF_RECORD_3S}__b{b}" for b in betas},
        2026112827,
    )
    v22_refs = load_ref_arms(
        ROOT / "cluster_v22_results.txt",
        r"^(v22_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$",
        {f"{t}__b{b}" for t in (REF_1S, REF_ALT_2S, REF_ALT_3S) for b in betas},
        2026112828,
    )
    all_arms = dict(arms)
    all_arms.update(v24b_refs)
    all_arms.update(v22_refs)

    print("\n=== FOUR-STEP VS SHALLOWER CODES AT MATCHED BETA (BP-OSD t_0.80 ratio) ===")
    contrasts = {}
    c_list = []
    for akey in sorted(arms):
        tag, b = akey.split("__b", 1)
        seq = specs[tag]["step_order"]
        c_list.append((f"{seq}_vs_3s_XXZ_b{b}", akey, f"{REF_RECORD_3S}__b{b}"))
        if seq == "XZXZ":
            c_list.append((f"XZXZ_vs_2s_XZ_b{b}", akey, f"{REF_ALT_2S}__b{b}"))
            c_list.append((f"XZXZ_vs_3s_XZX_b{b}", akey, f"{REF_ALT_3S}__b{b}"))
    for cname, kn, kd in c_list:
        if kn in all_arms and kd in all_arms:
            num, den = all_arms[kn]["decoders"]["bposd"], all_arms[kd]["decoders"]["bposd"]
            contrasts[cname] = {
                "bposd": indep_ratio(all_arms[kn], all_arms[kd], "bposd"),
                "uf": indep_ratio(all_arms[kn], all_arms[kd], "uf"),
                "numerator": kn,
                "denominator": kd,
                "numerator_status": num["t_80_status"],
                "denominator_status": den["t_80_status"],
            }
            rb = contrasts[cname]["bposd"]
            note = "" if (num["t_80_status"] == den["t_80_status"] == "measured") else \
                f"  ({num['t_80_status']} / {den['t_80_status']})"
            print(f"  [{cname:24s}]: {rb['ratio']:10.4g}x [{rb['ci95'][0]:.4g}, {rb['ci95'][1]:.4g}]{note}")

    print("\n=== ARRHENIUS SLOPES d ln t_0.80 / d beta BETWEEN ADJACENT MEASURED BETAS ===")
    slopes = {}
    for tag in sorted(specs):
        ks = sorted(k for k in arms if k.startswith(tag + "__b"))
        for k0, k1 in zip(ks, ks[1:]):
            a0, a1 = arms[k0]["decoders"]["bposd"], arms[k1]["decoders"]["bposd"]
            if a0["t_80_status"] != "measured" or a1["t_80_status"] != "measured":
                continue
            s = math.log(a1["t_80"] / a0["t_80"]) / (arms[k1]["beta"] - arms[k0]["beta"])
            slopes[f"{tag}__b{arms[k0]['beta']:.2f}_b{arms[k1]['beta']:.2f}"] = s
            print(f"  {tag:14s} b={arms[k0]['beta']:.2f}->{arms[k1]['beta']:.2f}: {s:.2f}")

    # Sector lifetime as a function of the coarse-to-fine protection pattern. By X <-> Z duality the
    # eight four-step classes realise all sixteen length-4 patterns once each.
    print("\n=== SECTOR t_0.80 BY PROTECTION PATTERN (P = step protects this sector, coarse -> fine) ===")
    sector_patterns = []
    for akey in sorted(all_arms):
        tag, b = akey.split("__b", 1)
        order = specs[tag]["step_order"] if tag in specs else REF_ORDERS.get(tag)
        if order is None:
            continue
        bp = all_arms[akey]["decoders"]["bposd"]
        for sec in ("X", "Z"):
            sector_patterns.append({
                "pattern": protection_pattern(order, sec),
                "depth": len(order),
                "beta": float(b),
                "arm": akey,
                "sector": f"{sec}_err",
                "N": specs[tag]["N"] if tag in specs else REF_N[tag],
                "t_80": bp[f"t_80_{sec}"],
                "status": bp[f"t_80_{sec}_status"],
            })
    for b in betas:
        rows = sorted((r for r in sector_patterns if f"{r['beta']:.2f}" == b), key=lambda r: (r["depth"], r["pattern"]))
        print(f"  beta={b}: " + "  ".join(
            f"{r['pattern']}={'' if r['status'] == 'measured' else ('<=' if r['status'].startswith('upper') else '>=')}{r['t_80']:.1e}"
            for r in rows))

    clean_arms = {k: {kk: vv for kk, vv in v.items() if not kk.startswith("_")} for k, v in arms.items()}
    with open(OUT_JSON, "w") as f:
        json.dump({
            "errors": errors,
            "specs": specs,
            "arms": clean_arms,
            "contrasts": contrasts,
            "sector_patterns": sector_patterns,
            "arrhenius_slopes": slopes,
        }, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
parse_v39_bdl.py
Zero-trust parser and 10,000-resample bootstrap analyzer for Campaign V39
(`cluster_v39_results.txt` + `v39_code_specs.json`), covering:

  - Exp 1  : Multi-step self-correcting scaling (k = 0..4) across planar & closed-torus BDL.
  - Exp 2a : Seed X_(0) ablation (planar vs g=1 ht4 vs g=2,3 multi-handle).
  - Exp 2b : Refinement, ribs, percolation cliff, & Z^3 vs O(1)-range R^3 (J=1).
  - Exp 2c : RG Decoder Showdown (`rg_strict`, `rg_relaxed`, `uf`, `bposd`) in threshold & KMC.
  - Exp 2d : Doubling schedule (s*, XZX vs ZZX, biased baths (beta_X, beta_Z)).
  - Exp 2e : Wave 2 compact BDL-derived candidates across alpha in {0.00, 0.25, 0.50, 1.00}.

Outputs `parsed_v39_bdl.json`.
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from parse_v31_multiaxis import survival_crossing_t
from parse_v38_principles import (
    clean_sector_horizon,
    deduplicate_sector_trials_v38,
    parse_paired_rows_v38,
)

IN_TXT = ROOT / "cluster_v39_results.txt"
SPECS_JSON = ROOT / "v39_code_specs.json"
OUT_JSON = ROOT / "parsed_v39_bdl.json"


def compute_biased_baths_v39(grouped_a0, specs, rng):
    """Evaluate two-temperature t_0.80(beta_X, beta_Z) pairing on V39 schedule/bias tags."""
    bias_tags = [
        t for t in sorted(specs)
        if any(p in t for p in (
            "v39_ht4_1s_X4r2", "v39_ht4_1s_Z4r2",
            "v39_ht4_L2r1_froz_s2", "v39_ht4_L2r1_froz_s3",
            "v39_ht4_3s_Z2_Z2_X2", "v39_ht4_2s_Z3r2_X2",
        )) or specs[t].get("group", "").startswith("Exp2e")
    ]
    betas = [4.5, 5.0, 5.5, 6.0, 6.5, 7.0]
    biased = {}
    for tg in bias_tags:
        sp = specs[tg]
        N, K = sp["N"], sp["K"]
        for bX in betas:
            for bZ in betas:
                if (tg, bX) not in grouped_a0 or (tg, bZ) not in grouped_a0:
                    continue
                sx = grouped_a0[(tg, bX)].get("X_err")
                sz = grouped_a0[(tg, bZ)].get("Z_err")
                if not sx or not sz:
                    continue
                tx_recs, _ = deduplicate_sector_trials_v38(sx)
                tz_recs, _ = deduplicate_sector_trials_v38(sz)
                bp = parse_paired_rows_v38(tx_recs, tz_recs, "bposd", rng, n_boot=10000)
                uf = parse_paired_rows_v38(tx_recs, tz_recs, "uf", rng, n_boot=2000)
                key = f"{tg}__bX{bX:.1f}__bZ{bZ:.1f}"
                biased[key] = {
                    "tag": tg,
                    "N": N,
                    "K": K,
                    "bX": bX,
                    "bZ": bZ,
                    "bposd": bp,
                    "uf": uf,
                }
    return biased


def parse_all():
    specs = json.load(open(SPECS_JSON))
    rng = np.random.default_rng(20261129)

    grouped_wa = defaultdict(lambda: {"X_err": [], "Z_err": []})
    rg_threshold = {}
    rg_kmc = {}
    n_errors = 0
    capped_total = 0
    n_records = 0

    with open(IN_TXT, "r") as f:
        for line in f:
            line = line.strip()
            if not line or "TASK_ID=" not in line:
                continue
            n_records += 1
            toks = {}
            for tok in line.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    toks[k] = v
            tid = toks["TASK_ID"]
            mode = toks["MODE"]
            if "ERROR" in line or "FATAL" in line:
                n_errors += 1
                continue

            parts = tid.split("__")
            tag_sec = parts[1]
            if tag_sec.endswith("_X_err"):
                tag, sec = tag_sec[:-6], "X_err"
            elif tag_sec.endswith("_Z_err"):
                tag, sec = tag_sec[:-6], "Z_err"
            else:
                raise ValueError(f"Unexpected tag_sec in {tid}")

            if mode in ("paired_readout", "paired_readout_walpha"):
                alpha = 0.00 if mode == "paired_readout" else round(float(toks["alpha"]), 4)
                beta = round(float(toks["beta"]), 4)
                soff = int(toks["seed_off"])
                capped_total += int(toks["capped"])
                g0, g1, ng = toks["grid"].split(":")
                t_grid = np.logspace(float(g0), float(g1), int(ng)).tolist()
                grouped_wa[(tag, round(alpha, 2), beta)][sec].append((
                    soff,
                    {
                        "t_grid": t_grid,
                        "capped": int(toks["capped"]),
                        "uf": toks["bits_uf"].split(","),
                        "cool": toks["bits_cool"].split(","),
                        "hier": toks["bits_hier"].split(","),
                        "bposd": toks["bits_bposd"].split(","),
                    },
                ))
            elif mode == "rg_threshold":
                dec = toks["dec"]
                p = round(float(toks["p"]), 4)
                pl = float(toks["P_L"])
                sem = float(toks["sem"])
                tr = int(toks["trials"])
                rg_threshold[f"{tag}_{sec}__d{dec}__p{p:.3f}"] = {
                    "tag": tag,
                    "sector": sec,
                    "dec": dec,
                    "p": p,
                    "N": int(toks["N"]),
                    "trials": tr,
                    "P_L": pl,
                    "sem": sem,
                }
            elif mode == "rg_kmc":
                dec = toks["dec"]
                beta = round(float(toks["beta"]), 3)
                cap = int(toks["capped"])
                capped_total += cap
                rg_kmc[f"{tag}_{sec}__d{dec}__b{beta:.2f}"] = {
                    "tag": tag,
                    "sector": sec,
                    "dec": dec,
                    "beta": beta,
                    "N": int(toks["N"]),
                    "trials": int(toks["trials"]),
                    "mean_t": float(toks["mean_t"]),
                    "sem_t": float(toks["sem_t"]),
                    "median_t": float(toks["median_t"]),
                    "mean_flips": float(toks["mean_flips"]),
                    "capped": cap,
                }

    arms_walpha = {}
    grouped_a0 = {}
    uncrossed_arms = []

    for (tag, alpha, beta), sec_dict in sorted(grouped_wa.items()):
        if not sec_dict["X_err"] or not sec_dict["Z_err"]:
            print(f"  [warn] Incomplete sectors for {tag} a={alpha:.2f} b={beta:.3f}")
            n_errors += 1
            continue
        tx_recs, dx_raw = deduplicate_sector_trials_v38(sec_dict["X_err"])
        tz_recs, dz_raw = deduplicate_sector_trials_v38(sec_dict["Z_err"])
        if abs(alpha) < 1e-9:
            grouped_a0[(tag, beta)] = sec_dict
        cap_x = sum(c["capped"] for c in dx_raw.values())
        cap_z = sum(c["capped"] for c in dz_raw.values())
        decs = {}
        for dec in ("uf", "cool", "hier", "bposd"):
            nb = 10000 if dec in ("bposd", "uf") else 2000
            decs[dec] = parse_paired_rows_v38(tx_recs, tz_recs, dec, rng, n_boot=nb)

        sp = specs[tag]
        arm_key = f"{tag}__a{alpha:.2f}__b{beta:.3f}"
        arm_obj = {
            "tag": tag,
            "group": sp["group"],
            "alpha": alpha,
            "beta": beta,
            "N": sp["N"],
            "K": sp["K"],
            "N_per_K": sp["N_per_K"],
            "max_wX": sp["max_wX"],
            "max_wZ": sp["max_wZ"],
            "w_bar": sp["w_bar"],
            "min_dX": sp["min_dX"],
            "min_dZ": sp["min_dZ"],
            "mean_JX": sp["mean_JX"],
            "mean_JZ": sp["mean_JZ"],
            "R_max": sp.get("R_max"),
            "max_occ_unit_cube": sp.get("max_occ_unit_cube"),
            "t_grid": decs["bposd"]["t_grid"],
            "capped_X": cap_x,
            "capped_Z": cap_z,
            "unfailed_cap_X": decs["bposd"]["unfailed_cap_X"],
            "unfailed_cap_Z": decs["bposd"]["unfailed_cap_Z"],
            "decoders": decs,
        }
        arms_walpha[arm_key] = arm_obj
        if not decs["bposd"]["t_80_crossed"]:
            uncrossed_arms.append(arm_key)

    arms_j1 = {f"{a['tag']}__b{a['beta']:.3f}": a for a in arms_walpha.values() if abs(a["alpha"] - 0.00) < 1e-6}
    arms_w025 = {f"{a['tag']}__b{a['beta']:.3f}": a for a in arms_walpha.values() if abs(a["alpha"] - 0.25) < 1e-6}
    arms_w050 = {f"{a['tag']}__b{a['beta']:.3f}": a for a in arms_walpha.values() if abs(a["alpha"] - 0.50) < 1e-6}
    arms_wnorm = {f"{a['tag']}__b{a['beta']:.3f}": a for a in arms_walpha.values() if abs(a["alpha"] - 1.00) < 1e-6}

    biased = compute_biased_baths_v39(grouped_a0, specs, rng)

    print(
        f"Parsed V39: {n_records} records | {len(arms_walpha)} (alpha,beta) arms "
        f"[a=0:{len(arms_j1)}, a=0.25:{len(arms_w025)}, a=0.5:{len(arms_w050)}, a=1.0:{len(arms_wnorm)}], "
        f"{len(rg_threshold)} rg_threshold, {len(rg_kmc)} rg_kmc, {len(biased)} biased_baths | "
        f"errors={n_errors}, uncrossed={len(uncrossed_arms)}"
    )

    out_obj = {
        "n_records": n_records,
        "n_errors": n_errors,
        "capped_total": capped_total,
        "uncrossed_arms": uncrossed_arms,
        "specs": specs,
        "arms_walpha": arms_walpha,
        "arms_j1": arms_j1,
        "arms_w025": arms_w025,
        "arms_w050": arms_w050,
        "arms_wnorm": arms_wnorm,
        "rg_threshold": rg_threshold,
        "rg_kmc": rg_kmc,
        "biased_baths": biased,
    }
    with open(OUT_JSON, "w") as out_f:
        json.dump(out_obj, out_f, indent=2)
    print(f"Saved {OUT_JSON}")


if __name__ == "__main__":
    parse_all()

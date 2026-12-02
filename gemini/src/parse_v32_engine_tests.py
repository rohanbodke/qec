#!/usr/bin/env python3
"""
parse_v32_engine_tests.py
Checks of `kmc_engine_v32_fast.cpp` against the V19 sampler and against committed V31 numbers.
Outputs `parsed_v32_engine_tests.json`.

Input: `cluster_v32_results.txt`, one line `task_id | <engine line>` per engine output line
(`cluster_v9/slurm_v32_engine_tests.sh`; a directory of its per-call files is also accepted).

A. Sampler tests, task ids `v32_<arm>__<sampler>__o<offset>`, 104 trajectories per call.
   `lockstep` is the V19 sampler; `fast` and `fast_nopair` draw other trajectories of the same
   process, so each is compared with `lockstep`:
     1. Recovery curves. At every grid time, the fraction of trajectories a decoder reads out
        correctly, for BP-OSD and UF. Two-proportion z score per grid time (only where the pooled
        fraction is not 0 or 1). Arms run with the stopping rule are compared up to the earliest
        stop among their calls.
     2. `t_0.80` of both decoders with a bootstrap interval, and the ratio to `lockstep`
        (independent bootstrap).
     3. Per-call averages for arms without the rule: flips per trajectory, share of time at zero
        syndrome, mean number of violated checks. Mean and standard error over calls, z score of
        the difference.

B. End to end, task ids `v32_e2e_<code tag>_{X,Z}_err__b<beta>__<mode>`: whole arms of 64 + 64
   trajectories with the V31 grids and flip budgets. The code's lifetime is evaluated as in
   `parse_v21_3d_local.py` (BP-OSD, product of the two pass fractions, `S` and `C` read as
   failures) and set next to the V31 number in `parsed_v31_balanced_three_step.json`, which came
   from other trajectories of the same process. An error type's own lifetime is `measured` if its
   curve crosses 0.80 by real failures and a lower bound if the call stopped (or the flip budget
   ran out) first.

Standard library only (the test nodes have no numpy). Arguments: results file or directory,
output JSON.
"""

from collections import defaultdict
import json
import math
from pathlib import Path
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
RESULTS = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "cluster_v32_results.txt"
V31_JSON = ROOT / "parsed_v31_balanced_three_step.json"
OUT_JSON = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "parsed_v32_engine_tests.json"
SAMPLERS = ("lockstep", "fast", "fast_nopair")
DECS = ("bposd", "uf")
ALL_DECS = ("uf", "cool", "hier", "bposd")
V31_LOG = ROOT / "cluster_v31_results.txt"
PASS = ("1", "2")
B = 400


def crossing_time_log(x_grid, p_curve, thresh=0.80):
    """As in `parse_v21_3d_local.py`."""
    for g in range(len(x_grid)):
        if p_curve[g] < thresh:
            if g == 0:
                return float(x_grid[0]), True
            p0, p1 = float(p_curve[g - 1]), float(p_curve[g])
            if p0 <= p1:
                return float(x_grid[g]), True
            frac = (p0 - thresh) / (p0 - p1)
            lg0, lg1 = math.log10(x_grid[g - 1]), math.log10(x_grid[g])
            return float(10.0 ** (lg0 + frac * (lg1 - lg0))), True
    return float(x_grid[-1]), False


def iter_lines(src):
    """(task id, engine line) pairs from the concatenated file, or from a directory of per-call files."""
    if src.is_dir():
        for f in sorted(src.glob("*.txt")):
            for i, line in enumerate(x for x in f.read_text().splitlines() if x.strip()):
                yield "v32_" + f.stem + (f"#{i}" if i else ""), line
    else:
        for line in src.read_text().splitlines():
            if " | " in line:
                tid, body = line.split(" | ", 1)
                yield tid.strip(), body


def read_call(line):
    kv = dict(x.split("=", 1) for x in line.split()[1:] if "=" in x)
    lg0, lg1, ng = kv["grid"].split(":")
    ng = int(ng)
    grid = [10.0 ** (float(lg0) + (float(lg1) - float(lg0)) * g / (ng - 1)) for g in range(ng)]
    tE = {int(k): float(v) for k, v in json.loads(kv["tE"])} if "tE" in kv else {}
    tot = sum(tE.values())
    return {
        "label": line.split()[0], "grid": grid, "trials": int(kv["trials"]), "seed_off": int(kv["seed_off"]),
        "mean_flips": float(kv["mean_flips"]), "capped": int(kv["capped"]), "stopped_at": int(kv.get("stopped_at", -1)),
        "bits": {d: kv[f"bits_{d}"].split(",") for d in ALL_DECS},
        "zero_syndrome_share": tE.get(0, 0.0) / tot if tot else float("nan"),
        "mean_E": sum(k * v for k, v in tE.items()) / tot if tot else float("nan"),
        "nulls": int(kv.get("nulls", 0)), "events": int(kv.get("events", 0)),
        "wall_s": float(kv["wall_s"]) if "wall_s" in kv else None,
        "threads": int(kv["threads"]) if "threads" in kv else None,
    }


def committed_v31_bits():
    """(tag, sector, beta) -> {decoder: 64 strings in trajectory order} from the committed V31 log."""
    out = defaultdict(dict)
    if not V31_LOG.exists():
        return {}
    for line in V31_LOG.read_text().splitlines():
        m = re.match(r"^(v31_\S+)_([XZ])_err__b([0-9.]+)__o(\d+) \| \S+ (.*)$", line)
        if not m:
            continue
        kv = dict(x.split("=", 1) for x in m.group(5).split() if "=" in x)
        out[(m.group(1), m.group(2), m.group(3))][int(m.group(4))] = {d: kv[f"bits_{d}"].split(",") for d in ALL_DECS}
    return {k: {d: [b for off in sorted(v) for b in v[off][d]] for d in ALL_DECS} for k, v in out.items()}


def mean_sem(v):
    n = len(v)
    m = sum(v) / n
    if n < 2:
        return m, float("nan")
    return m, math.sqrt(sum((x - m) ** 2 for x in v) / (n - 1) / n)


def boot_t80(rows, grid, rng):
    """`rows`: one 0/1 list per trajectory. Point estimate and B bootstrap draws of t_0.80."""
    n, ng = len(rows), len(grid)
    point = crossing_time_log(grid, [sum(r[g] for r in rows) / n for g in range(ng)])
    draws = []
    for _ in range(B):
        col = [0] * ng
        for i in rng.choices(range(n), k=n):
            r = rows[i]
            for g in range(ng):
                col[g] += r[g]
        draws.append(crossing_time_log(grid, [c / n for c in col])[0])
    draws.sort()
    return point, draws


def pct(sorted_v, q):
    return sorted_v[min(len(sorted_v) - 1, max(0, int(round(q / 100.0 * (len(sorted_v) - 1)))))]


def end_to_end(e2e, rng):
    """Whole arms: the code's BP-OSD lifetime from the product of the two pass fractions."""
    v31 = json.loads(V31_JSON.read_text()) if V31_JSON.exists() else {}
    committed = committed_v31_bits()
    out = {}
    for key in sorted(e2e):
        tag, beta, mode = key
        if set(e2e[key]) != {"X", "Z"}:
            continue
        cx, cz = e2e[key]["X"], e2e[key]["Z"]
        grid, ng, n = cx["grid"], len(cx["grid"]), cx["trials"]
        rows, bound, same = {}, {}, {}
        for sct, c in (("X", cx), ("Z", cz)):
            b = c["bits"]["bposd"]
            rows[sct] = [[1 if ch in PASS else 0 for ch in r] for r in b]
            # the same curve with unsimulated grid times counted as survivors
            hi = [sum(1 for r in b if r[g] in PASS or r[g] in "CS") / len(b) for g in range(ng)]
            lo = [sum(r[g] for r in rows[sct]) / len(b) for g in range(ng)]
            g80 = next((g for g in range(ng) if lo[g] < 0.80), None)
            if g80 is None:
                bound[sct] = (grid[-1], "lower_bound_grid_end")
            elif hi[g80] >= 0.80:      # the crossing is produced by grid times that were not simulated:
                bound[sct] = (grid[max(0, g80 - 1)], "lower_bound_not_simulated")   # last time still at 0.80
            else:
                bound[sct] = (crossing_time_log(grid, lo)[0], "measured")
            ref = committed.get((tag, sct, beta))
            if ref and mode in ("lockstep_joint", "paired"):
                upto = c["stopped_at"] + 1 if c["stopped_at"] >= 0 else ng
                same[sct] = all(len(ref[d]) == len(c["bits"][d]) and
                                all(x[:upto] == y[:upto] for x, y in zip(ref[d], c["bits"][d])) for d in ALL_DECS)
        px = [sum(r[g] for r in rows["X"]) / n for g in range(ng)]
        pz = [sum(r[g] for r in rows["Z"]) / n for g in range(ng)]
        t80, crossed = crossing_time_log(grid, [a * b for a, b in zip(px, pz)])
        draws = []
        for _ in range(4 * B):
            ax, az = [0] * ng, [0] * ng
            for i in rng.choices(range(n), k=n):
                for g in range(ng):
                    ax[g] += rows["X"][i][g]
            for i in rng.choices(range(n), k=n):
                for g in range(ng):
                    az[g] += rows["Z"][i][g]
            draws.append(crossing_time_log(grid, [a * b / (n * n) for a, b in zip(ax, az)])[0])
        draws.sort()
        calls = {(c["wall_s"], c["threads"]) for c in (cx, cz)} if cx["wall_s"] is not None else set()
        if mode.endswith("single") or mode == "paired":
            calls = [(c["wall_s"], c["threads"]) for c in (cx, cz)] if cx["wall_s"] is not None else []
        o = out[f"{tag}__b{beta}__{mode}"] = {
            "trajectories": [cx["trials"], cz["trials"]], "stopped_at": [cx["stopped_at"], cz["stopped_at"]],
            "mean_flips": [cx["mean_flips"], cz["mean_flips"]], "capped": [cx["capped"], cz["capped"]],
            "flips": cx["mean_flips"] * cx["trials"] + cz["mean_flips"] * cz["trials"],
            "wall_s": sum(w for w, _ in calls) if calls else None,
            "core_hours": sum(w * t for w, t in calls) / 3600.0 if calls else None,
            "t_80": t80, "t_80_crossed": crossed, "t_80_ci95": [pct(draws, 2.5), pct(draws, 97.5)],
            "t_80_X": bound["X"][0], "t_80_X_status": bound["X"][1],
            "t_80_Z": bound["Z"][0], "t_80_Z_status": bound["Z"][1],
            "same_as_committed_v31_up_to_stop": same or None,
            "p_Q": [a * b for a, b in zip(px, pz)],
        }
        d = v31.get("arms", {}).get(f"{tag}__b{beta}", {}).get("decoders", {}).get("bposd")
        o["v31"] = {k: d[k] for k in ("t_80", "t_80_ci95", "t_80_status", "t_80_X", "t_80_X_status",
                                      "t_80_Z", "t_80_Z_status")} if d else None
    return out


def main():
    calls = defaultdict(lambda: defaultdict(list))
    e2e = defaultdict(dict)
    for tid, line in iter_lines(RESULTS):
        m = re.match(r"^v32_e2e_(.+)_([XZ])_err__b([0-9.]+)__(\w+?)(?:#\d+)?$", tid)
        if m:
            e2e[(m.group(1), m.group(3), m.group(4))][m.group(2)] = read_call(line)
            continue
        m = re.match(r"^v32_(.+)__(lockstep|fast|fast_nopair)__o(\d+)$", tid)
        if m:
            calls[m.group(1)][m.group(2)].append(read_call(line))
    rng = random.Random(2026120237)
    out, all_z = {}, []
    for arm in sorted(calls):
        per = calls[arm]
        if "lockstep" not in per:
            continue
        grid = per["lockstep"][0]["grid"]
        ng = len(grid)
        stops = [c["stopped_at"] for s in per for c in per[s] if c["stopped_at"] >= 0]
        g_cmp = (min(stops) + 1) if stops else ng          # grid times every call simulated
        o = out[arm] = {"grid_points": ng, "compared_grid_points": g_cmp, "samplers": {}, "against_lockstep": {}}
        rows, t80 = {}, {}
        for s in SAMPLERS:
            if s not in per:
                continue
            cs = sorted(per[s], key=lambda c: c["seed_off"])
            rows[s] = {d: [[1 if ch in PASS else 0 for ch in b[:g_cmp]] for c in cs for b in c["bits"][d]] for d in DECS}
            n = len(rows[s]["bposd"])
            so = o["samplers"][s] = {"calls": len(cs), "trajectories": n, "capped": sum(c["capped"] for c in cs),
                                     "stopped_at": [c["stopped_at"] for c in cs]}
            for d in DECS:
                (pt, crossed), draws = boot_t80(rows[s][d], grid[:g_cmp], rng)
                t80[(s, d)] = (pt, draws)
                so[f"t80_{d}"] = pt
                so[f"t80_{d}_crossed"] = crossed
                so[f"t80_{d}_ci95"] = [pct(draws, 2.5), pct(draws, 97.5)]
                so[f"pass_{d}"] = [sum(r[g] for r in rows[s][d]) for g in range(g_cmp)]
            for key in ("mean_flips", "zero_syndrome_share", "mean_E"):
                m, se = mean_sem([c[key] for c in cs])
                so[key], so[key + "_sem"] = m, se
            so["null_event_share"] = sum(c["nulls"] for c in cs) / max(1, sum(c["events"] for c in cs))
        ref = o["samplers"]["lockstep"]
        for s in SAMPLERS[1:]:
            if s not in rows:
                continue
            so = o["samplers"][s]
            cmp_ = o["against_lockstep"][s] = {}
            for d in DECS:
                zs = []
                n1, n2 = ref["trajectories"], so["trajectories"]
                for g in range(g_cmp):
                    k1, k2 = ref[f"pass_{d}"][g], so[f"pass_{d}"][g]
                    p = (k1 + k2) / (n1 + n2)
                    if 0.0 < p < 1.0:
                        zs.append((k2 / n2 - k1 / n1) / math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)))
                all_z.extend(zs)
                cmp_[f"curve_z_{d}"] = zs
                cmp_[f"curve_max_abs_z_{d}"] = max((abs(z) for z in zs), default=0.0)
                (a, _), da = t80[(s, d)]
                (b, _), db = t80[("lockstep", d)]
                ratios = sorted(x / y for x, y in zip(da, random.Random(7).sample(db, len(db))))
                cmp_[f"t80_ratio_{d}"] = a / b
                cmp_[f"t80_ratio_{d}_ci95"] = [pct(ratios, 2.5), pct(ratios, 97.5)]
            if not stops:
                for key in ("mean_flips", "zero_syndrome_share", "mean_E"):
                    se = math.hypot(ref[key + "_sem"], so[key + "_sem"])
                    cmp_[f"{key}_z"] = (so[key] - ref[key]) / se if se and not math.isnan(se) else None

    print("=== RECOVERY CURVES AND LIFETIMES AGAINST THE V19 SAMPLER (lockstep) ===")
    for arm, o in out.items():
        ref = o["samplers"]["lockstep"]
        print(f"  {arm}: lockstep n={ref['trajectories']} t80 bposd={ref['t80_bposd']:.4g} "
              f"[{ref['t80_bposd_ci95'][0]:.4g}, {ref['t80_bposd_ci95'][1]:.4g}] uf={ref['t80_uf']:.4g}  "
              f"(compared on {o['compared_grid_points']} of {o['grid_points']} grid times)")
        for s, c in o["against_lockstep"].items():
            so = o["samplers"][s]
            extra = ""
            if "mean_flips_z" in c and c["mean_flips_z"] is not None:
                extra = (f"  per-call z: flips {c['mean_flips_z']:+.2f}, zero-syndrome share {c['zero_syndrome_share_z']:+.2f}, "
                         f"mean E {c['mean_E_z']:+.2f}")
            print(f"      {s:12s} n={so['trajectories']} t80 ratio bposd {c['t80_ratio_bposd']:.3f} "
                  f"[{c['t80_ratio_bposd_ci95'][0]:.3f}, {c['t80_ratio_bposd_ci95'][1]:.3f}] "
                  f"uf {c['t80_ratio_uf']:.3f} [{c['t80_ratio_uf_ci95'][0]:.3f}, {c['t80_ratio_uf_ci95'][1]:.3f}]  "
                  f"curve max|z| bposd {c['curve_max_abs_z_bposd']:.2f} uf {c['curve_max_abs_z_uf']:.2f}{extra}")
    summary = {}
    if all_z:
        n = len(all_z)
        summary = {"curve_z_scores": n, "share_abs_z_above_2": sum(abs(z) > 2 for z in all_z) / n,
                   "share_abs_z_above_3": sum(abs(z) > 3 for z in all_z) / n, "max_abs_z": max(abs(z) for z in all_z),
                   "mean_z": sum(all_z) / n, "rms_z": math.sqrt(sum(z * z for z in all_z) / n)}
        print(f"\n  all {n} curve z scores: mean {summary['mean_z']:+.3f}, rms {summary['rms_z']:.3f}, "
              f"|z| > 2: {100 * summary['share_abs_z_above_2']:.1f}% (4.6% expected), "
              f"|z| > 3: {100 * summary['share_abs_z_above_3']:.2f}% (0.27% expected), max {summary['max_abs_z']:.2f}")
    whole = end_to_end(e2e, rng)
    if whole:
        print("\n=== WHOLE ARMS, 64 + 64 TRAJECTORIES, BP-OSD ===")
        for name, o in whole.items():
            ref = o["v31"]
            ref_s = (f"V31 {ref['t_80']:.3g} [{ref['t_80_ci95'][0]:.3g}, {ref['t_80_ci95'][1]:.3g}]" if ref else "V31 not found")
            cost = f"{o['wall_s']:.1f} s wall, {o['core_hours']:.3g} core-h" if o["wall_s"] is not None else "no timing"
            same = o["same_as_committed_v31_up_to_stop"]
            same_s = f"  committed V31 bits up to the stop: {same}" if same else ""
            print(f"  {name}: t80 {o['t_80']:.3g} [{o['t_80_ci95'][0]:.3g}, {o['t_80_ci95'][1]:.3g}]  {ref_s}\n"
                  f"      X {o['t_80_X']:.3g} ({o['t_80_X_status']}), Z {o['t_80_Z']:.3g} ({o['t_80_Z_status']}), "
                  f"stopped at {o['stopped_at']}, flips {o['flips']:.3g}, {cost}{same_s}")
            last = max(o["stopped_at"]) if max(o["stopped_at"]) >= 0 else len(o["p_Q"]) - 1
            print("      p_X * p_Z up to the stop: " + " ".join(f"{v:.2f}" for v in o["p_Q"][max(0, last - 9):last + 1]))
    with open(OUT_JSON, "w") as f:
        json.dump({"bootstrap_draws": B, "arms": out, "summary": summary, "end_to_end": whole}, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

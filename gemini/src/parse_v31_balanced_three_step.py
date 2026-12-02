#!/usr/bin/env python3
"""
parse_v31_balanced_three_step.py
Zero-trust parser and 10,000-draw bootstrap analyzer for Campaign V31 (three welding steps chosen
for balance between the two error types). Outputs `parsed_v31_balanced_three_step.json`.

  1. Lifetimes (`t_0.80`, same estimator and bound statuses as V21-V30), total and per error type,
     of the four three-step weldings `<A>_<B>_Z3r2` with A, B in {X3r1, X3r2}, of the two-step
     weldings `<B>_Z3r2` and the one-step weldings `<B>` below them, unmodified (`base`) and with
     both loop families (`S2`), at beta = 2.5, 2.75, 3.0, 3.25.
  2. Reference arms. The two-step weldings at beta = 3.0 and 3.25 were measured in V28, the best
     two-step welding `X4r3_Z3r2` in V28 and V29, and the three-step welding `X4r3_X4r3_Z3r2` in
     V29. Their numbers are copied from `parsed_v28_welding_scan.json` and
     `parsed_v29_three_step.json`; the two logs are re-read only to redraw the bootstrap that the
     ratios need, and the point estimates of that re-read must equal the copied ones.
  3. Reproduction: the first loop task of each sector of the two-step codes at beta = 3.0 repeats
     a V28 task, and the first two of the two-bridge three-step loop code repeat V27's tasks of
     `3s_X2_X2_Z2_S2`; all must give the same lines.
  4. Balance (X-error over Z-error lifetime, with an interval) and ratios with independent-bootstrap
     intervals: each three-step code over the two-step code below it, over the best two-step
     welding and over the V29 three-step code; slopes; trace statistics of the traced tasks.

Needs numpy. Run `parse_v28_welding_scan.py` and `parse_v29_three_step.py` first.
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

from parse_v21_3d_local import DECS, PASS_CHARS, crossing_time_log, eval_thermal_arm, indep_ratio, parse_kv
from parse_v27_redundancy_tests import bits_part, trace_stats

V31_RAW = ROOT / "cluster_v31_results.txt"
V31_SPECS = ROOT / "v31_code_specs.json"
V27_RAW = ROOT / "cluster_v27_results.txt"
V28_RAW = ROOT / "cluster_v28_results.txt"
V28_JSON = ROOT / "parsed_v28_welding_scan.json"
V29_RAW = ROOT / "cluster_v29_results.txt"
V29_JSON = ROOT / "parsed_v29_three_step.json"
OUT_JSON = ROOT / "parsed_v31_balanced_three_step.json"

XS = ("X3r1", "X3r2")
ONE = [f"1s_{b}" for b in XS]
TWO = [f"2s_{b}_Z3r2" for b in XS]
THREE = [f"3s_{a}_{b}_Z3r2" for a in XS for b in XS]
LADDER = ONE + TWO + THREE
CANDIDATE = "3s_X3r2_X3r1_Z3r2"       # named in the builder before any task ran
BEST_TWO = "2s_X4r3_Z3r2"             # best L >= 3 two-step welding of V28
V29_THREE = "3s_X4r3_X4r3_Z3r2"
REFERENCE = [BEST_TWO, V29_THREE]
V27_TWIN = {"v31_3s_X3r2_X3r2_Z3r2_S2": "v27_3s_X2_X2_Z2_S2", "v31_3s_X3r2_X3r2_Z3r2_base": "v27_3s_X2_X2_Z2_base"}
BETAS = ("2.50", "2.75", "3.00", "3.25")
V28_BETAS = ("3.00", "3.25")
B = 10000


def parent(name):
    """The code one step shallower: a three-step code without its coarsest step, a two-step code
    without its fine Z-type step (the ladders of V27 and V29)."""
    n, rest = name.split("_", 1)
    if n == "3s":
        return f"2s_{rest.split('_', 1)[1]}"
    return f"1s_{rest.split('_', 1)[0]}" if n == "2s" else None


def load_log(path, prefix):
    """Trajectories, grids, traces and raw bodies of the PAIRED_ / TRACED_READOUT lines of one log
    (as in `parse_v29_three_step.py`, for V27, V28, V29 and V31 task ids)."""
    trajs, grids, betas, traces, bodies, errors = defaultdict(dict), {}, {}, defaultdict(list), {}, []
    with open(path) as f:
        for raw in f:
            line = raw.strip()
            if not line or "|" not in line:
                continue
            tid, body = [x.strip() for x in line.split("|", 1)]
            if not tid.startswith(prefix):
                continue
            if body.startswith("ERROR") or body == "TIMEOUT":
                errors.append((tid, body[:200]))
                continue
            traced = body.startswith("TRACED_READOUT")
            if not traced and not body.startswith("PAIRED_READOUT"):
                errors.append((tid, "UNKNOWN_LINE"))
                continue
            m = re.match(r"^(v(?:27|28|29|31)_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$", tid)
            if not m:
                errors.append((tid, "UNPARSED_TH"))
                continue
            tag, sec, b_s, off_s = m.groups()
            head, _, tr = body.partition(" trace=")
            kv = parse_kv(head)
            akey = f"{tag}__b{b_s}"
            if grids.setdefault(akey, kv["grid"]) != kv["grid"]:
                errors.append((tid, "GRID_MISMATCH"))
                continue
            betas[akey] = float(b_s)
            split_d = {d: kv[f"bits_{d}"].split(",") for d in DECS}
            for i in range(len(split_d["uf"])):
                trajs[(akey, sec)][int(off_s) + i] = {d: split_d[d][i] for d in DECS}
            if traced:
                traces[(akey, sec)].append((split_d["bposd"], json.loads(tr)))
            bodies[tid] = body
    return trajs, grids, betas, traces, bodies, errors


def status_pre(st):
    return {"measured": "", "upper_bound_grid_start": "<="}.get(st, ">=")


def sector_draws(tmap, t_grid, rng):
    """Bootstrap draws of one error type's BP-OSD `t_0.80` (whole trajectories resampled)."""
    keys = sorted(tmap)
    ng = len(t_grid)
    P = np.array([[1.0 if ch in PASS_CHARS else 0.0 for ch in tmap[k]["bposd"][:ng]] for k in keys])
    idx = rng.integers(0, len(keys), size=(B, len(keys)))
    curves = P[idx].mean(axis=1)
    return np.array([crossing_time_log(t_grid, curves[b], 0.80)[0] for b in range(B)])


def reread(trajs, grids, keys, published, rng, source):
    """Re-evaluates committed arms for their bootstrap draws; the point estimates have to be the published ones."""
    refs, ref_draws = {}, {}
    for akey in sorted(keys):
        xm, zm = trajs[(akey, "X_err")], trajs[(akey, "Z_err")]
        ev = eval_thermal_arm(xm, zm, grids[akey], rng, B=B)
        old = published[akey]
        for d in ("bposd", "uf"):
            for k in ("t_80", "t_80_status", "t_80_X", "t_80_Z", "t_80_X_status", "t_80_Z_status"):
                assert ev["decoders"][d][k] == old["decoders"][d][k], f"{akey}: {d} {k} differs from {source}"
        ev.update(_x=xm, _z=zm)
        ref_draws[akey] = ev
        refs[akey] = old
    return refs, ref_draws


def main():
    with open(V31_SPECS) as f:
        specs = json.load(f)
    with open(V28_JSON) as f:
        v28 = json.load(f)
    with open(V29_JSON) as f:
        v29 = json.load(f)

    trajs, grids, betas, traces, bodies, errors = load_log(V31_RAW, "v31_")
    print(f"Loaded V31 results: {len(grids)} arms, {len(bodies)} tasks (errors={len(errors)})")
    for e in errors[:10]:
        print("  ERR:", e)

    # ---- 3. repeated V28 and V27 tasks must reproduce the committed lines -----------------------
    t28, g28, _, _, bodies28, _ = load_log(V28_RAW, "v28_2s_X")
    _, _, _, _, bodies27, _ = load_log(V27_RAW, "v27_3s_X2_X2_Z2_")
    repro = {"tasks": 0, "identical_bits": 0, "traced_pairs": 0, "identical_traces": 0, "mismatches": [],
             "v28_tasks": 0, "v27_tasks": 0}
    for tid, body in sorted(bodies.items()):
        tag = tid.split("_X_err__")[0].split("_Z_err__")[0]
        if tag.startswith("v31_2s_"):
            old, src = bodies28.get(tid.replace("v31_", "v28_", 1)), "v28_tasks"
        elif tag in V27_TWIN:
            old, src = bodies27.get(tid.replace(tag, V27_TWIN[tag])), "v27_tasks"
        else:
            continue
        if old is None:
            continue
        repro["tasks"] += 1
        repro[src] += 1
        if bits_part(old) == bits_part(body):
            repro["identical_bits"] += 1
        else:
            repro["mismatches"].append(tid)
        if old.startswith("TRACED_READOUT") and body.startswith("TRACED_READOUT"):
            repro["traced_pairs"] += 1
            repro["identical_traces"] += old == body
    print(f"\n=== V28 / V27 TASKS REPEATED UNDER A V31 NAME: {repro['identical_bits']}/{repro['tasks']} carry the same bits "
          f"({repro['v28_tasks']} of V28, {repro['v27_tasks']} of V27); "
          f"{repro['identical_traces']}/{repro['traced_pairs']} traced lines identical in full ===")
    for mm in repro["mismatches"][:10]:
        print("  MISMATCH:", mm)
    # The repeated two-step tasks are a check, not data: those arms are V28's. (The repeated tasks
    # of the two-bridge three-step code are half of its 64 + 64 arm and stay.)
    for akey in [a for a in grids if a.startswith("v31_2s_") and a.rsplit("__b", 1)[1] in V28_BETAS]:
        for sec in ("X_err", "Z_err"):
            trajs.pop((akey, sec), None)
            traces.pop((akey, sec), None)
        del grids[akey]

    # ---- 1. lifetimes ---------------------------------------------------------------------------
    rng = np.random.default_rng(2026120233)
    arms = {}
    for akey in sorted(grids):
        tag = akey.split("__b", 1)[0]
        xm, zm = trajs.get((akey, "X_err"), {}), trajs.get((akey, "Z_err"), {})
        if not xm or not zm:
            continue
        ev = eval_thermal_arm(xm, zm, grids[akey], rng, B=B)
        sp = specs[tag]
        ev.update(tag=tag, N=sp["N"], K=sp["K"], beta=betas[akey], grid=grids[akey], _x=xm, _z=zm)
        arms[akey] = ev

    # ---- 2. reference arms of V28 and V29 -------------------------------------------------------
    want28 = [a for a in g28 if a.rsplit("__b", 1)[1] in V28_BETAS
              and a.split("__b")[0][len("v28_"):].rsplit("_", 1)[0] in TWO + [BEST_TWO]]
    refs28, draws28 = reread(t28, g28, want28, v28["arms"], np.random.default_rng(2026120234), V28_JSON.name)
    t29, g29, _, _, _, _ = load_log(V29_RAW, "v29_")
    want29 = [a for a in g29 if a in v29["arms"] and a.split("__b")[0][len("v29_"):].rsplit("_", 1)[0] in REFERENCE]
    refs29, draws29 = reread(t29, g29, want29, v29["arms"], np.random.default_rng(2026120235), V29_JSON.name)
    refs, ref_draws = {**refs28, **refs29}, {**draws28, **draws29}
    print(f"\n  {len(refs28)} V28 arms and {len(refs29)} V29 arms re-read: point estimates and statuses equal the published ones")

    def arm_key(name, var, b):
        k = f"v31_{name}_{var}__b{b}"
        if k in arms:
            return k, "v31"
        for pre in ("v29_", "v28_"):
            k = f"{pre}{name}_{var}__b{b}"
            if k in refs:
                return k, "ref"
        return None, None

    published = lambda k, src: (arms if src == "v31" else refs)[k]
    draws = lambda k, src: arms[k] if src == "v31" else ref_draws[k]
    ALL = LADDER + REFERENCE

    def spec_of(name, var):
        for sp_set, pre in ((specs, "v31_"), (v29["specs"], "v29_"), (v28["specs"], "v28_")):
            if f"{pre}{name}_{var}" in sp_set:
                return sp_set[f"{pre}{name}_{var}"]
        raise KeyError(f"{name}_{var}")

    # per-error-type bootstrap (after every arm has its total, so the streams above do not depend on it)
    rng_sec = np.random.default_rng(2026120236)
    for name in ALL:
        for var in ("S2", "base"):
            for b in BETAS:
                k, src = arm_key(name, var, b)
                if not k:
                    continue
                a = draws(k, src)
                tg = np.array(a["t_grid"])
                a["_b_X"], a["_b_Z"] = sector_draws(a["_x"], tg, rng_sec), sector_draws(a["_z"], tg, rng_sec)

    def nucleation_rate(sp, beta, sec):
        """Rate of single errors out of the zero-syndrome state (heat-bath rate at the qubit's degree)."""
        deg = sp["deg_hist_Z" if sec == "X" else "deg_hist_X"]
        return sum(n / (1.0 + math.exp(beta * int(d))) for d, n in deg.items())

    print("\n=== CHECK BUDGET ===")
    budget = {}
    for name in ALL:
        for var in ("base", "S2"):
            sp = spec_of(name, var)
            budget[f"{name}_{var}"] = o = {
                "N": sp["N"], "K": sp["K"], "steps": int(name[0]), "rank_HX": sp.get("rank_HX"), "rank_HZ": sp.get("rank_HZ"),
                "prep": sp.get("prep", "dense"), "checks_per_qubit": sp["checks_per_qubit"],
                "mean_degree": 0.5 * (sp["mean_dX"] + sp["mean_dZ"]), "min_degree": [sp["min_dX"], sp["min_dZ"]],
                "max_degree": max(sp["max_dX"], sp["max_dZ"]), "max_weight": [sp["max_wX"], sp["max_wZ"]],
                "L_blk": sp["L_blk"], "dim_F": sp["dim_F"],
            }
            print(f"  {name + '_' + var:26s}: N={o['N']:7d} K={o['K']} checks/qubit={o['checks_per_qubit']:.3f} "
                  f"mean degree={o['mean_degree']:.2f} min degree {o['min_degree']} max {o['max_degree']} w_max={o['max_weight']} "
                  f"dim_F={o['dim_F']:.3f} ({o['prep']} prep)")

    print("\n=== BP-OSD t_0.80 (>= / <= mark bounds); X and Z are the two error types ===")
    table = {}
    for b in BETAS:
        row = {}
        for name in ALL:
            for var in ("base", "S2"):
                k, src = arm_key(name, var, b)
                if not k:
                    continue
                a, dr = published(k, src), draws(k, src)
                bp, sp = a["decoders"]["bposd"], spec_of(name, var)
                xz = dr["_b_X"] / np.maximum(1e-30, dr["_b_Z"])
                row[f"{name}_{var}"] = {
                    "arm": k, "source": k[:3], "t_80": bp["t_80"], "status": bp["t_80_status"], "ci95": bp["t_80_ci95"],
                    "t_80_X": bp["t_80_X"], "t_80_X_status": bp["t_80_X_status"],
                    "t_80_X_ci95": [float(np.percentile(dr["_b_X"], q)) for q in (2.5, 97.5)],
                    "t_80_Z": bp["t_80_Z"], "t_80_Z_status": bp["t_80_Z_status"],
                    "t_80_Z_ci95": [float(np.percentile(dr["_b_Z"], q)) for q in (2.5, 97.5)],
                    "X_over_Z": bp["t_80_X"] / bp["t_80_Z"],
                    "X_over_Z_ci95": [float(np.percentile(xz, q)) for q in (2.5, 97.5)],
                    "t_80_uf": a["decoders"]["uf"]["t_80"], "n": [a["n_X"], a["n_Z"]],
                    "capped_pre_t80": [a["capped_pre_t80_X"], a["capped_pre_t80_Z"]],
                    "nucleations_in_t_80": bp["t_80"] * (nucleation_rate(sp, float(b), "X") + nucleation_rate(sp, float(b), "Z")),
                }
        table[b] = row
    for var in ("S2", "base"):
        print(f"  --- {var} ---")
        for b in BETAS:
            for name in ALL:
                r = table[b].get(f"{name}_{var}")
                if not r:
                    continue
                print(f"  beta={b} {name:18s} N={budget[name + '_' + var]['N']:7d} [{r['source']}] "
                      f"{status_pre(r['status'])}{r['t_80']:.3g} [{r['ci95'][0]:.3g}, {r['ci95'][1]:.3g}]  "
                      f"X={status_pre(r['t_80_X_status'])}{r['t_80_X']:.3g}  Z={status_pre(r['t_80_Z_status'])}{r['t_80_Z']:.3g}  "
                      f"X/Z={r['X_over_Z']:.3g} [{r['X_over_Z_ci95'][0]:.3g}, {r['X_over_Z_ci95'][1]:.3g}]  "
                      f"n={r['n']} capped before crossing={r['capped_pre_t80']}")

    print("\n=== BALANCE OF THE THREE-STEP LOOP CODES: X-error over Z-error lifetime ===")
    for name in THREE + [V29_THREE]:
        cells = []
        for b in BETAS:
            r = table[b].get(f"{name}_S2")
            if r:
                bound = "" if r["t_80_X_status"] == r["t_80_Z_status"] == "measured" else "*"
                cells.append(f"{b}: {r['X_over_Z']:.3g}{bound}")
        print(f"  {name:20s} " + "   ".join(cells) + ("   <- candidate" if name == CANDIDATE else ""))
    print("  (* one of the two lifetimes is a bound)")

    print("\n=== RATIOS AT MATCHED BETA (BP-OSD, independent bootstrap) ===")
    contrasts = {}

    def contrast(cname, num, den):
        (kn, sn), (kd, sd) = num, den
        if not kn or not kd:
            return
        pn, pd = published(kn, sn)["decoders"]["bposd"], published(kd, sd)["decoders"]["bposd"]
        dn, dd = draws(kn, sn), draws(kd, sd)
        c = {"bposd": indep_ratio(dn, dd, "bposd"), "uf": indep_ratio(dn, dd, "uf"),
             "numerator": kn, "denominator": kd, "numerator_status": pn["t_80_status"], "denominator_status": pd["t_80_status"]}
        for s in ("X", "Z"):
            br = dn[f"_b_{s}"] / np.maximum(1e-30, dd[f"_b_{s}"])
            c[f"bposd_{s}"] = {"ratio": pn[f"t_80_{s}"] / pd[f"t_80_{s}"],
                               "ci95": [float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))],
                               "numerator_status": pn[f"t_80_{s}_status"], "denominator_status": pd[f"t_80_{s}_status"]}
        contrasts[cname] = c
        note = "" if c["numerator_status"] == c["denominator_status"] == "measured" else f"  ({c['numerator_status']} / {c['denominator_status']})"

        def one(s):
            r = c[f"bposd_{s}"]
            pre = status_pre(r["numerator_status"]) if r["denominator_status"] == "measured" else "(bound in denominator) "
            return f"{s}: {pre}{r['ratio']:.3g}x [{r['ci95'][0]:.3g}, {r['ci95'][1]:.3g}]"

        sec = "  ".join(one(s) for s in ("X", "Z"))
        print(f"  [{cname:48s}]: {c['bposd']['ratio']:9.4g}x [{c['bposd']['ci95'][0]:.4g}, {c['bposd']['ci95'][1]:.4g}]{note}   {sec}")

    for var in ("S2", "base"):               # one more step, same temperature
        for name in TWO + THREE:
            for b in BETAS:
                contrast(f"{name}_{var}_vs_{parent(name)}_{var}_b{b}", arm_key(name, var, b), arm_key(parent(name), var, b))
    for name in THREE:                       # against the best two-step welding and the V29 three-step code
        for b in BETAS:
            contrast(f"{name}_S2_vs_{BEST_TWO}_S2_b{b}", arm_key(name, "S2", b), arm_key(BEST_TWO, "S2", b))
            contrast(f"{name}_S2_vs_{V29_THREE}_S2_b{b}", arm_key(name, "S2", b), arm_key(V29_THREE, "S2", b))
    for name in LADDER:                      # loops against no loops on the same code
        for b in BETAS:
            contrast(f"{name}_S2_vs_base_b{b}", arm_key(name, "S2", b), arm_key(name, "base", b))

    print("\n=== ARRHENIUS SLOPES d ln t_0.80 / d beta BETWEEN ADJACENT MEASURED BETAS ===")
    slopes = {}
    for name in LADDER:
        for var in ("S2", "base"):
            for key in ("t_80", "t_80_X", "t_80_Z"):
                st = "status" if key == "t_80" else f"{key}_status"
                pts = sorted((float(b), table[b][f"{name}_{var}"][key]) for b in BETAS
                             if f"{name}_{var}" in table[b] and table[b][f"{name}_{var}"][st] == "measured")
                row = []
                for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
                    slopes[f"{name}_{var}_{key}_b{b0:.2f}_b{b1:.2f}"] = s = math.log(t1 / t0) / (b1 - b0)
                    row.append(f"{b0:.2f}->{b1:.2f}: {s:.2f}")
                if len(pts) > 2:
                    slopes[f"{name}_{var}_{key}_b{pts[0][0]:.2f}_b{pts[-1][0]:.2f}"] = s = math.log(pts[-1][1] / pts[0][1]) / (pts[-1][0] - pts[0][0])
                    row.append(f"overall: {s:.2f}")
                if row and var == "S2":
                    print(f"  {name + '_' + var:26s} {key:7s} " + "   ".join(row))

    # ---- 4. traces ------------------------------------------------------------------------------
    print("\n=== TRACES (traced loop tasks only; per error type) ===")
    trace_out = {}
    for (akey, sec), recs in sorted(traces.items()):
        tag = akey.split("__b", 1)[0]
        st = trace_stats(recs, specs[tag], betas[akey], grids[akey], sec)
        trace_out[f"{akey}__{sec}"] = st
        ff = st["first_bposd_failure"]
        print(
            f"  {akey:36s} {sec[0]}: zero-syn {st['zero_syndrome_time_fraction']:.4f} <E>={st['mean_energy']:7.2f} "
            f"nuc/time={st['nucleation_rate']:.3g} exc={st['excursions']} log={st['logical_excursions']}"
            + (f" | before 1st BP fail: Emax {ff['median_peak_energy_before_last_pass']}-{ff['median_peak_energy_before_first_fail']}"
               f" nuc {ff['median_nucleations_before_last_pass']}-{ff['median_nucleations_before_first_fail']}"
               if ff["trajectories_failing_in_grid"] else "")
        )

    clean = lambda v: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
    with open(OUT_JSON, "w") as f:
        json.dump({
            "errors": errors,
            "specs": specs,
            "candidate": CANDIDATE,
            "budget": budget,
            "reproduction": repro,
            "arms": {k: clean(v) for k, v in arms.items()},
            "reference_arms": refs,
            "table_bposd": table,
            "contrasts": contrasts,
            "arrhenius_slopes": slopes,
            "traces": trace_out,
        }, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

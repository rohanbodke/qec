#!/usr/bin/env python3
"""
parse_v28_welding_scan.py
Zero-trust parser and 10,000-draw bootstrap analyzer for Campaign V28 (the star loops of V27 on
fifteen two-step torus weldings). Outputs `parsed_v28_welding_scan.json`.

  1. Lifetimes (`t_0.80`, same estimator and bound statuses as V21-V27) of every welding
     unmodified (`base`) and with both loop families (`S2`) at beta = 3.0, 3.25, 3.5.
  2. Reference arms. `X5r4_Z3r1` with loops, its unmodified code at beta = 3.0 and 3.5, and Haah's
     Cubic Code with and without paired cube checks were measured in V27. Their numbers are copied
     from `parsed_v27_redundancy_tests.json`; the V27 log is re-read only to redraw the bootstrap
     that the ratios need, and the point estimates of that re-read must equal the copied ones.
  3. Reproduction: `X3r2_Z3r2` is the code V27 ran as `2s_X2_Z2`, so the V28 tasks that repeat
     V27's arguments must carry the same `bits_*` strings.
  4. Ratios with independent-bootstrap intervals (loops over no loops, each welding over the V27
     welding, each welding over Haah with two and three paired cube sets, one first or second step
     over another, staggered over straight junctions), slopes, and the trace statistics of the
     traced loop tasks.

Needs numpy.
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

from parse_v21_3d_local import DECS, eval_thermal_arm, indep_ratio, parse_kv
from parse_v27_redundancy_tests import bits_part, fmt_t, trace_stats

V28_RAW = ROOT / "cluster_v28_results.txt"
V28_SPECS = ROOT / "v28_code_specs.json"
V27_RAW = ROOT / "cluster_v27_results.txt"
V27_JSON = ROOT / "parsed_v27_redundancy_tests.json"
OUT_JSON = ROOT / "parsed_v28_welding_scan.json"

FIRST = ("X3r1", "X3r2", "X4r3", "X5r4")
SECOND = ("Z2r1", "Z3r1", "Z3r2")
GRID = [f"{a}_{b}" for a in FIRST for b in SECOND]
STAGGERED = ["X3jog1_Z3jog1", "X3r2_Z3jog1", "X4r3_Z3jog1"]
WELDINGS = GRID + STAGGERED
BETAS = ("3.00", "3.25", "3.50")
REF = "X5r4_Z3r1"                       # the V27 welding
V27_REF = "v27_2s_X5r4_Z3r1_"
HAAH = [f"haah{L}{h}" for L in (17, 7) for h in ("", "_H1", "_H2", "_H2c", "_H3c", "_H4c")]


def haah_tag(kind):
    """`haah17_H2c` -> `v27_haah_L17_H2c`."""
    m = re.match(r"haah(\d+)(.*)$", kind)
    return f"v27_haah_L{m.group(1)}{m.group(2)}"


V27_TWIN = {"v28_2s_X3r2_Z3r2_S2": "v27_2s_X2_Z2_S2", "v28_2s_X3r2_Z3r2_base": "v27_2s_X2_Z2_base"}


def load_log(path, prefix):
    """Trajectories, grids, traces and raw bodies of the PAIRED_ / TRACED_READOUT lines of one log."""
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
            m = re.match(r"^(v2[78]_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$", tid)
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


def main():
    with open(V28_SPECS) as f:
        specs = json.load(f)
    with open(V27_JSON) as f:
        v27 = json.load(f)

    trajs, grids, betas, traces, bodies, errors = load_log(V28_RAW, "v28_")
    print(f"Loaded V28 results: {len(grids)} arms, {len(bodies)} tasks (errors={len(errors)})")
    for e in errors[:10]:
        print("  ERR:", e)

    # ---- 3. the V27 code under its V28 name must reproduce the V27 lines ------------------------
    t27, g27, _, _, bodies27, _ = load_log(V27_RAW, "v27_")
    repro = {"tasks": 0, "identical_bits": 0, "traced_pairs": 0, "identical_traces": 0, "mismatches": []}
    for tid, body in sorted(bodies.items()):
        tag = re.match(r"^(v28_.+)_(?:X_err|Z_err)__", tid).group(1)
        if tag not in V27_TWIN:
            continue
        old = bodies27.get(tid.replace(tag, V27_TWIN[tag]))
        if old is None:
            continue
        repro["tasks"] += 1
        if bits_part(old) == bits_part(body):
            repro["identical_bits"] += 1
        else:
            repro["mismatches"].append(tid)
        if old.startswith("TRACED_READOUT") and body.startswith("TRACED_READOUT"):
            repro["traced_pairs"] += 1
            repro["identical_traces"] += old == body
    print(f"\n=== V27 TASKS REPEATED UNDER THE V28 NAME: {repro['identical_bits']}/{repro['tasks']} carry the same bits; "
          f"{repro['identical_traces']}/{repro['traced_pairs']} traced lines identical in full ===")
    for mm in repro["mismatches"][:10]:
        print("  MISMATCH:", mm)

    # ---- 1. lifetimes ---------------------------------------------------------------------------
    rng = np.random.default_rng(2026113028)
    arms = {}
    for akey in sorted(grids):
        tag = akey.split("__b", 1)[0]
        xm, zm = trajs.get((akey, "X_err"), {}), trajs.get((akey, "Z_err"), {})
        if not xm or not zm:
            continue
        ev = eval_thermal_arm(xm, zm, grids[akey], rng, B=10000)
        sp = specs[tag]
        ev.update(tag=tag, N=sp["N"], K=sp["K"], beta=betas[akey], grid=grids[akey])
        arms[akey] = ev
        bp = ev["decoders"]["bposd"]
        print(
            f"  {akey:34s}: n=({ev['n_X']},{ev['n_Z']}) pre=({ev['capped_pre_t80_X']},{ev['capped_pre_t80_Z']}) "
            f"| UF={fmt_t(ev['decoders']['uf']):>10s} | BP Q={fmt_t(bp):>10s} [{bp['t_80_ci95'][0]:.2e}, {bp['t_80_ci95'][1]:.2e}] "
            f"X={fmt_t(bp, 't_80_X'):>10s} Z={fmt_t(bp, 't_80_Z'):>10s}"
        )

    # ---- 2. reference arms measured in V27 ------------------------------------------------------
    v27_arms = {**v27["arms"], **v27["reference_arms"]}
    want = [f"{V27_REF}{v}__b{b}" for v in ("S2", "base") for b in BETAS]
    want += [f"{haah_tag(k)}__b{b}" for k in HAAH for b in BETAS]
    rng_ref = np.random.default_rng(2026113029)
    refs, ref_draws = {}, {}
    for akey in sorted(a for a in want if a in g27):
        xm, zm = t27.get((akey, "X_err"), {}), t27.get((akey, "Z_err"), {})
        ev = eval_thermal_arm(xm, zm, g27[akey], rng_ref, B=10000)
        old = v27_arms[akey]
        for d in ("bposd", "uf"):
            for k in ("t_80", "t_80_status", "t_80_X", "t_80_Z", "t_80_X_status", "t_80_Z_status"):
                assert ev["decoders"][d][k] == old["decoders"][d][k], f"{akey}: {d} {k} differs from parsed_v27"
        ref_draws[akey] = ev                    # bootstrap draws for ratios
        refs[akey] = old                        # numbers as published in parsed_v27
    print(f"\n  {len(refs)} V27 arms re-read: point estimates and statuses equal those in {V27_JSON.name}")

    def arm_key(kind, var, b):
        """`kind` is a welding name or a Haah kind; returns the arm key and where it comes from."""
        if kind in WELDINGS:
            k = f"v28_2s_{kind}_{var}__b{b}"
            if k in arms:
                return k, "v28"
            k = f"{V27_REF}{var}__b{b}"
            return (k, "v27") if kind == REF and k in refs else (None, None)
        k = f"{haah_tag(kind)}__b{b}"
        return (k, "v27") if k in refs else (None, None)

    def published(k, src):
        return (arms if src == "v28" else refs)[k]

    def draws(k, src):
        return arms[k] if src == "v28" else ref_draws[k]

    def spec_of(kind, var):
        if kind in WELDINGS:
            return specs[f"v28_2s_{kind}_{var}"]
        return v27["specs"][haah_tag(kind)]

    print("\n=== CHECK BUDGET ===")
    budget = {}
    for w in WELDINGS:
        for var in ("base", "S2"):
            sp = spec_of(w, var)
            budget[f"{w}_{var}"] = o = {
                "N": sp["N"], "K": sp["K"], "checks_per_qubit": sp["checks_per_qubit"],
                "mean_degree": 0.5 * (sp["mean_dX"] + sp["mean_dZ"]), "min_degree": [sp["min_dX"], sp["min_dZ"]],
                "max_degree": max(sp["max_dX"], sp["max_dZ"]), "max_weight": max(sp["max_wX"], sp["max_wZ"]),
                "new_welding": sp.get("new_welding", False), "prior_tag": sp.get("base"),
            }
            print(f"  {w + '_' + var:20s}: N={o['N']:6d} checks/qubit={o['checks_per_qubit']:.3f} mean degree={o['mean_degree']:.2f} "
                  f"min degree {o['min_degree']} max {o['max_degree']} w_max={o['max_weight']}")
    for k in HAAH:
        sp = spec_of(k, "")
        budget[k] = {"N": sp["N"], "K": sp["K"], "checks_per_qubit": sp["checks_per_qubit"],
                     "mean_degree": 0.5 * (sp["mean_dX"] + sp["mean_dZ"])}

    def nucleation_rate(sp, beta, sec):
        """Rate of single errors out of the zero-syndrome state (heat-bath rate at the qubit's degree)."""
        deg = sp["deg_hist_Z" if sec == "X" else "deg_hist_X"]
        return sum(n / (1.0 + math.exp(beta * int(d))) for d, n in deg.items())

    print("\n=== BP-OSD t_0.80 (>= / <= mark bounds); X and Z are the two error types ===")
    table = {}
    for b in BETAS:
        row = {}
        for w in WELDINGS:
            for var in ("base", "S2"):
                k, src = arm_key(w, var, b)
                if not k:
                    continue
                a = published(k, src)
                bp, sp = a["decoders"]["bposd"], spec_of(w, var)
                row[f"{w}_{var}"] = {
                    "arm": k, "source": src, "t_80": bp["t_80"], "status": bp["t_80_status"], "ci95": bp["t_80_ci95"],
                    "t_80_X": bp["t_80_X"], "t_80_X_status": bp["t_80_X_status"],
                    "t_80_Z": bp["t_80_Z"], "t_80_Z_status": bp["t_80_Z_status"],
                    "X_over_Z": bp["t_80_X"] / bp["t_80_Z"],
                    "t_80_uf": a["decoders"]["uf"]["t_80"], "n": [a["n_X"], a["n_Z"]],
                    "capped_pre_t80": [a["capped_pre_t80_X"], a["capped_pre_t80_Z"]],
                    "nucleations_in_t_80": bp["t_80"] * (nucleation_rate(sp, float(b), "X") + nucleation_rate(sp, float(b), "Z")),
                }
        for hk in HAAH:
            k, src = arm_key(hk, "", b)
            if k:
                bp = refs[k]["decoders"]["bposd"]
                row[hk] = {"arm": k, "source": src, "t_80": bp["t_80"], "status": bp["t_80_status"], "ci95": bp["t_80_ci95"]}
        table[b] = row
    for var in ("S2", "base"):
        print(f"  --- {var} ---")
        for w in WELDINGS:
            cells = []
            for b in BETAS:
                r = table[b].get(f"{w}_{var}")
                cells.append("--" if not r else
                             f"{status_pre(r['status'])}{r['t_80']:.2e} [{r['ci95'][0]:.1e},{r['ci95'][1]:.1e}] "
                             f"X={status_pre(r['t_80_X_status'])}{r['t_80_X']:.1e} Z={status_pre(r['t_80_Z_status'])}{r['t_80_Z']:.1e}")
            print(f"  {w:14s} N={budget[w + '_' + var]['N']:6d} | " + " | ".join(f"{c:58s}" for c in cells))

    print("\n=== LOOP-CODE LIFETIME ON THE 4 x 3 GRID (rows: first step, columns: second step) ===")
    for b in BETAS:
        print(f"  beta = {b}       " + "".join(f"{s:>12s}" for s in SECOND))
        for a in FIRST:
            cells = []
            for s in SECOND:
                r = table[b].get(f"{a}_{s}_S2")
                cells.append(f"{status_pre(r['status'])}{r['t_80']:.2e}" if r else "--")
            print(f"    {a:14s}" + "".join(f"{c:>12s}" for c in cells))

    print("\n=== RATIOS AT MATCHED BETA (BP-OSD, independent bootstrap) ===")
    contrasts = {}

    def contrast(cname, num, den, b):
        (kn, sn), (kd, sd) = num, den
        if not kn or not kd or cname in contrasts:
            return
        stn, std = (published(k, s)["decoders"]["bposd"]["t_80_status"] for k, s in ((kn, sn), (kd, sd)))
        contrasts[cname] = c = {
            "bposd": indep_ratio(draws(kn, sn), draws(kd, sd), "bposd"), "uf": indep_ratio(draws(kn, sn), draws(kd, sd), "uf"),
            "numerator": kn, "denominator": kd, "numerator_status": stn, "denominator_status": std,
        }
        note = "" if stn == std == "measured" else f"  ({stn} / {std})"
        print(f"  [{cname:40s}]: {c['bposd']['ratio']:10.4g}x [{c['bposd']['ci95'][0]:.4g}, {c['bposd']['ci95'][1]:.4g}]{note}")

    for w in WELDINGS:                       # loops against no loops on the same welding
        for b in BETAS:
            contrast(f"{w}_S2_vs_base_b{b}", arm_key(w, "S2", b), arm_key(w, "base", b), b)
    for w in WELDINGS:                       # each welding against the V27 welding, with and without loops
        if w == REF:
            continue
        for var in ("S2", "base"):
            for b in BETAS:
                contrast(f"{w}_{var}_vs_{REF}_{var}_b{b}", arm_key(w, var, b), arm_key(REF, var, b), b)
    for w in WELDINGS:                       # loop codes against Haah with paired cube checks
        for hk in ("haah17_H2c", "haah7_H2c", "haah17_H3c", "haah7_H3c"):
            for b in BETAS:
                contrast(f"{w}_S2_vs_{hk}_b{b}", arm_key(w, "S2", b), arm_key(hk, "", b), b)
    for s in SECOND:                         # a first step against the next weaker one, same second step
        for a0, a1 in zip(FIRST, FIRST[1:]):
            for b in BETAS:
                contrast(f"{a1}_{s}_S2_vs_{a0}_{s}_S2_b{b}", arm_key(f"{a1}_{s}", "S2", b), arm_key(f"{a0}_{s}", "S2", b), b)
    for a in FIRST:                          # the other second steps against one bridge at L = 3, same first step
        for s in ("Z2r1", "Z3r2"):
            for b in BETAS:
                contrast(f"{a}_{s}_S2_vs_{a}_Z3r1_S2_b{b}", arm_key(f"{a}_{s}", "S2", b), arm_key(f"{a}_Z3r1", "S2", b), b)
    for w, straight in (("X3jog1_Z3jog1", "X3r1_Z3r1"), ("X3r2_Z3jog1", "X3r2_Z3r1"), ("X4r3_Z3jog1", "X4r3_Z3r1")):
        for b in BETAS:                      # staggered junctions against straight ones
            contrast(f"{w}_S2_vs_{straight}_S2_b{b}", arm_key(w, "S2", b), arm_key(straight, "S2", b), b)

    print("\n=== ARRHENIUS SLOPES d ln t_0.80 / d beta BETWEEN ADJACENT MEASURED BETAS ===")
    slopes = {}
    for w in WELDINGS:
        for var in ("S2", "base"):
            pts = sorted((float(b), table[b][f"{w}_{var}"]["t_80"]) for b in BETAS
                         if f"{w}_{var}" in table[b] and table[b][f"{w}_{var}"]["status"] == "measured")
            row = []
            for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
                slopes[f"{w}_{var}_b{b0:.2f}_b{b1:.2f}"] = s = math.log(t1 / t0) / (b1 - b0)
                row.append(f"{b0:.2f}->{b1:.2f}: {s:.2f}")
            if len(pts) == 3:
                slopes[f"{w}_{var}_b{pts[0][0]:.2f}_b{pts[2][0]:.2f}"] = s = math.log(pts[2][1] / pts[0][1]) / (pts[2][0] - pts[0][0])
                row.append(f"overall: {s:.2f}")
            if row:
                print(f"  {w + '_' + var:20s} " + "   ".join(row))

    # ---- 4. traces ------------------------------------------------------------------------------
    print("\n=== TRACES (traced loop tasks only; per error type) ===")
    trace_out = {}
    for (akey, sec), recs in sorted(traces.items()):
        tag = akey.split("__b", 1)[0]
        st = trace_stats(recs, specs[tag], betas[akey], grids[akey], sec)
        trace_out[f"{akey}__{sec}"] = st
        ff = st["first_bposd_failure"]
        print(
            f"  {akey:34s} {sec[0]}: zero-syn {st['zero_syndrome_time_fraction']:.4f} <E>={st['mean_energy']:7.2f} "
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

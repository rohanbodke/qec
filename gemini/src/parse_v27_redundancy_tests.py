#!/usr/bin/env python3
"""
parse_v27_redundancy_tests.py
Zero-trust parser and 10,000-draw bootstrap analyzer for Campaign V27. Outputs
`parsed_v27_redundancy_tests.json`.

  1. Lifetimes (`t_0.80`, same estimator and bound statuses as V21-V26) of the welded code
     `v24_2s_X5r4_Z3r1` with face pairs (F1-F4), star loops (SA, SB, S2, S2F1) and of Haah's Cubic
     Code (L = 7, 17) with paired cube checks (H1, H2, H2c, H3c, H4c), next to the committed
     V20 / V24 / V24b / V26 arms, which are re-evaluated here with the seeds `parse_v26` used so
     that they come out identical.
  2. Reproduction: every `TRACED_READOUT` re-run of a committed task must carry the committed
     `bits_*` strings.
  3. Trace statistics per arm and sector (from the traced tasks only): time at zero syndrome, mean
     energy, nucleations, excursions, logical excursions and their peak energy and weight, and the
     energy and nucleation count reached before the BP-OSD decoder first fails.

Needs numpy. The V27 log holds two kinds of line; both carry the four `bits_*` fields.
"""

from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from parse_v21_3d_local import DECS, PASS_CHARS, eval_thermal_arm, indep_ratio, parse_kv
from parse_v24_degree3_balanced import load_ref_arms

V27_RAW = ROOT / "cluster_v27_results.txt"
V27_SPECS = ROOT / "v27_code_specs.json"
V26_JSON = ROOT / "parsed_v26_degree4_sheets.json"
OUT_JSON = ROOT / "parsed_v27_redundancy_tests.json"

W = "v27_2s_X5r4_Z3r1_"
BETAS = ("2.50", "2.75", "3.00", "3.25", "3.50", "3.75", "4.00", "4.50", "5.00", "5.50", "6.00", "6.50", "7.00")
V26_BETAS = ("4.00", "4.25", "4.50", "5.00", "5.50", "6.00", "6.50", "7.00")       # as in parse_v26
WELDED = ("base", "F1", "F2", "F3", "F4", "SA", "SB", "S2", "S2F1")
HAAH = ("", "_H1", "_H2", "_H2c", "_H3c", "_H4c")
SIZES = ("1s_X2", "2s_X2_Z2", "3s_X2_X2_Z2")                      # pure-L = 3 two-bridge torus codes
LADDER = [f"{n}_{v}" for v in ("base", "S2") for n in SIZES]
KINDS = list(WELDED) + [f"haah{L}{h}" for L in (17, 7) for h in HAAH] + LADDER


def rerun_source(tag, sec, b_s, off):
    """(file, task id) of the committed task that a traced V27 task re-runs, or None."""
    b = float(b_s)
    if tag in (W + "F1", W + "F2") and b >= 4.0:
        return "cluster_v26_results.txt", f"v26_2s_X5r4_Z3r1_{tag[len(W):]}_{sec}__b{b_s}__o{off}"
    if tag == W + "base":
        if b == 4.0:
            return "cluster_v26_results.txt", f"v26_2s_X5r4_Z3r1_base_{sec}__b{b_s}__o{off}"
        if b in (5.0, 6.0, 6.5):
            return "cluster_v24_results.txt", f"v24_2s_X5r4_Z3r1_{sec}__b{b_s}__o{off}"
        if b == 7.0:
            return "cluster_v24b_results.txt", f"v24b_ref_2s_X5r4_Z3r1_{sec}__b{b_s}__o{off}"
    if tag == "v27_haah_L17" and b in (4.5, 5.0):
        return "cluster_v26_results.txt", f"v26_haah_L17_{sec}__b{b_s}__o{off}"
    if tag in ("v27_haah_L17", "v27_haah_L7") and b >= 4.0:      # V20 ids carry offset = seed_off - 1
        return "cluster_v20_results.txt", f"v20__v20{tag[3:]}_{sec}__br{b_s}__b{b:.5f}__o{off - 1}"
    return None


def kind_of(tag):
    if tag.startswith(W):
        return tag[len(W):]
    m = re.match(r"v2[067]_haah_L(\d+)(_H\w+)?$", tag)
    return f"haah{m.group(1)}{m.group(2) or ''}"


def fmt_t(d, key="t_80"):
    st = d[f"{key}_status"]
    pre = {"measured": "", "upper_bound_grid_start": "<="}.get(st, ">=")
    return f"{pre}{d[key]:.2e}"


def bits_part(body):
    """The fields shared by PAIRED_READOUT and TRACED_READOUT lines, as one string."""
    return body.split(" ", 1)[1].split(" trace=", 1)[0]


def trace_stats(recs, spec, beta, grid_spec, sec):
    """Statistics of the traced tasks of one arm and sector. `recs`: list of (bits_bposd list, trace dict)."""
    lg0, lg1, ng = grid_spec.split(":")
    lg0, lg1, ng = float(lg0), float(lg1), int(ng)
    grid = [10.0 ** (lg0 + (lg1 - lg0) * g / max(1, ng - 1)) for g in range(ng)]
    agg = defaultdict(Counter)
    trajs, bits = [], []
    for b, tr in recs:
        for k, pairs in tr["agg"].items():
            for a, v in pairs:
                agg[k][a] += v
        trajs += tr["traj"]
        bits += b
    tt = sum(t["tt"] for t in trajs)
    nn = sum(t["nn"] for t in trajs)
    nx = sum(t["nx"] for t in trajs)
    nl = sum(t["nl"] for t in trajs)
    te = agg["TE"]
    pl = Counter()
    for t in trajs:
        for a, v in t["PL"]:
            pl[a] += v
    # A single X (Z) error violates the H_Z (H_X) checks on its qubit: energy = that degree.
    deg = spec["deg_hist_Z" if sec == "X_err" else "deg_hist_X"]
    rate_pred = sum(n / (1.0 + math.exp(beta * int(d))) for d, n in deg.items())

    def hist_stats(c):
        n = sum(c.values())
        if not n:
            return None
        ks = sorted(c)
        cum, med = 0, ks[-1]
        for k in ks:
            cum += c[k]
            if 2 * cum >= n:
                med = k
                break
        return {"n": n, "min": ks[0], "median": med, "max": ks[-1], "mean": sum(k * v for k, v in c.items()) / n}

    # Before the first BP-OSD failure: the last passing grid time g* - 1 and the failing one g*.
    pre = {"E_max_low": [], "E_max_high": [], "nuc_low": [], "nuc_high": [], "E_at_fail": [], "corr_w_last_pass": []}
    n_fail = 0
    for b, t in zip(bits, trajs):
        gs = next((g for g, ch in enumerate(b) if ch not in PASS_CHARS), None)
        if gs is None or b[gs] == "C":
            continue
        n_fail += 1
        emax = lambda tlim: max([e for e, tm in zip(t["mE"], t["mt"]) if tm <= tlim], default=0)
        full = len(t["mE"]) < 32 or t["mt"][-1] > grid[gs]       # the stored maxima reach past grid[gs]
        if full:
            pre["E_max_high"].append(emax(grid[gs]))
            pre["E_max_low"].append(emax(grid[gs - 1]) if gs > 0 else 0)
        pre["nuc_high"].append(t["gn"][gs])
        pre["nuc_low"].append(t["gn"][gs - 1] if gs > 0 else 0)
        pre["E_at_fail"].append(t["gE"][gs])
        if gs > 0:
            pre["corr_w_last_pass"].append(max(t["gC"][gs - 1], 0))
    med = lambda v: float(np.median(v)) if v else None
    return {
        "trajectories": len(trajs),
        "time_total": tt,
        "zero_syndrome_time_fraction": sum(t["tv"] for t in trajs) / tt,
        "mean_energy": sum(a * v for a, v in te.items()) / tt,
        "nucleations": nn,
        "nucleation_rate": nn / tt,
        "nucleation_rate_from_zero_syndrome": rate_pred,
        "excursions": nx,
        "logical_excursions": nl,
        "logical_per_nucleation": nl / nn if nn else None,
        "logical_excursion_peak_energy": hist_stats(pl),
        "logical_excursion_final_weight": hist_stats(agg["WEL"]),
        "logical_excursion_peak_weight": hist_stats(agg["WPL"]),
        "trivial_excursion_peak_energy": hist_stats(agg["PK"] - pl),
        "trivial_excursion_final_weight_top": dict(sorted(agg["WET"].most_common(6))),
        "min_single_error_energy": min(map(int, deg)),
        "first_bposd_failure": {
            "trajectories_failing_in_grid": n_fail,
            "median_peak_energy_before_last_pass": med(pre["E_max_low"]),
            "median_peak_energy_before_first_fail": med(pre["E_max_high"]),
            "median_nucleations_before_last_pass": med(pre["nuc_low"]),
            "median_nucleations_before_first_fail": med(pre["nuc_high"]),
            "median_energy_at_first_fail": med(pre["E_at_fail"]),
            "median_bposd_correction_weight_at_last_pass": med(pre["corr_w_last_pass"]),
        },
    }


def main():
    with open(V27_SPECS) as f:
        specs = json.load(f)

    th_trajs = defaultdict(dict)
    th_grids, th_betas, errors = {}, {}, []
    traces = defaultdict(list)
    reruns = defaultdict(list)          # akey -> [(tid, source file, source id, bits part)]
    with open(V27_RAW) as f:
        for raw in f:
            line = raw.strip()
            if not line or "|" not in line:
                continue
            tid, body = [x.strip() for x in line.split("|", 1)]
            if body.startswith("ERROR") or body == "TIMEOUT":
                errors.append((tid, body[:200]))
                continue
            traced = body.startswith("TRACED_READOUT")
            if not traced and not body.startswith("PAIRED_READOUT"):
                errors.append((tid, "UNKNOWN_LINE"))
                continue
            m = re.match(r"^(v27_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$", tid)
            if not m:
                errors.append((tid, "UNPARSED_TH"))
                continue
            tag, sec, b_s, off_s = m.groups()
            off = int(off_s)
            head, _, tr = body.partition(" trace=")
            kv = parse_kv(head)
            akey = f"{tag}__b{b_s}"
            if th_grids.setdefault(akey, kv["grid"]) != kv["grid"]:
                errors.append((tid, "GRID_MISMATCH"))
                continue
            th_betas[akey] = float(b_s)
            split_d = {d: kv[f"bits_{d}"].split(",") for d in DECS}
            for i in range(len(split_d["uf"])):
                th_trajs[(akey, sec)][off + i] = {d: split_d[d][i] for d in DECS}
            if traced:
                traces[(akey, sec)].append((split_d["bposd"], json.loads(tr)))
            src = rerun_source(tag, sec, b_s, off)
            if src:
                reruns[akey].append((tid, src[0], src[1], bits_part(body)))

    print(f"Loaded V27 results: {len(th_grids)} arms (errors={len(errors)})")
    for e in errors[:10]:
        print("  ERR:", e)

    # ---- 2. re-runs of committed tasks must reproduce their bits ------------------------------
    committed = {}
    for fn in sorted({r[1] for rs in reruns.values() for r in rs}):
        with open(ROOT / fn) as f:
            for raw in f:
                if "|" in raw:
                    tid, body = [x.strip() for x in raw.split("|", 1)]
                    if body.startswith("PAIRED_READOUT"):
                        committed[(fn, tid)] = bits_part(body)
    repro = {"tasks": 0, "identical": 0, "mismatches": []}
    for akey, rs in sorted(reruns.items()):
        for tid, fn, src_id, bits in rs:
            repro["tasks"] += 1
            if committed.get((fn, src_id)) == bits:
                repro["identical"] += 1
            else:
                repro["mismatches"].append([tid, fn, src_id, "missing" if (fn, src_id) not in committed else "differs"])
    print(f"\n=== RE-RUNS OF COMMITTED TASKS: {repro['identical']}/{repro['tasks']} reproduce the committed line byte for byte ===")
    for mm in repro["mismatches"][:10]:
        print("  MISMATCH:", mm)

    # ---- 1. lifetimes ---------------------------------------------------------------------------
    rng = np.random.default_rng(2026112930)
    arms = {}
    for akey in sorted(th_grids.keys()):
        if akey in reruns:              # subsets of committed arms: evaluated from the full logs below
            continue
        tag, _ = akey.split("__b", 1)
        xm, zm = th_trajs.get((akey, "X_err"), {}), th_trajs.get((akey, "Z_err"), {})
        if not xm or not zm:
            continue
        ev = eval_thermal_arm(xm, zm, th_grids[akey], rng, B=10000)
        sp = specs[tag]
        ev.update(tag=tag, N=sp["N"], K=sp["K"], beta=th_betas[akey], grid=th_grids[akey])
        arms[akey] = ev
        bp = ev["decoders"]["bposd"]
        print(
            f"  {akey:30s}: n=({ev['n_X']},{ev['n_Z']}) pre=({ev['capped_pre_t80_X']},{ev['capped_pre_t80_Z']}) "
            f"| UF={fmt_t(ev['decoders']['uf']):>10s} | BP Q={fmt_t(bp):>10s} [{bp['t_80_ci95'][0]:.2e}, {bp['t_80_ci95'][1]:.2e}] "
            f"X={fmt_t(bp, 't_80_X'):>10s} Z={fmt_t(bp, 't_80_Z'):>10s}"
        )

    # Committed arms, with the calls of parse_v26 (same files, targets, seeds, order -> same numbers)
    refs = {}
    v26_keys = set()
    with open(ROOT / "cluster_v26_results.txt") as f:
        for raw in f:
            m = re.match(r"^(v26_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+) \| PAIRED_READOUT", raw)
            if m:
                v26_keys.add(f"{m.group(1)}__b{m.group(3)}")
    refs.update(load_ref_arms(ROOT / "cluster_v26_results.txt", r"^(v26_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$", v26_keys, 2026112830))
    refs.update(load_ref_arms(
        ROOT / "cluster_v24_results.txt", r"^(v24_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$",
        {f"v24_2s_X5r4_Z3r1__b{b}" for b in V26_BETAS}, 2026112831,
    ))
    refs.update(load_ref_arms(
        ROOT / "cluster_v24b_results.txt", r"^(v24b_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$",
        {"v24b_ref_2s_X5r4_Z3r1__b7.00"}, 2026112832,
    ))
    refs.update(load_ref_arms(
        ROOT / "cluster_v20_results.txt", r"^v20__(v20_haah_L\d+)_(X_err|Z_err)__br([0-9.]+)__b[0-9.]+__o(\d+)$",
        {f"v20_haah_L{L}__b{b}" for L in (7, 17) for b in V26_BETAS}, 2026112833,
    ))
    if V26_JSON.exists():
        with open(V26_JSON) as f:
            old = json.load(f)
        n_same = 0
        for k, v in {**old["arms"], **old["reference_arms"]}.items():
            a, b = v["decoders"]["bposd"], refs[k]["decoders"]["bposd"]
            assert a["t_80"] == b["t_80"] and a["t_80_ci95"] == b["t_80_ci95"], f"{k}: differs from parsed_v26"
            n_same += 1
        print(f"\n  {n_same} committed arms re-evaluated: t_80 and intervals equal those in {V26_JSON.name}")
    all_arms = {**arms, **refs}

    def arm_of(kind, b):
        if kind in LADDER:
            return f"v27_{kind}__b{b}" if f"v27_{kind}__b{b}" in all_arms else None
        if kind in WELDED:
            cands = [f"{W}{kind}__b{b}", f"v26_2s_X5r4_Z3r1_{kind}__b{b}"]
            if kind == "base":
                cands += [f"v24_2s_X5r4_Z3r1__b{b}", f"v24b_ref_2s_X5r4_Z3r1__b{b}"]
        else:
            m = re.match(r"haah(\d+)(.*)$", kind)
            L, h = m.groups()
            cands = [f"v27_haah_L{L}{h}__b{b}"] + ([f"v26_haah_L{L}__b{b}", f"v20_haah_L{L}__b{b}"] if not h else [])
        return next((k for k in cands if k in all_arms), None)

    def spec_of_kind(kind):
        if kind in LADDER:
            return specs[f"v27_{kind}"]
        if kind in WELDED:
            return specs[W + kind]
        m = re.match(r"haah(\d+)(.*)$", kind)
        return specs[f"v27_haah_L{m.group(1)}{m.group(2)}"]

    print("\n=== CHECK BUDGET OF EVERY CODE ===")
    budget = {}
    for k in KINDS:
        sp = spec_of_kind(k)
        budget[k] = {
            "N": sp["N"], "K": sp["K"], "checks_per_qubit": sp["checks_per_qubit"],
            "mean_degree": 0.5 * (sp["mean_dX"] + sp["mean_dZ"]), "min_degree": min(sp["min_dX"], sp["min_dZ"]),
            "max_degree": max(sp["max_dX"], sp["max_dZ"]), "max_weight": max(sp["max_wX"], sp["max_wZ"]),
        }
        o = budget[k]
        print(f"  {k:11s}: N={o['N']:6d} checks/qubit={o['checks_per_qubit']:.3f} mean degree={o['mean_degree']:.2f} "
              f"degree {o['min_degree']}-{o['max_degree']} w_max={o['max_weight']}")

    def nucleation_rate(kind, beta, sec):
        """Rate of single errors out of the zero-syndrome state: sum over qubits of the heat-bath rate
        at an energy cost equal to the qubit's degree in the checks that detect the error."""
        deg = spec_of_kind(kind)["deg_hist_Z" if sec == "X" else "deg_hist_X"]
        return sum(n / (1.0 + math.exp(beta * int(d))) for d, n in deg.items())

    print("\n=== BP-OSD t_0.80 BY CODE AND BETA (>= / <= mark bounds) ===")
    table = {}
    for b in BETAS:
        row = {}
        for k in KINDS:
            a = arm_of(k, b)
            if a:
                bp = all_arms[a]["decoders"]["bposd"]
                row[k] = {"arm": a, "t_80": bp["t_80"], "status": bp["t_80_status"], "ci95": bp["t_80_ci95"],
                          "t_80_X": bp["t_80_X"], "t_80_X_status": bp["t_80_X_status"],
                          "t_80_Z": bp["t_80_Z"], "t_80_Z_status": bp["t_80_Z_status"],
                          "t_80_uf": all_arms[a]["decoders"]["uf"]["t_80"],
                          "n": [all_arms[a]["n_X"], all_arms[a]["n_Z"]],
                          # single X and Z errors nucleated out of the zero-syndrome state during t_0.80
                          "nucleations_in_t_80": bp["t_80"] * (nucleation_rate(k, float(b), "X") + nucleation_rate(k, float(b), "Z"))}
        if row:
            table[b] = row
    groups = (WELDED, [f"haah17{h}" for h in HAAH], [f"haah7{h}" for h in HAAH], LADDER)
    for group in groups:
        w = max(13, max(map(len, group)) + 2)
        print("  beta  " + "".join(f"{k:>{w}s}" for k in group))
        for b in table:
            if any(k in table[b] for k in group):
                print(f"  {b}  " + "".join(f"{fmt_t(all_arms[table[b][k]['arm']]['decoders']['bposd']) if k in table[b] else '--':>{w}s}" for k in group))

    print("\n=== SINGLE ERRORS (X AND Z) NUCLEATED FROM ZERO SYNDROME WITHIN t_0.80 ===")
    for group in groups:
        w = max(13, max(map(len, group)) + 2)
        print("  beta  " + "".join(f"{k:>{w}s}" for k in group))
        for b in table:
            if any(k in table[b] for k in group):
                cells = []
                for k in group:
                    if k not in table[b]:
                        cells.append("--")
                        continue
                    r = table[b][k]
                    pre = "" if r["status"] == "measured" else (">=" if r["status"].startswith("lower") else "<=")
                    cells.append(f"{pre}{r['nucleations_in_t_80']:.3g}")
                print(f"  {b}  " + "".join(f"{c:>{w}s}" for c in cells))

    print("\n=== RATIOS AT MATCHED BETA (BP-OSD, independent bootstrap) ===")
    contrasts = {}
    pairs = [
        # the V26 lead of F2 over same-size Haah, against Haah with paired checks
        ("haah17_H1", "haah17"), ("haah17_H2", "haah17_H1"), ("haah17_H2c", "haah17_H1"), ("haah17_H3c", "haah17_H2c"),
        ("haah7_H1", "haah7"), ("haah7_H2", "haah7_H1"), ("haah7_H2c", "haah7_H1"), ("haah7_H3c", "haah7_H2c"),
        ("F1", "haah17_H1"), ("F2", "haah17_H1"), ("F2", "haah17_H2"), ("F2", "haah17_H2c"), ("F2", "haah7_H2"), ("F2", "haah7_H2c"),
        # loops against pairs on the same code
        ("F3", "F2"), ("F4", "F3"), ("SA", "base"), ("SB", "base"), ("SA", "F2"), ("SB", "F2"),
        ("S2", "base"), ("S2", "F2"), ("S2", "F3"), ("S2", "F4"), ("S2F1", "S2"),
        # loops against Haah
        ("S2", "haah17"), ("S2", "haah7"), ("S2", "haah17_H1"), ("S2", "haah17_H2"), ("S2", "haah17_H2c"),
        ("S2", "haah17_H3c"), ("S2", "haah17_H4c"), ("S2", "haah7_H2"), ("S2", "haah7_H2c"), ("S2", "haah7_H3c"), ("S2", "haah7_H4c"),
        ("S2F1", "haah17_H3c"), ("S2F1", "haah7_H3c"),
        # the same comparisons the other way round, and the two ways of spending a second cube pairing
        ("haah17_H1", "F2"), ("haah7_H1", "F2"), ("haah17_H3c", "S2"), ("haah7_H3c", "S2"),
        ("haah17_H4c", "S2"), ("haah7_H4c", "S2"), ("haah17_H2c", "haah17_H2"), ("haah7_H2c", "haah7_H2"),
        # size check
        ("2s_X2_Z2_S2", "1s_X2_S2"), ("3s_X2_X2_Z2_S2", "2s_X2_Z2_S2"), ("2s_X2_Z2_base", "1s_X2_base"),
        ("3s_X2_X2_Z2_base", "2s_X2_Z2_base"), ("3s_X2_X2_Z2_S2", "haah17"), ("haah7", "haah17"),
        ("haah7_H2c", "haah17_H2c"), ("haah7_H3c", "haah17_H3c"),
    ]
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
            print(f"  [{cname:30s}]: {rb['ratio']:10.4g}x [{rb['ci95'][0]:.4g}, {rb['ci95'][1]:.4g}]{note}")

    print("\n=== ARRHENIUS SLOPES d ln t_0.80 / d beta BETWEEN ADJACENT MEASURED BETAS ===")
    slopes = {}
    for k in KINDS:
        pts = sorted((float(b), table[b][k]["t_80"]) for b in table if k in table[b] and table[b][k]["status"] == "measured")
        row = []
        for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
            s = math.log(t1 / t0) / (b1 - b0)
            slopes[f"{k}_b{b0:.2f}_b{b1:.2f}"] = s
            row.append(f"{b0:.2f}->{b1:.2f}: {s:.2f}")
        if row:
            print(f"  {k:11s} " + "   ".join(row))

    # Temperature at which a reference code has the same lifetime: log-linear interpolation between
    # adjacent reference points. If the upper one is only a lower bound on the reference lifetime, the
    # interpolated temperature is an upper bound (the reference gets there at least that early).
    print("\n=== TEMPERATURE OF A REFERENCE CODE WITH THE SAME LIFETIME ===")
    equiv = {}
    for k, ref in [("S2", "base"), ("S2", "haah17"), ("S2", "haah7"), ("S2F1", "haah17"), ("S2F1", "haah7"),
                   ("F2", "base"), ("F4", "base"), ("F4", "haah17"), ("haah17_H1", "haah17"), ("haah17_H2", "haah17"),
                   ("haah17_H2c", "haah17"), ("haah17_H3c", "haah17"), ("haah7_H1", "haah7"), ("haah7_H2", "haah7"),
                   ("haah7_H2c", "haah7"), ("haah7_H3c", "haah7")]:
        ref_pts = sorted((float(b), table[b][ref]["t_80"], table[b][ref]["status"]) for b in table
                         if ref in table[b] and table[b][ref]["status"] in ("measured", "lower_bound_flip_cap", "lower_bound_grid_end"))
        for b in table:
            if k not in table[b] or table[b][k]["status"] != "measured":
                continue
            t = table[b][k]["t_80"]
            for (b0, t0, s0), (b1, t1, s1) in zip(ref_pts, ref_pts[1:]):
                if s0 == "measured" and t0 <= t <= t1:
                    be = b0 + (b1 - b0) * math.log(t / t0) / math.log(t1 / t0)
                    e = equiv[f"{k}_b{b}_as_{ref}"] = {
                        "beta": float(b), "reference_beta_same_lifetime": be, "cooling_factor": be / float(b),
                        "is_upper_bound": s1 != "measured",
                        "checks_ratio": budget[k]["checks_per_qubit"] / budget[ref]["checks_per_qubit"],
                        "degree_ratio": budget[k]["mean_degree"] / budget[ref]["mean_degree"],
                    }
                    pre = "<=" if e["is_upper_bound"] else ""
                    print(f"  {k:10s} at beta={b}: lifetime of {ref:7s} at beta{pre or '='}{be:.2f} (x{pre}{e['cooling_factor']:.3f}; "
                          f"checks x{e['checks_ratio']:.3f}, mean degree x{e['degree_ratio']:.3f})")
                    break

    # ---- 3. traces ------------------------------------------------------------------------------
    print("\n=== TRACES (traced tasks only; per sector) ===")
    trace_out = {}
    for (akey, sec), recs in sorted(traces.items()):
        tag, _ = akey.split("__b", 1)
        st = trace_stats(recs, specs[tag], th_betas[akey], th_grids[akey], sec)
        trace_out[f"{akey}__{sec}"] = st
        ff, pk = st["first_bposd_failure"], st["logical_excursion_peak_energy"]
        print(
            f"  {akey:30s} {sec[0]}: zero-syn {st['zero_syndrome_time_fraction']:.4f} <E>={st['mean_energy']:7.2f} "
            f"nuc/time={st['nucleation_rate']:.3g} (zero-syn. rate {st['nucleation_rate_from_zero_syndrome']:.3g}) "
            f"exc={st['excursions']} log={st['logical_excursions']}"
            + (f" peakE(log) med={pk['median']} min={pk['min']}" if pk else "")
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
            "reference_arms": {k: clean(v) for k, v in refs.items()},
            "table_bposd": table,
            "contrasts": contrasts,
            "arrhenius_slopes": slopes,
            "reference_temperature_equivalent": equiv,
            "traces": trace_out,
        }, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

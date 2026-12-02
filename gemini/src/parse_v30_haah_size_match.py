#!/usr/bin/env python3
"""
parse_v30_haah_size_match.py
Zero-trust parser and 10,000-draw bootstrap analyzer for Campaign V30 (Haah's Cubic Code at the
size of the three-step loop code of V29). Outputs `parsed_v30_haah_size_match.json`.

  1. Lifetimes (`t_0.80`, same estimator and bound statuses as V21-V29) of Haah's code at L = 55
     (332,750 qubits), unmodified and with two, three and four cover sets of cubes paired, at
     beta = 2.5, 2.75, 3.0, 3.25. Every L = 55 trajectory is its own log line, followed by a
     `#cap` line with the flip budget it ended on (the worker lowers the budget until the engine
     call ends; see the builder). A trajectory that runs out of budget counts as failed from
     there on, as in every campaign, so a lifetime that needs such trajectories for its crossing
     is a lower bound (`lower_bound_flip_cap`). How each arm's trajectories end is reported under
     `endings`.
  2. Reference arms. The three-step code `X4r3_X4r3_Z3r2` (345,600 qubits), with and without
     loops, was measured in V29, and Haah's code at L = 17 in V27. Their numbers are copied from
     `parsed_v29_three_step.json` and `parsed_v27_redundancy_tests.json`; the two logs are re-read
     only to redraw the bootstrap that the ratios need, and the point estimates of that re-read
     must equal the copied ones.
  3. Reproduction: the V30 build of the L = 17 codes repeats the first V27 task of each sector of
     three arms at beta = 3.0, which must give the same lines.
  4. Ratios with independent-bootstrap intervals: the three-step code over each Haah variant at
     the same temperature, and L = 55 over L = 17 for the same variant where V27 has the arm.
     A bound in the denominator makes the ratio an upper bound, one in the numerator a lower
     bound (`ratio_is`).

Needs numpy. Run `parse_v27_redundancy_tests.py` and `parse_v29_three_step.py` first.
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
from parse_v27_redundancy_tests import bits_part

V30_RAW = ROOT / "cluster_v30_results.txt"
V30_SPECS = ROOT / "v30_code_specs.json"
V29_RAW = ROOT / "cluster_v29_results.txt"
V29_JSON = ROOT / "parsed_v29_three_step.json"
V27_RAW = ROOT / "cluster_v27_results.txt"
V27_JSON = ROOT / "parsed_v27_redundancy_tests.json"
OUT_JSON = ROOT / "parsed_v30_haah_size_match.json"

L_BIG, L_REF = 55, 17
VARIANTS = ("", "_H2c", "_H3c", "_H4c")
BETAS = ("2.50", "2.75", "3.00", "3.25")
THREE_STEP = "v29_3s_X4r3_X4r3_Z3r2_"
B = 10000


def load_log(path, prefix):
    """Trajectories, grids, traces and raw bodies of the PAIRED_ / TRACED_READOUT lines of one log
    (as in `parse_v29_three_step.py`, for V27, V29 and V30 task ids)."""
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
            m = re.match(r"^(v(?:27|29|30)_.+)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$", tid)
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


def load_caps(path):
    """`#cap <task id> max_flips=<budget> attempt=<rung, from 1>` lines: the rung each trajectory ended on."""
    caps = {}
    with open(path) as f:
        for raw in f:
            if raw.startswith("#cap "):
                _, tid, mf, att = raw.split()
                caps[tid] = (int(mf.split("=")[1]), int(att.split("=")[1]))
    return caps


def endings(tmap, tag, sec, b_s, t_grid, caps):
    """How the trajectories of one arm and error type end under BP-OSD: with a decoding failure,
    out of flip budget before any failure, or at the end of the grid with every snapshot decoded."""
    out = {"n": len(tmap), "failed": 0, "capped": 0, "reached_grid_end": 0, "rung_used": {}, "budget_used": {}}
    last_pass = {"failed": [], "capped": []}
    for g, tr in sorted(tmap.items()):
        bits = tr["bposd"]
        fail = next((i for i, ch in enumerate(bits) if ch not in PASS_CHARS), None)
        kind = "reached_grid_end" if fail is None else ("capped" if bits[fail] == "C" else "failed")
        out[kind] += 1
        if fail is not None:
            last_pass[kind].append(t_grid[fail - 1] if fail else 0.0)
        mf, att = caps[f"{tag}_{sec}__b{b_s}__o{g}"]
        out["rung_used"][str(att)] = out["rung_used"].get(str(att), 0) + 1
        out["budget_used"][str(mf)] = out["budget_used"].get(str(mf), 0) + 1
    for kind, v in last_pass.items():
        out[f"median_last_decoded_time_{kind}"] = float(np.median(v)) if v else None
    return out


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
    with open(V30_SPECS) as f:
        specs = json.load(f)
    with open(V29_JSON) as f:
        v29 = json.load(f)
    with open(V27_JSON) as f:
        v27 = json.load(f)

    trajs, grids, betas, traces, bodies, errors = load_log(V30_RAW, "v30_")
    caps = load_caps(V30_RAW)
    print(f"Loaded V30 results: {len(grids)} arms, {len(bodies)} lines, {len(caps)} with a recorded flip budget (errors={len(errors)})")
    for e in errors[:10]:
        print("  ERR:", e)
    # A trajectory for which no rung of the ladder ended is not dropped (that would remove the
    # worst trajectories): it counts as out of budget from the first grid point.
    no_rung = []
    for tid, msg in errors:
        m = re.match(rf"^(v30_haah_L{L_BIG}.*)_(X_err|Z_err)__b([0-9.]+)__o(\d+)$", tid)
        if m and "no rung of the ladder" in msg:
            tag, sec, b_s, off_s = m.groups()
            n_grid = int(grids[f"{tag}__b{b_s}"].split(":")[2])
            trajs[(f"{tag}__b{b_s}", sec)][int(off_s)] = {d: "C" * n_grid for d in DECS}
            caps[tid] = (0, 0)
            no_rung.append(tid)
    print(f"  {len(no_rung)} trajectories ended on no rung and count as failed from the start")

    # ---- 3. the V27 codes under their V30 names must reproduce the V27 lines --------------------
    t27, g27, _, _, bodies27, _ = load_log(V27_RAW, f"v27_haah_L{L_REF}")
    repro = {"tasks": 0, "identical_bits": 0, "traced_pairs": 0, "identical_traces": 0, "mismatches": []}
    for tid, body in sorted(bodies.items()):
        if not tid.startswith(f"v30_haah_L{L_REF}"):
            continue
        old = bodies27.get(tid.replace("v30_", "v27_", 1))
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
    print(f"\n=== V27 TASKS REPEATED UNDER THE V30 NAME: {repro['identical_bits']}/{repro['tasks']} carry the same bits; "
          f"{repro['identical_traces']}/{repro['traced_pairs']} traced lines identical in full ===")
    for mm in repro["mismatches"][:10]:
        print("  MISMATCH:", mm)
    # The repeated tasks are a check, not data: the L = 17 arms are V27's.
    for akey in [a for a in grids if a.startswith(f"v30_haah_L{L_REF}")]:
        for sec in ("X_err", "Z_err"):
            trajs.pop((akey, sec), None)
            traces.pop((akey, sec), None)
        del grids[akey]

    # ---- 1. lifetimes ---------------------------------------------------------------------------
    rng = np.random.default_rng(2026120229)
    arms = {}
    for akey in sorted(grids):
        tag = akey.split("__b", 1)[0]
        xm, zm = trajs.get((akey, "X_err"), {}), trajs.get((akey, "Z_err"), {})
        if not xm or not zm:
            continue
        ev = eval_thermal_arm(xm, zm, grids[akey], rng, B=B)
        sp = specs[tag]
        ev.update(tag=tag, N=sp["N"], K=sp["K"], beta=betas[akey], grid=grids[akey], _x=xm, _z=zm)
        ev["endings"] = {sec[0]: endings(m, tag, sec, akey.rsplit("__b", 1)[1], ev["t_grid"], caps)
                         for sec, m in (("X_err", xm), ("Z_err", zm))}
        arms[akey] = ev

    print("\n=== HOW THE L = 55 TRAJECTORIES END (BP-OSD; X / Z errors) ===")
    for akey, ev in arms.items():
        cells = []
        for s in ("X", "Z"):
            e = ev["endings"][s]
            rungs = ",".join(f"{k}:{v}" for k, v in sorted(e["rung_used"].items()))
            cells.append(f"{s}: failed {e['failed']:2d} capped {e['capped']:2d} grid end {e['reached_grid_end']:2d} of {e['n']} (rung {rungs})")
        print(f"  {akey:28s} " + "   ".join(cells))

    # ---- 2. reference arms: the three-step code (V29) and Haah at L = 17 (V27) ------------------
    t29, g29, _, _, _, _ = load_log(V29_RAW, THREE_STEP)
    refs29, draws29 = reread(t29, g29, [a for a in g29 if a in v29["arms"]], v29["arms"],
                             np.random.default_rng(2026120230), V29_JSON.name)
    v27_arms = {**v27["arms"], **v27["reference_arms"]}
    want27 = [f"v27_haah_L{L_REF}{sfx}__b{b}" for sfx in VARIANTS for b in BETAS]
    refs27, draws27 = reread(t27, g27, [a for a in want27 if a in g27 and a in v27_arms], v27_arms,
                             np.random.default_rng(2026120231), V27_JSON.name)
    refs, ref_draws = {**refs29, **refs27}, {**draws29, **draws27}
    print(f"\n  {len(refs29)} V29 arms and {len(refs27)} V27 arms re-read: point estimates and statuses equal the published ones")

    def arm_key(kind, b):
        """`kind`: `haah55<variant>`, `haah17<variant>`, `loop3` or `base3`."""
        if kind.startswith("haah55"):
            k = f"v30_haah_L{L_BIG}{kind[6:]}__b{b}"
            return (k, "v30") if k in arms else (None, None)
        if kind.startswith("haah17"):
            k = f"v27_haah_L{L_REF}{kind[6:]}__b{b}"
        else:
            k = f"{THREE_STEP}{'S2' if kind == 'loop3' else 'base'}__b{b}"
        return (k, "ref") if k in refs else (None, None)

    published = lambda k, src: (arms if src == "v30" else refs)[k]
    draws = lambda k, src: arms[k] if src == "v30" else ref_draws[k]
    KINDS = [f"haah55{s}" for s in VARIANTS] + ["loop3", "base3"] + [f"haah17{s}" for s in VARIANTS]

    # per-error-type bootstrap (after every arm has its total, so the streams above do not depend on it)
    rng_sec = np.random.default_rng(2026120232)
    for kind in KINDS:
        for b in BETAS:
            k, src = arm_key(kind, b)
            if not k:
                continue
            a = draws(k, src)
            tg = np.array(a["t_grid"])
            a["_b_X"], a["_b_Z"] = sector_draws(a["_x"], tg, rng_sec), sector_draws(a["_z"], tg, rng_sec)

    def spec_of(kind):
        if kind.startswith("haah55"):
            return specs[f"v30_haah_L{L_BIG}{kind[6:]}"]
        if kind.startswith("haah17"):
            return v27["specs"][f"v27_haah_L{L_REF}{kind[6:]}"]
        return v29["specs"][f"{THREE_STEP}{'S2' if kind == 'loop3' else 'base'}"]

    print("\n=== CHECK BUDGET ===")
    budget = {}
    for kind in KINDS:
        sp = spec_of(kind)
        budget[kind] = o = {
            "N": sp["N"], "K": sp["K"], "checks_per_qubit": sp["checks_per_qubit"],
            "mean_degree": 0.5 * (sp["mean_dX"] + sp["mean_dZ"]), "min_degree": [sp["min_dX"], sp["min_dZ"]],
            "max_degree": max(sp["max_dX"], sp["max_dZ"]), "max_weight": [sp["max_wX"], sp["max_wZ"]],
        }
        if kind.startswith("haah55"):
            o.update(rank_HX=sp["rank_HX"], rank_HZ=sp["rank_HZ"], prep=sp["prep"])
        print(f"  {kind:12s}: N={o['N']:7d} K={o['K']} checks/qubit={o['checks_per_qubit']:.3f} mean degree={o['mean_degree']:.2f} "
              f"min degree {o['min_degree']} max {o['max_degree']} w_max={o['max_weight']}")

    print("\n=== BP-OSD t_0.80 (>= / <= mark bounds); X and Z are the two error types ===")
    table = {}
    for b in BETAS:
        row = {}
        for kind in KINDS:
            k, src = arm_key(kind, b)
            if not k:
                continue
            a, dr = published(k, src), draws(k, src)
            bp = a["decoders"]["bposd"]
            row[kind] = {
                "arm": k, "source": k[:3], "t_80": bp["t_80"], "status": bp["t_80_status"], "ci95": bp["t_80_ci95"],
                "t_80_X": bp["t_80_X"], "t_80_X_status": bp["t_80_X_status"],
                "t_80_X_ci95": [float(np.percentile(dr["_b_X"], q)) for q in (2.5, 97.5)],
                "t_80_Z": bp["t_80_Z"], "t_80_Z_status": bp["t_80_Z_status"],
                "t_80_Z_ci95": [float(np.percentile(dr["_b_Z"], q)) for q in (2.5, 97.5)],
                "t_80_uf": a["decoders"]["uf"]["t_80"], "n": [a["n_X"], a["n_Z"]],
                "capped_pre_t80": [a["capped_pre_t80_X"], a["capped_pre_t80_Z"]],
            }
            if "endings" in a:
                row[kind]["endings"] = a["endings"]
        table[b] = row
    for kind in KINDS:
        for b in BETAS:
            r = table[b].get(kind)
            if not r:
                continue
            print(f"  beta={b} {kind:12s} N={budget[kind]['N']:7d} [{r['source']}] "
                  f"{status_pre(r['status'])}{r['t_80']:.3g} [{r['ci95'][0]:.3g}, {r['ci95'][1]:.3g}]  "
                  f"X={status_pre(r['t_80_X_status'])}{r['t_80_X']:.3g}  Z={status_pre(r['t_80_Z_status'])}{r['t_80_Z']:.3g}  "
                  f"n={r['n']} capped before crossing={r['capped_pre_t80']}")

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
        contrasts[cname] = c
        ns, ds = c["numerator_status"], c["denominator_status"]
        # a bound in the denominator turns the ratio into an upper bound, one in the numerator into a lower bound
        pre = "" if ns == ds == "measured" else ("<=" if ns == "measured" else (">=" if ds == "measured" else "(bound/bound) "))
        c["ratio_is"] = {"": "measured", "<=": "upper_bound", ">=": "lower_bound"}.get(pre, "undetermined")
        print(f"  [{cname:34s}]: {pre}{c['bposd']['ratio']:9.4g}x [{c['bposd']['ci95'][0]:.4g}, {c['bposd']['ci95'][1]:.4g}]"
              + ("" if not pre else f"  ({ns} / {ds})"))

    for sfx in VARIANTS:                     # the three-step code over Haah at its own size
        for b in BETAS:
            contrast(f"loop3_vs_haah55{sfx}_b{b}", arm_key("loop3", b), arm_key(f"haah55{sfx}", b))
    for b in BETAS:                          # without redundant checks on either side
        contrast(f"base3_vs_haah55_b{b}", arm_key("base3", b), arm_key("haah55", b))
    for sfx in VARIANTS:                     # Haah against its own size
        for b in BETAS:
            contrast(f"haah55{sfx}_vs_haah17{sfx}_b{b}", arm_key(f"haah55{sfx}", b), arm_key(f"haah17{sfx}", b))
    for sfx in VARIANTS[1:]:                 # paired cubes over none, at L = 55
        for b in BETAS:
            contrast(f"haah55{sfx}_vs_haah55_b{b}", arm_key(f"haah55{sfx}", b), arm_key("haah55", b))

    print("\n=== ARRHENIUS SLOPES d ln t_0.80 / d beta BETWEEN ADJACENT MEASURED BETAS ===")
    slopes = {}
    for kind in KINDS[:len(VARIANTS)]:
        pts = sorted((float(b), table[b][kind]["t_80"]) for b in BETAS if kind in table[b] and table[b][kind]["status"] == "measured")
        row = []
        for (b0, t0), (b1, t1) in zip(pts, pts[1:]):
            slopes[f"{kind}_b{b0:.2f}_b{b1:.2f}"] = s = math.log(t1 / t0) / (b1 - b0)
            row.append(f"{b0:.2f}->{b1:.2f}: {s:.2f}")
        if row:
            print(f"  {kind:12s} " + "   ".join(row))

    clean = lambda v: {kk: vv for kk, vv in v.items() if not kk.startswith("_")}
    with open(OUT_JSON, "w") as f:
        json.dump({
            "errors": errors,
            "no_rung_ended": no_rung,
            "specs": specs,
            "budget": budget,
            "reproduction": repro,
            "arms": {k: clean(v) for k, v in arms.items()},
            "reference_arms": refs,
            "table_bposd": table,
            "contrasts": contrasts,
            "arrhenius_slopes": slopes,
        }, f, indent=2)
    print(f"\nWrote {OUT_JSON}")


if __name__ == "__main__":
    main()

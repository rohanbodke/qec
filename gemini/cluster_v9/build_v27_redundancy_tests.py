#!/usr/bin/env python3
"""
build_v27_redundancy_tests.py
Builds and verifies the V27 codes and emits `manifest_v27.txt` and `v27_code_specs.json`.

Three questions left open by V26, all about redundant checks (products of existing checks, so the
code space, K and the logical operators never change):

 1. Control. V26 added face-pair checks to the welded color code only. Here Haah's Cubic Code gets
    the same kind of check: `H1` adds, to H_X and to H_Z, products of two disjoint cube checks
    chosen so that every qubit lies in at least one product (minimum degree 5); `H2` pairs the
    same cubes a second time (minimum degree 6). The cubes are those with x = y = z (mod 2), which
    cover every qubit exactly once except near the periodic seam of an odd L, plus the few cubes
    a greedy pass needs for the qubits missed there. `H2c`, `H3c`, `H4c` instead use two, three
    and all four such cube sets (the shifts of that sublattice), paired once each, so `H4c` puts
    nearly every cube check in a product. Everything is deterministic (no solver).

 2. Diagnosis. `traced_readout` (kmc_engine_v27_trace.cpp) re-runs committed V20 / V24 / V26 arms
    and records energies, nucleations and excursions along the same trajectories. The codes are
    rebuilt here under `v27_` names; the files are the same, so the bits must match the old logs.

 3. Loops instead of pairs. In the welded 4.8.8 flag code a face-pair check only sees face
    defects, so two-qubit errors that leave a pair of vertex or edge defects still cost 2 with
    any number of pairings. `S2` adds instead, per sector,
      A: every vertex check moved to the far ends of its edges (vertex check x edge checks), and
      B: every face check moved across its four edges onto the neighbouring faces
         (face check x edge checks),
    which in a flat sheet are the closed string operators around a vertex star and around a face:
    they measure the charge enclosed, so they are violated by an isolated defect of any type.
    `SA` and `SB` add only A or only B, `S2F1` adds pairing A of V26 on top of both, and `F3`,
    `F4` (three and four pairings) are the pair-only codes of comparable degree and check count.
    The third and fourth pairings are frozen in `v27_pairings.json`. A size check puts the same
    loops on the pure-L = 3 two-bridge codes with one, two and three welding steps
    (240, 5,088 and 110,400 qubits).

Ran on MIT ORCD (Engaging). From the work directory (default `~/orcd/scratch/qmem_v27`, holding
`kmc_engine_v27`, `v26_face_pairings.json`, `v27_pairings.json` and this file under `src/`), with
Python >= 3.10:
  python3.12 src/build_v27_redundancy_tests.py            # build missing codes, write specs + manifest
  sbatch src/slurm_worker_v27.sh
"""

from collections import Counter, defaultdict
import itertools
import json
import math
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.environ.get("QMEM_WORK_DIR", os.path.expanduser("~/orcd/scratch/qmem_v27"))
DATA_DIR = os.path.join(WORK_DIR, "data_v27")
ENGINE = os.path.join(WORK_DIR, "kmc_engine_v27")
PAIR_FILE = os.environ.get("QMEM_PAIR_FILE", os.path.join(os.path.dirname(HERE), "v26_face_pairings.json"))
PAIR27_FILE = os.environ.get("QMEM_PAIR27_FILE", os.path.join(os.path.dirname(HERE), "v27_pairings.json"))
sys.path.insert(0, WORK_DIR)
sys.path.insert(0, HERE)

from build_v23_extensionA import build_complex_from_steps, build_flag_color_css_bdry
from build_v18_rework import gf2_rank_bigint
from build_v26_degree4_sheets import BASE_STEPS, face_adjacency, pair_rows

BASE_KEY = "v24_2s_X5r4_Z3r1"


# ------------------------------------------------------------------------------------------
# Welded 4.8.8 flag code: face pairings and star loops
# ------------------------------------------------------------------------------------------
def load_pairings(comp):
    """Pairings A, B (V26, frozen) and C, D (V27, frozen): edge-disjoint perfect matchings of the faces."""
    with open(PAIR_FILE) as f:
        pr = dict(json.load(f)[BASE_KEY])
    data = {}
    if os.path.exists(PAIR27_FILE):
        with open(PAIR27_FILE) as f:
            data = json.load(f)
    names = ("A", "B", "C", "D")
    adj = face_adjacency(comp)
    for i, name in enumerate(names[2:], 2):
        if name in data.get(BASE_KEY, {}):
            pr[name] = data[BASE_KEY][name]
            continue
        import networkx as nx

        G = nx.Graph()
        G.add_nodes_from(range(len(comp.faces)))
        G.add_edges_from((a, b) for a in range(len(comp.faces)) for b in sorted(adj[a]) if a < b)
        G.remove_edges_from(tuple(p) for prev in names[:i] for p in pr[prev])
        M = sorted(tuple(sorted(p)) for p in nx.max_weight_matching(G, maxcardinality=True))
        pr[name] = data.setdefault(BASE_KEY, {})[name] = [list(p) for p in M]
        with open(PAIR27_FILE, "w") as f:
            json.dump(data, f)
    F = len(comp.faces)
    seen = set()
    for name in names:
        assert sorted(x for p in pr[name] for x in p) == list(range(F)), f"pairing {name} is not perfect"
        for a, b in pr[name]:
            assert b in adj[a], f"pairing {name}: faces {a},{b} do not share an edge"
            assert (a, b) not in seen, "pairings share a pair"
            seen.add((a, b))
    return pr


def flags_of(comp):
    """Qubit q = 8 f + i is the flag (vertex, edge, face) in the order the code builders use."""
    flags, fid = [], {}
    for f, (v00, v10, v11, v01, eb, et, el, er) in enumerate(comp.faces):
        for v, e in [(v00, eb), (v00, el), (v10, eb), (v10, er), (v11, et), (v11, er), (v01, et), (v01, el)]:
            fid[(v, e, f)] = len(flags)
            flags.append((v, e, f))
    return flags, fid


def classify_rows(comp, flags, H):
    """('F', face) for the first F rows, then ('E', edge) or ('V', vertex) by what a row's flags share."""
    F = len(comp.faces)
    kinds = []
    for i, r in enumerate(H):
        if i < F:
            kinds.append(("F", i))
            continue
        es = {flags[q][1] for q in r}
        vs = {flags[q][0] for q in r}
        if len(es) == 1:
            kinds.append(("E", next(iter(es))))
        else:
            assert len(vs) == 1, "row is neither an edge nor a vertex check"
            kinds.append(("V", next(iter(vs))))
    return kinds


def star_loops(comp, flags, fid, H):
    """
    A: for every vertex check, the same flags taken at the other end of each edge. Its product with
       the vertex check is, on every edge at the vertex, the set of flag pairs of the faces the
       check uses there, which the builder's vertex checks make a product of that edge's checks.
    B: for every face f and each of its edges e, the flag pairs on e of the other faces of one
       product of e's checks that contains f: all of them where e carries a single check, the one
       chain neighbour where it carries pair checks.
    Both are therefore products of rows of H (the build asserts the rank does not move).
    """
    kinds = classify_rows(comp, flags, H)

    def far(v, e):
        u, w = comp.edges[e]
        return u if w == v else w

    egroup = defaultdict(list)
    for (k, idx), r in zip(kinds, H):
        if k == "E":
            egroup[idx].append(frozenset(flags[q][2] for q in r))
    A, B = [], []
    for (k, v), r in zip(kinds, H):
        if k == "V":
            A.append(sorted(fid[(far(v, flags[q][1]), flags[q][1], flags[q][2])] for q in r))
    for f in range(len(comp.faces)):
        row = []
        for e in sorted({flags[q][1] for q in range(8 * f, 8 * f + 8)}):
            inc = comp.edge_faces[e]
            u, w = comp.edges[e]
            sets = egroup[e]
            if len(sets) == 1 and len(sets[0]) == len(inc):
                others = [g for g in inc if g != f]
            else:
                others = sorted(next(iter(s - {f})) for s in sets if f in s)[:1]
            assert others, f"face {f}: edge {e} has no check containing it"
            for g in others:
                row += [fid[(u, e, g)], fid[(w, e, g)]]
        assert len(set(row)) == len(row)
        B.append(sorted(row))
    return A, B


def build_color_job(tag, pairs, loops, steps=BASE_STEPS, base_key=BASE_KEY, cache={}):
    """
    `pairs`: names of the face pairings added to H_X and H_Z (only frozen for the default code);
    `loops`: "", "A", "B" or "AB"; `steps`: welding steps of the torus code the checks are added to.
    """
    key = repr(steps)
    if key not in cache:
        comp, L_blk = build_complex_from_steps("tor1", steps)
        N, HX, HZ, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode="color")
        F = len(comp.faces)
        assert all(HX[f] == list(range(8 * f, 8 * f + 8)) and HZ[f] == HX[f] for f in range(F)), "face rows moved"
        flags, fid = flags_of(comp)
        cache[key] = dict(comp=comp, L_blk=L_blk, N=N, HX=HX, HZ=HZ,
                          pr=load_pairings(comp) if steps == BASE_STEPS else {},
                          loops_X=star_loops(comp, flags, fid, HX), loops_Z=star_loops(comp, flags, fid, HZ))
    c = cache[key]
    HX = c["HX"] + [r for name in pairs for r in pair_rows(c["pr"][name])]
    HZ = c["HZ"] + [r for name in pairs for r in pair_rows(c["pr"][name])]
    extra = {}
    if loops:
        (AX, BX), (AZ, BZ) = c["loops_X"], c["loops_Z"]
        LX = (AX if "A" in loops else []) + (BX if "B" in loops else [])
        LZ = (AZ if "A" in loops else []) + (BZ if "B" in loops else [])
        HX, HZ = HX + LX, HZ + LZ
        extra = {
            "loops_HX": len(LX), "loops_HZ": len(LZ),
            "loop_weights_HX": dict(sorted(Counter(len(r) for r in LX).items())),
            "loop_weights_HZ": dict(sorted(Counter(len(r) for r in LZ).items())),
        }
    write_code(tag, c["N"], HX, HZ, 4)      # the engine computes K from exact ranks and the build asserts it
    F = len(c["comp"].faces)
    extra.update({
        "base": base_key, "steps": [list(st) for st in steps], "F": F, "L_blk": c["L_blk"],
        "dim_F": math.log(F) / math.log(c["L_blk"]), "pairings": list(pairs), "star_loops": loops,
    })
    info = spec_of(tag, "welded_488_redundant", c["N"], HX, HZ, 4, extra, ranks=c["N"] <= 30_000)
    return tag, add_degree_hist(info, c["N"], HX, HZ)


# ------------------------------------------------------------------------------------------
# Haah's Cubic Code with paired cube checks
# ------------------------------------------------------------------------------------------
def haah_checks(L):
    """Same rows, in the same order, as `build_v26_degree4_sheets.build_haah_job` (row = site (x L + y) L + z)."""
    def qid(x, y, z, s):
        return 2 * (((x % L) * L + (y % L)) * L + (z % L)) + s

    hx, hz = [], []
    for x, y, z in itertools.product(range(L), repeat=3):
        hx.append(sorted([
            qid(x, y, z, 0), qid(x + 1, y + 1, z, 0), qid(x + 1, y, z + 1, 0), qid(x, y + 1, z + 1, 0),
            qid(x, y, z, 1), qid(x + 1, y, z, 1), qid(x, y + 1, z, 1), qid(x, y, z + 1, 1),
        ]))
        hz.append(sorted([
            qid(x + 1, y + 1, z + 1, 0), qid(x + 1, y + 1, z, 0), qid(x + 1, y, z + 1, 0), qid(x, y + 1, z + 1, 0),
            qid(x + 1, y + 1, z + 1, 1), qid(x, y, z + 1, 1), qid(x, y + 1, z, 1), qid(x + 1, y, z, 1),
        ]))
    return hx, hz


COSETS = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]


def haah_cover(L, rows, shift=(0, 0, 0)):
    """
    Cube checks covering every qubit: the sites with x - a = y - b = z - c (mod 2) for the shift
    (a, b, c), then a greedy completion. The four shifts in `COSETS` give four such sets which,
    away from the periodic seam, are disjoint and together hold every cube.
    """
    N = 2 * L ** 3
    a, b, c = shift
    chosen = [(x * L + y) * L + z for x, y, z in itertools.product(range(L), repeat=3)
              if (x - a) % 2 == (y - b) % 2 == (z - c) % 2]
    n_lattice = len(chosen)
    q_rows = [[] for _ in range(N)]
    for i, r in enumerate(rows):
        for q in r:
            q_rows[q].append(i)
    in_set = set(chosen)
    cov = [0] * N
    for s in chosen:
        for q in rows[s]:
            cov[q] += 1
    unc = {q for q in range(N) if cov[q] == 0}
    while unc:
        gain = Counter()
        for q in unc:
            for i in q_rows[q]:
                if i not in in_set:
                    gain[i] += 1
        best = min(gain, key=lambda i: (-gain[i], i))
        in_set.add(best)
        chosen.append(best)
        for q in rows[best]:
            cov[q] += 1
            unc.discard(q)
    return sorted(chosen), n_lattice


_DISPS = sorted(
    (d for d in itertools.product(range(-4, 5), repeat=3) if d != (0, 0, 0)),
    key=lambda d: (d[0] ** 2 + d[1] ** 2 + d[2] ** 2, d),
)


def haah_pairing(L, rows, chosen, forbidden=frozenset()):
    """
    Pairs the chosen cubes, nearest displacement first, sweeping the sites in index order; only
    cubes with disjoint supports are paired, so every product has weight 16. A cube left over at
    the end shares the nearest admissible partner (that partner is then in two products).
    """
    def pos(s):
        return (s // (L * L), (s // L) % L, s % L)

    def at(p, d):
        return (((p[0] + d[0]) % L) * L + (p[1] + d[1]) % L) * L + (p[2] + d[2]) % L

    cset = set(chosen)
    supp = {s: set(rows[s]) for s in chosen}
    free = set(chosen)
    pairs, pset = [], set()

    def ok(s, t):
        k = (min(s, t), max(s, t))
        return t != s and k not in forbidden and k not in pset and not (supp[s] & supp[t])

    for d in _DISPS:
        for s in chosen:
            if s not in free:
                continue
            t = at(pos(s), d)
            if t in free and ok(s, t):
                k = (min(s, t), max(s, t))
                pairs.append(k)
                pset.add(k)
                free.discard(s)
                free.discard(t)
    n_shared = len(free)
    for s in sorted(free):
        for d in _DISPS:
            t = at(pos(s), d)
            if t in cset and ok(s, t):
                k = (min(s, t), max(s, t))
                pairs.append(k)
                pset.add(k)
                break
        else:
            raise AssertionError(f"no partner for cube {s}")

    def disp2(k):
        a, b = pos(k[0]), pos(k[1])
        return sum(min((a[i] - b[i]) % L, (b[i] - a[i]) % L) ** 2 for i in range(3))

    return sorted(pairs), n_shared, max(disp2(k) for k in pairs)


def haah_pair_rows(L, base, plan):
    """
    `plan` lists, per cover set (coset index into `COSETS`), how many times its cubes are paired.
    Returns the pair-product rows and a description. No pair of cubes is used twice.
    """
    rows, info, done = [], [], set()
    for coset, n_pairings in plan:
        chosen, n_lattice = haah_cover(L, base, COSETS[coset])
        for j in range(n_pairings):
            pairs, n_shared, d2 = haah_pairing(L, base, chosen, frozenset(done))
            done |= set(pairs)
            assert all(not (set(base[a]) & set(base[b])) for a, b in pairs)
            rows.extend(sorted(base[a] + base[b]) for a, b in pairs)
            info.append({"coset": coset, "cubes": len(chosen), "cubes_on_lattice": n_lattice, "pairing": j + 1,
                         "pairs": len(pairs), "shared_partner": n_shared, "max_disp2": d2})
    return rows, info


def build_haah_job(tag, L, plan):
    hx, hz = haah_checks(L)
    N = 2 * L ** 3
    px, ix = haah_pair_rows(L, hx, plan)
    pz, iz = haah_pair_rows(L, hz, plan)
    HX, HZ = hx + px, hz + pz
    n_layers = sum(n for _, n in plan)
    write_code(tag, N, HX, HZ, 2)
    info = spec_of(tag, "haah_3d_paired" if plan else "haah_3d", N, HX, HZ, 2,
                   {"L": L, "plan": [list(p) for p in plan], "pair_layers": n_layers, "pairing_X": ix, "pairing_Z": iz})
    info = add_degree_hist(info, N, HX, HZ)
    assert info["min_dX"] >= 4 + n_layers and info["min_dZ"] >= 4 + n_layers, "a qubit is not covered"
    return tag, info


# ------------------------------------------------------------------------------------------
# Common
# ------------------------------------------------------------------------------------------
def spec_of(tag, family, N, HX, HZ, K, extra, ranks=True):
    """Same fields as the V26 specs. Python ranks are skipped above 30,000 qubits (too slow); K is
    then the value the engine's exact elimination returned, which `write_code` has asserted."""
    dx = [0] * N
    for r in HX:
        for q in r:
            dx[q] += 1
    dz = [0] * N
    for r in HZ:
        for q in r:
            dz[q] += 1
    info = {"tag": tag, "family": family, "N": N, "M_X": len(HX), "M_Z": len(HZ)}
    if ranks:
        info["rank_HX"], info["rank_HZ"] = gf2_rank_bigint(HX), gf2_rank_bigint(HZ)
        assert N - info["rank_HX"] - info["rank_HZ"] == K, f"{tag}: K mismatch"
    info.update({
        "K": K,
        "checks_per_qubit": (len(HX) + len(HZ)) / N,
        "max_wX": max(len(r) for r in HX), "max_wZ": max(len(r) for r in HZ),
        "mean_wX": sum(len(r) for r in HX) / len(HX), "mean_wZ": sum(len(r) for r in HZ) / len(HZ),
        "min_dX": min(dx), "max_dX": max(dx), "mean_dX": sum(dx) / N,
        "min_dZ": min(dz), "max_dZ": max(dz), "mean_dZ": sum(dz) / N,
    })
    info.update(extra)
    return info


def add_degree_hist(info, N, HX, HZ):
    for name, H in (("X", HX), ("Z", HZ)):
        d = [0] * N
        for r in H:
            for q in r:
                d[q] += 1
        info[f"deg_hist_{name}"] = dict(sorted(Counter(d).items()))
        info[f"weight_hist_{name}"] = dict(sorted(Counter(len(r) for r in H).items()))
    return info


def write_code(tag, N, HX, HZ, k_exp):
    for sec, checks, stabs in [("X_err", HZ, HX), ("Z_err", HX, HZ)]:
        raw_p = os.path.join(DATA_DIR, f"{tag}_{sec}.raw")
        cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
        with open(raw_p, "w") as out:
            out.write(f"{N} {len(checks)} {len(stabs)}\n")
            for r in checks:
                out.write(str(len(r)) + " " + " ".join(map(str, r)) + "\n")
            for r in stabs:
                out.write(str(len(r)) + " " + " ".join(map(str, r)) + "\n")
        subprocess.run([ENGINE, "prep_logicals", raw_p, cpath], check=True, stdout=subprocess.DEVNULL)
        os.remove(raw_p)
        vout = subprocess.check_output([ENGINE, "verify", cpath], text=True).strip()
        assert f"K={k_exp}" in vout and "bad_comm=0" in vout, f"{tag}_{sec}: {vout}"
        # The V26 self-test (beta = 4.5, t <= 100) sees no error on these codes, so also run a hot
        # one in which every decoder has a syndrome to explain at every grid time.
        for args in (["4.5", "2", "1", "1.0", "2.0", "2", "50000", "2"], ["1.5", "2", "1", "-1.0", "0.5", "4", "200000", "2"]):
            subprocess.run([ENGINE, "self_test", cpath] + args, check=True, stdout=subprocess.DEVNULL)


# Haah plans: H1 / H2 pair one cover set once / twice (the analogue of F1 / F2, which pair the same
# faces again); H2c, H3c, H4c use two, three and all four cover sets, one pairing each.
H_PLANS = {"": [], "_H1": [(0, 1)], "_H2": [(0, 2)], "_H2c": [(0, 1), (1, 1)],
           "_H3c": [(0, 1), (1, 1), (2, 1)], "_H4c": [(0, 1), (1, 1), (2, 1), (3, 1)]}

SIZE_LADDER = {
    "1s_X2": [(3, [1, 2], "X")],
    "2s_X2_Z2": [(3, [1, 2], "X"), (3, [1, 2], "Z")],
    "3s_X2_X2_Z2": [(3, [1, 2], "X"), (3, [1, 2], "X"), (3, [1, 2], "Z")],
}

JOBS = [
    ("v27_2s_X5r4_Z3r1_base", "color", ((), "")),
    ("v27_2s_X5r4_Z3r1_F1",   "color", (("A",), "")),
    ("v27_2s_X5r4_Z3r1_F2",   "color", (("A", "B"), "")),
    ("v27_2s_X5r4_Z3r1_F3",   "color", (("A", "B", "C"), "")),
    ("v27_2s_X5r4_Z3r1_F4",   "color", (("A", "B", "C", "D"), "")),
    ("v27_2s_X5r4_Z3r1_SA",   "color", ((), "A")),
    ("v27_2s_X5r4_Z3r1_SB",   "color", ((), "B")),
    ("v27_2s_X5r4_Z3r1_S2",   "color", ((), "AB")),
    ("v27_2s_X5r4_Z3r1_S2F1", "color", (("A",), "AB")),
] + [(f"v27_haah_L{L}{sfx}", "haah", (L, plan)) for L in (7, 17) for sfx, plan in H_PLANS.items()] + [
    # Size check: the same loops on the pure-L = 3, two-bridge torus codes with one, two and three
    # welding steps (the 1-step L_{3,2} module, V22's `cc2s_R3` and V24b's `3s_X2_X2_Z2`).
    (f"v27_{name}_{var}", "color", ((), loops, steps, name))
    for name, steps in SIZE_LADDER.items() for var, loops in (("base", ""), ("S2", "AB"))
]

# ------------------------------------------------------------------------------------------
# Arms
# ------------------------------------------------------------------------------------------
# A shard is (seed_off, trials, mode); task ids end in `__o<seed_off>` and trajectory
# seed_off + i is the same trajectory whichever mode runs it.
T, P = "traced_readout", "paired_readout"


def new_arm(beta, lg0, lg1, max_fl, n=64):
    """New measurement: 4 grid points per decade, 16 trajectories per task, the first task traced."""
    ng = round(4 * (lg1 - lg0)) + 1
    return (beta, lg0, lg1, ng, max_fl, [(off, 16, T if off == 0 else P) for off in range(0, n, 16)])


def old_arm(beta, lg0, lg1, ng, max_fl, shards):
    """Traced re-run of committed V20 / V24 / V24b / V26 tasks with their own arguments."""
    return (beta, lg0, lg1, ng, max_fl, [(off, nt, T) for off, nt in shards])


W = "v27_2s_X5r4_Z3r1_"
V26S = [(0, 16), (16, 16)]
# Grids of the new arms come from 16-trajectory pilots on a 2-per-decade grid; flip budgets are
# sized so that an unfailed trajectory reaches the end of the grid. Where that is out of reach
# (the 32 + 32 arms marked "bound") the result is reported as a lower bound.
ARMS = {
    W + "base": [
        new_arm(3.0, 0.00, 3.50, 1.0e8), new_arm(3.5, 0.25, 4.00, 1.0e8),
        old_arm(4.0, 1.0, 5.0, 17, 6.0e7, V26S),                        # V26
        old_arm(5.0, 2.5, 8.0, 23, 6.0e7, [(0, 32)]),                   # V24
        old_arm(6.0, 4.5, 9.5, 21, 1.0e8, V26S),                        # V24
        old_arm(6.5, 5.5, 10.5, 21, 1.5e8, V26S),                       # V24
        old_arm(7.0, 6.0, 11.5, 23, 1.5e8, V26S),                       # V24b
    ],
    W + "F1": [
        new_arm(3.0, 0.75, 4.25, 1.0e8), new_arm(3.5, 1.75, 5.25, 1.0e8),
        old_arm(4.0, 2.0, 6.5, 19, 6.0e7, V26S), old_arm(5.0, 4.0, 8.5, 19, 1.0e8, V26S),
        old_arm(6.0, 7.0, 11.5, 19, 3.0e8, V26S), old_arm(6.5, 9.0, 13.25, 18, 3.0e8, V26S),
    ],
    W + "F2": [
        new_arm(3.0, 2.00, 5.50, 1.0e8), new_arm(3.5, 3.25, 6.75, 1.0e8),
        old_arm(4.0, 4.0, 8.5, 19, 1.0e8, V26S), old_arm(4.5, 5.25, 9.75, 19, 1.5e8, V26S),
        old_arm(5.0, 6.25, 10.75, 19, 1.5e8, V26S), old_arm(5.5, 7.5, 12.0, 19, 3.0e8, V26S),
    ],
    W + "F3": [new_arm(3.0, 3.25, 6.75, 1.5e8), new_arm(3.5, 4.50, 8.00, 1.5e8), new_arm(4.0, 5.75, 9.75, 1.5e8)],
    W + "F4": [new_arm(3.0, 4.75, 8.25, 1.5e8), new_arm(3.5, 6.00, 9.75, 1.5e8), new_arm(4.0, 7.75, 11.25, 2.0e8)],
    W + "SA": [new_arm(3.0, 1.25, 5.00, 1.0e8), new_arm(3.5, 2.00, 6.25, 1.0e8), new_arm(4.0, 3.50, 7.25, 1.0e8)],
    W + "SB": [new_arm(3.0, 1.25, 4.75, 1.0e8), new_arm(3.5, 2.50, 6.00, 1.0e8), new_arm(4.0, 3.00, 6.75, 1.0e8)],
    W + "S2": [
        new_arm(2.5, 3.00, 6.50, 1.5e8), new_arm(2.75, 4.75, 8.25, 1.5e8), new_arm(3.0, 6.00, 9.75, 3.0e8),
        new_arm(3.25, 7.50, 11.25, 6.0e8), new_arm(3.5, 8.75, 12.75, 2.5e9), new_arm(3.75, 9.75, 13.25, 2.5e9),
        new_arm(4.0, 11.00, 14.25, 8.0e9),
    ],
    W + "S2F1": [new_arm(3.0, 7.50, 11.25, 4.0e8), new_arm(3.5, 9.75, 13.75, 8.0e8)],
    "v27_haah_L17": [
        new_arm(3.0, 1.00, 4.50, 1.0e8), new_arm(3.5, 2.00, 5.50, 1.0e8),
        old_arm(4.0, 3.2, 6.6, 28, 1.2e8, [(1, 32)]),                   # V20 (its seed_off is offset + 1)
        old_arm(4.5, 5.5, 9.0, 15, 6.0e8, V26S), old_arm(5.0, 8.5, 12.25, 16, 1.0e9, V26S),   # V26
    ],
    "v27_haah_L17_H1": [new_arm(3.0, 2.50, 6.00, 1.0e8), new_arm(3.5, 4.25, 7.75, 2.0e8), new_arm(4.0, 6.75, 10.25, 4.0e9)],
    "v27_haah_L17_H2": [new_arm(3.0, 3.50, 7.25, 1.5e8), new_arm(3.5, 5.50, 9.00, 4.0e8), new_arm(4.0, 8.25, 11.50, 6.0e9, n=32)],
    "v27_haah_L17_H2c": [
        new_arm(3.0, 4.00, 7.50, 1.5e8), new_arm(3.5, 6.25, 10.25, 5.0e9, n=32),
        new_arm(4.0, 9.50, 12.25, 5.0e9, n=32),                         # bound
    ],
    "v27_haah_L17_H3c": [new_arm(3.0, 6.75, 10.50, 3.0e9, n=32), new_arm(3.5, 10.00, 12.50, 3.0e9, n=32)],   # 3.5: bound
    "v27_haah_L17_H4c": [
        new_arm(2.5, 2.00, 13.00, 5.0e8, n=32), new_arm(2.75, 2.00, 13.00, 5.0e8, n=32),   # no pilot: wide grids
        new_arm(3.0, 11.00, 14.00, 3.0e8, n=32),                        # bound
    ],
    "v27_haah_L7": [
        new_arm(3.0, 1.50, 5.50, 1.0e8), new_arm(3.5, 2.75, 6.25, 1.0e8),
        old_arm(4.0, 3.5, 7.2, 30, 6.0e7, [(1, 32)]), old_arm(4.5, 4.5, 8.4, 27, 1.0e8, [(1, 32)]),   # V20
        old_arm(5.0, 5.0, 8.8, 26, 1.2e8, [(1, 32)]),
    ],
    "v27_haah_L7_H1": [new_arm(3.0, 2.50, 6.75, 1.0e8), new_arm(3.5, 4.75, 8.50, 2.0e8), new_arm(4.0, 7.00, 10.50, 1.0e9)],
    "v27_haah_L7_H2": [new_arm(3.0, 4.00, 7.75, 1.5e8), new_arm(3.5, 6.25, 9.75, 3.0e8), new_arm(4.0, 8.25, 12.00, 2.5e9, n=32)],
    "v27_haah_L7_H2c": [new_arm(3.0, 5.25, 8.75, 2.0e8), new_arm(3.5, 7.25, 10.75, 8.0e8), new_arm(4.0, 9.00, 12.50, 4.0e9, n=32)],
    "v27_haah_L7_H3c": [new_arm(3.0, 7.25, 11.50, 3.0e9, n=32), new_arm(3.5, 10.00, 13.00, 3.0e9, n=32)],   # 3.5: bound
    "v27_haah_L7_H4c": [
        new_arm(2.5, 2.00, 13.00, 5.0e8, n=32), new_arm(2.75, 2.00, 13.00, 5.0e8, n=32),
        new_arm(3.0, 10.50, 13.50, 3.0e8, n=32),                        # bound
    ],
}


# Added after the first 478 tasks were submitted; listed (and written to the manifest) after them so
# that their array indices do not move. No pilots: wide grids.
LATE_ARMS = [
    ("v27_haah_L17", new_arm(3.25, 1.25, 5.00, 1.0e8)), ("v27_haah_L17", new_arm(3.75, 2.50, 6.25, 1.0e8)),
    ("v27_haah_L7", new_arm(3.25, 2.00, 5.75, 1.0e8)), ("v27_haah_L7", new_arm(3.75, 3.00, 7.00, 1.0e8)),
    ("v27_1s_X2_S2", new_arm(3.0, 1.00, 10.00, 3.0e8, n=32)), ("v27_1s_X2_S2", new_arm(3.5, 1.00, 11.00, 3.0e8, n=32)),
    ("v27_2s_X2_Z2_S2", new_arm(3.0, 2.00, 11.00, 5.0e8, n=32)), ("v27_2s_X2_Z2_S2", new_arm(3.5, 3.00, 13.00, 2.0e9, n=32)),
    ("v27_3s_X2_X2_Z2_S2", new_arm(3.0, 2.00, 11.00, 1.0e9, n=32)), ("v27_3s_X2_X2_Z2_S2", new_arm(3.5, 3.00, 13.00, 4.0e9, n=32)),
    ("v27_1s_X2_base", new_arm(3.0, -1.00, 4.00, 1.0e8, n=32)), ("v27_2s_X2_Z2_base", new_arm(3.0, -1.00, 4.00, 1.0e8, n=32)),
    ("v27_3s_X2_X2_Z2_base", new_arm(3.0, -1.00, 4.00, 2.0e8, n=32)),
]


def write_manifest():
    tasks = []
    for tag, row in [(tag, row) for tag, rows in ARMS.items() for row in rows] + LATE_ARMS:
        for (beta, lg0, lg1, ng, max_fl, shards) in [row]:
            for sec in ("X_err", "Z_err"):
                cpath = os.path.join(DATA_DIR, f"{tag}_{sec}.code")
                assert os.path.exists(cpath), f"Missing {cpath}"
                for (off, nt, mode) in shards:
                    tid = f"{tag}_{sec}__b{beta:.2f}__o{off}"
                    tasks.append(f"{len(tasks)}|{tid}|{mode}|{cpath}|{beta:.5f}|{nt}|{off}|{lg0:.4f}|{lg1:.4f}|{ng}|{int(max_fl)}")
    assert len({t.split("|")[1] for t in tasks}) == len(tasks), "duplicate task id"
    mpath = os.path.join(WORK_DIR, "manifest_v27.txt")
    with open(mpath, "w") as out:
        out.write("\n".join(tasks) + "\n")
    print(f"Wrote {len(tasks)} tasks (array indices 0-{len(tasks) - 1}) to {mpath}")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    spath = os.path.join(WORK_DIR, "v27_code_specs.json")
    specs = {}
    if os.path.exists(spath):
        with open(spath) as f:
            specs = json.load(f)
    if "manifest" not in sys.argv[1:]:
        for tag, kind, args in JOBS:
            if tag in specs and all(os.path.exists(os.path.join(DATA_DIR, f"{tag}_{s}.code")) for s in ("X_err", "Z_err")):
                continue
            tag, info = build_color_job(tag, *args) if kind == "color" else build_haah_job(tag, *args)
            specs[tag] = info
            print(
                f"  [BUILD] {tag:24s}: N={info['N']:6,d} K={info['K']} M=({info['M_X']},{info['M_Z']}) "
                f"d_min=({info['min_dX']},{info['min_dZ']}) d_mean=({info['mean_dX']:.3f},{info['mean_dZ']:.3f}) "
                f"d_max=({info['max_dX']},{info['max_dZ']}) w_max=({info['max_wX']},{info['max_wZ']}) "
                f"checks/qubit={info['checks_per_qubit']:.3f}",
                flush=True,
            )
            with open(spath, "w") as f:
                json.dump(specs, f, indent=2)
    write_manifest()


if __name__ == "__main__":
    main()

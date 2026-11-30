# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code and manuscript for an MIT 6.S980 (Quantum Error Correction) project on finite welded ("sheaf") CSS quantum memories under thermal Glauber dynamics. Everything lives under `gemini/`; all paths below are relative to it. There is no package, build system, test runner, or linter — just standalone scripts, C++ engines, raw cluster logs, and a REVTeX paper.

## The repo is a versioned lab notebook

Files carry a campaign suffix (`v2` … `v28` for simulation campaigns; the figure script is `render_v26_*` and writes `fig_v26_*` … `fig_v32_*`). Old versions are kept as a historical record, not as live code. **Only the latest generation feeds the current paper**; do not "fix" or refactor superseded versions unless asked.

Current pipeline (see `README.md` for the scientific claims each step backs):

| Step | Script | Reads | Writes |
|---|---|---|---|
| Geometry / algebra checks | `src/verify_3d_local_embeddings_and_L3.py`, `verify_3d_color_welded_algebra.py`, `verify_3d_extensionA_and_regimes.py`, `verify_3d_v24_degree3_balanced.py`, `verify_3d_v25_four_step.py`, `verify_3d_v26_degree4_sheets.py`, `verify_3d_v27_redundancy_tests.py`, `verify_3d_v28_welding_scan.py` | (build codes in memory; V26 also reads `v26_face_pairings.json`, V27 that file and `v27_pairings.json`) | `verified_3d_local_L3_geometry.json`, `verified_3d_color_welded_geometry.json`, `verified_v23_extensionA.json`, `verified_v24_degree3_balanced.json`, `verified_v25_four_step.json`, `verified_v26_degree4_sheets.json`, `verified_v27_redundancy_tests.json`, `verified_v28_welding_scan.json` |
| Exact quotients | `src/verify_local_quotients_and_algebra.py` | (builds codes in memory) | `local_quotient_and_pruning_data.json` |
| Benchmarks parse (toric, Michnicki, Haah) | `src/parse_v20_benchmarks.py` | `cluster_v20_results.txt`, `v20_code_specs.json` | `parsed_v20_benchmarks.json` |
| Surface parse | `src/parse_v21_3d_local.py` | `cluster_v21_results.txt`, `v21_code_specs.json` | `parsed_v21_3d_local.json` |
| Color-code parses | `src/parse_v22_color_welded.py`, `parse_v23_extensionA.py`, `parse_v24_degree3_balanced.py`, `parse_v24b_xxz_clincher.py` | matching `cluster_vNN_results.txt`, `vNN_code_specs.json` | matching `parsed_vNN_*.json` |
| Four-step parse | `src/parse_v25_four_step.py` | `cluster_v25_results.txt`, `v25_code_specs.json`, plus `cluster_v22_results.txt` and `cluster_v24b_results.txt` for the shallower reference arms | `parsed_v25_four_step.json` |
| Raised-degree parse | `src/parse_v26_degree4_sheets.py` | `cluster_v26_results.txt`, `v26_code_specs.json`, plus `cluster_v20_results.txt`, `cluster_v24_results.txt` and `cluster_v24b_results.txt` for the base-code and Haah reference arms | `parsed_v26_degree4_sheets.json` |
| Redundancy-test parse | `src/parse_v27_redundancy_tests.py` | `cluster_v27_results.txt`, `v27_code_specs.json`, plus `cluster_v20_results.txt`, `cluster_v24_results.txt`, `cluster_v24b_results.txt` and `cluster_v26_results.txt` for the committed arms it re-evaluates and the re-runs it checks, and `parsed_v26_degree4_sheets.json` to assert those arms come out unchanged | `parsed_v27_redundancy_tests.json` |
| Welding-scan parse | `src/parse_v28_welding_scan.py` | `cluster_v28_results.txt`, `v28_code_specs.json`, plus `cluster_v27_results.txt` for the V27 arms it uses as references (the loop code on `X5r4_Z3r1`, Haah with and without paired cube checks) and for the repeated tasks it checks, and `parsed_v27_redundancy_tests.json` for the published numbers of those arms | `parsed_v28_welding_scan.json` |
| Figures | `src/render_v26_3d_local_figures.py` | the JSONs above (V25 feeds only `fig_v29_3` panel b, V26 only `fig_v30_5`, V27 only `fig_v31_6`, V28 only `fig_v32_7`) plus `parsed_v17/v18/v19*.json`, `reanalyzed_v16_v17_suiteA.json`, `frozen_interface_predictions.json` | `figures/fig_v26_1..7_*`, `fig_v27_8_*`, `fig_v28_9_*`, `fig_v29_3_*`, `fig_v29_4_*`, `fig_v30_5_*`, `fig_v31_6_*`, `fig_v32_7_*` (`.pdf` and `.png`) |
| Paper | `paper/main.tex` | `figures/fig_v26_1_frontier`, `fig_v26_5_welding_order`, `fig_v29_3_benchmarks_and_color`, `fig_v29_4_scaling_and_boundaries`, `fig_v30_5_raised_degree`, `fig_v31_6_loop_checks`, `fig_v32_7_welding_scan` | `paper/main.pdf` |
| Summary | `proposal_improved.tex` | `paper/references.bib` | `proposal_improved.pdf` (3 pages) |

`parse_v22`, `v23`, `v24` and `v24b` import `eval_thermal_arm`, `eval_iid_arm` and helpers from `parse_v21_3d_local.py`, so a change there re-flows through all five surface and color JSONs; `parse_v20_benchmarks.py` has its own copy of the evaluation. `parse_v27` repeats the `load_ref_arms` calls of `parse_v26` (same files, target sets and seeds) so that the committed arms get the same intervals in both JSONs, and asserts it; change those calls in both or in neither. `parse_v28` imports the evaluation from `parse_v21_3d_local.py` and `bits_part`, `fmt_t` and `trace_stats` from `parse_v27_redundancy_tests.py`. It copies the published numbers of its V27 reference arms from `parsed_v27_redundancy_tests.json` and re-reads the V27 log only for the bootstrap draws its ratios need (its own generator), asserting that the re-read point estimates equal the copied ones, so run `parse_v27` before it. Two steps cannot be re-run from the repo: `src/eval_L3_collared_predictions.py` (adds the collared-prediction keys to `verified_3d_local_L3_geometry.json`) needs the engine binaries and an `interface_patches/` directory that is not committed, so do not regenerate that JSON and expect those keys to survive.

## Commands

Run from `gemini/` (scripts resolve `ROOT` from their own location, so cwd does not actually matter). Requires `numpy`, `scipy`, `matplotlib`.

```bash
python3 src/parse_v21_3d_local.py        # ~2 min; then v20, v22, v23, v24, v24b (v24b imports v24)
python3 src/render_v26_3d_local_figures.py
cd paper && pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
cd .. && pdflatex proposal_improved.tex && bibtex proposal_improved && pdflatex proposal_improved.tex && pdflatex proposal_improved.tex
```

C++ engines (C++20, single translation unit each, binaries are gitignored):

```bash
g++ -O3 -std=c++20 -pthread cluster_v9/kmc_engine_v19_decoders.cpp -o kmc_engine_v19   # current campaigns
g++ -O3 -std=c++20 -pthread cluster_v9/kmc_engine_v27_trace.cpp -o kmc_engine_v27      # V27: V19 plus `traced_readout`
g++ -O3 -std=c++20 -pthread cluster_v9/kmc_engine_v17.cpp -o src/kmc_engine_v17_local  # legacy, frozen predictor only
g++ -O3 -std=c++20 cluster_v9/prep_logicals_sparse.cpp -o prep_logicals_sparse           # V25: ranks and logicals at N ~ 2.4e6
g++ -O3 -std=c++20 -pthread src/eval_coarse_uf.cpp -o src/eval_coarse_uf               # legacy, frozen predictor only
```

`eval_coarse_uf.cpp` `#include`s `kmc_engine_v17.cpp` with `main` renamed so it reuses the decoder verbatim — keep that relationship if the engine moves. `kmc_engine_v27_trace.cpp` does the same with `kmc_engine_v19_decoders.cpp`: it forwards every V19 mode unchanged and adds `traced_readout`, a copy of the `paired_readout` loop with bookkeeping that never touches the RNG, so a change to that loop in V19 has to be mirrored there. The cluster build used `-march=x86-64`.

`kmc_engine_v19` is positional, mode first, thread count last (optional):

```
kmc_engine_v19 verify <file.code>
kmc_engine_v19 prep_logicals <file.raw> <file.code>      # computes ranks, K and dual logicals
kmc_engine_v19 paired_readout <file.code> <beta> <trials> <seed_off> <log10 t0> <log10 t1> <n_grid> <max_flips> [threads]
kmc_engine_v19 iid_readout <file.code> <trials> <seed_off> <p0> <p1> <n_grid> [threads]
kmc_engine_v19 self_test <file.code> <same args as paired_readout>   # also checks every decoder's syndrome
kmc_engine_v27 traced_readout <file.code> <same args as paired_readout> # same trajectories and bits, plus a trace
```

Output is deterministic in the arguments (the RNG seed depends on the global trajectory index, beta, N, K and M_stab), so a committed log line can be reproduced byte for byte by rebuilding the code and re-running the task locally.

`src/test_*.py`, `src/prove_*.py`, `src/reproducibility_certificates.py`, and `src/independent_audit.py` are standalone assertion scripts from earlier versions (run directly with `python3`), not a test suite.

## Architecture

**Code construction (Python).** Builders chain across versions by import rather than living in a library: `cluster_v9/build_v7_rescue.py` supplies the cell-complex class, seeds, and `sheaf_to_css_with_seams`; `build_v9_quarter_million.py` supplies logical-operator pushing; `build_v18_rework.py` supplies `gf2_rank_bigint`; `build_v21_3d_local.py` supplies `apply_step_L3_general` and the torus seed; `build_v22_color_welded.py` supplies `build_flag_color_code`; `build_v23_extensionA.py` supplies the open-boundary variant and `build_complex_from_steps`. Later builders and the `src/` scripts import these via `sys.path.insert(0, ROOT/cluster_v9)`, so the old-numbered files are live dependencies. `apply_step_general` is duplicated in `build_v18_rework.py` and `verify_local_quotients_and_algebra.py` (keep those identical); `verify_3d_local_embeddings_and_L3.py` has a coordinate-tracking variant, `apply_step_3d_tracked`.

A memory is a list of welding steps `(L, rib_coords, "X"|"Z", gadget_mode)` applied to a seed. Shorthand used everywhere (paper, tags, specs): `C3` = one bridge per step at L=3, `R3` = two bridges, `RX3`/`RZ3` = second bridge only in the X/Z step, a `ZX` suffix = that cycle runs Z then X, `X3r2` = one X step at L=3 with 2 bridges, `tor` = torus seed, `plan` = open boundary, `jog1`/`disp` = staggered T-junction, `cc…` = 4.8.8 color-code sheets, `_sd` = self-dual seams. A two-module name like `C3_R3ZX` is coarse-then-fine concatenation of step lists.

Surface builders push the seed logicals through each step and only compute GF(2) ranks for N ≤ 30,000; above that K is assumed, not checked. Color builders call the engine's `prep_logicals`, which does compute K, then assert it and run `self_test`. That `prep_logicals` is a dense N x N elimination and is unusable above a few 1e5 qubits, so the V25 builder (N = 2,391,168) calls `prep_logicals_sparse` instead: it reads the X_err `.raw` file, computes both exact ranks by sparse elimination, draws random kernel vectors of H_X and H_Z, and writes both sector `.code` files once a K x K Gram minor certifies them. Its logical rows are dense, but engine output depends only on their span: on the 3-step record code it reproduces a committed log line byte for byte.

V26 (`build_v26_degree4_sheets.py`) does not change the code at all: it appends products of two neighboring face checks to both check matrices of `v24_2s_X5r4_Z3r1`, one per pair of a perfect matching of the faces, which raises every qubit's check degree by one per matching while leaving K and the logicals untouched. The matchings come from networkx and are frozen in the committed `v26_face_pairings.json`; the builder re-reads that file, so do not delete or regenerate it, or the `F1`/`F1b`/`F2` codes change and the log can no longer be reproduced. (The campaign number collides with the figure script's `render_v26_*` name; they are unrelated.)

V27 (`build_v27_redundancy_tests.py`) adds redundant checks of three more kinds, again without changing any code: more face pairings on the same welded code (`F3`, `F4`; the two extra matchings are frozen in `v27_pairings.json`, same rule as above), "star loops" (`SA`, `SB`, `S2`, `S2F1`: every vertex check moved to the far ends of its edges and every face check moved across its edges, both products of existing checks), and products of disjoint cube checks on Haah's Cubic Code (`H1` … `H4c`, built deterministically from the sublattice x = y = z mod 2, no solver). It also rebuilds the V26 codes under `v27_` names (identical files) for the traced re-runs, and puts the loops on the 1-, 2- and 3-step pure-L=3 two-bridge codes. The arm table lives in the builder; `LATE_ARMS` is written to the manifest after `ARMS` because those tasks were added once the first 478 were queued, so do not merge the two lists.

V28 (`build_v28_welding_scan.py`) builds no new kind of check. It calls the V27 builder (`b27.build_color_job`, after pointing `b27.WORK_DIR`, `DATA_DIR` and `ENGINE` at the V28 directories) to put both loop families on fifteen two-step torus weldings: the full grid of four first steps (`X3r1`, `X3r2`, `X4r3`, `X5r4`) and three second steps (`Z2r1`, `Z3r1`, `Z3r2`), plus the three staggered-junction weldings of V23/V24. Each welding is built unmodified (`base`) and with loops (`S2`) under the tag `v28_2s_<first>_<second>_{base,S2}`; `PRIOR` maps a welding to the tag it had in V22-V24 and the builder asserts the same N. `X3r2_Z3r2` is the code V27 called `2s_X2_Z2`, and `X5r4_Z3r1_S2` is not re-run because V27 measured it. The weldings and the time grids (one per temperature, the same for every welding, flip budgets proportional to N) were fixed before any task ran, so do not retune one welding's grid on its own data.

**`.code` file format.** One file per error sector (`<tag>_X_err.code`, `<tag>_Z_err.code`): header `N M_check M_stab K`, then `M_check` check rows, `M_stab` stabilizer rows, `K` logical rows, each row as `degree q0 q1 …`. For X errors the checks are `H_Z` and stabs are `H_X` (and vice versa).

**Simulation (C++).** `kmc_engine_v19_decoders.cpp` runs continuous-time BKL kinetic Monte Carlo with heat-bath rates and decodes each time-grid snapshot with four decoders on the same trajectory (UF, Cool-UF, Hier-UF, BP-OSD). X and Z sectors are simulated independently and combined in the parsers. Self-dual codes have identical sector files and seeds, so their two sectors are the same simulation.

**Cluster workflow.** Simulations ran on MIT SubMIT via Slurm arrays, not locally. Builders hardcode `WORK_DIR = /work/submit/harshila/6s980_qmem_v9` and module-level `DATA_DIR`/`ENGINE`; to build codes locally, import a builder, overwrite those two attributes, and call its `build_code_job` (building a 500k-qubit code takes well under a minute). V25 instead ran on MIT ORCD (Engaging): `build_v25_four_step.py` takes its work directory from `QMEM_WORK_DIR` (default `~/orcd/scratch/qmem_v25`), needs Python >= 3.10, and `slurm_worker_v25.sh` writes one result file per task so preempted shards can be resubmitted. V26 ran there too (`~/orcd/scratch/qmem_v26`, `slurm_worker_v26.sh`, one manifest line per array element, with `v26_face_pairings.json` copied into the work directory), and so did V27 (`~/orcd/scratch/qmem_v27`, `slurm_worker_v27.sh`, both pairing files in the work directory; its 546-element array has to be submitted in chunks because the preemptable partition accepts 256 jobs per user). V28 ran there as well (`~/orcd/scratch/qmem_v28`, `slurm_worker_v28.sh`, engine `kmc_engine_v27`): an array index runs every manifest line that starts with it, which is one line for a loop-code task and all tasks of one welding for the unmodified codes (seconds each). The concatenated shard outputs are committed as `cluster_vNN_results.txt` — these are the raw data. `.code` files and V20+ manifests are not in the repo.

**Result lines and parsing.** Each line is `task_id | MODE key=value …`. Task ids encode code tag, sector, beta, and trajectory offset (`v22_cc2s_RX3_Z_err__b6.50__o32`; V21 ids carry a `v21__` prefix and use `seed_off = offset + 1`; V20 ids add `bq`/`br`, where `br` is the true beta at J=1). For `PAIRED_READOUT`, each `bits_<decoder>=` holds one string per trajectory over the log-spaced time grid: `2` = decodes correctly and never failed before, `1` = correct after an earlier failure, `0`/`G`/`Q` = fails (`G` = zero syndrome in the wrong logical state), `C` = the trajectory hit `max_flips` before that grid time. Parsers dedupe trajectories by global index, combine sectors, and get `t_0.80` (first grid crossing of recovery probability below 0.80, log-interpolated) with whole-trajectory bootstrap CIs. V27 lines are either `PAIRED_READOUT` or `TRACED_READOUT`; the latter carries the same fields followed by ` trace={"agg":…,"traj":[…]}` (JSON without spaces: energy, nucleation and excursion statistics, described at the top of `kmc_engine_v27_trace.cpp`). Its traced re-runs of committed V20/V24/V24b/V26 tasks must match the committed lines byte for byte, which `parse_v27` checks and reports under `reproduction`. V28 lines have the same two formats. Its `X3r2_Z3r2` tasks at offsets 0 and 16 repeat V27's `2s_X2_Z2` tasks under another task id, so they must carry the same `bits_*` strings, which `parse_v28` checks.

## Invariants to respect

- **Bounds, not measurements.** Capped (`C`) trajectories count as failures. Every `t_80`, `t_80_X`, `t_80_Z` in the V21–V24b JSONs has a `*_status`: `measured`, `lower_bound_flip_cap`, `lower_bound_grid_end`, or `upper_bound_grid_start`. Anything not `measured` must be written with ≥ or ≤ in the paper, README and proposal, and the figure script draws it as an open marker with an arrow. Check the status before quoting a new number.
- **Redundant checks are a budget.** The V26 and V27 variants add unit-coupling terms to the same code, so a lifetime gain there is bought with checks. Quote checks per qubit and mean check degree next to any such number, and do not write that the loop code beats Haah's code without saying which of the two is held equal: by check weight it leads the paired cubic codes tested, by check count it trails them.
- **`L = 2` second steps are finite instances.** Four V28 weldings end in `Z2r1`, an `L = 2` step, which the packing bound excludes as a family (`d_pack(2, 1) ≈ 3.30 > 3`; two of the four have `dim_F > 3` already at two steps). They are the longest-lived loop codes in the scan, so say that they lie outside the `L ≥ 3` family wherever one of their numbers is quoted, and keep the comparison among `L ≥ 3` weldings separate.
- **Grid placement at N ~ 2.4e6.** Each V25 arm's time grid ends about one decade past the limiting sector's `t_80`. Much further out the failed sector is fully disordered and the decoders are killed for memory (`ERROR rc=137`), so do not widen those grids without a pilot.
- **Bootstrap reproducibility.** RNG seeds are fixed and arms are evaluated in sorted order from one generator, so changing draw counts, seeds, or the number or order of `rng` calls changes every later published interval. (This is why `iz` is still drawn when a self-dual arm resamples its single trajectory set jointly.)
- Numbers in `README.md`, `paper/main.tex`, and `proposal_improved.tex` are transcribed from the parsed JSONs. If an analysis change moves a number, update all three and re-render figures.
- `frozen_interface_predictions.json` is a pre-registration: its SHA-256 (`36048c69…a0ff4`, computed over the JSON without the hash field) is asserted by `parse_v18_rework.py`. It covers the probe recipe and the L=2-coarse predictions only, not the L=3 predictions in the paper. Do not edit or regenerate it; re-running `freeze_interface_predictor.py` overwrites it.
- `paper/main.pdf`, `paper/main.bbl`, `proposal_improved.pdf`, `proposal_improved.bbl`, and `figures/*.{pdf,png}` are committed build outputs; rebuild them alongside source changes. Re-rendering rewrites every figure file even when its pixels are unchanged, so restore the ones that did not actually change before committing. LaTeX byproducts are gitignored.
- The paper is 16 pages and the summary 3 (the last holds about two thirds of the reference list). The author has said page count is not a constraint (2026-11-29), so do not cut content to shrink them, but do check the log for overfull tables after editing (Tables II and IV have almost no spare width). The paper's log carries three `float is stuck` warnings (one at the end of the conclusion, where the welding-scan figure and table wait for their page, and a pair in the last appendix) from REVTeX balancing pages; every figure and table still appears, and those pages were checked by eye.
- The L=3 codes are finite instances at scale factor 3; BDL's explicit embedding uses scale factor ≥ 7 with gadgets, so do not describe these codes as covered by BDL's locality or lifetime proofs.

# Design Principles for Compact Three-Dimensional Self-Correcting Quantum Memories (MIT 6.S980)

## Overview
Balasubramanian, Davydova, and Lin (BDL, [arXiv:2605.10943](https://arxiv.org/abs/2605.10943)) built a three-dimensional local stabilizer Hamiltonian that stores a qubit for a time exponential in a power of the system size. They do this by alternately refining and doubling a two-dimensional sheaf code. Their explicit construction uses scale factor $\ell = 8$ and is designed for the proof. One full cycle already has $56{,}312$ qubits, and in our kinetic Monte Carlo simulations at $\beta = 7$ it survives for $t_{80} = 5.9 \times 10^2$, which is 58 times shorter than an 8-qubit closed seed.

Following the approach of Lee *et al.* for ultra-high-rate active codes ([arXiv:2609.30069](https://arxiv.org/abs/2609.30069)), this project takes the BDL construction apart. It identifies four design choices that control finite-size lifetime, tests each in 6,324 controlled simulations, and uses the results to build compact BDL-derived codes embedded in open $\mathbb{R}^3$ (no periodic connections, check range $R_{\max} \le 11.3$, bounded qubits per unit cube).

**Physical model:** $H(\alpha) = \tfrac12 \sum_a J_a(\alpha)(1 - S_a)$ with $J_a(\alpha) = \min(1, (4/w_a)^\alpha)$, independent $X$ and $Z$ Glauber baths, and single-shot Union-Find or BP-OSD decoding. $t_{80}$ is the time at which $p_X(t)\,p_Z(t)$ first drops below 0.8 (48 trajectories per sector, 95% bootstrap intervals).

## Four design choices
1. **Seed topology and rib connectivity.**
   - Closing the open BDL seed into a torus raises $t_{80}$ at $\beta = 7$ from $2.69 \times 10^5$ to $8.74 \times 10^7$ ($325\times$).
   - Doubling preserves the logical qubits if and only if the rib graph is connected and carries every cycle of the surface (a Mayer–Vietoris result). Rib layouts that fail this test inflate $K$ to 30–126 and collapse $t_{80}$ by $4.7 \times 10^4$ to $9.0 \times 10^7$.
2. **Refinement scale, subdivision rule, and decoder.**
   - $\ell \in \{2, 3\}$ with a direct $O(1)$-range embedding and global decoding beats $\ell = 8$ by $1{,}602\times$ on the same seed.
   - Global BP-OSD does not need BDL's second rib.
   - The closed torus then grows at every step for $\beta \ge 6.5$: $t_{80} = 3.38 \times 10^4 \to 2.37 \times 10^5 \to 2.04 \times 10^6 \to 1.54 \times 10^7$ for $k = 0, 2, 3, 4$.
   - Freezing previous cylinder edges wins at two steps; BDL's uniform subdivision wins from three steps on.
3. **Order of doubling steps.**
   - Alternating $X$ and $Z$ steps leaves one sector more than 3,500 times weaker at finite size.
   - $Z_{3,2}X_{2,1}$ (2,072 qubits) gains $229\times$, and $Z_{2,1}Z_{2,1}X_{2,1}$ (8,552 qubits) reaches $t_{80} = 3.00 \times 10^8$ at $\beta = 7$. The optimal depth is three steps.
4. **Checks per qubit versus check weight.**
   - Block lifts raise the number of checks per qubit from 2 to 3 ($[[4,2,2]]$) or 4 ($[[8,6,2]]$, StrongPair), at check weights up to 12 or 24.
   - On one 840-qubit shell at $\alpha = 0$, $t_{80}$ rises from $3.81 \times 10^5$ to $2.89 \times 10^7$ to $3.66 \times 10^{11}$.
   - StrongPair also blocks two-qubit relaxation ($\Delta E_2 = 4$) and lives 3.2–5.6 times longer than $[[8,6,2]]$ at equal size.
   - At $\alpha = 1$ the order reverses: the unlifted shell beats StrongPair by $843\times$.

## Compact constructions
- **Twisted sheaves:** a rank-three sheaf on a genus-two surface, twisted by fixed-point-free order-seven holonomy in $\mathrm{GL}(3,\mathbb{F}_2) \cong \mathrm{PSL}(2,7)$.
  - $N = 3{,}780$, $K = 6$, $w_{\max} = (8,6)$, distance bounds $(32, 27)$ versus $(16, 18)$ untwisted.
  - It outlives the untwisted code by 18.9–144 times across $\alpha$.
- **Self-dual walls:** a punctured torus joined to its $180^\circ$ rotation across an $e \leftrightarrow m$ wall.
  - $N = 1{,}876$, $K = 4$, $w = 6$, with exact $X \leftrightarrow Z$ symmetry.
  - It folds by symplectic halving into a 938-qubit non-CSS code.
- **Regimes:**
  - At $\alpha = 0$, $\gamma_{\min} = 4$ lifts lead (StrongPair above $5.48 \times 10^{11}$; $[[8,6,2]]$ reaches $3.66 \times 10^{11}$ at 6,720 qubits).
  - From $\alpha = 0.5$ on, bounded-weight sheaf codes lead.
  - At $\alpha = 1$, $\beta = 10.5$, the sheaf codes ($5.89 \times 10^8$ to $6.76 \times 10^{11}$) beat every two-step lift by $5.65 \times 10^2$ to $6.82 \times 10^6$.

## Key files
- **Manuscript, summary, and presentation**
  - [paper/main.tex](paper/main.tex) → [paper/main.pdf](paper/main.pdf), with [paper/references.bib](paper/references.bib)
  - [proposal_improved.tex](proposal_improved.tex) → [proposal_improved.pdf](proposal_improved.pdf) (2 pages)
  - [slides/presentation.tex](slides/presentation.tex) → [slides/presentation.pdf](slides/presentation.pdf) (11-slide MIT 6.S980 presentation)
- **Code construction and verification**
  - [src/verify_v39_open_r3.py](src/verify_v39_open_r3.py) → [verified_v39_open_r3.json](verified_v39_open_r3.json): 20 open-$\mathbb{R}^3$ CSS codes and 3 folded non-CSS codes, with checks of commutation, exact $K$, logical bases, check range, and occupancy.
  - [cluster_v9/build_v39_bdl.py](cluster_v9/build_v39_bdl.py) → [v39_code_specs.json](v39_code_specs.json): the 95 CSS codes used in the ablation study.
- **Simulation and analysis**
  - [cluster_v9/run_shard_v39.py](cluster_v9/run_shard_v39.py) with [cluster_v9/kmc_engine_v21.cpp](cluster_v9/kmc_engine_v21.cpp) (Glauber kinetic Monte Carlo with UF and BP-OSD) and [cluster_pkg/kmc_engine.cpp](cluster_pkg/kmc_engine.cpp) (hierarchical RG decoder study)
  - [cluster_v39_results.txt](cluster_v39_results.txt) → [src/parse_v39_bdl.py](src/parse_v39_bdl.py) → [parsed_v39_bdl.json](parsed_v39_bdl.json)
- **Figures**
  - [src/make_slide_geometries.py](src/make_slide_geometries.py) → `slides/figs/slide_geom_1_passive_vs_2d`, `slide_geom_2_barrier_vs_entropy`, `slide_geom_3_bdl_construction`, `slide_geom_4_why_bdl_stalls`, `slide_geom_5_ribs_and_decoding`, `slide_geom_6_three_designs` (Slides 2–5 and 7–8 in [slides/presentation.pdf](slides/presentation.pdf))
  - [src/make_slide_diagram.py](src/make_slide_diagram.py) → `slides/figs/slide_fig_0_bdl_diagram` (Fig. 1 in [paper/main.pdf](paper/main.pdf))
  - [src/make_slide_figs.py](src/make_slide_figs.py) → `slides/figs/slide_fig_1_bdl_stall_vs_compact`, `slide_fig_2_self_correcting_growth`, `slide_fig_3_ribs_and_decoders`, `slide_fig_4_pinning_vs_weight`, `slide_fig_5_vs_existing_codes` (Figs. 2–4 and 6–7 in [paper/main.pdf](paper/main.pdf) and Slides 6 and 9–10 in [slides/presentation.pdf](slides/presentation.pdf))
  - [src/make_figs_v39_schematics.py](src/make_figs_v39_schematics.py) → `figures/fig_4_compact_bdl_constructions` (Fig. 5 in [paper/main.pdf](paper/main.pdf)) and supplementary `figures/fig_1_bdl_anatomy_and_flow`
  - [src/make_figs_v39_numerics.py](src/make_figs_v39_numerics.py) → supplementary multi-panel summaries `figures/fig_2_bdl_ablations`, `fig_3_multistep_scaling_and_bias`, `fig_5_alpha_crossover_and_psl27`, `fig_6_pareto_frontiers`
- **GitHub archive:** https://github.com/rohanbodke/qec/tree/main/gemini

#!/usr/bin/env python3
"""
make_slide_figs.py
Generates 5 ultra-clean, plain-English, slide-readable (13-15 pt) numerical figures
for the MIT 6.S980 presentation in slides/figs/:
  1. slide_fig_1_bdl_stall_vs_compact.{pdf,png}
  2. slide_fig_2_self_correcting_growth.{pdf,png}
  3. slide_fig_3_ribs_and_decoders.{pdf,png}
  4. slide_fig_4_pinning_vs_weight.{pdf,png}
  5. slide_fig_5_vs_existing_codes.{pdf,png}

All numbers are loaded dynamically from parsed_v39_bdl.json, parsed_v38_principles.json,
parsed_v20_benchmarks.json, cluster_results_all.txt, and cluster_v6_results.txt.
"""

import json
import re
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "slides" / "figs"
ART_DIR = Path("/Users/harshilavlani/.gemini/antigravity/brain/35299b0d-7439-4f8e-8617-0b646151a931")
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 13.5,
    "axes.labelsize": 14.5,
    "xtick.labelsize": 13.0,
    "ytick.labelsize": 13.0,
    "legend.fontsize": 12.2,
    "axes.linewidth": 1.15,
    "xtick.major.width": 1.05,
    "ytick.major.width": 1.05,
    "xtick.major.size": 5.0,
    "ytick.major.size": 5.0,
    "xtick.minor.size": 2.8,
    "ytick.minor.size": 2.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# High-contrast colorblind-safe slide palette
BLUE = "#0072B2"
SKY = "#38BDF8"
TEAL = "#0D9488"
GREEN = "#009E73"
AMBER = "#D97706"
RED = "#D55E00"
CRIMSON = "#991B1B"
SLATE = "#64748B"
CHARCOAL = "#1E293B"
CHESTNUT = "#7F3B08"
ROSE = "#AD1457"

D39 = json.load(open(ROOT / "parsed_v39_bdl.json"))
D38 = json.load(open(ROOT / "parsed_v38_principles.json"))
D20 = json.load(open(ROOT / "parsed_v20_benchmarks.json"))
ARMS39 = D39["arms_walpha"]
ARMS38 = D38["arms_walpha"]


def get_uf(tag, a, b, src="v39"):
    key = f"{tag}__a{a:.2f}__b{b:.3f}"
    rec = (ARMS39 if src == "v39" else ARMS38)[key]
    u = rec["decoders"]["uf"]
    lo, hi = u["t_80_ci95"]
    return u["t_80"], lo, hi, u["t_80_crossed"], rec["N"], rec["K"]


def get_toric2d_b7():
    out = {}
    for line in open(ROOT / "cluster_results_all.txt"):
        m = re.search(
            r"KMC_Q\|toric2d_L(12|20|30)_Xerr\.code\|.*beta=7\.00 dec=uf N=(\d+) trials=\d+ mean_t=([0-9.e+-]+) sem_t=([0-9.e+-]+)",
            line,
        )
        if m:
            L, N_val, mt, st = int(m.group(1)), int(m.group(2)), float(m.group(3)), float(m.group(4))
            out[L] = (N_val, mt, max(mt - 1.96 * st, mt * 0.1), mt + 1.96 * st)
    return out


def get_gucaha_n11_b7():
    Ns, mts = [], []
    for line in open(ROOT / "cluster_v6_results.txt"):
        m = re.search(
            r"kmc__caha_n11_code_\d+_X_err__uniform__uf__b7\.00 \| KMC dec=uf beta=7\.00 N=(\d+) K=1 trials=\d+ mean_t=([0-9.e+-]+)",
            line,
        )
        if m:
            Ns.append(int(m.group(1)))
            mts.append(float(m.group(2)))
    mt = float(np.mean(mts))
    sem = float(np.std(mts, ddof=1) / np.sqrt(len(mts)))
    return float(np.mean(Ns)), mt, max(mt - sem, mt * 0.1), mt + sem


def plabel(ax, s, dx=-0.13, dy=1.03):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=15.5, fontweight="bold",
            ha="left", va="bottom")


def clean_spines(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(direction="out", top=False, right=False)


def save_slide_fig(fig, name):
    for ext in ("pdf", "png"):
        out = OUT_DIR / f"{name}.{ext}"
        fig.savefig(out, dpi=300 if ext == "png" else None, bbox_inches="tight", pad_inches=0.14)
        shutil.copy(out, ART_DIR / out.name)
    plt.close(fig)
    print("wrote", name)


# =====================================================================================
# Slide Fig 1: Why original BDL (l=8) stalls & how compact closed-torus BDL (l=2) fixes it
# =====================================================================================
def slide_fig_1():
    fig, ax = plt.subplots(figsize=(9.8, 4.1))
    rows = [
        ("v39_plan_L8r2_unif_s2", r"Original BDL ($\ell = 8$, open planar, 56k qubits)", RED),
        ("v39_ht4_L2r1_s0",       r"Closed-torus seed ($k = 0$, 8 qubits)", SLATE),
        ("v39_ht4_L2r1_unif_s2",  r"Compact torus BDL ($\ell = 2$, 2 steps, 1.3k qubits)", BLUE),
        ("v39_ht4_3s_Z2_Z2_X2",   r"Balanced torus BDL ($\ell = 2$, 3 steps, 8.6k qubits)", GREEN),
    ]
    ys = np.arange(len(rows))[::-1]
    seed_val = get_uf("v39_ht4_L2r1_s0", 0.0, 7.0)[0]
    base = 1e2

    for y, (tag, lab, col) in zip(ys, rows):
        v, lo, hi, _, _, _ = get_uf(tag, 0.0, 7.0)
        ax.barh(y, v - base, height=0.56, left=base, color=col, alpha=0.88, edgecolor=CHARCOAL, linewidth=0.9, zorder=3)
        ax.errorbar(v, y, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="none",
                    ecolor=CHARCOAL, elinewidth=1.6, capsize=4.5, capthick=1.4, zorder=4)

    ax.axvline(seed_val, color=SLATE, lw=1.2, ls="--", zorder=2)
    ax.set_xscale("log")
    ax.set_xlim(base, 1e9)
    ax.set_xticks([1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9])
    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rows])
    ax.set_xlabel(r"Memory lifetime $t_{80}$ at $\beta = 7$ (uniform coupling $J = 1$)")
    ax.grid(axis="x", lw=0.5, alpha=0.35, zorder=1)
    ax.minorticks_off()
    clean_spines(ax)
    save_slide_fig(fig, "slide_fig_1_bdl_stall_vs_compact")


# =====================================================================================
# Slide Fig 2: Self-correcting growth across full recursion steps (k = 0, 2, 3, 4)
# =====================================================================================
def slide_fig_2():
    fig, axs = plt.subplots(1, 2, figsize=(10.6, 4.4), gridspec_kw=dict(wspace=0.32))

    # Panel (a): Full-cycle growth k = 0, 2, 3, 4 across beta = 6.5, 7.0, 7.5
    ax = axs[0]
    step_tags = [
        (0, "v39_ht4_L2r1_s0"),
        (2, "v39_ht4_L2r1_unif_s2"),
        (3, "v39_ht4_L2r1_unif_s3"),
        (4, "v39_ht4_L2r1_unif_s4"),
    ]
    for beta, col, mk, lab in [
        (6.5, SKY,   "o", r"Compact torus BDL ($\beta = 6.5$)"),
        (7.0, BLUE,  "s", r"Compact torus BDL ($\beta = 7.0$)"),
        (7.5, GREEN, "D", r"Compact torus BDL ($\beta = 7.5$)"),
    ]:
        xs, vs, los, his = [], [], [], []
        for idx, (k_step, tag) in enumerate(step_tags):
            key = f"{tag}__a0.00__b{beta:.3f}"
            if key in ARMS39:
                v, lo, hi, _, _, _ = get_uf(tag, 0.0, beta)
                xs.append(idx); vs.append(v); los.append(lo); his.append(hi)
        ax.plot(xs, vs, color=col, lw=2.3, marker=mk, ms=7.5, label=lab, zorder=3)
        ax.fill_between(xs, los, his, color=col, alpha=0.14, lw=0, zorder=2)

    # Stalled original BDL (l=8, k=2) at beta = 7.0
    v_l8, lo_l8, hi_l8, _, _, _ = get_uf("v39_plan_L8r2_unif_s2", 0.0, 7.0)
    ax.errorbar([1], [v_l8], yerr=[[v_l8 - lo_l8], [hi_l8 - v_l8]], fmt="X", color=RED,
                ms=9.5, elinewidth=1.6, capsize=4.0, label=r"Original BDL ($\ell = 8$, $\beta = 7.0$)", zorder=4)

    ax.set_yscale("log")
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["$k = 0$\n(8q)", "$k = 2$\n(1.3kq)", "$k = 3$\n(12kq)", "$k = 4$\n(190kq)"])
    ax.set_xlim(-0.25, 3.25)
    ax.set_ylim(2e2, 8e7)
    ax.set_xlabel("Full BDL recursion step")
    ax.set_ylabel(r"Memory lifetime $t_{80}$")
    ax.grid(lw=0.45, alpha=0.3)
    ax.minorticks_off()
    clean_spines(ax)
    plabel(ax, "(a)", -0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)

    # Panel (b): Lifetime vs physical qubits N at beta = 7.0 (Compact BDL grows vs 2D Toric shrinks)
    ax = axs[1]
    Ns_bdl, vs_bdl, lo_bdl, hi_bdl = [], [], [], []
    for _, tag in step_tags:
        v, lo, hi, _, N_val, _ = get_uf(tag, 0.0, 7.0)
        Ns_bdl.append(N_val); vs_bdl.append(v); lo_bdl.append(lo); hi_bdl.append(hi)
    ax.plot(Ns_bdl, vs_bdl, color=BLUE, lw=2.4, marker="s", ms=7.5,
            label=r"Compact torus BDL ($\ell = 2$, $k = 0 \to 4$)", zorder=3)
    ax.fill_between(Ns_bdl, lo_bdl, hi_bdl, color=BLUE, alpha=0.14, lw=0, zorder=2)

    tor2 = get_toric2d_b7()
    Ls = [12, 20, 30]
    Ns_t = [tor2[L][0] for L in Ls]
    vs_t = [tor2[L][1] for L in Ls]
    lo_t = [tor2[L][2] for L in Ls]
    hi_t = [tor2[L][3] for L in Ls]
    ax.plot(Ns_t, vs_t, color=AMBER, lw=2.3, ls="--", marker="o", ms=7.5,
            label=r"2D toric code ($L = 12 \to 20 \to 30$)", zorder=3)
    ax.fill_between(Ns_t, lo_t, hi_t, color=AMBER, alpha=0.15, lw=0, zorder=2)

    v_l8, lo_l8, hi_l8, _, N_l8, _ = get_uf("v39_plan_L8r2_unif_s2", 0.0, 7.0)
    ax.errorbar([N_l8], [v_l8], yerr=[[v_l8 - lo_l8], [hi_l8 - v_l8]], fmt="X", color=RED,
                ms=9.5, elinewidth=1.6, capsize=4.0, label=r"Original BDL ($\ell = 8$, open, 56kq)", zorder=4)

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(5, 3.5e5); ax.set_ylim(2e2, 8e7)
    ax.set_xticks([1e1, 1e2, 1e3, 1e4, 1e5])
    ax.set_xlabel(r"Physical qubits $N$ (at $\beta = 7.0$)")
    ax.set_ylabel("Memory lifetime")
    ax.grid(lw=0.45, alpha=0.3)
    ax.minorticks_off()
    clean_spines(ax)
    plabel(ax, "(b)", -0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=1, frameon=False)

    save_slide_fig(fig, "slide_fig_2_self_correcting_growth")


# =====================================================================================
# Slide Fig 3: What breaks vs. what works in BDL ribs & decoding
# =====================================================================================
def slide_fig_3():
    fig, axs = plt.subplots(1, 2, figsize=(10.8, 4.4), gridspec_kw=dict(width_ratios=[1.12, 1.0], wspace=0.38))

    # Panel (a): 5 clean horizontal bars at beta = 7.0
    ax = axs[0]
    rib_rows = [
        ("v39_ht4_L3r2_froz_s2",   r"2-rib ($\#$, $\ell = 3$)", BLUE),
        ("v39_ht4_L2r1_froz_s2",   r"1-rib ($+$, $\ell = 2$)", TEAL),
        ("v39_ht4_L3r1_froz_s2",   r"1-rib ($+$, $\ell = 3$)", AMBER),
        ("v39_ht4_L3_oddgap_s2",   r"Gapped ribs ($\ell = 3$)", RED),
        ("v39_ht4_L3_cb3rib_s2",   r"Broken 3-seg T ribs ($\ell = 3$)", CRIMSON),
    ]
    ys = np.arange(len(rib_rows))[::-1]
    left_base = 1e-3
    for y, (tag, lab, col) in zip(ys, rib_rows):
        v, lo, hi, _, _, _ = get_uf(tag, 0.0, 7.0)
        ax.barh(y, v - left_base, left=left_base, height=0.56, color=col, alpha=0.88,
                edgecolor=CHARCOAL, linewidth=0.9, zorder=3)
        ax.errorbar(v, y, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="none",
                    ecolor=CHARCOAL, elinewidth=1.5, capsize=4.0, zorder=4)

    ax.set_xscale("log")
    ax.set_xlim(left_base, 3e6)
    ax.set_xticks([1e-3, 1e-1, 1e1, 1e3, 1e5])
    ax.set_yticks(ys)
    ax.set_yticklabels([r[1] for r in rib_rows])
    ax.set_xlabel(r"Memory lifetime $t_{80}$ at $\beta = 7$")
    ax.grid(axis="x", lw=0.45, alpha=0.3)
    ax.minorticks_off()
    clean_spines(ax)
    plabel(ax, "(a)", -0.04)

    # Panel (b): Local RG vs Global BP-OSD decoder (P_L vs p)
    ax = axs[1]
    RT = D39["rg_threshold"]
    def get_pl(tag, dec):
        pts = sorted((v["p"], v["P_L"], v["sem"]) for v in RT.values()
                     if v["tag"] == tag and v["sector"] == "Z_err" and v["dec"] == dec)
        return np.array(pts)

    curves = [
        ("v39_plan_L3r2_unif_s2", "rg_strict", BLUE,  "-",  "o", r"Open 2-rib ($\ell = 3$), local RG"),
        ("v39_plan_L3r1_unif_s2", "rg_strict", AMBER, "-",  "s", r"Open 1-rib ($\ell = 3$), local RG"),
        ("v39_ht4_L2r1_unif_s2",  "rg_strict", SLATE, "--", "^", r"Torus 1-rib ($\ell = 2$), local RG"),
        ("v39_ht4_L2r1_unif_s2",  "bposd",     GREEN, "-",  "D", r"Torus 1-rib ($\ell = 2$), global BP-OSD"),
    ]
    for tag, dec, col, ls, mk, lab in curves:
        arr = get_pl(tag, dec)
        ax.errorbar(arr[:, 0], arr[:, 1], yerr=arr[:, 2], color=col, ls=ls, lw=2.2,
                    marker=mk, ms=6.8, capsize=3.0, elinewidth=1.2, label=lab, zorder=3)

    ax.set_xscale("log")
    ax.set_xlim(0.0045, 0.11)
    ax.set_ylim(-0.025, 0.82)
    ax.set_xlabel(r"Physical error rate $p$")
    ax.set_ylabel(r"Logical failure probability $P_L$")
    ax.grid(lw=0.45, alpha=0.3)
    clean_spines(ax)
    plabel(ax, "(b)", -0.18)
    ax.legend(loc="upper center", bbox_to_anchor=(0.45, -0.22), ncol=1, frameon=False)

    save_slide_fig(fig, "slide_fig_3_ribs_and_decoders")


# =====================================================================================
# Slide Fig 4: Check-weight vs. qubit-pinning tradeoff across hardware penalty alpha
# =====================================================================================
def slide_fig_4():
    fig, ax = plt.subplots(figsize=(8.6, 4.3))
    alphas = [0.25, 0.50, 1.00]
    series = [
        ("v39_ht4_surf_2s_Z3X2_2rib", BLUE,  "o", r"Light-check BDL ($w \leq 6$, 2 checks/qubit)"),
        ("v39_ht4_p422_2s_Z3X2",      GREEN, "^", r"3-check block lift ($w \leq 12$)"),
        ("v39_ht4_862_2s_Z2X2",       RED,   "s", r"4-check block lift ($w \leq 12$)"),
    ]
    for tag, col, mk, lab in series:
        vs, los, his = [], [], []
        for a in alphas:
            v, lo, hi, _, _, _ = get_uf(tag, a, 8.5)
            vs.append(v); los.append(lo); his.append(hi)
        ax.plot(alphas, vs, color=col, lw=2.6, marker=mk, ms=8.5, label=lab, zorder=3)
        ax.fill_between(alphas, los, his, color=col, alpha=0.14, lw=0, zorder=2)

    ax.set_yscale("log")
    ax.set_xticks(alphas)
    ax.set_xticklabels(["0.25\n(mild penalty)", "0.50\n(moderate penalty)", "1.00\n(linear $4/w$ penalty)"])
    ax.set_xlim(0.20, 1.05)
    ax.set_ylim(2e3, 1.5e12)
    ax.set_yticks([1e4, 1e6, 1e8, 1e10, 1e12])
    ax.set_xlabel(r"Hardware check-weight penalty exponent $\alpha$  [$J_a = \min(1, (4/w_a)^\alpha)$]")
    ax.set_ylabel(r"Memory lifetime $t_{80}$ at $\beta = 8.5$")
    ax.grid(lw=0.45, alpha=0.3)
    ax.minorticks_off()
    clean_spines(ax)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#CBD5E1", framealpha=0.95)

    save_slide_fig(fig, "slide_fig_4_pinning_vs_weight")


# =====================================================================================
# Slide Fig 5: Head-to-head vs. Haah, 2D Toric, Michnicki Welded, & Layer codes
# =====================================================================================
def slide_fig_5():
    fig, axs = plt.subplots(1, 2, figsize=(13.6, 4.6), gridspec_kw=dict(width_ratios=[1.05, 1.05], wspace=0.86))

    tor2 = get_toric2d_b7()
    _, caha_v, caha_lo, caha_hi = get_gucaha_n11_b7()
    mrec = D20["arms"]["v20_mich1c_L4__br7.00"]["decoders"]["uf"]
    mich_v, (mich_lo, mich_hi) = mrec["t_80"], mrec["t_80_ci95"]

    bdl_orig = get_uf("v39_plan_L8r2_unif_s2", 0.0, 7.0)
    bdl_light_a0 = get_uf("v39_ht4_surf_2s_Z3X2_2rib", 0.0, 7.0)
    bdl_lift_a0 = get_uf("v39_ht4_862_2s_Z2X2", 0.0, 7.0)
    haah7_a0 = get_uf("v31_haah_L7", 0.0, 7.0, src="v38")

    # Panel (a): Equal check strength (alpha = 0, beta = 7.0)
    ax = axs[0]
    rows_a = [
        (r"Original BDL ($\ell = 8$, open, 56kq)",      bdl_orig[0],     bdl_orig[1],     bdl_orig[2],     True,  SLATE),
        ("Michnicki 3D welded (2.9kq)",                 mich_v,          mich_lo,         mich_hi,         True,  ROSE),
        ("2D toric code ($L = 20$, 800q)*",             tor2[20][1],     tor2[20][2],     tor2[20][3],     True,  CHESTNUT),
        ("3D random layer code (2.2kq)*",               caha_v,          caha_lo,         caha_hi,         True,  AMBER),
        (r"Compact BDL ($w \leq 6$, open, 2.1kq)",      bdl_light_a0[0], bdl_light_a0[1], bdl_light_a0[2], True,  BLUE),
        ("Compact BDL (4-check lift, open, 6.7kq)",     bdl_lift_a0[0],  bdl_lift_a0[1],  bdl_lift_a0[2],  True,  GREEN),
        ("Haah cubic ($L = 7$, periodic, 686q)",        haah7_a0[0],     haah7_a0[1],     haah7_a0[2],     False, CHARCOAL),
    ]
    ys_a = np.arange(len(rows_a))
    base_a = 1e2
    for y, (lab, v, lo, hi, crossed, col) in zip(ys_a, rows_a):
        if crossed:
            ax.barh(y, v - base_a, left=base_a, height=0.58, color=col, alpha=0.88,
                    edgecolor=CHARCOAL, linewidth=0.9, zorder=3)
            ax.errorbar(v, y, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="none",
                        ecolor=CHARCOAL, elinewidth=1.4, capsize=3.8, zorder=4)
        else:
            ax.barh(y, v - base_a, left=base_a, height=0.58, facecolor="white", edgecolor=col,
                    hatch="///", linewidth=1.4, zorder=3)
            ax.plot(v, y, marker=">", color=col, mfc="white", mew=1.8, ms=9.5, zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(base_a, 3e14)
    ax.set_xticks([1e2, 1e5, 1e8, 1e11, 1e14])
    ax.set_yticks(ys_a)
    ax.set_yticklabels([r[0] for r in rows_a], fontsize=12.2)
    ax.set_xlabel(r"Lifetime, equal checks ($\alpha = 0$, $\beta = 7.0$)", fontsize=13.5)
    ax.grid(axis="x", lw=0.45, alpha=0.3)
    ax.minorticks_off()
    clean_spines(ax)
    plabel(ax, "(a)", -0.04)

    # Panel (b): Weight-penalized (alpha = 1.0, beta = 10.5)
    ax = axs[1]
    bdl_lift_a1 = get_uf("v39_ht4_862_2s_Z2X2", 1.0, 10.5)
    haah7_a1 = get_uf("v31_haah_L7", 1.0, 10.5, src="v38")
    haah13_a1 = get_uf("v31_haah_L13", 1.0, 10.5, src="v38")
    bdl_light_a1 = get_uf("v39_ht4_surf_2s_Z3X2_2rib", 1.0, 10.5)

    rows_b = [
        ("Compact BDL (4-check lift, open, 6.7kq)",   bdl_lift_a1[0],  bdl_lift_a1[1],  bdl_lift_a1[2],  True,  RED),
        ("Haah cubic ($L = 7$, periodic, 686q)",      haah7_a1[0],     haah7_a1[1],     haah7_a1[2],     True,  CHARCOAL),
        ("Haah cubic ($L = 13$, periodic, 4.4kq)",    haah13_a1[0],    haah13_a1[1],    haah13_a1[2],    False, CHARCOAL),
        (r"Compact BDL ($w \leq 6$, open, 2.1kq)",    bdl_light_a1[0], bdl_light_a1[1], bdl_light_a1[2], True,  BLUE),
    ]
    ys_b = np.arange(len(rows_b))
    base_b = 1e4
    for y, (lab, v, lo, hi, crossed, col) in zip(ys_b, rows_b):
        if crossed:
            ax.barh(y, v - base_b, left=base_b, height=0.52, color=col, alpha=0.88,
                    edgecolor=CHARCOAL, linewidth=0.9, zorder=3)
            ax.errorbar(v, y, xerr=[[max(v - lo, 0)], [max(hi - v, 0)]], fmt="none",
                        ecolor=CHARCOAL, elinewidth=1.4, capsize=3.8, zorder=4)
        else:
            ax.barh(y, v - base_b, left=base_b, height=0.52, facecolor="white", edgecolor=col,
                    hatch="///", linewidth=1.4, zorder=3)
            ax.plot(v, y, marker=">", color=col, mfc="white", mew=1.8, ms=9.5, zorder=5)

    ax.set_xscale("log")
    ax.set_xlim(base_b, 4e12)
    ax.set_xticks([1e4, 1e6, 1e8, 1e10, 1e12])
    ax.set_yticks(ys_b)
    ax.set_yticklabels([r[0] for r in rows_b], fontsize=12.2)
    ax.set_xlabel(r"Lifetime, weight penalty ($\alpha = 1$, $\beta = 10.5$)", fontsize=13.5)
    ax.grid(axis="x", lw=0.45, alpha=0.3)
    ax.minorticks_off()
    clean_spines(ax)
    plabel(ax, "(b)", -0.04)

    handles = [
        Patch(facecolor=BLUE, edgecolor=CHARCOAL, alpha=0.88, label="Measured $t_{80}$ (*single-sector mean)"),
        Patch(facecolor="white", edgecolor=CHARCOAL, hatch="///", linewidth=1.3, label="Simulation cap lower bound ($>$)"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.17))

    save_slide_fig(fig, "slide_fig_5_vs_existing_codes")


if __name__ == "__main__":
    slide_fig_1()
    slide_fig_2()
    slide_fig_3()
    slide_fig_4()
    slide_fig_5()

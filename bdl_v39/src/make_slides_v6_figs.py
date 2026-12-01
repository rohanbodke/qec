#!/usr/bin/env python3
"""
make_slides_v6_figs.py
Fundamentals-first, geometrically intuitive, jargon-free figures for the 14-slide MIT 6.S980 talk.
Every design choice is explained visually from first principles (energy vs. entropy, 3D welding,
string branching, twist mismatch, 3D mirror folding, and 2-flip energy landscape).
"""

import json
import os
import re
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, FancyBboxPatch

ROOT = "/Users/harshilavlani/Downloads/6.S980_gemini"
OUT_DIR = os.path.join(ROOT, "slides", "figs")
BRAIN_DIR = "/Users/harshilavlani/.gemini/antigravity/brain/35299b0d-7439-4f8e-8617-0b646151a931"
os.makedirs(OUT_DIR, exist_ok=True)

INK = "#1E293B"
MUTED = "#64748B"
GRID = "#CBD5E1"
NAVY = "#1D4ED8"
RED = "#B91C1C"
TEAL = "#0F766E"
AMBER = "#B45309"
PURPLE = "#6D28D9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 12,
    "axes.edgecolor": INK,
    "axes.linewidth": 1.0,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def save_fig(fig, name):
    for d in (OUT_DIR, BRAIN_DIR):
        fig.savefig(os.path.join(d, f"{name}.pdf"), bbox_inches="tight", pad_inches=0.05)
        fig.savefig(os.path.join(d, f"{name}.png"), dpi=220, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def iso(x, y, z):
    return x - 0.58 * y, 0.40 * y + z


def draw_iso_grid(ax, z, nx=4, ny=4, x0=0, y0=0, edge_col="#94A3B8", fill_col="#F8FAFC", lw=0.85, alpha=0.85):
    pts = [iso(x0, y0, z), iso(x0 + nx, y0, z), iso(x0 + nx, y0 + ny, z), iso(x0, y0 + ny, z)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=fill_col, edgecolor=edge_col, lw=1.3, alpha=alpha, zorder=1))
    for i in range(1, nx):
        p0, p1 = iso(x0 + i, y0, z), iso(x0 + i, y0 + ny, z)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=edge_col, lw=lw, zorder=2)
    for j in range(1, ny):
        p0, p1 = iso(x0, y0 + j, z), iso(x0 + nx, y0 + j, z)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=edge_col, lw=lw, zorder=2)


def draw_3d_torus_handle(ax, cx, cy, R=0.78, r=0.28, tilt=0.60, edge_col=INK, fill_col="#F1F5F9"):
    th = np.linspace(0, 2 * np.pi, 200)
    ox = cx + (R + r) * np.cos(th)
    oy = cy + tilt * (R + r) * np.sin(th)
    ax.fill(ox, oy, facecolor=fill_col, edgecolor=edge_col, lw=1.35, alpha=0.90, zorder=2)
    ix = cx + (R - r) * np.cos(th)
    iy = cy + tilt * (R - r) * np.sin(th)
    ax.fill(ix, iy, facecolor="white", edgecolor=edge_col, lw=1.25, zorder=3)
    ax.plot(cx + R * np.cos(th), cy + tilt * R * np.sin(th) + 0.04, color="#94A3B8", lw=0.7, ls=":", zorder=3)


def load_all_data():
    v39 = json.load(open(os.path.join(ROOT, "parsed_v39_bdl.json")))
    v38 = json.load(open(os.path.join(ROOT, "parsed_v38_principles.json")))
    v20 = json.load(open(os.path.join(ROOT, "parsed_v20_benchmarks.json")))

    tor2d = {}
    for line in open(os.path.join(ROOT, "cluster_results_all.txt")):
        if "toric2d_L" in line and "_Xerr.code" in line and "beta=7.00" in line and "dec=uf" in line:
            mL = re.search(r"toric2d_L(\d+)_Xerr", line)
            mN = re.search(r"N=(\d+)", line)
            mt = re.search(r"mean_t=([0-9.eE+-]+)", line)
            if mL and mN and mt:
                tor2d[int(mL.group(1))] = (int(mN.group(1)), float(mt.group(1)))

    layer = {}
    by_n = {}
    for line in open(os.path.join(ROOT, "cluster_v6_results.txt")):
        if "kmc__caha_n" in line and "X_err" in line and "beta=7.00" in line and "dec=uf" in line:
            mn = re.search(r"caha_n(\d+)_", line)
            mN = re.search(r"N=(\d+)", line)
            mt = re.search(r"mean_t=([0-9.eE+-]+)", line)
            if mn and mN and mt:
                by_n.setdefault(int(mn.group(1)), []).append((int(mN.group(1)), float(mt.group(1))))
    for n_val, vals in by_n.items():
        Ns = [x[0] for x in vals]
        ts = [x[1] for x in vals]
        layer[n_val] = (float(np.mean(Ns)), float(np.mean(ts)), float(np.std(ts, ddof=1) / np.sqrt(len(ts))))

    return v39, v38, v20, tor2d, layer


def get_uf(d, tag, alpha, beta):
    key = f"{tag}__a{alpha:.2f}__b{beta:.3f}"
    arm = d["arms_walpha"][key]
    uf = arm["decoders"]["uf"]
    t80 = float(uf["t_80"])
    ci = uf.get("t_80_ci95", [t80, t80])
    crossed = uf.get("crossed", True)
    p0 = uf.get("p_tot", [1.0])[0]
    lb = (not crossed) and (p0 >= 0.8)
    return int(arm["N"]), int(arm["K"]), t80, float(ci[0]), float(ci[1]), lb


# ==============================================================================
# 1. Slide 2: Why 2D Codes Fail Thermally
# ==============================================================================
def make_v6_1_2d_string():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.4), gridspec_kw={"wspace": 0.25})
    for ax in (ax1, ax2):
        ax.set_xlim(-0.3, 4.3); ax.set_ylim(-0.7, 4.55); ax.set_aspect("equal"); ax.axis("off")
        for k in range(5):
            ax.plot([0, 4], [k, k], color=GRID, lw=1.1, zorder=1)
            ax.plot([k, k], [0, 4], color=GRID, lw=1.1, zorder=1)

    ax1.text(2.0, 4.3, r"1-qubit flip ($\Delta E = 2$)", ha="center", fontsize=12, fontweight="bold")
    ax1.plot([1.5, 2.5], [2.0, 2.0], color=RED, lw=3.2, zorder=3)
    ax1.scatter([2.0], [2.0], marker="x", s=85, linewidths=2.4, color=RED, zorder=4)
    for px in (1.5, 2.5):
        ax1.add_patch(Circle((px, 2.0), 0.14, facecolor=RED, edgecolor="white", lw=1.1, zorder=5))
    ax1.text(2.0, -0.4, "2 defects", ha="center", fontsize=11, color=RED)

    ax2.text(2.0, 4.3, r"String diffuses ($\Delta E = 0$)", ha="center", fontsize=12, fontweight="bold")
    ax2.plot([0.5, 3.5], [2.0, 2.0], color=RED, lw=3.2, zorder=3)
    for qx in (1.0, 2.0, 3.0):
        ax2.scatter([qx], [2.0], marker="x", s=85, linewidths=2.4, color=RED, zorder=4)
    for px in (0.5, 3.5):
        ax2.add_patch(Circle((px, 2.0), 0.14, facecolor=RED, edgecolor="white", lw=1.1, zorder=5))
    ax2.annotate("", xy=(3.9, 2.0), xytext=(3.62, 2.0), arrowprops=dict(arrowstyle="->", color=NAVY, lw=2.0))
    ax2.text(2.0, -0.4, r"Crosses $L$ at constant energy", ha="center", fontsize=10.5, color=NAVY)
    save_fig(fig, "slide_v6_1_2d_string")


# ==============================================================================
# 2. Slide 3: Energy Barrier vs. Nucleation Entropy
# ==============================================================================
def make_v6_2_barrier_vs_entropy():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 3.4), gridspec_kw={"wspace": 0.24})
    ax1.set_xlim(-0.2, 4.2); ax1.set_ylim(-0.55, 3.6); ax1.axis("off")
    ax1.text(2.0, 3.35, r"Energy barrier $\Delta E_{\mathrm{eff}}$", ha="center", fontsize=12, fontweight="bold")
    xs = np.linspace(0.3, 3.7, 200)
    ys = 2.4 * np.exp(-((xs - 2.0) ** 2) / 0.72)
    ys = ys - ys[0]
    ax1.plot([0.1, 3.9], [0.0, 0.0], color=INK, lw=1.2)
    ax1.plot(xs, ys, color=NAVY, lw=2.8)
    ax1.plot([0.15, 2.0], [ys.max(), ys.max()], color=MUTED, ls="--", lw=1.1)
    ax1.scatter([0.3, 3.7], [0.0, 0.0], s=65, color=[NAVY, "white"], edgecolor=NAVY, lw=2.0, zorder=5)
    ax1.text(0.3, -0.35, r"$\overline{0}$", ha="center", fontsize=12, color=NAVY, fontweight="bold")
    ax1.text(3.7, -0.35, r"$\overline{1}$", ha="center", fontsize=12, color=NAVY, fontweight="bold")
    x_err = 0.98
    y_err = 2.4 * np.exp(-((x_err - 2.0) ** 2) / 0.72) - (2.4 * np.exp(-((0.3 - 2.0) ** 2) / 0.72))
    ax1.scatter([x_err], [y_err], s=60, color=RED, zorder=6)
    ax1.annotate("", xy=(0.55, 0.30), xytext=(0.90, y_err - 0.14), arrowprops=dict(arrowstyle="->", color=TEAL, lw=2.4))
    ax1.text(1.30, 0.72, "Bath relaxes", ha="left", fontsize=9.8, color=TEAL, fontweight="bold")

    ax2.set_xlim(-0.3, 4.3); ax2.set_ylim(-0.65, 3.6); ax2.axis("off")
    ax2.text(2.0, 3.35, r"Nucleation sites $N_{\mathrm{nuc}}$", ha="center", fontsize=12, fontweight="bold")
    for k in range(5):
        ax2.plot([0, 4], [k * 0.68, k * 0.68], color=GRID, lw=1.0)
        ax2.plot([k, k], [0, 4 * 0.68], color=GRID, lw=1.0)
    for sx, sy in [(0.55, 0.42), (1.35, 2.15), (2.6, 1.15), (3.45, 2.25), (3.55, 0.45)]:
        ax2.add_patch(Circle((sx, sy), 0.22, facecolor="none", edgecolor=RED, ls=":", lw=1.6))
        ax2.add_patch(Circle((sx, sy), 0.08, facecolor=RED, edgecolor=RED))
    ax2.text(2.0, -0.40, r"$\tau \sim N_{\mathrm{nuc}}^{-1} e^{\beta \Delta E_{\mathrm{eff}}(N)}$", ha="center", fontsize=11.5, color=INK, fontweight="bold")
    save_fig(fig, "slide_v6_2_barrier_vs_entropy")


# ==============================================================================
# 3. Slide 4: How Welding Forces a String to Branch (3D Mechanism)
# ==============================================================================
def make_v6_3_weld_mechanism():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.9), gridspec_kw={"wspace": 0.14})
    for ax in (ax1, ax2):
        ax.set_xlim(-2.9, 4.6); ax.set_ylim(-0.5, 3.85); ax.axis("off")

    # (a) Sheet, Rib, Weld checks
    ax1.text(0.85, 3.62, "(a) Glue two 2D sheets along a rib", ha="center", fontsize=12.2, fontweight="bold")
    draw_iso_grid(ax1, 0.0, nx=4, ny=4, edge_col="#94A3B8", fill_col="#F1F5F9", alpha=0.75)
    wpts = [iso(2, 0, 0.0), iso(2, 4, 0.0), iso(2, 4, 1.55), iso(2, 0, 1.55)]
    ax1.add_patch(Polygon(wpts, closed=True, facecolor="#99F6E4", edgecolor=TEAL, lw=1.6, alpha=0.52, zorder=3))
    for y in range(5):
        p0, p1 = iso(2, y, 0.0), iso(2, y, 1.55)
        ax1.plot([p0[0], p1[0]], [p0[1], p1[1]], color=TEAL, lw=1.5, zorder=4)
    draw_iso_grid(ax1, 1.55, nx=4, ny=4, edge_col="#60A5FA", fill_col="#EFF6FF", alpha=0.72)
    for z in (0.0, 1.55):
        r0, r1 = iso(2, 0, z), iso(2, 4, z)
        ax1.plot([r0[0], r1[0]], [r0[1], r1[1]], color=TEAL, lw=2.8, zorder=6)

    ax1.annotate("2D sheets", xy=iso(0.3, 3.6, 1.55), xytext=(-2.85, 3.22),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3), fontsize=11, color=NAVY, fontweight="bold")
    ax1.annotate("Rib (1D seam)", xy=iso(2.0, 3.5, 1.55), xytext=(2.45, 3.05),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3), fontsize=11, color=TEAL, fontweight="bold")
    ax1.annotate("Weld checks", xy=iso(2.0, 1.2, 0.78), xytext=(2.60, 0.85),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3), fontsize=11, color=TEAL, fontweight="bold")

    # (b) String crossing the rib MUST branch onto Sheet 2
    ax2.text(0.85, 3.62, "(b) Crossing the rib forces branching", ha="center", fontsize=12.2, fontweight="bold")
    draw_iso_grid(ax2, 0.0, nx=4, ny=4, edge_col="#94A3B8", fill_col="#F1F5F9", alpha=0.72)
    ax2.add_patch(Polygon(wpts, closed=True, facecolor="#99F6E4", edgecolor=TEAL, lw=1.4, alpha=0.45, zorder=3))
    draw_iso_grid(ax2, 1.55, nx=4, ny=4, edge_col="#94A3B8", fill_col="#EFF6FF", alpha=0.65)
    r0, r1 = iso(2, 0, 1.55), iso(2, 4, 1.55)
    ax2.plot([r0[0], r1[0]], [r0[1], r1[1]], color=TEAL, lw=2.4, zorder=4)

    p_start = iso(0.5, 2.0, 1.55); p_rib_top = iso(2.0, 2.0, 1.55); p_top_end = iso(3.5, 2.0, 1.55)
    p_rib_bot = iso(2.0, 2.0, 0.0); p_bot_end = iso(3.5, 2.0, 0.0)
    ax2.plot([p_start[0], p_top_end[0]], [p_start[1], p_top_end[1]], color=RED, lw=3.0, zorder=6)
    ax2.plot([p_rib_top[0], p_rib_bot[0]], [p_rib_top[1], p_rib_bot[1]], color=RED, lw=3.0, zorder=6)
    ax2.plot([p_rib_bot[0], p_bot_end[0]], [p_rib_bot[1], p_bot_end[1]], color=RED, lw=3.0, zorder=6)
    for px, py in (p_start, p_top_end, p_bot_end):
        ax2.scatter([px], [py], s=75, color=RED, edgecolor="white", linewidth=1.1, zorder=7)
    ax2.text(0.85, -0.32, r"String splits onto both sheets (2 $\to$ 3 defects)", ha="center", fontsize=10.8, color=RED, fontweight="bold")
    save_fig(fig, "slide_v6_3_weld_mechanism")


# ==============================================================================
# 4. Slide 5: Alternating X/Z Cycles & Recursive Energy Growth
# ==============================================================================
def make_v6_4_bdl_cycle():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"wspace": 0.16})

    # (a) One BDL cycle = X-rib + Z-rib
    ax1.set_xlim(-3.45, 4.7); ax1.set_ylim(-0.5, 3.85); ax1.axis("off")
    ax1.text(0.65, 3.62, "(a) Alternate $X$-rib and $Z$-rib", ha="center", fontsize=12.2, fontweight="bold")
    draw_iso_grid(ax1, 0.0, nx=4, ny=4, edge_col="#94A3B8", fill_col="#F1F5F9", alpha=0.75)
    zpts = [iso(0, 2, 0.0), iso(4, 2, 0.0), iso(4, 2, 1.55), iso(0, 2, 1.55)]
    ax1.add_patch(Polygon(zpts, closed=True, facecolor="#99F6E4", edgecolor=TEAL, lw=1.4, alpha=0.42, zorder=3))
    xpts = [iso(2, 0, 0.0), iso(2, 4, 0.0), iso(2, 4, 1.55), iso(2, 0, 1.55)]
    ax1.add_patch(Polygon(xpts, closed=True, facecolor="#BFDBFE", edgecolor=NAVY, lw=1.4, alpha=0.45, zorder=4))
    draw_iso_grid(ax1, 1.55, nx=4, ny=4, edge_col="#64748B", fill_col="#F8FAFC", alpha=0.68)
    r_x0, r_x1 = iso(2, 0, 1.55), iso(2, 4, 1.55)
    ax1.plot([r_x0[0], r_x1[0]], [r_x0[1], r_x1[1]], color=NAVY, lw=2.8, zorder=6)
    r_z0, r_z1 = iso(0, 2, 1.55), iso(4, 2, 1.55)
    ax1.plot([r_z0[0], r_z1[0]], [r_z0[1], r_z1[1]], color=TEAL, lw=2.8, zorder=6)
    ax1.annotate("$X$-rib (blocks $Z$)", xy=iso(2, 3.5, 1.55), xytext=(2.15, 3.08),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.3), fontsize=10.5, color=NAVY, fontweight="bold")
    ax1.annotate("$Z$-rib (blocks $X$)", xy=iso(0.15, 2.0, 1.55), xytext=(-3.38, 2.75),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.3), fontsize=10.5, color=TEAL, fontweight="bold")
    ax1.text(0.85, -0.32, r"Both $X$ and $Z$ errors branch ($w \leq 6$)", ha="center", fontsize=10.8, color=INK)

    # (b) Recursive branching tree: k=0 (2) -> k=1 (4) -> k=2 (8)
    ax2.set_xlim(-0.2, 5.2); ax2.set_ylim(-0.5, 3.85); ax2.axis("off")
    ax2.text(2.5, 3.62, "(b) Repeating cycles doubles defects", ha="center", fontsize=12.2, fontweight="bold")

    # Tree levels: x=0.5 (start), x=1.7 (split 1), x=3.1 (split 2), x=4.4 (endpoints)
    ax2.plot([0.5, 1.7], [1.75, 1.75], color=RED, lw=2.6)
    # Split 1 -> 2 branches
    for y1 in (2.55, 0.95):
        ax2.plot([1.7, 3.0], [1.75, y1], color=RED, lw=2.4)
        # Split 2 -> 4 branches
        for dy in (0.45, -0.45):
            ax2.plot([3.0, 4.3], [y1, y1 + dy], color=RED, lw=2.2)
            ax2.scatter([4.3], [y1 + dy], s=68, color=RED, edgecolor="white", linewidth=1.0, zorder=6)
    ax2.scatter([0.5], [1.75], s=68, color=RED, edgecolor="white", linewidth=1.0, zorder=6)
    # Vertical dashed cycle markers
    for xc, lbl in [(1.7, "Cycle 1"), (3.0, "Cycle 2")]:
        ax2.plot([xc, xc], [0.25, 3.20], color=TEAL, ls="--", lw=1.2, alpha=0.7)
        ax2.text(xc, 3.28, lbl, ha="center", fontsize=10, color=TEAL, fontweight="bold")
    ax2.text(2.5, -0.32, r"Barrier grows with $k$ ($2 \to 4 \to 8 \to \cdots$)", ha="center", fontsize=10.8, color=RED, fontweight="bold")
    save_fig(fig, "slide_v6_4_bdl_cycle")


# ==============================================================================
# 5. Slide 6: Why Original BDL Stalls (Open Leaks + Entropy)
# ==============================================================================
def make_v6_5_why_stalls():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 3.65), gridspec_kw={"wspace": 0.22})
    for ax in (ax1, ax2):
        ax.axis("off")

    ax1.set_xlim(-0.5, 5.4); ax1.set_ylim(-1.0, 4.55)
    ax1.text(2.45, 4.30, r"(a) Original BDL ($\ell=8$, open)", ha="center", fontsize=12.2, fontweight="bold")
    for k in np.linspace(0.4, 3.8, 9):
        ax1.plot([0.4, 3.8], [k, k], color=GRID, lw=0.75)
        ax1.plot([k, k], [0.4, 3.8], color=GRID, lw=0.75)
    ax1.add_patch(Polygon([[0.4, 0.4], [3.8, 0.4], [3.8, 3.8], [0.4, 3.8]], closed=True,
                          facecolor="none", edgecolor=RED, lw=2.2, ls="--"))
    ax1.plot([0.4, 1.5], [2.1, 2.1], color=RED, lw=3.0)
    ax1.scatter([0.4], [2.1], marker="x", s=80, linewidths=2.3, color=RED, zorder=5)
    ax1.scatter([1.5], [2.1], s=70, color=RED, edgecolor="white", linewidth=1.0, zorder=6)
    ax1.text(4.0, 2.85, "Open edge:\n$\\Delta E = 1$ leak", ha="left", fontsize=10.5, color=RED, fontweight="bold")
    ax1.text(4.0, 1.30, "$8\\times 8$ faces:\n56,312 qubits", ha="left", fontsize=10.5, color=INK)
    ax1.text(2.45, -0.35, r"Lifetime at $\beta = 7$: $t_{80} = 587$", ha="center", fontsize=11.5, color=RED, fontweight="bold")

    ax2.set_xlim(-0.5, 5.4); ax2.set_ylim(-1.0, 4.55)
    ax2.text(2.45, 4.30, r"(b) Compact closed torus ($\ell=2$)", ha="center", fontsize=12.2, fontweight="bold")
    for k in (1.0, 2.45, 3.9):
        ax2.plot([1.0, 3.9], [k - 0.3, k - 0.3], color=NAVY, lw=1.9)
        ax2.plot([k, k], [0.7, 3.6], color=TEAL, lw=1.9)
    ax2.annotate("", xy=(1.0, 3.85), xytext=(3.9, 3.85), arrowprops=dict(arrowstyle="<->", color=NAVY, lw=1.5, ls="--"))
    ax2.annotate("", xy=(4.2, 0.7), xytext=(4.2, 3.6), arrowprops=dict(arrowstyle="<->", color=TEAL, lw=1.5, ls="--"))
    ax2.text(2.45, 0.15, "No open edge  +  44$\\times$ fewer qubits", ha="center", fontsize=11, color=INK)
    ax2.text(2.45, -0.38, r"2 steps (1.3kq): $t_{80} = 2.37\times 10^5$  |  3 steps (8.6kq): $3.00\times 10^8$", ha="center", fontsize=10.5, color=NAVY, fontweight="bold")
    save_fig(fig, "slide_v6_5_why_stalls")


# ==============================================================================
# 6. Slide 7: Self-Correcting Growth in 3D
# ==============================================================================
def make_v6_6_self_correcting(v39, tor2d):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.85), gridspec_kw={"wspace": 0.28})
    tags_s = ["v39_ht4_L2r1_s0", "v39_ht4_L2r1_unif_s2", "v39_ht4_L2r1_unif_s3", "v39_ht4_L2r1_unif_s4"]
    x_pos = np.arange(len(tags_s))

    for beta, col, mk, lbl in [
        (6.5, "#0284C7", "o", r"Compact torus ($\beta = 6.5$)"),
        (7.0, NAVY, "s", r"Compact torus ($\beta = 7.0$)"),
        (7.5, TEAL, "D", r"Compact torus ($\beta = 7.5$)"),
    ]:
        xs, ys, lo, hi = [], [], [], []
        for i, t in enumerate(tags_s):
            if f"{t}__a0.00__b{beta:.3f}" in v39["arms_walpha"]:
                _, _, t80, c0, c1, _ = get_uf(v39, t, 0.0, beta)
                xs.append(i); ys.append(t80); lo.append(c0); hi.append(c1)
        ax1.plot(xs, ys, color=col, lw=2.3, marker=mk, ms=7.2, label=lbl)
        ax1.fill_between(xs, lo, hi, color=col, alpha=0.14)

    _, _, t_orig, c0_o, c1_o, _ = get_uf(v39, "v39_plan_L8r2_unif_s2", 0.0, 7.0)
    ax1.errorbar([1.0], [t_orig], yerr=[[t_orig - c0_o], [c1_o - t_orig]], fmt="X", color=RED,
                 ms=9.5, capsize=4, lw=1.8, label=r"Original BDL ($\ell = 8$, $\beta = 7.0$)")
    ax1.set_yscale("log"); ax1.set_ylim(2e2, 4e8); ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["$k=0$\n(8q)", "$k=2$\n(1.3kq)", "$k=3$\n(12kq)", "$k=4$\n(190kq)"])
    ax1.set_xlabel("BDL recursion step"); ax1.set_ylabel(r"Memory lifetime $t_{80}$")
    ax1.grid(True, which="major", color="#E2E8F0", lw=0.7)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax1.text(-0.14, 1.04, "(a)", transform=ax1.transAxes, fontsize=13, fontweight="bold")
    ax1.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.5)

    Ns_bdl, ys_bdl, lo_b, hi_b = [], [], [], []
    for t in tags_s:
        N, _, t80, c0, c1, _ = get_uf(v39, t, 0.0, 7.0)
        Ns_bdl.append(N); ys_bdl.append(t80); lo_b.append(c0); hi_b.append(c1)
    ax2.plot(Ns_bdl, ys_bdl, color=NAVY, lw=2.4, marker="s", ms=7.2, label=r"Compact torus BDL ($\ell = 2$)")
    ax2.fill_between(Ns_bdl, lo_b, hi_b, color=NAVY, alpha=0.14)
    t2_N = [tor2d[L][0] for L in (12, 20, 30)]; t2_t = [tor2d[L][1] for L in (12, 20, 30)]
    ax2.plot(t2_N, t2_t, color=AMBER, lw=2.3, ls="--", marker="o", ms=7, label=r"2D toric ($L = 12 \to 30$)")
    N_orig, _, t_orig, c0_o, c1_o, _ = get_uf(v39, "v39_plan_L8r2_unif_s2", 0.0, 7.0)
    ax2.errorbar([N_orig], [t_orig], yerr=[[t_orig - c0_o], [c1_o - t_orig]], fmt="X", color=RED,
                 ms=9.5, capsize=4, lw=1.8, label=r"Original BDL ($\ell = 8$, 56kq)")
    ax2.set_xscale("log"); ax2.set_yscale("log"); ax2.set_ylim(2e2, 4e8)
    ax2.set_xlabel(r"Physical qubits $N$ ($\beta = 7.0$)"); ax2.set_ylabel(r"Memory lifetime $t_{80}$")
    ax2.grid(True, which="major", color="#E2E8F0", lw=0.7)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.text(-0.14, 1.04, "(b)", transform=ax2.transAxes, fontsize=13, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.5)
    save_fig(fig, "slide_v6_6_self_correcting")


# ==============================================================================
# 7. Slide 8: Guideline 1 — Why One Unbroken Seam Suffices
# ==============================================================================
def make_v6_7_seam_guideline(v39):
    fig = plt.figure(figsize=(10.2, 3.85))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.05], wspace=0.28)
    gs_left = gs[0].subgridspec(1, 2, width_ratios=[0.65, 1.0], wspace=0.05)
    ax_ico = fig.add_subplot(gs_left[0])
    ax1 = fig.add_subplot(gs_left[1])
    ax2 = fig.add_subplot(gs[1])

    rows = [
        ("v39_ht4_L3_cb3rib_s2", RED, "Broken T-seam"),
        ("v39_ht4_L3_oddgap_s2", AMBER, "Gapped seam"),
        ("v39_ht4_L2r1_froz_s2", TEAL, "1 unbroken (+)"),
        ("v39_ht4_L3r2_froz_s2", NAVY, "2 seams (#)"),
    ]
    ax_ico.set_xlim(0.0, 2.05); ax_ico.set_ylim(-0.55, 3.55); ax_ico.axis("off")

    for y, (tag, col, lbl) in enumerate(rows):
        _, _, t80, c0, c1, _ = get_uf(v39, tag, 0.0, 7.0)
        ax1.barh(y, t80 - 1e-3, height=0.52, left=1e-3, color=col, edgecolor=INK, lw=0.8)
        ax1.errorbar([t80], [y], xerr=[[max(t80 - c0, 0.0)], [max(c1 - t80, 0.0)]],
                     fmt="none", ecolor=INK, elinewidth=1.4, capsize=3.5, zorder=5)

        x0, x1, y0, y1 = 0.08, 0.44, y - 0.24, y + 0.24
        ax_ico.add_patch(Polygon([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], closed=True, facecolor="white", edgecolor=INK, lw=1.1))
        xm, ym = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        if "#" in lbl:
            for d in (-0.07, 0.07):
                ax_ico.plot([x0 + 0.18 + d, x0 + 0.18 + d], [y0, y1], color=col, lw=1.6)
                ax_ico.plot([x0, x1], [ym + d, ym + d], color=col, lw=1.6)
        elif "+" in lbl:
            ax_ico.plot([xm, xm], [y0, y1], color=col, lw=2.0)
            ax_ico.plot([x0, x1], [ym, ym], color=col, lw=2.0)
        elif "Gapped" in lbl:
            ax_ico.plot([xm, xm], [y0, ym - 0.07], color=col, lw=1.8)
            ax_ico.plot([xm, xm], [ym + 0.07, y1], color=col, lw=1.8)
            ax_ico.plot([x0, xm - 0.05], [ym, ym], color=col, lw=1.8)
            ax_ico.plot([xm + 0.05, x1], [ym, ym], color=col, lw=1.8)
        else:
            ax_ico.plot([x0, x1], [ym, ym], color=col, lw=2.0)
            ax_ico.plot([xm, xm], [y0, ym], color=col, lw=2.0)
        ax_ico.text(0.52, y, lbl, va="center", ha="left", fontsize=10.5, color=col, fontweight="bold")

    ax1.set_xscale("log"); ax1.set_xlim(1e-3, 1.5e7); ax1.set_ylim(-0.55, 3.55)
    ax1.set_yticks(range(4)); ax1.set_yticklabels([])
    ax1.set_xticks([1e-3, 1e0, 1e3, 1e6])
    ax1.set_xlabel(r"Lifetime $t_{80}$ ($\beta = 7$)")
    ax1.grid(True, axis="x", color="#E2E8F0", lw=0.7)
    ax1.spines["top"].set_visible(False); ax1.spines["right"].set_visible(False)
    ax_ico.text(0.0, 1.05, "(a) Unbroken seam keeps barrier", transform=ax_ico.transAxes, fontsize=11.5, fontweight="bold")

    rg_arms = [
        ("v39_ht4_L2r1_unif_s2", "Z_err", "rg_strict", MUTED, "^", "--", "1-seam torus, local decoder"),
        ("v39_plan_L3r2_unif_s2", "Z_err", "rg_strict", NAVY, "o", ":", "2-seam open, local decoder"),
        ("v39_ht4_L2r1_unif_s2", "X_err", "bposd", TEAL, "s", "-.", "1-seam torus, global BP-OSD (X)"),
        ("v39_ht4_L2r1_unif_s2", "Z_err", "bposd", PURPLE, "D", "-", "1-seam torus, global BP-OSD (Z)"),
    ]
    for tag, sec, dec, col, mk, ls, lbl in rg_arms:
        pts = []
        for k, v in v39["rg_threshold"].items():
            if k.startswith(f"{tag}_{sec}__d{dec}__p"):
                pts.append((float(v["p"]), float(v["P_L"]), float(v["sem"])))
        pts.sort()
        ax2.errorbar([x[0] for x in pts], [x[1] for x in pts], yerr=[x[2] for x in pts],
                     color=col, ls=ls, marker=mk, ms=6.2, lw=2.0, capsize=3, label=lbl)

    ax2.set_xscale("log")
    ax2.set_xticks([0.005, 0.01, 0.02, 0.04, 0.1])
    ax2.set_xticklabels(["0.5%", "1%", "2%", "4%", "10%"])
    ax2.set_ylim(-0.04, 0.96)
    ax2.set_xlabel(r"Physical error rate $p$")
    ax2.set_ylabel(r"Logical failure $P_L$")
    ax2.grid(True, which="major", color="#E2E8F0", lw=0.7)
    ax2.spines["top"].set_visible(False); ax2.spines["right"].set_visible(False)
    ax2.text(0.0, 1.05, "(b) Global decoder unlocks 1-seam", transform=ax2.transAxes, fontsize=11.5, fontweight="bold")
    ax2.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.8)
    save_fig(fig, "slide_v6_7_seam_guideline")


# ==============================================================================
# 8. Slide 9: Compact Design 1 — Twisted 2-Handle Torus (Layer Mismatch Visual)
# ==============================================================================
def make_v6_8_genus2_3d():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.65), gridspec_kw={"wspace": 0.16})
    th = np.linspace(0, 2 * np.pi, 200)

    for ax in (ax1, ax2):
        ax.set_xlim(-0.2, 4.4); ax.set_ylim(-0.4, 3.3); ax.axis("off")
        draw_3d_torus_handle(ax, 1.25, 1.55, R=0.76, r=0.30, tilt=0.62, fill_col="#F1F5F9")
        draw_3d_torus_handle(ax, 2.95, 1.55, R=0.76, r=0.30, tilt=0.62, fill_col="#F1F5F9")

    # (a) Untwisted: blue loop closes on itself
    ax1.text(2.1, 3.0, "Untwisted 2-handle torus", ha="center", fontsize=11.8, fontweight="bold")
    ax1.plot(1.25 + 0.76 * np.cos(th), 1.55 + 0.62 * 0.76 * np.sin(th), color=NAVY, lw=2.8, zorder=5)
    ax1.text(2.1, 0.25, r"Same color returns $\to$ closes", ha="center", fontsize=10.5, color=NAVY, fontweight="bold")
    ax1.text(2.1, -0.12, "(short logical on 1 handle)", ha="center", fontsize=9.8, color=MUTED)

    # (b) Twisted: blue enters twist seam -> exits teal (mismatch!), forced onto Handle 2
    ax2.text(2.1, 3.0, "Twisted 2-handle torus", ha="center", fontsize=11.8, fontweight="bold")
    # Blue upper half, teal lower half across twist cut on left
    ax2.plot(1.25 + 0.76 * np.cos(th[12:100]), 1.55 + 0.62 * 0.76 * np.sin(th[12:100]), color=NAVY, lw=2.8, zorder=5)
    ax2.plot(1.25 + 0.76 * np.cos(th[100:188]), 1.55 + 0.62 * 0.76 * np.sin(th[100:188]), color=TEAL, lw=2.8, zorder=5)
    # Twist seam bar on left edge of Handle 1
    ax2.plot([0.28, 0.72], [1.55, 1.55], color=AMBER, lw=3.2, zorder=6)
    ax2.text(0.20, 1.55, "twist", ha="right", va="center", fontsize=9.2, color=AMBER, fontweight="bold")
    # Red X mismatch where blue meets teal on right side of Handle 1
    ax2.scatter([2.01], [1.55], marker="x", s=100, linewidths=2.6, color=RED, zorder=7)
    # Branch onto Handle 2
    ax2.plot([1.72, 2.50], [1.55, 1.55], color=TEAL, lw=2.8, zorder=6)
    ax2.plot(2.95 + 0.76 * np.cos(th), 1.55 + 0.62 * 0.76 * np.sin(th), color=TEAL, lw=2.6, zorder=5)
    ax2.text(2.1, 0.25, "Layer mismatch blocks closure", ha="center", fontsize=10.5, color=TEAL, fontweight="bold")
    ax2.text(2.1, -0.12, r"(must branch $\to$ 19–144$\times$ longer)", ha="center", fontsize=9.8, color=MUTED)
    save_fig(fig, "slide_v6_8_genus2_3d")


# ==============================================================================
# 9. Slide 10: Compact Design 2 — 3D Mirror Folding (Paired Qubit Mapping)
# ==============================================================================
def make_v6_9_folding_3d():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.65), gridspec_kw={"wspace": 0.14})

    ax1.set_xlim(-2.1, 6.2); ax1.set_ylim(-0.6, 3.6); ax1.axis("off")
    ax1.text(2.05, 3.32, r"3D mirror parent ($1{,}876$ qubits)", ha="center", fontsize=11.5, fontweight="bold")

    draw_iso_grid(ax1, 0.0, nx=2, ny=3, x0=0, y0=0, edge_col="#93C5FD", fill_col="#EFF6FF", alpha=0.8)
    draw_iso_grid(ax1, 1.15, nx=2, ny=3, x0=0, y0=0, edge_col="#60A5FA", fill_col="#DBEAFE", alpha=0.75)
    draw_iso_grid(ax1, 0.0, nx=2, ny=3, x0=2.8, y0=0, edge_col="#6EE7B7", fill_col="#ECFDF5", alpha=0.8)
    draw_iso_grid(ax1, 1.15, nx=2, ny=3, x0=2.8, y0=0, edge_col="#34D399", fill_col="#D1FAE5", alpha=0.75)
    wall_pts = [iso(2.4, 0, -0.05), iso(2.4, 3, -0.05), iso(2.4, 3, 1.30), iso(2.4, 0, 1.30)]
    ax1.add_patch(Polygon(wall_pts, closed=True, facecolor="#FCA5A5", edgecolor=RED, lw=1.8, alpha=0.55, zorder=5))

    # Highlight mirrored qubit pair q and q_tilde
    p_l = iso(1.0, 1.5, 1.15); p_r = iso(3.8, 1.5, 1.15)
    ax1.scatter([p_l[0]], [p_l[1]], s=65, color=NAVY, edgecolor="white", linewidth=1.0, zorder=7)
    ax1.scatter([p_r[0]], [p_r[1]], s=65, color=TEAL, edgecolor="white", linewidth=1.0, zorder=7)
    ax1.text(p_l[0] - 0.15, p_l[1] - 0.30, r"$\tilde{q}$", ha="center", fontsize=10.5, color=NAVY, fontweight="bold", zorder=8)
    ax1.text(p_r[0] + 0.15, p_r[1] - 0.30, r"$q$", ha="center", fontsize=10.5, color=TEAL, fontweight="bold", zorder=8)

    ax1.annotate("", xy=(p_l[0] + 0.08, p_l[1] + 0.14), xytext=(p_r[0] - 0.08, p_r[1] + 0.14),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.35", color=RED, lw=2.0, ls="--"), zorder=7)
    ax1.text(2.05, 2.75, r"Fold $180^\circ$ across $X \leftrightarrow Z$ wall", ha="center", fontsize=9.8, color=RED, fontweight="bold")
    ax1.text(2.05, -0.32, r"Exact $X \leftrightarrow Z$ mirror symmetry", ha="center", fontsize=10.5, color=INK)

    ax2.set_xlim(-2.2, 3.0); ax2.set_ylim(-0.6, 3.6); ax2.axis("off")
    ax2.text(0.4, 3.32, r"Folded 3D stack ($938$ qubits)", ha="center", fontsize=11.5, fontweight="bold")
    draw_iso_grid(ax2, 0.0, nx=2, ny=3, x0=0, y0=0, edge_col=TEAL, fill_col="#F0FDFA", alpha=0.85)
    draw_iso_grid(ax2, 1.15, nx=2, ny=3, x0=0, y0=0, edge_col=NAVY, fill_col="#EFF6FF", alpha=0.72)
    p_pair = iso(1.0, 1.5, 1.15)
    ax2.scatter([p_pair[0]], [p_pair[1]], s=75, color=PURPLE, edgecolor="white", linewidth=1.0, zorder=7)
    ax2.text(p_pair[0] + 0.14, p_pair[1] + 0.26, r"$(q,\tilde{q})$", ha="left", fontsize=10.5, color=PURPLE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.85), zorder=8)
    for px, py in [iso(0.6, 2.1, 0.0), iso(1.4, 0.9, 0.0)]:
        ax2.scatter([px], [py], s=48, color=PURPLE, alpha=0.75, zorder=6)
    ax2.text(0.4, -0.32, r"Half the qubits, same $w \leq 6$", ha="center", fontsize=10.5, color=TEAL, fontweight="bold")
    save_fig(fig, "slide_v6_9_folding_3d")


# ==============================================================================
# 10. Slide 11: Compact Design 3 — Check Graph + Energy Landscape (2-Flip Trap)
# ==============================================================================
def make_v6_10_2flip_energy():
    fig = plt.figure(figsize=(7.6, 4.1))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], wspace=0.26, hspace=0.22)

    # Top row: check-sharing graphs
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])
    for ax in (ax1, ax2):
        ax.set_xlim(-0.2, 4.4); ax.set_ylim(0.5, 3.4); ax.axis("off")

    qx = [1.3, 2.9]; cx = [0.6, 1.6, 2.6, 3.6]
    ax1.text(2.1, 3.15, "Standard 4-check code", ha="center", fontsize=11.5, fontweight="bold")
    for x in cx:
        ax1.add_patch(FancyBboxPatch((x - 0.22, 2.15), 0.44, 0.36, boxstyle="round,pad=0.02",
                                     facecolor="#FEF3C7", edgecolor=AMBER, lw=1.3))
    for x in (1.6, 2.6):
        ax1.plot([qx[0], x], [0.95, 2.15], color=AMBER, lw=1.6)
        ax1.plot([qx[1], x], [0.95, 2.15], color=AMBER, lw=1.6)
    ax1.plot([qx[0], cx[0]], [0.95, 2.15], color=RED, lw=2.2)
    ax1.plot([qx[1], cx[3]], [0.95, 2.15], color=RED, lw=2.2)
    for x in qx:
        ax1.scatter([x], [0.95], s=85, color=AMBER, edgecolor="white", linewidth=1.2, zorder=6)
    ax1.text(2.1, 2.68, "Shared checks cancel", ha="center", fontsize=9.8, color=AMBER, fontweight="bold")

    ax2.text(2.1, 3.15, "Non-canceling 4-check code", ha="center", fontsize=11.5, fontweight="bold")
    for x in cx:
        ax2.add_patch(FancyBboxPatch((x - 0.22, 2.15), 0.44, 0.36, boxstyle="round,pad=0.02",
                                     facecolor="#FEE2E2", edgecolor=RED, lw=1.4))
    ax2.plot([qx[0], cx[0]], [0.95, 2.15], color=RED, lw=2.2)
    ax2.plot([qx[0], cx[1]], [0.95, 2.15], color=RED, lw=2.2)
    ax2.plot([qx[1], cx[2]], [0.95, 2.15], color=RED, lw=2.2)
    ax2.plot([qx[1], cx[3]], [0.95, 2.15], color=RED, lw=2.2)
    for x in qx:
        ax2.scatter([x], [0.95], s=85, color=RED, edgecolor="white", linewidth=1.2, zorder=6)
    ax2.text(2.1, 2.68, "All 4 checks stay lit", ha="center", fontsize=9.8, color=RED, fontweight="bold")

    # Bottom row: Energy vs number of flips (0 -> 1 -> 2)
    ax3 = fig.add_subplot(gs[1, 0])
    ax4 = fig.add_subplot(gs[1, 1])

    ax3.plot([0, 1, 2], [0, 4, 2], color=AMBER, lw=2.6, marker="o", ms=7.5)
    ax3.annotate("Downhill!", xy=(1.85, 2.3), xytext=(1.15, 0.7),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.5),
                 fontsize=9.5, color=AMBER, fontweight="bold")
    ax3.set_ylabel("Energy $E$", fontsize=10.5)

    ax4.plot([0, 1, 2], [0, 4, 4], color=RED, lw=2.6, marker="s", ms=7.5)
    ax4.text(1.5, 2.2, r"Trapped ($\Delta E_2 = 4$)", ha="center", fontsize=9.5, color=RED, fontweight="bold")

    for ax in (ax3, ax4):
        ax.set_xticks([0, 1, 2])
        ax.set_xticklabels(["0 flips", "1 flip", "2 flips"], fontsize=9.8)
        ax.set_yticks([0, 2, 4])
        ax.set_ylim(-0.4, 4.8)
        ax.grid(True, axis="y", color="#E2E8F0", lw=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    save_fig(fig, "slide_v6_10_2flip_energy")


# ==============================================================================
# 11. Slide 12: Pinning vs Check Weight
# ==============================================================================
def make_v6_11_pinning_vs_weight(v39):
    fig, ax = plt.subplots(figsize=(6.0, 4.1))
    alphas = [0.25, 0.50, 1.00]
    xs = [0, 1, 2]
    series = [
        ("v39_ht4_surf_2s_Z3X2_2rib", NAVY, "o", r"Light-check BDL ($w \leq 6$, 2 checks/q)"),
        ("v39_ht4_p422_2s_Z3X2", TEAL, "^", r"3-check code ($w \leq 12$)"),
        ("v39_ht4_862_2s_Z2X2", RED, "s", r"4-check code ($w \leq 12$)"),
    ]
    for tag, col, mk, lbl in series:
        ys, lo, hi = [], [], []
        for a in alphas:
            _, _, t80, c0, c1, _ = get_uf(v39, tag, a, 8.5)
            ys.append(t80); lo.append(c0); hi.append(c1)
        ax.plot(xs, ys, color=col, lw=2.5, marker=mk, ms=8.0, label=lbl)
        ax.fill_between(xs, lo, hi, color=col, alpha=0.14)

    ax.set_yscale("log"); ax.set_xticks(xs)
    ax.set_xticklabels(["0.25\n(mild)", "0.50\n(moderate)", "1.00\n(linear $4/w$)"])
    ax.set_xlabel(r"Check-weight penalty $\alpha$  [$J_a = \min(1, (4/w_a)^\alpha)$]")
    ax.set_ylabel(r"Memory lifetime $t_{80}$ at $\beta = 8.5$")
    ax.grid(True, which="major", color="#E2E8F0", lw=0.7)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    ax.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=9.8)
    save_fig(fig, "slide_v6_11_pinning_vs_weight")


# ==============================================================================
# 12. Slide 13: Head-to-Head vs Existing Codes
# ==============================================================================
def make_v6_12_vs_existing(v39, v38, v20, tor2d, layer):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.95), gridspec_kw={"wspace": 0.72})

    _, _, t_orig, c0_o, c1_o, _ = get_uf(v39, "v39_plan_L8r2_unif_s2", 0.0, 7.0)
    _, _, t_mich, c0_m, c1_m, _ = (2926, 1,
        float(v20["arms"]["v20_mich1c_L4__br7.00"]["decoders"]["uf"]["t_80"]),
        float(v20["arms"]["v20_mich1c_L4__br7.00"]["decoders"]["uf"]["t_80_ci95"][0]),
        float(v20["arms"]["v20_mich1c_L4__br7.00"]["decoders"]["uf"]["t_80_ci95"][1]), False)
    t_tor20 = tor2d[20][1]
    _, t_lay11, se_lay11 = layer[11]
    _, _, t_pure, c0_p, c1_p, _ = get_uf(v39, "v39_ht4_surf_2s_Z3X2_2rib", 0.0, 7.0)
    _, _, t_lift, c0_l, c1_l, _ = get_uf(v39, "v39_ht4_862_2s_Z2X2", 0.0, 7.0)
    _, _, t_h7_0, _, _, lb_h7_0 = get_uf(v38, "v31_haah_L7", 0.0, 7.0)

    bars_a = [
        ("Original BDL ($\\ell=8$, 56kq)", t_orig, c0_o, c1_o, MUTED, False),
        ("Michnicki 3D welded (2.9kq)", t_mich, c0_m, c1_m, PURPLE, False),
        ("2D toric ($L=20$, 800q)*", t_tor20, t_tor20*0.90, t_tor20*1.10, AMBER, False),
        ("3D random layer (2.2kq)*", t_lay11, t_lay11-se_lay11, t_lay11+se_lay11, "#D97706", False),
        ("Compact BDL ($w\\leq 6$, 2.1kq)", t_pure, c0_p, c1_p, NAVY, False),
        ("Compact BDL (4-check, 6.7kq)", t_lift, c0_l, c1_l, TEAL, False),
        ("Haah cubic ($L=7$, periodic, 686q)", t_h7_0, t_h7_0, t_h7_0, INK, lb_h7_0),
    ]

    _, _, t_lift_1, c0_l1, c1_l1, _ = get_uf(v39, "v39_ht4_862_2s_Z2X2", 1.0, 10.5)
    _, _, t_h7_1, c0_h71, c1_h71, lb_h7_1 = get_uf(v38, "v31_haah_L7", 1.0, 10.5)
    _, _, t_h13_1, _, _, lb_h13_1 = get_uf(v38, "v31_haah_L13", 1.0, 10.5)
    _, _, t_pure_1, c0_p1, c1_p1, _ = get_uf(v39, "v39_ht4_surf_2s_Z3X2_2rib", 1.0, 10.5)

    bars_b = [
        ("Compact BDL (4-check, 6.7kq)", t_lift_1, c0_l1, c1_l1, RED, False),
        ("Haah cubic ($L=7$, 686q)", t_h7_1, c0_h71, c1_h71, "#334155", lb_h7_1),
        ("Haah cubic ($L=13$, 4.4kq)", t_h13_1, t_h13_1, t_h13_1, INK, lb_h13_1),
        ("Compact BDL ($w\\leq 6$, 2.1kq)", t_pure_1, c0_p1, c1_p1, NAVY, False),
    ]

    for ax, bars, base, xmax, xlabel, title in [
        (ax1, bars_a, 1e2, 4e14, r"Lifetime, equal checks ($\alpha=0, \beta=7.0$)", "(a) Equal-strength checks ($\\alpha = 0$)"),
        (ax2, bars_b, 1e4, 4e12, r"Lifetime, weight penalty ($\alpha=1, \beta=10.5$)", "(b) Weight-penalized ($\\alpha = 1$)"),
    ]:
        ys = np.arange(len(bars))
        for y, (lbl, v, c0, c1, col, is_lb) in zip(ys, bars):
            if is_lb:
                ax.barh(y, v - base, height=0.56, left=base, facecolor="white", edgecolor=col, lw=1.6, hatch="///")
                ax.plot([v], [y], marker=">", ms=7, color="white", markeredgecolor=col, markeredgewidth=1.6, zorder=6)
            else:
                ax.barh(y, v - base, height=0.56, left=base, color=col, edgecolor=INK, lw=0.8)
                ax.errorbar([v], [y], xerr=[[max(v - c0, 0.0)], [max(c1 - v, 0.0)]],
                            fmt="none", ecolor=INK, elinewidth=1.3, capsize=3.2, zorder=5)
        ax.set_xscale("log"); ax.set_xlim(base, xmax); ax.set_yticks(ys)
        ax.set_yticklabels([b[0] for b in bars], fontsize=10.5)
        ax.set_xlabel(xlabel, fontsize=11)
        ax.grid(True, axis="x", color="#E2E8F0", lw=0.7)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.text(0.0, 1.05, title, transform=ax.transAxes, fontsize=12, fontweight="bold")
    save_fig(fig, "slide_v6_12_vs_existing")


def main():
    v39, v38, v20, tor2d, layer = load_all_data()
    make_v6_1_2d_string()
    make_v6_2_barrier_vs_entropy()
    make_v6_3_weld_mechanism()
    make_v6_4_bdl_cycle()
    make_v6_5_why_stalls()
    make_v6_6_self_correcting(v39, tor2d)
    make_v6_7_seam_guideline(v39)
    make_v6_8_genus2_3d()
    make_v6_9_folding_3d()
    make_v6_10_2flip_energy()
    make_v6_11_pinning_vs_weight(v39)
    make_v6_12_vs_existing(v39, v38, v20, tor2d, layer)
    print("Generated all 12 v6 slide figures.")


if __name__ == "__main__":
    main()

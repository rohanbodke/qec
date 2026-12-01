#!/usr/bin/env python3
"""
make_slides_v9_figs.py
Clean, publication-grade, exact-z-order vector figures designed for FULL-WIDTH
16:9 Beamer slides (zero mplot3d margin bloat, zero z-order glitches, large uniform typography).
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Ellipse, Polygon, FancyBboxPatch, FancyArrowPatch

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
AMBER = "#D97706"
PURPLE = "#6D28D9"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 12.5,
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
    """Exact axonometric 3D -> 2D projection with zero margin bloat."""
    return x - 0.56 * y, 0.42 * y + z


def draw_iso_sheet(ax, z, x0=0, x1=4, y0=0, y1=4, nx=4, ny=4, face="#EFF6FF", edge="#60A5FA", lw=0.9, alpha=0.85, zord=1):
    pts = [iso(x0, y0, z), iso(x1, y0, z), iso(x1, y1, z), iso(x0, y1, z)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=face, edgecolor=edge, lw=1.4, alpha=alpha, zorder=zord))
    for x in np.linspace(x0, x1, nx + 1)[1:-1]:
        p0, p1 = iso(x, y0, z), iso(x, y1, z)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=edge, lw=lw, alpha=0.8, zorder=zord + 0.1)
    for y in np.linspace(y0, y1, ny + 1)[1:-1]:
        p0, p1 = iso(x0, y, z), iso(x1, y, z)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=edge, lw=lw, alpha=0.8, zorder=zord + 0.1)


def draw_iso_wall_x(ax, x, y0=0, y1=4, z0=0, z1=1.55, ny=4, face="#99F6E4", edge=TEAL, alpha=0.58, zord=3):
    pts = [iso(x, y0, z0), iso(x, y1, z0), iso(x, y1, z1), iso(x, y0, z1)]
    ax.add_patch(Polygon(pts, closed=True, facecolor=face, edgecolor=edge, lw=1.6, alpha=alpha, zorder=zord))
    for y in np.linspace(y0, y1, ny + 1)[1:-1]:
        p0, p1 = iso(x, y, z0), iso(x, y, z1)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=edge, lw=1.2, alpha=0.85, zorder=zord + 0.1)
    p0, p1 = iso(x, y0, z1), iso(x, y1, z1)
    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=edge, lw=2.8, zorder=zord + 0.2)


def draw_shaded_torus(ax, cx, cy, rx=1.18, ry=0.72, fill="#DBEAFE", rim="#3B82F6", zord=2):
    """Smooth, academic shaded 3D-looking torus (no ugly wireframe mesh)."""
    # Outer shadow/body
    ax.add_patch(Ellipse((cx, cy - 0.05), 2 * rx, 2 * ry, facecolor=rim, edgecolor="none", alpha=0.18, zorder=zord))
    ax.add_patch(Ellipse((cx, cy), 2 * rx, 2 * ry, facecolor=fill, edgecolor=rim, lw=1.8, alpha=0.95, zorder=zord + 0.2))
    # Subtle top specular highlight band
    ax.add_patch(Ellipse((cx, cy + 0.14 * ry), 1.55 * rx, 1.15 * ry, facecolor="white", edgecolor="none", alpha=0.35, zorder=zord + 0.3))
    # Inner doughnut hole
    ax.add_patch(Ellipse((cx, cy - 0.02), 0.78 * rx, 0.56 * ry, facecolor="white", edgecolor=rim, lw=1.5, zorder=zord + 0.5))
    # Inner bottom lip arc to give 3D depth
    th = np.linspace(0.15 * np.pi, 0.85 * np.pi, 60)
    ax.plot(cx + 0.39 * rx * np.cos(th), cy - 0.02 - 0.28 * ry * np.sin(th), color=rim, lw=1.1, alpha=0.55, zorder=zord + 0.6)


# ==============================================================================
# 1. Slide 4: Exact-Z-Order 3D Welding & String Branching (Full Width)
# ==============================================================================
def make_v9_3_weld():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.85), gridspec_kw={"wspace": 0.14})
    for ax in (ax1, ax2):
        ax.set_xlim(-2.6, 4.7); ax.set_ylim(-0.55, 3.85); ax.axis("off")

    # (a) Sheets + Rib + Weld checks
    ax1.text(1.0, 3.60, "(a) Glue two 2D sheets along a 1D rib", ha="center", fontsize=13, fontweight="bold")
    draw_iso_sheet(ax1, 0.0, face="#F1F5F9", edge="#94A3B8", alpha=0.90, zord=1)
    draw_iso_wall_x(ax1, 2.0, z0=0.0, z1=1.55, face="#5EEAD4", edge=TEAL, alpha=0.55, zord=3)
    draw_iso_sheet(ax1, 1.55, face="#EFF6FF", edge="#3B82F6", alpha=0.72, zord=5)
    # Re-draw top rib line crisply on top
    r0, r1 = iso(2, 0, 1.55), iso(2, 4, 1.55)
    ax1.plot([r0[0], r1[0]], [r0[1], r1[1]], color=TEAL, lw=3.0, zorder=7)

    ax1.annotate("2D sheets", xy=iso(0.25, 3.7, 1.55), xytext=(-2.55, 3.38),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.5), fontsize=11.5, color=NAVY, fontweight="bold", zorder=12)
    ax1.annotate("Rib (1D seam)", xy=iso(2.0, 3.4, 1.55), xytext=(2.45, 3.10),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5), fontsize=11.5, color=TEAL, fontweight="bold", zorder=12)
    ax1.annotate("Weld checks", xy=iso(2.0, 1.0, 0.78), xytext=(2.65, 0.80),
                 arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.5), fontsize=11.5, color=TEAL, fontweight="bold", zorder=12)

    # (b) Crossing the rib forces branching
    ax2.text(1.0, 3.60, "(b) Crossing the rib splits the string", ha="center", fontsize=13, fontweight="bold")
    draw_iso_sheet(ax2, 0.0, face="#F1F5F9", edge="#94A3B8", alpha=0.88, zord=1)
    draw_iso_wall_x(ax2, 2.0, z0=0.0, z1=1.55, face="#99F6E4", edge=TEAL, alpha=0.45, zord=3)
    draw_iso_sheet(ax2, 1.55, face="#EFF6FF", edge="#94A3B8", alpha=0.62, zord=5)
    ax2.plot([r0[0], r1[0]], [r0[1], r1[1]], color=TEAL, lw=2.6, zorder=6)

    p_s = iso(0.5, 2.0, 1.55); p_rt = iso(2.0, 2.0, 1.55); p_te = iso(3.5, 2.0, 1.55)
    p_rb = iso(2.0, 2.0, 0.0); p_be = iso(3.5, 2.0, 0.0)
    # White halo under red string for crisp readability
    for (a, b) in [(p_s, p_te), (p_rt, p_rb), (p_rb, p_be)]:
        ax2.plot([a[0], b[0]], [a[1], b[1]], color="white", lw=5.5, zorder=8)
        ax2.plot([a[0], b[0]], [a[1], b[1]], color=RED, lw=3.2, zorder=9)
    for px, py in (p_s, p_te, p_be):
        ax2.scatter([px], [py], s=95, color=RED, edgecolor="white", linewidth=1.4, zorder=10)

    ax2.text(1.0, -0.35, r"2 defects $\to$ 3 defects (cannot stay on 1 sheet)", ha="center", fontsize=11.5, color=RED, fontweight="bold")
    save_fig(fig, "slide_v9_3_weld")


# ==============================================================================
# 2. Slide 5: 3-Stage Full BDL Cycle (Clean 2D Sheet -> X-weld -> Z-weld)
# ==============================================================================
def make_v9_4_cycle():
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.75), gridspec_kw={"wspace": 0.16})

    # Panel 1: Top-down crystal-clear 2D surface code (NO tilted text occlusion!)
    ax1.set_xlim(-0.3, 3.3); ax1.set_ylim(-0.65, 3.55); ax1.set_aspect("equal"); ax1.axis("off")
    ax1.text(1.5, 3.32, "1. Seed: 2D surface code", ha="center", fontsize=12.5, fontweight="bold")
    for k in range(4):
        ax1.plot([0, 3], [k, k], color=GRID, lw=1.2, zorder=1)
        ax1.plot([k, k], [0, 3], color=GRID, lw=1.2, zorder=1)
    # Z-plaquette on cell (0..1, 0..1)
    ax1.add_patch(Polygon([[0, 0], [1, 0], [1, 1], [0, 1]], closed=True, facecolor="#99F6E4", edgecolor=TEAL, lw=2.2, alpha=0.75, zorder=2))
    ax1.text(0.5, 0.5, "$Z$", ha="center", va="center", fontsize=13, color=TEAL, fontweight="bold", zorder=4)
    # X-star at vertex (2, 2)
    ax1.plot([1.5, 2.5], [2, 2], color=NAVY, lw=3.2, zorder=3)
    ax1.plot([2, 2], [1.5, 2.5], color=NAVY, lw=3.2, zorder=3)
    ax1.text(2.38, 2.38, "$X$", ha="center", va="center", fontsize=13, color=NAVY, fontweight="bold", zorder=4)
    # Edge qubits
    for qx, qy in [(0.5, 0), (0.5, 1), (0, 0.5), (1, 0.5), (1.5, 2), (2.5, 2), (2, 1.5), (2, 2.5)]:
        ax1.scatter([qx], [qy], s=55, color=INK, edgecolor="white", linewidth=0.9, zorder=5)
    ax1.text(1.5, -0.42, "Qubits on edges ($X$-star, $Z$-plaq)", ha="center", fontsize=10.8, color=MUTED)

    # Panel 2: Half-cycle (X-weld): 2 sheets glued by blue X-rib
    ax2.set_xlim(-2.2, 3.8); ax2.set_ylim(-0.65, 3.65); ax2.axis("off")
    ax2.text(0.8, 3.40, r"2. Half-cycle: $X$-weld", ha="center", fontsize=12.5, fontweight="bold")
    draw_iso_sheet(ax2, 0.1, x0=0, x1=3.2, y0=0, y1=3.2, nx=3, ny=3, face="#F1F5F9", edge="#94A3B8", alpha=0.88, zord=1)
    draw_iso_wall_x(ax2, 1.6, y0=0, y1=3.2, z0=0.1, z1=1.55, ny=3, face="#93C5FD", edge=NAVY, alpha=0.58, zord=3)
    draw_iso_sheet(ax2, 1.55, x0=0, x1=3.2, y0=0, y1=3.2, nx=3, ny=3, face="#EFF6FF", edge="#3B82F6", alpha=0.72, zord=5)
    r0, r1 = iso(1.6, 0, 1.55), iso(1.6, 3.2, 1.55)
    ax2.plot([r0[0], r1[0]], [r0[1], r1[1]], color=NAVY, lw=2.8, zorder=7)
    ax2.text(0.8, -0.42, r"2 copies glued by blue $X$-rib", ha="center", fontsize=10.8, color=NAVY, fontweight="bold")

    # Panel 3: Full cycle (Z-weld): 2 copies of the X-welded pair joined by teal Z-rib
    ax3.set_xlim(-2.7, 3.9); ax3.set_ylim(-0.65, 3.95); ax3.axis("off")
    ax3.text(0.6, 3.68, r"3. Full cycle: glue 2 pairs ($Z$-rib)", ha="center", fontsize=12.5, fontweight="bold")
    # Back X-welded pair (y = 2.4..4.0)
    draw_iso_sheet(ax3, 0.0, x0=0, x1=3.2, y0=2.4, y1=4.0, nx=3, ny=2, face="#F1F5F9", edge="#94A3B8", alpha=0.85, zord=1)
    draw_iso_wall_x(ax3, 1.6, y0=2.4, y1=4.0, z0=0.0, z1=1.40, ny=2, face="#93C5FD", edge=NAVY, alpha=0.52, zord=2)
    draw_iso_sheet(ax3, 1.40, x0=0, x1=3.2, y0=2.4, y1=4.0, nx=3, ny=2, face="#EFF6FF", edge="#3B82F6", alpha=0.72, zord=3)
    # Teal Z-rib bridges connecting front pair (y=1.6) to back pair (y=2.4)
    for z, zo in [(0.0, 4), (1.40, 8)]:
        bpts = [iso(0, 1.6, z), iso(3.2, 1.6, z), iso(3.2, 2.4, z), iso(0, 2.4, z)]
        ax3.add_patch(Polygon(bpts, closed=True, facecolor="#5EEAD4", edgecolor=TEAL, lw=1.6, alpha=0.72, zorder=zo))
        for x in np.linspace(0, 3.2, 4)[1:-1]:
            p0, p1 = iso(x, 1.6, z), iso(x, 2.4, z)
            ax3.plot([p0[0], p1[0]], [p0[1], p1[1]], color=TEAL, lw=1.3, zorder=zo + 0.1)
    # Front X-welded pair (y = 0.0..1.6)
    draw_iso_sheet(ax3, 0.0, x0=0, x1=3.2, y0=0.0, y1=1.6, nx=3, ny=2, face="#F1F5F9", edge="#94A3B8", alpha=0.88, zord=5)
    draw_iso_wall_x(ax3, 1.6, y0=0.0, y1=1.6, z0=0.0, z1=1.40, ny=2, face="#93C5FD", edge=NAVY, alpha=0.55, zord=6)
    draw_iso_sheet(ax3, 1.40, x0=0, x1=3.2, y0=0.0, y1=1.6, nx=3, ny=2, face="#EFF6FF", edge="#3B82F6", alpha=0.76, zord=7)
    ax3.text(0.6, -0.42, r"Both $X$ & $Z$ branch ($w \leq 6$)", ha="center", fontsize=10.8, color=TEAL, fontweight="bold")

    save_fig(fig, "slide_v9_4_cycle")


# ==============================================================================
# 3. Slide 9: Design 1 — Full-Width 3 Stacked Layers + Smooth 3D 2-Handle Torus
# ==============================================================================
def make_v9_8_genus2():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), gridspec_kw={"wspace": 0.18})

    # (a) 3 stacked surface-code layers + braided twist cut
    ax1.set_xlim(-1.6, 5.2); ax1.set_ylim(-0.5, 3.65); ax1.axis("off")
    ax1.text(1.8, 3.40, "(a) 3 stacked surface-code layers + twist cut", ha="center", fontsize=12.5, fontweight="bold")
    zs = [0.15, 1.10, 2.05]
    cols = [(NAVY, "#DBEAFE", "Layer 1"), (TEAL, "#CCFBF1", "Layer 2"), (PURPLE, "#EDE9FE", "Layer 3")]
    for z, (ec, fc, lbl) in zip(zs, cols):
        draw_iso_sheet(ax1, z, x0=0.0, x1=1.6, y0=0.0, y1=1.6, nx=2, ny=2, face=fc, edge=ec, alpha=0.85, zord=2 + z)
        draw_iso_sheet(ax1, z, x0=3.1, x1=4.7, y0=0.0, y1=1.6, nx=2, ny=2, face=fc, edge=ec, alpha=0.85, zord=2 + z)
        p_lbl = iso(0.0, 0.8, z)
        ax1.text(p_lbl[0] - 0.18, p_lbl[1], lbl, ha="right", va="center", fontsize=10.5, color=ec, fontweight="bold")

    # Clean braided connections across x = 1.6 -> 3.1
    t = np.linspace(0, 1, 40)
    for i_src, i_dst, col in [(0, 1, NAVY), (1, 2, TEAL), (2, 0, PURPLE)]:
        for y in (0.35, 1.25):
            p0 = iso(1.6, y, zs[i_src])
            p1 = iso(3.1, y, zs[i_dst])
            # Smooth S-curve
            xs = p0[0] + (p1[0] - p0[0]) * t
            ys = p0[1] + (p1[1] - p0[1]) * (3 * t**2 - 2 * t**3)
            ax1.plot(xs, ys, color="white", lw=3.8, zorder=6)
            ax1.plot(xs, ys, color=col, lw=2.2, zorder=7)

    ax1.text(1.8, -0.30, r"Twist cut permutes layers ($1 \to 2 \to 3 \to 1$)", ha="center", fontsize=11, color=INK, fontweight="bold")

    # (b) Smooth shaded 2-handle torus showing layer mismatch forcing branching
    ax2.set_xlim(-2.6, 2.6); ax2.set_ylim(-1.35, 1.55); ax2.axis("off")
    ax2.text(0.0, 1.32, "(b) Why single-handle loops cannot close", ha="center", fontsize=12.5, fontweight="bold")
    draw_shaded_torus(ax2, -1.12, 0.05, rx=1.18, ry=0.78, fill="#F1F5F9", rim="#64748B", zord=2)
    draw_shaded_torus(ax2, 1.12, 0.05, rx=1.18, ry=0.78, fill="#F1F5F9", rim="#64748B", zord=2)
    # Blend neck between the two handles
    ax2.add_patch(Polygon([[-0.22, -0.32], [0.22, -0.32], [0.22, 0.42], [-0.22, 0.42]], closed=True, facecolor="#F1F5F9", edgecolor="none", zorder=2.4))

    th = np.linspace(0, 2 * np.pi, 180)
    rx_l, ry_l = 0.78, 0.50
    # Upper half Layer 1 (blue), lower half Layer 2 (teal)
    ax2.plot(-1.12 + rx_l * np.cos(th[12:90]), 0.05 + ry_l * np.sin(th[12:90]), color=NAVY, lw=3.4, zorder=6)
    ax2.plot(-1.12 + rx_l * np.cos(th[90:168]), 0.05 + ry_l * np.sin(th[90:168]), color=TEAL, lw=3.4, zorder=6)
    # Orange twist cut on outer left edge of Handle 1
    ax2.plot([-2.32, -1.56], [0.05, 0.05], color=AMBER, lw=4.0, zorder=8)
    ax2.text(-2.40, 0.05, "twist", ha="right", va="center", fontsize=10, color=AMBER, fontweight="bold", zorder=9)
    # Red X mismatch at neck
    ax2.scatter([-0.34], [0.05], marker="x", s=130, linewidths=3.0, color=RED, zorder=9)
    # Branch onto Handle 2
    ax2.plot([-0.34, 0.34], [0.05, 0.05], color=TEAL, lw=3.4, zorder=7)
    ax2.plot(1.12 + rx_l * np.cos(th), 0.05 + ry_l * np.sin(th), color=TEAL, lw=3.2, zorder=6)

    ax2.text(0.0, -1.12, r"Layer 1 $\to$ Layer 2 mismatch forces 2-handle branching (19–144$\times$ longer)", ha="center", fontsize=10.8, color=TEAL, fontweight="bold")
    save_fig(fig, "slide_v9_8_genus2")


# ==============================================================================
# 4. Slide 10: Design 2 — Full-Width Smooth 3D Mirror Folding (1,876 -> 938q)
# ==============================================================================
def make_v9_9_folding():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 3.65), gridspec_kw={"wspace": 0.18})

    # (a) Two mirrored tori glued across red X<->Z wall + 180 deg fold arc
    ax1.set_xlim(-2.85, 2.85); ax1.set_ylim(-1.35, 1.65); ax1.axis("off")
    ax1.text(0.0, 1.42, r"(a) Glue two mirrored tori across $X \leftrightarrow Z$ wall", ha="center", fontsize=12.5, fontweight="bold")

    draw_shaded_torus(ax1, -1.48, -0.05, rx=1.15, ry=0.74, fill="#DBEAFE", rim=NAVY, zord=2)
    draw_shaded_torus(ax1, 1.48, -0.05, rx=1.15, ry=0.74, fill="#D1FAE5", rim=TEAL, zord=2)
    # Connecting neck
    ax1.add_patch(Polygon([[-0.42, -0.26], [0.42, -0.26], [0.42, 0.16], [-0.42, 0.16]], closed=True, facecolor="#E2E8F0", edgecolor=MUTED, lw=1.4, zorder=3))
    # Red X<->Z mirror wall
    ax1.add_patch(Polygon([[-0.06, -0.68], [0.06, -0.68], [0.06, 0.62], [-0.06, 0.62]], closed=True, facecolor="#FCA5A5", edgecolor=RED, lw=1.8, alpha=0.85, zorder=5))
    ax1.text(-1.48, -0.96, r"Left torus ($X$)", ha="center", fontsize=10.5, color=NAVY, fontweight="bold")
    ax1.text(1.48, -0.96, r"Rotated copy ($Z$)", ha="center", fontsize=10.5, color=TEAL, fontweight="bold")

    # Highlighted mirror pair q -> q_tilde + bold fold arrow
    ax1.scatter([-1.48, 1.48], [0.42, 0.42], s=85, color=[NAVY, TEAL], edgecolor="white", linewidth=1.3, zorder=8)
    ax1.text(-1.82, 0.42, r"$\tilde{q}$", ha="right", va="center", fontsize=12, color=NAVY, fontweight="bold")
    ax1.text(1.82, 0.42, r"$q$", ha="left", va="center", fontsize=12, color=TEAL, fontweight="bold")
    ax1.annotate("", xy=(-1.35, 0.56), xytext=(1.35, 0.56),
                 arrowprops=dict(arrowstyle="->", connectionstyle="arc3,rad=0.35", color=RED, lw=2.6, ls="--"), zorder=9)
    ax1.text(0.0, 1.06, r"Fold $180^\circ$ ($1{,}876$ qubits)", ha="center", fontsize=10.8, color=RED, fontweight="bold")

    # (b) Folded single torus (938 qubits)
    ax2.set_xlim(-2.2, 2.2); ax2.set_ylim(-1.35, 1.65); ax2.axis("off")
    ax2.text(0.0, 1.42, r"(b) Folded single torus ($938$ qubits)", ha="center", fontsize=12.5, fontweight="bold")
    draw_shaded_torus(ax2, 0.0, -0.05, rx=1.45, ry=0.90, fill="#EDE9FE", rim=PURPLE, zord=2)
    for ang in np.linspace(0, 2 * np.pi, 7)[:-1]:
        ax2.scatter([0.96 * np.cos(ang)], [-0.05 + 0.58 * np.sin(ang)], s=75, color=PURPLE, edgecolor="white", linewidth=1.2, zorder=8)
    ax2.text(0.0, 0.58, r"$(q, \tilde{q})$ paired", ha="center", fontsize=11, color=PURPLE, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor="none", alpha=0.85), zorder=9)
    ax2.text(0.0, -1.12, r"Exact $X \leftrightarrow Z$ symmetry, half the qubits ($w \leq 6$)", ha="center", fontsize=10.8, color=TEAL, fontweight="bold")
    save_fig(fig, "slide_v9_9_folding")


# ==============================================================================
# 5. Slide 11: Design 3 — Full-Width Check Graph + Energy Step Plot
# ==============================================================================
def make_v9_10_2flip():
    fig = plt.figure(figsize=(10.6, 3.65))
    gs = fig.add_gridspec(1, 2, wspace=0.22)
    gs_l = gs[0].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.24)
    gs_r = gs[1].subgridspec(1, 2, width_ratios=[1.15, 1.0], wspace=0.24)

    ax1 = fig.add_subplot(gs_l[0]); ax2 = fig.add_subplot(gs_l[1])
    ax3 = fig.add_subplot(gs_r[0]); ax4 = fig.add_subplot(gs_r[1])

    qx = [1.3, 2.9]; cx = [0.6, 1.6, 2.6, 3.6]
    # Left: Standard 4-check code
    ax1.set_xlim(0.0, 4.2); ax1.set_ylim(0.2, 3.4); ax1.axis("off")
    ax1.text(2.1, 3.15, "Standard 4-check", ha="center", fontsize=12, fontweight="bold", color=AMBER)
    for x in cx:
        ax1.add_patch(FancyBboxPatch((x - 0.24, 2.05), 0.48, 0.42, boxstyle="round,pad=0.02", facecolor="#FEF3C7", edgecolor=AMBER, lw=1.4))
    for x in (1.6, 2.6):
        ax1.plot([qx[0], x], [0.85, 2.05], color=AMBER, lw=1.8)
        ax1.plot([qx[1], x], [0.85, 2.05], color=AMBER, lw=1.8)
    ax1.plot([qx[0], cx[0]], [0.85, 2.05], color=RED, lw=2.4)
    ax1.plot([qx[1], cx[3]], [0.85, 2.05], color=RED, lw=2.4)
    for x in qx:
        ax1.scatter([x], [0.85], s=100, color=AMBER, edgecolor="white", linewidth=1.3, zorder=6)
    ax1.text(2.1, 2.68, "Shared checks cancel", ha="center", fontsize=10.5, color=AMBER, fontweight="bold")
    ax1.text(2.1, 0.35, "2 flipped qubits", ha="center", fontsize=10, color=MUTED)

    ax2.plot([0, 1, 2], [0, 4, 2], color=AMBER, lw=2.8, marker="o", ms=8)
    ax2.annotate("Downhill!", xy=(1.85, 2.3), xytext=(1.05, 0.75),
                 arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.6), fontsize=10, color=AMBER, fontweight="bold")
    ax2.set_ylabel("Energy $E$", fontsize=11)

    # Right: Non-canceling 4-check code
    ax3.set_xlim(0.0, 4.2); ax3.set_ylim(0.2, 3.4); ax3.axis("off")
    ax3.text(2.1, 3.15, "Non-canceling 4-check", ha="center", fontsize=12, fontweight="bold", color=RED)
    for x in cx:
        ax3.add_patch(FancyBboxPatch((x - 0.24, 2.05), 0.48, 0.42, boxstyle="round,pad=0.02", facecolor="#FEE2E2", edgecolor=RED, lw=1.5))
    ax3.plot([qx[0], cx[0]], [0.85, 2.05], color=RED, lw=2.4)
    ax3.plot([qx[0], cx[1]], [0.85, 2.05], color=RED, lw=2.4)
    ax3.plot([qx[1], cx[2]], [0.85, 2.05], color=RED, lw=2.4)
    ax3.plot([qx[1], cx[3]], [0.85, 2.05], color=RED, lw=2.4)
    for x in qx:
        ax3.scatter([x], [0.85], s=100, color=RED, edgecolor="white", linewidth=1.3, zorder=6)
    ax3.text(2.1, 2.68, "All 4 checks stay lit", ha="center", fontsize=10.5, color=RED, fontweight="bold")
    ax3.text(2.1, 0.35, "2 flipped qubits", ha="center", fontsize=10, color=MUTED)

    ax4.plot([0, 1, 2], [0, 4, 4], color=RED, lw=2.8, marker="s", ms=8)
    ax4.text(1.45, 2.3, r"Trapped ($\Delta E_2 = 4$)", ha="center", fontsize=10, color=RED, fontweight="bold")

    for ax in (ax2, ax4):
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["0", "1", "2"], fontsize=10.5)
        ax.set_xlabel("Flipped qubits", fontsize=10.5)
        ax.set_yticks([0, 2, 4]); ax.set_ylim(-0.4, 4.8)
        ax.grid(True, axis="y", color="#E2E8F0", lw=0.7)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    save_fig(fig, "slide_v9_10_2flip")


def main():
    make_v9_3_weld()
    make_v9_4_cycle()
    make_v9_8_genus2()
    make_v9_9_folding()
    make_v9_10_2flip()
    print("Generated all 5 crisp full-width v9 vector figures.")


if __name__ == "__main__":
    main()

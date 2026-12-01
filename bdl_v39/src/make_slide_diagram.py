#!/usr/bin/env python3
"""
make_slide_diagram.py
Renders the spacious, jargon-free 1-panel widescreen Beamer schematic
`slides/figs/slide_fig_0_bdl_diagram.{pdf,png}` for the MIT 6.S980 presentation:
  Step 1: Closed Torus Seed (no open boundaries)
  Step 2: Subdivide l x l (compact l = 2, 3 vs. original l = 8)
  Step 3: Copy Sheet & Weld With Ribs (1-rib `+` vs. 2-rib `#` in 3D space)
Uses large slide-readable 13-15pt sans-serif typography and generous whitespace.
"""

from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "slides" / "figs"
ART_DIR = Path("/Users/harshilavlani/.gemini/antigravity/brain/35299b0d-7439-4f8e-8617-0b646151a931")

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 13.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Clean MIT-slide palette
C_DARK   = "#0f172a"
C_SLATE  = "#475569"
C_MUTED  = "#94a3b8"
C_BORDER = "#cbd5e1"
C_BLUE   = "#0284c7"
C_GREEN  = "#059669"
C_VIOLET = "#6d28d9"
C_RED    = "#dc2626"
C_AMBER  = "#d97706"


def draw_chevron(ax, cx, cy, w=0.42, h=0.62, color=C_SLATE):
    pts = [
        (cx - 0.50 * w, cy + 0.50 * h),
        (cx + 0.55 * w, cy),
        (cx - 0.50 * w, cy - 0.50 * h),
        (cx - 0.12 * w, cy),
    ]
    ax.add_patch(Polygon(pts, closed=True, fc=color, ec="none", zorder=6))


def render_slide_fig_0():
    fig = plt.figure(figsize=(12.2, 5.15), facecolor="white")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0.0, 30.5)
    ax.set_ylim(0.0, 12.8)
    ax.axis("off")

    # ==========================================================================
    # CARD 1 (Left): 1. Closed Torus Seed  (x = 0.35 .. 8.75)
    # ==========================================================================
    c1_x, c1_w = 0.35, 8.40
    ax.add_patch(FancyBboxPatch(
        (c1_x, 0.35), c1_w, 12.10,
        boxstyle="round,pad=0.06,rounding_size=0.38",
        fc="white", ec=C_VIOLET, lw=1.6, zorder=1
    ))
    ax.add_patch(FancyBboxPatch(
        (c1_x + 0.20, 10.65), c1_w - 0.40, 1.55,
        boxstyle="round,pad=0.04,rounding_size=0.25",
        fc="#f5f3ff", ec="none", zorder=2
    ))
    ax.text(c1_x + 0.5 * c1_w, 11.42, "1. Closed Torus Seed",
            fontsize=14.5, fontweight="bold", color=C_VIOLET, ha="center", va="center", zorder=3)

    # Torus illustration in center of Card 1 (cx = 4.55, cy = 6.95)
    cx1, cy1 = c1_x + 0.5 * c1_w, 7.05
    th = np.linspace(0, 2 * np.pi, 140)
    outer_ring = np.column_stack([cx1 + 2.95 * np.cos(th), cy1 + 1.85 * np.sin(th)])
    inner_hole = np.column_stack([cx1 + 0.98 * np.cos(th[::-1]), cy1 + 0.58 * np.sin(th[::-1])])
    ax.add_patch(Polygon(np.vstack([outer_ring, inner_hole]), closed=True,
                         fc="#ede9fe", ec="none", zorder=3))
    ax.plot(cx1 + 2.95 * np.cos(th), cy1 + 1.85 * np.sin(th), color=C_VIOLET, lw=1.8, zorder=4)
    ax.plot(cx1 + 0.98 * np.cos(th), cy1 + 0.58 * np.sin(th), color=C_VIOLET, lw=1.6, zorder=4)

    # Two non-contractible logical loops (longitude + meridian)
    ax.plot(cx1 + 1.98 * np.cos(th), cy1 + 1.22 * np.sin(th),
            color=C_BLUE, lw=2.4, ls="--", zorder=5)
    mer_t = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 50)
    ax.plot(cx1 + 1.98 + 0.96 * np.cos(mer_t), cy1 + 0.52 * np.sin(mer_t),
            color=C_RED, lw=2.5, zorder=5)
    ax.plot(cx1 + 1.98 - 0.96 * np.cos(mer_t), cy1 + 0.52 * np.sin(mer_t),
            color=C_RED, lw=1.6, ls=":", zorder=4)

    # Crisp plain-English takeaway bullets at bottom of Card 1
    ax.text(cx1, 3.65, "No open boundaries",
            fontsize=13.2, fontweight="bold", color=C_DARK, ha="center", va="center")
    ax.text(cx1, 2.40, "(eliminates cheap edge errors)",
            fontsize=12.2, color=C_SLATE, ha="center", va="center")
    ax.add_patch(FancyBboxPatch(
        (c1_x + 0.45, 0.72), c1_w - 0.90, 1.05,
        boxstyle="round,pad=0.04,rounding_size=0.20",
        fc="#f8fafc", ec=C_BORDER, lw=1.0, zorder=2
    ))
    ax.text(cx1, 1.24, r"2×2 torus: 8 qubits, $K = 2$",
            fontsize=12.4, fontweight="bold", color=C_VIOLET, ha="center", va="center", zorder=3)

    # Transition chevron 1 -> 2
    draw_chevron(ax, 9.28, 6.40, w=0.52, h=0.82, color=C_SLATE)

    # ==========================================================================
    # CARD 2 (Middle): 2. Subdivide Each Face (l x l)  (x = 9.80 .. 19.10)
    # ==========================================================================
    c2_x, c2_w = 9.80, 9.30
    ax.add_patch(FancyBboxPatch(
        (c2_x, 0.35), c2_w, 12.10,
        boxstyle="round,pad=0.06,rounding_size=0.38",
        fc="white", ec=C_BLUE, lw=1.6, zorder=1
    ))
    ax.add_patch(FancyBboxPatch(
        (c2_x + 0.20, 10.65), c2_w - 0.40, 1.55,
        boxstyle="round,pad=0.04,rounding_size=0.25",
        fc="#eff6ff", ec="none", zorder=2
    ))
    ax.text(c2_x + 0.5 * c2_w, 11.42, r"2. Subdivide Faces ($\ell \times \ell$)",
            fontsize=14.5, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=3)

    # Left sub-box inside Card 2: Original BDL l = 8 (dense 8x8 grid)
    g8_x, g8_y, g8_s = c2_x + 0.65, 5.55, 3.30
    ax.add_patch(Rectangle((g8_x, g8_y), g8_s, g8_s, fc="#fef2f2", ec="#fca5a5", lw=1.3, zorder=2))
    for k in range(1, 8):
        off = k * (g8_s / 8.0)
        ax.plot([g8_x + off, g8_x + off], [g8_y, g8_y + g8_s], color="#f87171", lw=0.75, alpha=0.75, zorder=3)
        ax.plot([g8_x, g8_x + g8_s], [g8_y + off, g8_y + off], color="#f87171", lw=0.75, alpha=0.75, zorder=3)
    ax.text(g8_x + 0.5 * g8_s, 9.48, r"Original: $\ell = 8$",
            fontsize=12.6, fontweight="bold", color=C_RED, ha="center", va="center")
    ax.text(g8_x + 0.5 * g8_s, 4.82, "56k qubits (2 steps)",
            fontsize=11.6, color=C_RED, ha="center", va="center")

    draw_chevron(ax, c2_x + 4.58, 7.20, w=0.42, h=0.64, color=C_BLUE)

    # Right sub-box inside Card 2: Compact BDL l = 2, 3 (clean 3x3 grid)
    g3_x, g3_y, g3_s = c2_x + 5.25, 5.55, 3.30
    ax.add_patch(Rectangle((g3_x, g3_y), g3_s, g3_s, fc="#eff6ff", ec=C_BLUE, lw=1.9, zorder=2))
    for k in (1, 2):
        off = k * (g3_s / 3.0)
        ax.plot([g3_x + off, g3_x + off], [g3_y, g3_y + g3_s], color=C_BLUE, lw=2.2, zorder=3)
        ax.plot([g3_x, g3_x + g3_s], [g3_y + off, g3_y + off], color=C_BLUE, lw=2.2, zorder=3)
    ax.text(g3_x + 0.5 * g3_s, 9.48, r"Ours: $\ell = 2, 3$",
            fontsize=12.6, fontweight="bold", color=C_BLUE, ha="center", va="center")
    ax.text(g3_x + 0.5 * g3_s, 4.82, "0.8k–2.1k qubits",
            fontsize=11.6, fontweight="bold", color=C_BLUE, ha="center", va="center")

    cx2 = c2_x + 0.5 * c2_w
    ax.text(cx2, 3.50, "Shrinks code size 25–65×",
            fontsize=13.2, fontweight="bold", color=C_DARK, ha="center", va="center")
    ax.text(cx2, 2.35, "with direct local checks in 3D",
            fontsize=12.2, color=C_SLATE, ha="center", va="center")
    ax.add_patch(FancyBboxPatch(
        (c2_x + 0.45, 0.72), c2_w - 0.90, 1.05,
        boxstyle="round,pad=0.04,rounding_size=0.20",
        fc="#f8fafc", ec=C_BORDER, lw=1.0, zorder=2
    ))
    ax.text(cx2, 1.24, r"Avoids $\mathbb{Z}^3$ lattice-padding blowup",
            fontsize=12.2, fontweight="bold", color=C_BLUE, ha="center", va="center", zorder=3)

    # Transition chevron 2 -> 3
    draw_chevron(ax, 19.62, 6.40, w=0.52, h=0.82, color=C_SLATE)

    # ==========================================================================
    # CARD 3 (Right): 3. Copy Sheet & Weld With Ribs  (x = 20.15 .. 30.15)
    # ==========================================================================
    c3_x, c3_w = 20.15, 10.00
    ax.add_patch(FancyBboxPatch(
        (c3_x, 0.35), c3_w, 12.10,
        boxstyle="round,pad=0.06,rounding_size=0.38",
        fc="white", ec=C_GREEN, lw=1.6, zorder=1
    ))
    ax.add_patch(FancyBboxPatch(
        (c3_x + 0.20, 10.65), c3_w - 0.40, 1.55,
        boxstyle="round,pad=0.04,rounding_size=0.25",
        fc="#ecfdf5", ec="none", zorder=2
    ))
    ax.text(c3_x + 0.5 * c3_w, 11.42, "3. Copy Sheet & Weld With Ribs",
            fontsize=14.5, fontweight="bold", color=C_GREEN, ha="center", va="center", zorder=3)

    # Left part of Card 3: Isometric 3D two-sheet + vertical rib cylinders
    def iso3(u, v, z):
        bx, by = c3_x + 0.55, 5.15
        sx = bx + 3.95 * u + 1.45 * v + 0.45 * z
        sy = by + 0.42 * u + 1.95 * v + 2.35 * z
        return (sx, sy)

    # Sheet 0 (bottom)
    s0_poly = [iso3(0, 0, 0), iso3(1, 0, 0), iso3(1, 1, 0), iso3(0, 1, 0)]
    ax.add_patch(Polygon(s0_poly, closed=True, fc="#f1f5f9", ec=C_SLATE, lw=1.2, alpha=0.95, zorder=2))
    for f in (1.0 / 3.0, 2.0 / 3.0):
        p0, p1 = iso3(f, 0, 0), iso3(f, 1, 0)
        q0, q1 = iso3(0, f, 0), iso3(1, f, 0)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=C_GREEN, lw=1.3, alpha=0.75, zorder=3)
        ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color=C_GREEN, lw=1.3, alpha=0.75, zorder=3)

    # Vertical rib walls connecting Sheet 0 and Sheet 1
    for f in (1.0 / 3.0, 2.0 / 3.0):
        wv = [iso3(f, 0, 0), iso3(f, 1, 0), iso3(f, 1, 1), iso3(f, 0, 1)]
        wh = [iso3(0, f, 0), iso3(1, f, 0), iso3(1, f, 1), iso3(0, f, 1)]
        ax.add_patch(Polygon(wv, closed=True, fc="#a7f3d0", ec=C_GREEN, lw=1.0, alpha=0.55, zorder=4))
        ax.add_patch(Polygon(wh, closed=True, fc="#6ee7b7", ec=C_GREEN, lw=1.0, alpha=0.48, zorder=4))

    # Sheet 1 (top)
    s1_poly = [iso3(0, 0, 1), iso3(1, 0, 1), iso3(1, 1, 1), iso3(0, 1, 1)]
    ax.add_patch(Polygon(s1_poly, closed=True, fc="white", ec=C_DARK, lw=1.3, alpha=0.82, zorder=5))
    for f in (1.0 / 3.0, 2.0 / 3.0):
        p0, p1 = iso3(f, 0, 1), iso3(f, 1, 1)
        q0, q1 = iso3(0, f, 1), iso3(1, f, 1)
        ax.plot([p0[0], p1[0]], [p0[1], p1[1]], color=C_GREEN, lw=2.1, zorder=6)
        ax.plot([q0[0], q1[0]], [q0[1], q1[1]], color=C_GREEN, lw=2.1, zorder=6)

    # Right part of Card 3: Two crisp mini-icons for 1-rib (+) and 2-rib (#)
    rx = c3_x + 6.75
    # Mini-box A: 1-rib (+)
    b1_y, bs = 7.95, 1.55
    ax.add_patch(Rectangle((rx, b1_y), bs, bs, fc="white", ec=C_SLATE, lw=1.1, zorder=3))
    ax.plot([rx + 0.5 * bs, rx + 0.5 * bs], [b1_y, b1_y + bs], color=C_BLUE, lw=2.4, zorder=4)
    ax.plot([rx, rx + bs], [b1_y + 0.5 * bs, b1_y + 0.5 * bs], color=C_BLUE, lw=2.4, zorder=4)
    ax.text(rx + 0.5 * bs, b1_y - 0.42, "1-rib (+)", fontsize=11.6, fontweight="bold", color=C_BLUE, ha="center", va="top")

    # Mini-box B: 2-rib (#)
    b2_y = 5.15
    ax.add_patch(Rectangle((rx, b2_y), bs, bs, fc="white", ec=C_SLATE, lw=1.1, zorder=3))
    for f in (1.0 / 3.0, 2.0 / 3.0):
        ax.plot([rx + f * bs, rx + f * bs], [b2_y, b2_y + bs], color=C_GREEN, lw=2.1, zorder=4)
        ax.plot([rx, rx + bs], [b2_y + f * bs, b2_y + f * bs], color=C_GREEN, lw=2.1, zorder=4)
    ax.text(rx + 0.5 * bs, b2_y - 0.42, "2-rib (#)", fontsize=11.6, fontweight="bold", color=C_GREEN, ha="center", va="top")

    cx3 = c3_x + 0.5 * c3_w
    ax.text(cx3, 3.50, "Alternate X-weld & Z-weld steps",
            fontsize=13.2, fontweight="bold", color=C_DARK, ha="center", va="center")
    ax.text(cx3, 2.35, r"Defects branch across sheets $\rightarrow$ barrier grows",
            fontsize=11.8, color=C_SLATE, ha="center", va="center")
    ax.add_patch(FancyBboxPatch(
        (c3_x + 0.45, 0.72), c3_w - 0.90, 1.05,
        boxstyle="round,pad=0.04,rounding_size=0.20",
        fc="#f8fafc", ec=C_BORDER, lw=1.0, zorder=2
    ))
    ax.text(cx3, 1.24, r"Check weight stays $w \leq 6$ in 3D",
            fontsize=12.4, fontweight="bold", color=C_GREEN, ha="center", va="center", zorder=3)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pdf_p = OUT_DIR / "slide_fig_0_bdl_diagram.pdf"
    png_p = OUT_DIR / "slide_fig_0_bdl_diagram.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.06, facecolor="white")
    plt.close(fig)
    if ART_DIR.exists():
        shutil.copy2(pdf_p, ART_DIR / "slide_fig_0_bdl_diagram.pdf")
        shutil.copy2(png_p, ART_DIR / "slide_fig_0_bdl_diagram.png")
    print(f"Saved {pdf_p} and {png_p}")


if __name__ == "__main__":
    render_slide_fig_0()

#!/usr/bin/env python3
"""
render_color_code_diagrams.py
Explanatory diagrams (no simulation data) for the welded 4.8.8 color code:

  figures/diagram_loop_checks.{pdf,png}
      (a) the 4.8.8 sheet: eight qubits per face of the square complex, one check per face, edge
          and vertex; (b) a vertex loop and (c) a face loop, the two families of redundant checks
          of V27 (`star_loops` in build_v27_redundancy_tests.py); (d-g) the checks and loops that
          four small errors violate.
  figures/diagram_welding.{pdf,png}
      (a) a face subdivided L x L with its rib lines; (b) the two copies joined by bridge faces;
      (c) cross-section of two steps; (d, e) the edge checks on a seam of an X step in H_X and in
      H_Z; (f) a face loop next to a seam.

Nothing here is drawn from a hand-made list of qubits. The script builds a flat torus and a
one-step welded torus with the builders the campaigns used (`apply_step_3d_tracked`, which is
`apply_step_L3_general` with coordinates; `build_flag_color_css_bdry`; `star_loops`), reads the
checks, loops and syndromes off those matrices, asserts what the labels say about them (weights,
that every loop is the stated product of checks, the violated-check counts) and only then draws.
Only (c) of the welding figure is a schematic.

Run: python3 src/render_color_code_diagrams.py     (a few seconds, numpy + matplotlib only)
"""

from collections import Counter
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "figures"
sys.path.insert(0, str(ROOT / "cluster_v9"))
sys.path.insert(0, str(ROOT / "src"))

from build_v7_rescue import GeneralCubical2D
from build_v21_3d_local import apply_step_L3_general
from build_v23_extensionA import build_flag_color_css_bdry
from build_v27_redundancy_tests import flags_of, classify_rows, star_loops
from verify_3d_local_embeddings_and_L3 import apply_step_3d_tracked

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
    "mathtext.fontset": "cm",
    "font.size": 8.6,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_INK = "#1e293b"
C_SLATE = "#475569"
C_MUTED = "#94a3b8"
C_LINE = "#cbd5e1"
# Tile tints: face checks, vertex checks, edge checks (light fill, strong fill, outline)
T_FACE = ("#fdf1dc", "#f8d79a", "#b45309")
T_VERT = ("#dff1ee", "#a5dcd4", "#0f766e")
T_EDGE = ("#e9ecf3", "#c3cadb", "#475569")
TINT = {"F": T_FACE, "V": T_VERT, "E": T_EDGE}
C_VLOOP = "#0f766e"     # vertex loops
C_FLOOP = "#b45309"     # face loops
C_ERR = "#dc2626"
C_XSTEP = "#1d4ed8"     # bridges and seams of an X step ("blue" in the builders)
C_ZSTEP = "#dc2626"     # bridges and seams of a Z step ("red")

# Qubit 8 f + i sits at these face coordinates (s, t); the order is the builders' flag order
# (v00,eb) (v00,el) (v10,eb) (v10,er) (v11,et) (v11,er) (v01,et) (v01,el). With these offsets the
# face and vertex checks of a flat sheet are regular octagons and the edge checks squares.
_C, _S = 0.5 / 2 ** 0.5, 0.5 - 0.5 / 2 ** 0.5
LOCAL = [(_C, _S), (_S, _C), (1 - _C, _S), (1 - _S, _C), (1 - _C, 1 - _S), (1 - _S, 1 - _C), (_C, 1 - _S), (_S, 1 - _C)]


# --------------------------------------------------------------------------------------------
# Codes
# --------------------------------------------------------------------------------------------
def torus_complex(n):
    """n x n square torus with vertex (x, y) at (x, y, 0); same cell order as `build_2d_488_torus`."""
    vid = lambda x, y: (x % n) * n + (y % n)
    edges, he, ve = [], {}, {}
    for x in range(n):
        for y in range(n):
            he[x, y] = len(edges)
            edges.append((vid(x, y), vid(x + 1, y)))
            ve[x, y] = len(edges)
            edges.append((vid(x, y), vid(x, y + 1)))
    faces = [(vid(x, y), vid(x + 1, y), vid(x + 1, y + 1), vid(x, y + 1),
              he[x, y], he[x, (y + 1) % n], ve[x, y], ve[(x + 1) % n, y]) for x in range(n) for y in range(n)]
    pos = [(float(v // n), float(v % n), 0.0) for v in range(n * n)]
    return GeneralCubical2D(n * n, edges, ["none"] * len(edges), faces), pos


class Code:
    """A complex with coordinates, its 4.8.8 code, and both loop families in both sectors."""

    def __init__(self, comp, pos):
        self.comp, self.pos = comp, np.array(pos, dtype=float)
        self.N, self.HX, self.HZ, _ = build_flag_color_css_bdry(comp, seam_mode="welded", bdry_mode="color")
        self.flags, self.fid = flags_of(comp)
        self.H = {"X": self.HX, "Z": self.HZ}
        self.kinds = {s: classify_rows(comp, self.flags, self.H[s]) for s in "XZ"}
        self.loops = {s: star_loops(comp, self.flags, self.fid, self.H[s]) for s in "XZ"}
        # Cells that cross the periodic cut have no honest coordinates (the builder interpolates
        # straight through the torus, so some even land on top of real ones). Every edge of these
        # complexes has unit length, so a vertex is trusted only if all its edges do, and a face
        # only if all its corners are; the rest is never drawn.
        v_ok = [True] * comp.num_vertices
        for a, b in comp.edges:
            if abs(np.linalg.norm(self.pos[a] - self.pos[b]) - 1.0) > 1e-6:
                v_ok[a] = v_ok[b] = False
        self.v_ok = np.array(v_ok)
        self.good = [all(v_ok[v] for v in f[:4]) for f in comp.faces]
        self.qpos = np.zeros((self.N, 3))
        for f, face in enumerate(comp.faces):
            p00, p10, p11, p01 = self.pos[list(face[:4])]
            for i, (s, t) in enumerate(LOCAL):
                self.qpos[8 * f + i] = (1 - s) * (1 - t) * p00 + s * (1 - t) * p10 + s * t * p11 + (1 - s) * t * p01

    def row_of(self, sec, kind, idx):
        """All rows of sector `sec` that are the checks of one face, edge or vertex."""
        return [r for (k, i), r in zip(self.kinds[sec], self.H[sec]) if k == kind and i == idx]

    def vertex_loop(self, sec, v):
        vs = [i for k, i in self.kinds[sec] if k == "V"]
        return [self.loops[sec][0][j] for j, i in enumerate(vs) if i == v]

    def face_loop(self, sec, f):
        return self.loops[sec][1][f]

    def syndrome(self, sec, err):
        e = set(err)
        hit = lambda rows: [i for i, r in enumerate(rows) if len(e.intersection(r)) & 1]
        A, B = self.loops[sec]
        return hit(self.H[sec]), hit(A), hit(B)

    def vertex_at(self, x, y, z=0.0):
        d = np.abs(self.pos - np.array([x, y, z])).max(axis=1)
        (v,) = np.nonzero((d < 1e-6) & self.v_ok)[0]
        return int(v)

    def edge_between(self, u, w):
        (e,) = [e for e in self.comp.vert_edges[u] if set(self.comp.edges[e]) == {u, w}]
        return e

    def face_at(self, cx, cy, cz=0.0):
        (f,) = [f for f, face in enumerate(self.comp.faces) if self.good[f]
                and np.abs(self.pos[list(face[:4])].mean(axis=0) - np.array([cx, cy, cz])).max() < 1e-6]
        return f


def xor_rows(rows):
    out = set()
    for r in rows:
        out ^= set(r)
    return sorted(out)


# --------------------------------------------------------------------------------------------
# Drawing helpers
# --------------------------------------------------------------------------------------------
def ring(pts):
    """Order points counter-clockwise around their centroid (all polygons drawn here are convex)."""
    pts = np.asarray(pts)
    c = pts.mean(axis=0)
    return pts[np.argsort(np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0]))]


def save(fig, stem):
    FIG_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{stem}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    print(f"wrote figures/{stem}.pdf, .png")


def panel_label(ax, tag, title, y=1.03):
    kw = dict(xy=(0.0, y), xycoords="axes fraction", va="bottom", ha="left", color=C_INK, annotation_clip=False)
    ax.annotate(f"({tag})", fontsize=9.6, fontweight="bold", **kw)
    ax.annotate(title, xytext=(17, 0), textcoords="offset points", fontsize=8.8, **kw)


def swatch(ax, x, y, tint=None, line=None, s=0.2):
    """Legend key in data coordinates: a tile in a strong tint, or a short piece of loop."""
    if line:
        ax.plot([x, x + 1.7 * s], [y, y], color=line, lw=2.3, solid_capstyle="round", zorder=9)
        ax.plot([x, x + 1.7 * s], [y, y], "o", ms=3.6, mfc=line, mec="white", mew=0.5, zorder=10)
        return x + 1.7 * s
    ax.add_patch(Polygon([(x, y - s / 2), (x + s, y - s / 2), (x + s, y + s / 2), (x, y + s / 2)], closed=True,
                         fc=tint[1], ec=tint[2], lw=1.0, zorder=9))
    return x + s


class Sheet:
    """Top view of a block of faces of the flat code."""

    def __init__(self, code, x0, y0, nx, ny):
        self.code = code
        self.box = (x0, y0, nx, ny)
        n = int(round(len(code.comp.faces) ** 0.5))
        self.faces = {x * n + y for x in range(x0, x0 + nx) for y in range(y0, y0 + ny)}
        assert all(code.good[f] for f in self.faces)
        self.qubits = sorted(q for f in self.faces for q in range(8 * f, 8 * f + 8))
        qs = set(self.qubits)
        # every check of the sheet whose qubits all lie in the block (flat sheet: H_X == H_Z)
        self.tiles = [(k, i, r) for (k, i), r in zip(code.kinds["X"], code.HX) if set(r) <= qs]

    def setup(self, ax, pad=0.12, below=0.0, above=0.0):
        x0, y0, nx, ny = self.box
        ax.set_xlim(x0 - pad, x0 + nx + pad)
        ax.set_ylim(y0 - pad - below, y0 + ny + pad + above)
        ax.set_aspect("equal")
        ax.axis("off")

    def xy(self, qs):
        return self.code.qpos[list(qs), :2]

    def draw(self, ax, lattice=False, strong=(), qubit_ms=2.3, dim=False):
        """`strong`: set of (kind, index) drawn with the strong tint and a dark outline."""
        x0, y0, nx, ny = self.box
        for k, i, r in self.tiles:
            light, heavy, edge = TINT[k]
            hot = (k, i) in strong
            ax.add_patch(Polygon(ring(self.xy(r)), closed=True, fc=heavy if hot else light,
                                 ec=edge if hot else "#b6bfcc", lw=1.15 if hot else 0.5,
                                 zorder=3 if hot else 2, alpha=0.55 if (dim and not hot) else 1.0))
        if lattice:
            for i in range(nx + 1):
                ax.plot([x0 + i] * 2, [y0, y0 + ny], color=C_SLATE, lw=0.6, ls=(0, (3, 2.2)), zorder=4)
            for j in range(ny + 1):
                ax.plot([x0, x0 + nx], [y0 + j] * 2, color=C_SLATE, lw=0.6, ls=(0, (3, 2.2)), zorder=4)
            xs, ys = np.meshgrid(np.arange(x0, x0 + nx + 1), np.arange(y0, y0 + ny + 1))
            ax.plot(xs.ravel(), ys.ravel(), "s", ms=2.6, color=C_SLATE, zorder=5)
        p = self.xy(self.qubits)
        ax.plot(p[:, 0], p[:, 1], "o", ms=qubit_ms, mfc="white", mec=C_INK, mew=0.55, zorder=6)

    def loop(self, ax, row, color, lw=2.3, ms=4.6, z=8):
        p = ring(self.xy(row))
        ax.add_patch(Polygon(p, closed=True, fc="none", ec=color, lw=lw, joinstyle="round", zorder=z))
        ax.plot(p[:, 0], p[:, 1], "o", ms=ms, mfc=color, mec="white", mew=0.6, zorder=z + 1)


def leader(ax, text, xy, xytext, color=C_INK, ha="center", va="center", fs=7.6, rad=0.0):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fs, color=color, ha=ha, va=va, zorder=20,
                arrowprops=dict(arrowstyle="-", color=color, lw=0.7, shrinkA=1.5, shrinkB=0,
                                connectionstyle=f"arc3,rad={rad}"),
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.92))


# --------------------------------------------------------------------------------------------
# Figure 1: the two loop checks on a flat sheet
# --------------------------------------------------------------------------------------------
def render_loop_checks():
    code = Code(*torus_complex(8))
    assert code.HX == code.HZ, "a flat sheet is self-dual"
    A, B = code.loops["X"]
    assert {len(r) for r in A} == {8} and {len(r) for r in B} == {8}

    sh = Sheet(code, 2, 2, 4, 4)
    v0 = code.vertex_at(4, 4)                    # centre vertex of the block
    f0 = code.face_at(3.5, 3.5)                  # a face next to it
    v_edges = code.comp.vert_edges[v0]
    f_edges = sorted(set(code.comp.faces[f0][4:]))
    (v_check,) = code.row_of("X", "V", v0)
    (v_loop,) = code.vertex_loop("X", v0)
    f_loop = code.face_loop("X", f0)
    edge_row = lambda e: code.row_of("X", "E", e)[0]
    # What panels (b) and (c) say: each loop is one check times the four edge checks around it.
    assert v_loop == xor_rows([v_check] + [edge_row(e) for e in v_edges]) and len(v_edges) == 4
    assert f_loop == xor_rows([code.HX[f0]] + [edge_row(e) for e in f_edges]) and len(f_edges) == 4

    fig = plt.figure(figsize=(7.3, 5.6))
    top = [fig.add_axes([0.004 + i * 0.334, 0.415, 0.325, 0.535]) for i in range(3)]
    bot = [fig.add_axes([0.004 + i * 0.2505, 0.075, 0.24, 0.235]) for i in range(4)]
    band = dict(below=0.78, above=0.05)

    # (a) the sheet -------------------------------------------------------------------------
    ax = top[0]
    sh.setup(ax, **band)
    fa = code.face_at(2.5, 2.5)
    ea = code.edge_between(code.vertex_at(4, 2), code.vertex_at(4, 3))
    va = code.vertex_at(5, 3)
    sh.draw(ax, lattice=True, strong={("F", fa), ("E", ea), ("V", va)})
    for text, xy, x, tint in (("face check\n8 qubits", (2.5, 2.26), 2.55, T_FACE), ("edge check\n4 qubits", (4.0, 2.38), 3.95, T_EDGE),
                              ("vertex check\n8 qubits", (5.0, 2.66), 5.3, T_VERT)):
        leader(ax, text, xy, (x, 1.5), color=tint[2])
    panel_label(ax, "a", "4.8.8 sheet: 8 qubits per face")

    # (b) vertex loop, (c) face loop ----------------------------------------------------------
    for ax, tag, title, kind, idx, edges, row, col, tint, name, where in (
            (top[1], "b", "Vertex loop", "V", v0, v_edges, v_loop, C_VLOOP, T_VERT, "vertex check", "at the far ends"),
            (top[2], "c", "Face loop", "F", f0, f_edges, f_loop, C_FLOOP, T_FACE, "face check", "across the edges")):
        sh.setup(ax, **band)
        sh.draw(ax, strong={(kind, idx)} | {("E", e) for e in edges}, dim=True)
        sh.loop(ax, row, col)
        x = swatch(ax, 2.0, 1.62, tint=tint)
        ax.text(x + 0.08, 1.62, name + r"  $\times$", fontsize=7.6, va="center", color=C_INK)
        x = swatch(ax, 3.62 if kind == "V" else 3.42, 1.62, tint=T_EDGE)
        ax.text(x + 0.08, 1.62, "its 4 edge checks", fontsize=7.6, va="center", color=C_INK)
        x = swatch(ax, 2.0, 1.27, line=col)
        ax.text(x + 0.1, 1.27, "= the 8 qubits " + where, fontsize=7.6, va="center", color=C_INK)
        panel_label(ax, tag, title)

    # (d-g) what small errors violate ---------------------------------------------------------
    q0 = 8 * f0 + 2                               # flag (v10, eb): at vertex (4,3), on edge (3,3)-(4,3)
    v, e, _ = code.flags[q0]
    u, w = code.comp.edges[e]
    far = u if w == v else w
    (g,) = [x for x in code.comp.edge_faces[e] if x != f0]
    cases = [
        ("d", "One error", [q0], (3, 1, 1)),
        ("e", "Pair along an edge", [q0, code.fid[(far, e, f0)]], (2, 2, 0)),
        ("f", "Pair across an edge", [q0, code.fid[(v, e, g)]], (2, 0, 2)),
        ("g", "Pair at a corner", [q0, q0 + 1], (2, 2, 2)),
    ]
    sub = Sheet(code, 2, 1, 4, 4)
    names = {"F": "face", "E": "edge", "V": "vertex"}
    for ax, (tag, title, err, expect) in zip(bot, cases):
        base, la, lb = code.syndrome("X", err)
        assert (len(base), len(la), len(lb)) == expect, (title, len(base), len(la), len(lb))
        sub.setup(ax, pad=0.05)
        sub.draw(ax, strong={code.kinds["X"][i] for i in base}, qubit_ms=1.3, dim=True)
        for i in la:
            sub.loop(ax, A[i], C_VLOOP, lw=1.5, ms=0)
        for i in lb:
            sub.loop(ax, B[i], C_FLOOP, lw=1.5, ms=0)
        p = sub.xy(err)
        ax.plot(p[:, 0], p[:, 1], "X", ms=5.6, mfc=C_ERR, mec="white", mew=0.5, zorder=12)
        panel_label(ax, tag, title, y=1.01)
        kinds = Counter(code.kinds["X"][i][0] for i in base)
        what = ", ".join(f"{kinds[k]} {names[k]}" if kinds[k] > 1 else names[k] for k in "FEV" if kinds[k])
        ax.text(0.5, -0.04, f"{len(base)} checks violated ({what})", transform=ax.transAxes,
                fontsize=6.9, ha="center", va="top", color=C_INK)
        ax.text(0.5, -0.155, f"{len(base) + len(la) + len(lb)} with loops", transform=ax.transAxes,
                fontsize=7.8, ha="center", va="top", color=C_INK, fontweight="bold")

    fig.text(0.004, 0.357, "What the loops add", fontsize=9.2, fontweight="bold", color=C_INK, va="bottom")
    fig.text(0.212, 0.3585, "crosses: flipped qubits.  Dark tiles: violated checks.  "
             "Rings: violated vertex loops (green) and face loops (orange).",
             fontsize=7.1, color=C_SLATE, va="bottom")
    save(fig, "diagram_loop_checks")


# --------------------------------------------------------------------------------------------
# Figure 2: one welding step, and the code on a seam
# --------------------------------------------------------------------------------------------
VIEW_B = dict(ex=(1.0, -0.20), ey=(0.50, 0.40), ez=(0.0, 0.92))       # overview: seen from the front, above
# Seam panels: the seam recedes steeply, so that a check's qubits on the bridge do not land on those of a sheet.
VIEW_S = dict(ex=(1.0, -0.05), ey=(0.70, 0.72), ez=(0.0, 1.0))
# Loop panel: the loop's face lies behind the bridge and the face across the seam in front of it, so
# that the two bridge qubits sit clear of the two sheet qubits they hang above.
VIEW_F = dict(ex=(1.0, -0.05), ey=(0.50, 0.50), ez=(0.0, 1.0))
C_BRIDGE = "#c9dafa"


def proj(p, ex, ey, ez):
    p = np.atleast_2d(np.asarray(p, dtype=float))
    return np.outer(p[:, 0], ex) + np.outer(p[:, 1], ey) + np.outer(p[:, 2], ez)


def nearness(p):
    """Painter's order for both views (the viewer sits at +x, -y, +z): larger is nearer."""
    p = np.atleast_2d(p).mean(axis=0)
    return 0.45 * p[0] - p[1] + 0.4 * p[2]


def welded_code(L, ribs):
    """A 4 x 4 torus of faces after one X step; the block (0, 3L)^2 of it is clear of the cut."""
    comp0, pos0 = torus_complex(4)
    comp, pos, _, _ = apply_step_3d_tracked(comp0, pos0, L, ribs, "X", 1)
    ref, _, _ = apply_step_L3_general(comp0, L, ribs, "X")      # the step the color-code builders call
    assert (comp.edges, comp.faces, comp.edge_colors) == (ref.edges, ref.faces, ref.edge_colors)
    return Code(comp, pos)


def face_quad(code, f):
    return code.pos[list(code.comp.faces[f][:4])]


def faces_in_box(code, lo, hi):
    lo, hi = np.array(lo) - 1e-6, np.array(hi) + 1e-6
    return [f for f in range(len(code.comp.faces)) if code.good[f]
            and (face_quad(code, f) >= lo).all() and (face_quad(code, f) <= hi).all()]


def is_bridge(code, f):
    z = face_quad(code, f)[:, 2]
    return z.max() - z.min() > 0.5


def flap_polys(code, row, e):
    """One quad per face of an edge check: from the seam edge out to that face's two qubits."""
    u, w = code.comp.edges[e]
    pu, pw = code.pos[u], code.pos[w]
    a, b = pu + _C * (pw - pu), pw + _C * (pu - pw)
    return [np.array([a, b, code.qpos[code.fid[(w, e, f)]], code.qpos[code.fid[(u, e, f)]]])
            for f in sorted({code.flags[q][2] for q in row})]


def seam_scene(ax, code, faces, origin, view, hot_face=None):
    """The sheet (copy 0) first, then the bridge faces standing on it, translucent, far to near."""
    for f in sorted(faces, key=lambda f: (1 if is_bridge(code, f) else 0, nearness(face_quad(code, f)))):
        br = is_bridge(code, f)
        ax.add_patch(Polygon(proj(face_quad(code, f) - origin, **view), closed=True,
                             fc=C_BRIDGE if br else (T_FACE[0] if f == hot_face else "#f8fafc"),
                             ec="#8b9bb5" if br else C_MUTED, lw=0.7, alpha=0.6 if br else 1.0, zorder=2 if br else 1,
                             joinstyle="round"))


def render_welding():
    L, ribs = 3, [1, 2]
    code = welded_code(L, ribs)
    comp = code.comp
    fig = plt.figure(figsize=(7.3, 5.25))

    # (a) subdivide and choose rib lines ------------------------------------------------------
    ax = fig.add_axes([0.004, 0.475, 0.235, 0.475], anchor="N")
    ax.set_xlim(-0.3, 3.3)
    ax.set_ylim(-2.2, 3.15)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Polygon([(0, 0), (3, 0), (3, 3), (0, 3)], closed=True, fc="#f8fafc", ec=C_INK, lw=1.3, zorder=1))
    for k in range(1, L):
        ax.plot([k, k], [0, 3], color=C_XSTEP, lw=1.9, zorder=3)
        ax.plot([0, 3], [k, k], color=C_XSTEP, lw=1.9, zorder=3)
    leader(ax, "rib line", (2.0, 2.55), (2.5, 2.72), color=C_XSTEP, fs=7.2)
    ax.text(1.5, -0.14, r"one face $\rightarrow$ $L \times L$ faces, $r$ rib lines", fontsize=7.4, ha="center", va="top", color=C_INK)
    ax.text(1.5, -0.50, r"each way  (here $L = 3$, $r = 2$)", fontsize=7.4, ha="center", va="top", color=C_INK)
    # rib patterns of the first steps of the welding scan (FIRST in build_v28_welding_scan.py)
    for i, (name, Lk, rk) in enumerate([("X_{3,1}", 3, [1]), ("X_{3,2}", 3, [1, 2]), ("X_{4,3}", 4, [1, 2, 3]), ("X_{5,4}", 5, [1, 2, 3, 4])]):
        x0, y0, sz = -0.22 + i * 0.90, -1.82, 0.70
        ax.add_patch(Polygon([(x0, y0), (x0 + sz, y0), (x0 + sz, y0 + sz), (x0, y0 + sz)], closed=True, fc="white", ec=C_INK, lw=0.7))
        for k in range(1, Lk):
            c, lw_ = (C_XSTEP, 1.1) if k in rk else (C_LINE, 0.5)
            ax.plot([x0 + sz * k / Lk] * 2, [y0, y0 + sz], color=c, lw=lw_)
            ax.plot([x0, x0 + sz], [y0 + sz * k / Lk] * 2, color=c, lw=lw_)
        ax.text(x0 + sz / 2, y0 - 0.07, f"${name}$", fontsize=7.4, ha="center", va="top", color=C_INK)
    panel_label(ax, "a", "Subdivide a face", y=1.0)

    # (b) copy and bridge -------------------------------------------------------------------
    ax = fig.add_axes([0.245, 0.475, 0.405, 0.475], anchor="N")
    org = np.array([L, L, 0.0])
    block = faces_in_box(code, (L, L, 0), (2 * L, 2 * L, 1))
    n_sheet = sum(not is_bridge(code, f) for f in block)
    n_bridge = sum(is_bridge(code, f) for f in block)
    assert (n_sheet, n_bridge) == (2 * L * L, 2 * len(ribs) * L)

    def layer(f):
        q = face_quad(code, f)
        return 1 if is_bridge(code, f) else (0 if q[:, 2].max() < 0.5 else 2)

    for f in sorted(block, key=lambda f: (layer(f), nearness(face_quad(code, f)))):
        k = layer(f)
        ax.add_patch(Polygon(proj(face_quad(code, f) - org, **VIEW_B), closed=True, fc=("#e8edf4", C_BRIDGE, "#f8fafc")[k],
                             ec=(C_MUTED, C_XSTEP, "#8b9bb5")[k], lw=0.6, alpha=(1.0, 0.80, 0.70)[k], zorder=2 + k, joinstyle="round"))
    n_seam = 0
    for e, inc in enumerate(comp.edge_faces):                      # seams: edges where three or four faces meet
        if len(inc) >= 3 and all(f in block for f in inc):
            p = code.pos[list(comp.edges[e])]
            vertical = abs(p[0, 2] - p[1, 2]) > 0.5
            n_seam += not vertical
            q = proj(p - org, **VIEW_B)
            ax.plot(q[:, 0], q[:, 1], color=C_XSTEP, lw=0.9 if vertical else 1.9, solid_capstyle="round",
                    zorder=3.5 if (vertical or p[:, 2].max() < 0.5) else 6)
    assert n_seam == n_bridge * 2                                  # each bridge face hangs between two rib edges
    ax.set_xlim(-0.2, 4.75)
    ax.set_ylim(-1.05, 2.42)
    ax.set_aspect("equal")
    ax.axis("off")
    at = lambda *p: tuple(proj(np.array(p, dtype=float), **VIEW_B)[0])
    leader(ax, "copy 1", at(0.15, 2.9, 1), (0.45, 2.12), fs=7.4)
    leader(ax, "copy 0", at(0.4, 0.0, 0), (0.2, -0.62), fs=7.4)
    leader(ax, "bridge face,\none per rib edge", at(2.75, 1.0, 0.45), (4.0, -0.5), color=C_XSTEP, fs=7.4)
    leader(ax, "seam: 3 faces\nshare an edge", at(2.5, 2.0, 1.0), (4.25, 2.14), color=C_XSTEP, fs=7.4)
    ax.text(1.7, -0.93, f"{n_sheet} sheet faces + {n_bridge} bridge faces", fontsize=7.4, ha="center", va="center", color=C_INK)
    panel_label(ax, "b", "Copy it, and bridge the rib lines", y=1.0)

    # (c) two steps in cross-section (schematic) -----------------------------------------------
    ax = fig.add_axes([0.665, 0.475, 0.33, 0.475], anchor="N")
    ax.set_xlim(-0.7, 10.3)
    ax.set_ylim(-5.6, 8.7)
    ax.set_aspect("equal")
    ax.axis("off")

    def ladder(x0, y0, n, h, rungs, sheet=C_INK, rung=C_XSTEP, zo=3):
        for z in (0, h):
            ax.plot([x0, x0 + n], [y0 + z] * 2, color=sheet, lw=1.3, zorder=zo, solid_capstyle="round")
            ax.plot(np.arange(n + 1) + x0, [y0 + z] * (n + 1), "|", ms=3.0, color=sheet, mew=0.6, zorder=zo)
        for x in rungs:
            ax.plot([x0 + x] * 2, [y0, y0 + h], color=rung, lw=1.6, zorder=zo, solid_capstyle="round")

    ax.text(-0.5, 7.9, "start", fontsize=7.4, color=C_INK, va="center")
    ax.plot([5.0, 8.0], [7.9, 7.9], color=C_INK, lw=1.3)
    ax.text(-0.5, 6.25, r"step 1,  $X_{3,2}$", fontsize=7.4, color=C_INK, va="center")
    ladder(5.0, 5.75, 3, 1, ribs)
    ax.text(-0.5, 4.3, r"step 2,  $Z_{3,1}$", fontsize=7.4, color=C_INK, va="center")
    x0, y0, sx, sy = 0.0, -0.6, 1.0, 0.95                           # second copy, displaced along the new direction
    ladder(x0 + sx, y0 + sy, 9, 3, [3, 6], sheet="#8b9bb5", rung="#8fb0f0", zo=2)
    for z in (0, 3):                                                # new bridges at coordinate 1 of every unit face
        for x in (1, 4, 7):
            ax.plot([x0 + x, x0 + x + sx], [y0 + z, y0 + z + sy], color=C_ZSTEP, lw=1.7, zorder=4, solid_capstyle="round")
    ladder(x0, y0, 9, 3, [3, 6], zo=5)
    ax.text(4.8, -1.35, "every face is subdivided again (old bridge\nedges are not), the whole complex is\n"
            "copied (grey), and bridges of the other\ntype join the copies on the new rib lines", fontsize=7.0, ha="center", va="top",
            color=C_INK, linespacing=1.25)
    ax.plot([0.2, 1.0], [-5.3, -5.3], color=C_XSTEP, lw=1.7)
    ax.text(1.2, -5.3, r"$X$-step bridge", fontsize=7.0, va="center", color=C_XSTEP)
    ax.plot([5.4, 6.2], [-5.3, -5.3], color=C_ZSTEP, lw=1.7)
    ax.text(6.4, -5.3, r"$Z$-step bridge", fontsize=7.0, va="center", color=C_ZSTEP)
    panel_label(ax, "c", "Repeat (cross-section)", y=1.0)

    # (d, e) the edge checks on a seam ----------------------------------------------------------
    # Seam edge from (L+1, L+1, 0) to (L+1, L+2, 0) on the rib line x = L + 1 of copy 0: a sheet face
    # on either side and the bridge face standing on it.
    u, w = code.vertex_at(L + 1, L + 1, 0), code.vertex_at(L + 1, L + 2, 0)
    e = code.edge_between(u, w)
    inc = comp.edge_faces[e]
    assert len(inc) == 3 and comp.edge_colors[e] == "blue" and sum(is_bridge(code, f) for f in inc) == 1
    rows = {sec: code.row_of(sec, "E", e) for sec in "XZ"}
    assert sorted(map(len, rows["X"])) == [4, 4] and list(map(len, rows["Z"])) == [6]
    assert len(set(rows["X"][0]) & set(rows["X"][1])) == 2 and set(rows["Z"][0]) == set(rows["X"][0]) | set(rows["X"][1])
    sorg = np.array([L + 1.0, L + 1.5, 0.0])
    check_cols = {"X": ["#7c3aed", "#0891b2"], "Z": ["#be185d"]}
    sat = lambda *p: tuple(proj(np.array(p, dtype=float), **VIEW_S)[0])

    def seam_panel(ax, sec):
        seam_scene(ax, code, inc, sorg, VIEW_S)
        polys = [(fl, check_cols[sec][i]) for i, r in enumerate(rows[sec]) for fl in flap_polys(code, r, e)]
        for fl, col in sorted(polys, key=lambda t: nearness(t[0])):
            ax.add_patch(Polygon(proj(fl - sorg, **VIEW_S), closed=True, fc=col, ec=col, lw=0.9, alpha=0.62, zorder=4, joinstyle="round"))
        q = proj(code.pos[[u, w]] - sorg, **VIEW_S)
        ax.plot(q[:, 0], q[:, 1], color=C_XSTEP, lw=2.2, zorder=5, solid_capstyle="round")
        qs = [x for f in inc for x in range(8 * f, 8 * f + 8)]
        used = {x for r in rows[sec] for x in r}
        for x, (px, py) in zip(qs, proj(code.qpos[qs] - sorg, **VIEW_S)):
            ax.plot(px, py, "o", ms=3.7 if x in used else 2.5, mfc=C_INK if x in used else "white",
                    mec=C_INK if x in used else C_SLATE, mew=0.55, zorder=7)
        ax.set_xlim(-1.42, 1.42)
        ax.set_ylim(-0.92, 1.42)
        ax.set_aspect("equal")
        ax.axis("off")
        for x in (-0.62, 0.62):
            px, py = sat(x, -0.5, 0)
            ax.text(px, py - 0.05, "sheet face", fontsize=6.8, color=C_SLATE, ha="center", va="top")
        px, py = sat(0.0, 0.5, 0.8)
        ax.text(px + 0.07, py, "bridge face", fontsize=6.8, color=C_XSTEP, ha="left", va="center")

    ax = fig.add_axes([0.004, 0.03, 0.30, 0.375], anchor="N")
    seam_panel(ax, "X")
    leader(ax, "seam", sat(0, -0.47, 0), (-0.1, -0.62), color=C_XSTEP, fs=7.0)
    ax.text(0.0, -0.92, r"two weight-4 checks:  $d - 1$ where $d$ faces meet", fontsize=7.3, ha="center", va="bottom", color=C_INK)
    panel_label(ax, "d", r"Seam of an $X$ step, in $H_X$", y=0.99)

    ax = fig.add_axes([0.325, 0.03, 0.30, 0.375], anchor="N")
    seam_panel(ax, "Z")
    ax.text(0.0, -0.92, r"one weight-6 check:  weight $2d$", fontsize=7.3, ha="center", va="bottom", color=C_INK)
    panel_label(ax, "e", r"The same seam in $H_Z$", y=0.99)

    # (f) a face loop next to a seam ----------------------------------------------------------
    # One-bridge step: face [L, L+1] x [L+2, L+3] of copy 0 has a single seam edge, on x = L + 1.
    c1 = welded_code(3, [1])
    f1 = c1.face_at(L + 0.5, L + 2.5, 0.0)
    f1_edges = sorted(set(c1.comp.faces[f1][4:]))
    seam_edges = [x for x in f1_edges if len(c1.comp.edge_faces[x]) == 3]
    assert len(f1_edges) == 4 and len(seam_edges) == 1 and all(len(c1.comp.edge_faces[x]) == 2 for x in f1_edges if x not in seam_edges)
    (se,) = seam_edges
    lx, lz = c1.face_loop("X", f1), c1.face_loop("Z", f1)
    assert len(lx) == 8 and len(lz) == 10 and set(lx) < set(lz)
    extra = sorted(set(lz) - set(lx))
    assert all(is_bridge(c1, c1.flags[q][2]) for q in extra) and not any(is_bridge(c1, c1.flags[q][2]) for q in lx)
    for sec, row in (("X", lx), ("Z", lz)):
        # Same rule as on the flat sheet: the face check times one check of each of its edges, namely
        # the one made of this face and the faces the loop reaches across that edge.
        mult = [c1.H[sec][f1]]
        for x in f1_edges:
            reach = {c1.flags[q][2] for q in row if c1.flags[q][1] == x}
            (r,) = [r for r in c1.row_of(sec, "E", x) if {c1.flags[q][2] for q in r} == reach | {f1}]
            mult.append(r)
        assert row == xor_rows(mult), sec
    assert len(c1.row_of("X", "E", se)) == 2 and len(c1.row_of("Z", "E", se)) == 1

    ax = fig.add_axes([0.642, 0.03, 0.355, 0.375], anchor="N")
    forg = np.array([L + 0.5, L + 2.5, 0.0])
    near = faces_in_box(c1, (L - 1, L + 1, 0), (L + 2, L + 4, 1))
    top_faces = [f for f in near if not is_bridge(c1, f) and face_quad(c1, f)[:, 2].max() < 0.5]
    x_seam = c1.pos[c1.comp.edges[se][0]][0]
    bridges = [f for f in near if is_bridge(c1, f) and np.allclose(face_quad(c1, f)[:, 0], x_seam)]
    assert len(top_faces) == 9 and len(bridges) == 3 and x_seam == L + 1
    seam_scene(ax, c1, top_faces + bridges, forg, VIEW_F, hot_face=f1)
    q = proj(np.array([[x_seam, L + 1, 0.0], [x_seam, L + 4, 0.0]]) - forg, **VIEW_F)
    ax.plot(q[:, 0], q[:, 1], color=C_XSTEP, lw=2.0, zorder=3, solid_capstyle="round")
    p8 = c1.qpos[lx] - forg
    ringp = proj(p8[np.argsort(np.arctan2(p8[:, 1], p8[:, 0]))], **VIEW_F)
    ax.add_patch(Polygon(ringp, closed=True, fc="none", ec=C_FLOOP, lw=2.0, zorder=5, joinstyle="round"))
    ax.plot(ringp[:, 0], ringp[:, 1], "o", ms=4.2, mfc=C_FLOOP, mec="white", mew=0.6, zorder=7)
    across = [x for x in lx if c1.flags[x][1] == se]
    assert len(across) == 2
    tab = []                                                        # sheet qubit, its bridge partner at the same vertex, ...
    for qb in extra:
        (qs_,) = [x for x in across if c1.flags[x][0] == c1.flags[qb][0]]
        tab.append((qs_, qb))
    path = proj(c1.qpos[[tab[0][0], tab[0][1], tab[1][1], tab[1][0]]] - forg, **VIEW_F)
    ax.plot(path[:, 0], path[:, 1], color=C_FLOOP, lw=2.0, zorder=6, solid_capstyle="round", solid_joinstyle="round")
    pe = proj(c1.qpos[extra] - forg, **VIEW_F)
    ax.plot(pe[:, 0], pe[:, 1], "o", ms=4.6, mfc=C_FLOOP, mec=C_XSTEP, mew=1.1, zorder=8)
    ax.set_xlim(-2.32, 2.32)
    ax.set_ylim(-1.4, 1.9)
    ax.set_aspect("equal")
    ax.axis("off")
    fat = lambda *p: tuple(proj(np.array(p, dtype=float), **VIEW_F)[0])
    leader(ax, "2 more qubits,\non the bridge", tuple(pe.mean(axis=0) + np.array([-0.04, 0.04])), (-1.5, 1.2), color=C_XSTEP, fs=7.2)
    leader(ax, "seam", fat(0.5, -1.45, 0), (-0.75, -1.02), color=C_XSTEP, fs=7.2)
    leader(ax, "bridge faces", fat(0.5, 1.2, 0.8), (1.9, 1.62), color=C_XSTEP, fs=7.2)
    ax.text(0.0, -1.4, r"$H_X$: the 8 qubits on the sheet.   $H_Z$: all 10.", fontsize=7.3, ha="center", va="bottom", color=C_INK)
    panel_label(ax, "f", "Face loop next to a seam", y=0.99)

    save(fig, "diagram_welding")


def main():
    render_loop_checks()
    render_welding()


if __name__ == "__main__":
    main()

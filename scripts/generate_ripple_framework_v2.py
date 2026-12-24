#!/usr/bin/env python3
"""Generate an organic, Illustrator-style ACL/EMNLP System Framework Diagram for RIPPLE.

Deliberately avoids the cliché 3-column boxed AI flowchart:
- Uses an asymmetric cyclic architecture inspired by FreeAL (EMNLP 2023) and
  CoAnnotating (EMNLP 2023): compact top contrast strip + main cyclic
  pre-annotation forecasting/optimization loop + clean one-shot fine-tuning exit.
- Clean sans-serif figure typography, light white canvas, soft muted pastels,
  thin 0.9pt charcoal outlines, concrete SQL running example, dot-matrix pool,
  mini plan table, true circular capability graph with ripple waves, and actual
  predictive Gaussian curves.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "acl2027" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Real ACL/EMNLP figures drawn in Illustrator/Figma use crisp clean sans-serif!
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Liberation Sans", "Arial", "Helvetica"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Soft, refined pastel academic palette (inspired by FreeAL / CoAnnotating / NeurIPS Illustrator figures)
INK = "#1F2937"
MUTED = "#64748B"
LINE = "#475569"

BLUE_FILL = "#EBF3FB"
BLUE_EDGE = "#3B74B5"
BLUE_DEEP = "#1D4E89"

CORAL_FILL = "#FCECEB"
CORAL_EDGE = "#C94A4A"
CORAL_DEEP = "#A32626"

AMBER_FILL = "#FEF5E7"
AMBER_EDGE = "#D48A29"
AMBER_DEEP = "#9C5B0B"

SAGE_FILL = "#EAF6EE"
SAGE_EDGE = "#3A8D5C"
SAGE_DEEP = "#1E6B3E"

LAV_FILL = "#F3EFFA"
LAV_EDGE = "#7C5EB5"

GRAY_FILL = "#F5F7FA"
GRAY_EDGE = "#94A3B8"

FIG_W, FIG_H = 14.0, 5.95
XLIM, YLIM = 1.0, 0.64
ASPECT = (FIG_W / XLIM) / (FIG_H / YLIM)


def card(ax, x, y, w, h, fc="white", ec=LINE, lw=0.95, r=0.012, ls="-", zorder=2, pad=0.002):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder,
    )
    ax.add_patch(p)
    return p


def tab_label(ax, cx, y_top, w, h, text, fc=BLUE_FILL, ec=BLUE_EDGE, tc=BLUE_DEEP, fs=8.0, zorder=6):
    """Floating centered pill tab sitting cleanly on a container's top border (like FreeAL Fig. 2)."""
    card(ax, cx - w / 2, y_top - h / 2, w, h, fc=fc, ec=ec, lw=0.9, r=0.009, pad=0.001, zorder=zorder)
    ax.text(cx, y_top, text, ha="center", va="center", fontsize=fs, fontweight="bold", color=tc, zorder=zorder + 1)


def arrow(ax, p1, p2, color=LINE, lw=1.35, rad=0.0, ls="-", ms=9.5, zorder=8):
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle=f"-|>,head_length={ms*0.58},head_width={ms*0.34}",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(a)
    return a


def circle(ax, cx, cy, rx, **kwargs):
    e = Ellipse((cx, cy), width=2.0 * rx, height=2.0 * rx * ASPECT, **kwargs)
    ax.add_patch(e)
    return e


def draw_dot_pool(ax, x0, y0, cols=6, rows=4, dx=0.0115, dy=0.0145, highlight=None, zorder=5):
    """Draw a clean minimalist dot-matrix dataset icon (like FreeAL Fig. 2)."""
    highlight = highlight or {}
    for r in range(rows):
        for c in range(cols):
            cx = x0 + c * dx
            cy = y0 + (rows - 1 - r) * dy
            col = highlight.get((r, c), "#CBD5E1")
            circle(ax, cx, cy, 0.0036, facecolor=col, edgecolor="none", zorder=zorder)


def draw_ripple_graph(ax, cx, cy, scale=1.0, zorder=5):
    """Draw the core signed capability graph with translucent ripple rings radiating from noisy nodes."""
    dx_s = 0.068 * scale
    dy_s = 0.056 * scale
    pts = {
        "Filter":   (cx - dx_s,        cy + dy_s * 0.85),
        "Agg":      (cx - dx_s,        cy - dy_s * 0.85),
        "Join":     (cx - 0.002*scale, cy + 0.000),
        "String":   (cx + dx_s * 1.05, cy + dy_s * 0.85),
        "Distinct": (cx + dx_s * 1.05, cy - dy_s * 0.85),
        "Subq":     (cx - 0.002*scale, cy - dy_s * 1.22),
    }
    colors = {
        "Filter":   CORAL_DEEP,
        "Agg":      AMBER_DEEP,
        "Join":     BLUE_DEEP,
        "String":   CORAL_DEEP,
        "Distinct": CORAL_DEEP,
        "Subq":     SAGE_DEEP,
    }
    fills = {
        "Filter":   CORAL_FILL,
        "Agg":      AMBER_FILL,
        "Join":     BLUE_FILL,
        "String":   CORAL_FILL,
        "Distinct": CORAL_FILL,
        "Subq":     SAGE_FILL,
    }
    rx = 0.0175 * scale

    # Concentric translucent ripple rings from noisy Teacher-labeled Filter node
    sx, sy = pts["Filter"]
    for mult, alp in [(1.55, 0.45), (2.25, 0.27), (3.00, 0.14)]:
        circle(ax, sx, sy, rx * mult, facecolor="none", edgecolor=CORAL_EDGE,
               lw=1.1, ls="--", alpha=alp, zorder=zorder - 1)

    edges = [
        ("Filter", "String",   CORAL_EDGE, "-", -0.22, r"$-5.2$", (0.000,  0.022)),
        ("Filter", "Distinct", CORAL_EDGE, "-", -0.34, r"$-4.6$", (0.022,  0.014)),
        ("Agg",    "String",   CORAL_EDGE, "--", 0.06, "",        (0.0,    0.0)),
        ("Join",   "Distinct", CORAL_EDGE, "-",  0.16, r"$-3.6$", (-0.004,-0.017)),
        ("Filter", "Join",     SAGE_EDGE,  "-",  0.06, "",        (0.0,    0.0)),
        ("Agg",    "Join",     SAGE_EDGE,  "-", -0.06, "",        (0.0,    0.0)),
        ("Agg",    "Subq",     SAGE_EDGE,  "--", 0.14, "",        (0.0,    0.0)),
    ]
    for u, v, col, ls, rad, lbl, (ox, oy) in edges:
        x1, y1 = pts[u]
        x2, y2 = pts[v]
        vx, vy = (x2 - x1), (y2 - y1) / ASPECT
        dist = math.hypot(vx, vy)
        ux, uy = vx / dist, vy / dist
        p1 = (x1 + ux * rx * 1.15, y1 + uy * rx * ASPECT * 1.15)
        p2 = (x2 - ux * rx * 1.22, y2 - uy * rx * ASPECT * 1.22)
        arrow(ax, p1, p2, color=col, lw=1.2, rad=rad, ls=ls, ms=8.0, zorder=zorder)
        if lbl:
            mx = (p1[0] + p2[0]) / 2 + ox
            my = (p1[1] + p2[1]) / 2 + oy
            ax.text(mx, my, lbl, ha="center", va="center", fontsize=6.4, fontweight="bold",
                    color=CORAL_DEEP,
                    bbox={"boxstyle": "round,pad=0.10", "facecolor": "white", "edgecolor": "none", "alpha": 0.90},
                    zorder=zorder + 3)

    short = {"Filter": "Filter", "Agg": "Agg", "Join": "Join", "String": "String", "Distinct": "Distinct", "Subq": "Subq"}
    for k, (nx, ny) in pts.items():
        circle(ax, nx, ny, rx, facecolor=fills[k], edgecolor=colors[k], lw=1.4, zorder=zorder + 1)
        ax.text(nx, ny, short[k], ha="center", va="center", fontsize=6.5, fontweight="bold", color=colors[k], zorder=zorder + 2)


def draw_small_gaussian(ax, x, y, w, h, title, mu_n, sig_n, damaged=False, zorder=5):
    """Minimal, clean predictive Gaussian density plot without heavy borders."""
    card(ax, x, y, w, h, fc="white", ec=CORAL_EDGE if damaged else SAGE_EDGE, lw=0.85, r=0.007, pad=0.001, zorder=zorder)
    ax.text(x + 0.005, y + h - 0.006, title, ha="left", va="top", fontsize=6.8,
            fontweight="bold", color=CORAL_DEEP if damaged else SAGE_DEEP, zorder=zorder + 2)

    px0, px1 = x + 0.006, x + w - 0.006
    py0, py1 = y + 0.011, y + h - 0.025
    zx = px0 + 0.50 * (px1 - px0)
    ax.plot([zx, zx], [py0, py1], color="#94A3B8", lw=0.7, ls=":", zorder=zorder + 1)
    ax.plot([px0, px1], [py0, py0], color="#CBD5E1", lw=0.65, zorder=zorder + 1)

    xs = np.linspace(-3.0, 3.0, 100)
    ys = np.exp(-0.5 * ((xs - mu_n) / sig_n) ** 2)
    xm = px0 + ((xs + 3.0) / 6.0) * (px1 - px0)
    ym = py0 + ys * (py1 - py0) * 0.90
    col = CORAL_EDGE if damaged else SAGE_EDGE
    ax.plot(xm, ym, color=col, lw=1.35, zorder=zorder + 2)
    ax.fill_between(xm, py0, ym, color=col, alpha=0.14, zorder=zorder + 1)
    if damaged:
        mask = xs <= 0.0
        ax.fill_between(xm[mask], py0, ym[mask], color=CORAL_EDGE, alpha=0.38, zorder=zorder + 2)
    val_txt = r"$\hat{\mu}\!<\!0$" if damaged else r"$\hat{\mu}\!>\!0$"
    ax.text(x + w - 0.005, y + h - 0.006, val_txt, ha="right", va="top", fontsize=6.4,
            color=CORAL_DEEP if damaged else SAGE_DEEP, zorder=zorder + 2)


def main() -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0.0, XLIM)
    ax.set_ylim(0.0, YLIM)
    ax.axis("off")

    # =========================================================================
    # TOP COMPACT CONTRAST STRIP (CoAnnotating Fig. 2 style — explains WHY!)
    # =========================================================================
    # Unlabeled Pool Icon (far top-left)
    card(ax, 0.014, 0.515, 0.140, 0.105, fc="white", ec=GRAY_EDGE, lw=0.95, r=0.010, zorder=3)
    ax.text(0.084, 0.612, "Unlabeled Pool $\mathcal{D}_{\\mathrm{pool}}$", ha="center", va="top",
            fontsize=7.6, fontweight="bold", color=INK, zorder=5)
    # Dot grid with small highlighted m-audit dots
    hl = {(0, 1): CORAL_EDGE, (1, 3): CORAL_EDGE, (2, 0): BLUE_EDGE, (2, 4): CORAL_EDGE, (3, 2): BLUE_EDGE}
    draw_dot_pool(ax, 0.028, 0.545, cols=6, rows=4, dx=0.011, dy=0.013, highlight=hl, zorder=5)
    ax.text(0.118, 0.578, "17.2K SQL\nor 6.5K\nSciQA", ha="center", va="center",
            fontsize=6.5, color=MUTED, linespacing=1.22, zorder=5)
    ax.text(0.084, 0.520, "Capability-tagged queries", ha="center", va="bottom", fontsize=6.2, color=MUTED, zorder=5)

    # Top baseline contrast ribbon (showing what happens WITHOUT RIPPLE)
    card(ax, 0.215, 0.556, 0.545, 0.064, fc=GRAY_FILL, ec="#CBD5E1", lw=0.85, r=0.009, ls="--", zorder=2)
    ax.text(0.226, 0.606, "Prior One-Shot / Isolated Routing:", ha="left", va="center",
            fontsize=7.3, fontweight="bold", color=MUTED, zorder=4)
    ax.text(0.226, 0.575, "Teacher Confidence (CoAnnotating) or Highest Error Rate  (ignores spillover)",
            ha="left", va="center", fontsize=6.9, color=MUTED, zorder=4)
    arrow(ax, (0.585, 0.588), (0.622, 0.588), color=CORAL_EDGE, lw=1.25, ls="--", ms=8.0, zorder=6)
    # Outcome badge on right of strip
    card(ax, 0.625, 0.566, 0.125, 0.044, fc=CORAL_FILL, ec=CORAL_EDGE, lw=0.85, r=0.007, pad=0.001, zorder=4)
    ax.text(0.6875, 0.588, "Collateral Drop\nDistinct: $-$7.6 pp", ha="center", va="center",
            fontsize=6.5, fontweight="bold", color=CORAL_DEEP, linespacing=1.18, zorder=5)
    arrow(ax, (0.156, 0.588), (0.212, 0.588), color="#94A3B8", lw=1.2, ls="--", ms=8.5, zorder=6)

    # Legend pill at top-right (clean, FreeAL style)
    card(ax, 0.785, 0.542, 0.200, 0.078, fc="white", ec="#CBD5E1", lw=0.85, r=0.009, zorder=3)
    ax.text(0.795, 0.608, "Legend", ha="left", va="center", fontsize=7.0, fontweight="bold", color=INK, zorder=5)
    # 4 compact legend items in 2x2 grid
    circle(ax, 0.802, 0.584, 0.0042, facecolor=BLUE_EDGE, edgecolor="none", zorder=5)
    ax.text(0.812, 0.584, "Human (Gold)", ha="left", va="center", fontsize=6.5, color=INK, zorder=5)
    circle(ax, 0.896, 0.584, 0.0042, facecolor=CORAL_EDGE, edgecolor="none", zorder=5)
    ax.text(0.906, 0.584, "Teacher (7B)", ha="left", va="center", fontsize=6.5, color=INK, zorder=5)
    ax.plot([0.796, 0.810], [0.560, 0.560], color=CORAL_EDGE, lw=1.4, zorder=5)
    ax.text(0.814, 0.560, "Spillover harm", ha="left", va="center", fontsize=6.5, color=CORAL_DEEP, zorder=5)
    ax.plot([0.890, 0.904], [0.560, 0.560], color=SAGE_EDGE, lw=1.4, zorder=5)
    ax.text(0.908, 0.560, "Clean transfer", ha="left", va="center", fontsize=6.5, color=SAGE_DEEP, zorder=5)

    # =========================================================================
    # LEFT ENTRY: Stratified Pre-Annotation Audit (feeds INTO the cyclic loop!)
    # =========================================================================
    arrow(ax, (0.084, 0.512), (0.084, 0.456), color=BLUE_DEEP, lw=1.55, ms=10.0, zorder=8)
    ax.text(0.092, 0.484, r"Audit $m$ / node" + "\n" + r"($B_{\mathrm{audit}}\!\subset\! B$)",
            ha="left", va="center", fontsize=6.6, fontweight="bold", color=BLUE_DEEP, linespacing=1.18, zorder=7)

    card(ax, 0.014, 0.258, 0.168, 0.192, fc="white", ec=BLUE_EDGE, lw=1.0, r=0.011, zorder=3)
    tab_label(ax, 0.098, 0.450, 0.146, 0.026, "Pre-Annotation Profile", fc=BLUE_FILL, ec=BLUE_EDGE, tc=BLUE_DEEP, fs=7.5)
    # Mini table inside: Capability | M0 | Est. Error
    ax.text(0.024, 0.422, "Capability", ha="left", va="center", fontsize=6.5, fontweight="bold", color=MUTED, zorder=5)
    ax.text(0.104, 0.422, r"$M_0$", ha="center", va="center", fontsize=6.5, fontweight="bold", color=BLUE_DEEP, zorder=5)
    ax.text(0.150, 0.422, r"$\hat{e}_v^{(m)}$", ha="center", va="center", fontsize=6.5, fontweight="bold", color=CORAL_DEEP, zorder=5)
    ax.plot([0.022, 0.174], [0.411, 0.411], color="#CBD5E1", lw=0.7, zorder=4)
    rows_prof = [
        ("Arith/Cast", "13.8%", "75.6%", CORAL_FILL),
        ("String Ops", "22.8%", "58.3%", AMBER_FILL),
        ("Filter",     "37.0%", "44.6%", "white"),
        ("Distinct",   "22.4%", "43.5%", "white"),
        ("Subquery",   "34.7%", "42.6%", SAGE_FILL),
    ]
    for i, (nm, m0s, ers, bg) in enumerate(rows_prof):
        ry = 0.394 - i * 0.024
        if bg != "white":
            ax.add_patch(Rectangle((0.021, ry - 0.010), 0.154, 0.021, facecolor=bg, edgecolor="none", alpha=0.75, zorder=3))
        ax.text(0.024, ry, nm, ha="left", va="center", fontsize=6.4, color=INK, zorder=5)
        ax.text(0.104, ry, m0s, ha="center", va="center", fontsize=6.3, color=BLUE_DEEP, zorder=5)
        ax.text(0.150, ry, ers, ha="center", va="center", fontsize=6.3, fontweight="bold", color=CORAL_DEEP, zorder=5)
    # Anti-leakage micro-note
    ax.text(0.098, 0.270, "No full-pool truth leakage", ha="center", va="center",
            fontsize=6.2, style="italic", color=CORAL_DEEP, zorder=5)

    # =========================================================================
    # CENTER-TOP MAIN MODULE: RIPPLE Signed Residual GATv2 Engine (Organic Box!)
    # =========================================================================
    card(ax, 0.215, 0.258, 0.545, 0.264, fc="white", ec=CORAL_EDGE, lw=1.15, r=0.014, zorder=2)
    tab_label(ax, 0.4875, 0.522, 0.365, 0.028, "RIPPLE Consequence Forecaster (Signed Residual GATv2)",
              fc=CORAL_FILL, ec=CORAL_EDGE, tc=CORAL_DEEP, fs=8.0)

    # Left half of Center-Top: Actual Capability Graph with Ripple Waves!
    ax.text(0.320, 0.493, r"Capability Graph $G=(V,E)$ Spillover Propagation",
            ha="center", va="center", fontsize=7.3, fontweight="bold", color=INK, zorder=5)
    draw_ripple_graph(ax, 0.320, 0.378, scale=1.02, zorder=5)
    ax.text(0.320, 0.273, "V1 Syntactic (16 edges) / V2 Skill-it! (107 signed edges)",
            ha="center", va="center", fontsize=6.4, color=MUTED, zorder=5)

    # Middle narrow neural stack: Feature -> 2x GATv2 -> Global Pool -> NLL+Conformal
    ax.plot([0.432, 0.432], [0.274, 0.498], color="#E2E8F0", lw=0.85, ls=":", zorder=3)
    steps_nn = [
        (0.445, 0.448, 0.145, 0.044, BLUE_FILL, BLUE_EDGE, BLUE_DEEP,
         "Node Features + Emb", r"$[M_{0,v}, h_v, t_v, \hat{e}_v, w_v, \hat{\mathbf{c}}_v] \oplus \mathbf{e}_v$"),
        (0.445, 0.382, 0.145, 0.048, CORAL_FILL, CORAL_EDGE, CORAL_DEEP,
         r"2$\times$ Residual GATv2", r"Edge bias $\phi_h(A_{ij})$, 35.8K params"),
        (0.445, 0.322, 0.145, 0.042, LAV_FILL, LAV_EDGE, "#4C2E85",
         "Global Budget Pool", r"Concat $[\mathbf{h}_v^{(2)} \| \mathbf{g}]$"),
        (0.445, 0.268, 0.145, 0.038, AMBER_FILL, AMBER_EDGE, AMBER_DEEP,
         "Conformal Gaussian", r"NLL + scale $\alpha$ (90% PI)"),
    ]
    for sx, sy, sw, sh, sfc, sec, stc, st1, st2 in steps_nn:
        card(ax, sx, sy, sw, sh, fc=sfc, ec=sec, lw=0.85, r=0.008, pad=0.001, zorder=4)
        ax.text(sx + sw / 2, sy + sh * 0.68, st1, ha="center", va="center", fontsize=6.7, fontweight="bold", color=stc, zorder=5)
        ax.text(sx + sw / 2, sy + sh * 0.27, st2, ha="center", va="center", fontsize=6.0, color=INK, zorder=5)
    arrow(ax, (0.5175, 0.446), (0.5175, 0.432), color=LINE, lw=1.05, ms=7.0, zorder=6)
    arrow(ax, (0.5175, 0.380), (0.5175, 0.366), color=LINE, lw=1.05, ms=7.0, zorder=6)
    arrow(ax, (0.5175, 0.320), (0.5175, 0.308), color=LINE, lw=1.05, ms=7.0, zorder=6)

    # Right strip inside Center-Top: Stacked Predictive Distributions (actual bell curves!)
    ax.text(0.678, 0.493, r"Forecast $\hat{\Delta}_v \sim \mathcal{N}(\hat{\mu}_v,\hat{\sigma}_v^2)$",
            ha="center", va="center", fontsize=7.2, fontweight="bold", color=INK, zorder=5)
    draw_small_gaussian(ax, 0.608, 0.408, 0.140, 0.072, "Distinct",   -1.35, 0.62, damaged=True,  zorder=5)
    draw_small_gaussian(ax, 0.608, 0.330, 0.140, 0.072, "String Ops", -1.10, 0.68, damaged=True,  zorder=5)
    draw_small_gaussian(ax, 0.608, 0.268, 0.140, 0.056, "Subquery",   +1.10, 0.58, damaged=False, zorder=5)
    arrow(ax, (0.592, 0.378), (0.606, 0.378), color=CORAL_EDGE, lw=1.15, ms=7.5, zorder=7)

    # Arrow from Profile into Forecaster
    arrow(ax, (0.184, 0.365), (0.213, 0.365), color=BLUE_EDGE, lw=1.55, ms=9.5, zorder=8)

    # =========================================================================
    # BOTTOM CYCLIC OPTIMIZATION TRACK (FreeAL Fig. 2 bottom-return style!)
    # =========================================================================
    # Bottom-Left: Concrete Running-Example Candidate Plan P Table
    card(ax, 0.060, 0.032, 0.355, 0.178, fc="white", ec=AMBER_EDGE, lw=1.0, r=0.012, zorder=3)
    tab_label(ax, 0.2375, 0.210, 0.245, 0.026, r"Candidate Plan $P$ (Concrete SQL Example)",
              fc=AMBER_FILL, ec=AMBER_EDGE, tc=AMBER_DEEP, fs=7.5)

    # Mini concrete table showing plan evolution (zero fine-tuning needed!)
    hdrs = [("Capability Slice", 0.070, "left"), ("SQL Snippet", 0.172, "left"), ("Route", 0.335, "center"), ("Cost", 0.388, "center")]
    for htxt, hx, hal in hdrs:
        ax.text(hx, 0.180, htxt, ha=hal, va="center", fontsize=6.4, fontweight="bold", color=MUTED, zorder=5)
    ax.plot([0.068, 0.408], [0.169, 0.169], color="#CBD5E1", lw=0.7, zorder=4)

    plan_rows = [
        ("Distinct",   "SELECT DISTINCT ...", "Human",   "High risk", BLUE_FILL,  BLUE_DEEP),
        ("String Ops", "WHERE name LIKE ...", "Human",   "Spillover", BLUE_FILL,  BLUE_DEEP),
        ("Filter",     "WHERE age > 30",      "Teacher", "Safe",      CORAL_FILL, CORAL_DEEP),
        ("Subquery",   "WHERE id IN (SEL..)", "Teacher", "Safe",      CORAL_FILL, CORAL_DEEP),
    ]
    for i, (cap, snip, src, note, pbg, ptc) in enumerate(plan_rows):
        ry = 0.153 - i * 0.0255
        ax.text(0.070, ry, cap, ha="left", va="center", fontsize=6.5, fontweight="bold", color=INK, zorder=5)
        ax.text(0.172, ry, snip, ha="left", va="center", fontsize=6.1, family="monospace", color=MUTED, zorder=5)
        card(ax, 0.308, ry - 0.009, 0.054, 0.018, fc=pbg, ec=ptc, lw=0.65, r=0.005, pad=0.0005, zorder=4)
        ax.text(0.335, ry, src, ha="center", va="center", fontsize=6.0, fontweight="bold", color=ptc, zorder=5)
        ax.text(0.388, ry, note, ha="center", va="center", fontsize=6.0, color=MUTED, zorder=5)
    ax.text(0.2375, 0.048, r"Constraint: $\sum_v n_v^{\mathrm{H}} \leq B_{\mathrm{eff}} = B - B_{\mathrm{audit}}$  (strictly pre-annotation)",
            ha="center", va="center", fontsize=6.3, color=INK, zorder=5)

    # Bottom-Right (inside loop): Risk-Aware Allocator (RIPPLE-Greedy / RIPPLE-IP)
    card(ax, 0.460, 0.032, 0.300, 0.178, fc="white", ec=SAGE_EDGE, lw=1.05, r=0.012, zorder=3)
    tab_label(ax, 0.610, 0.210, 0.245, 0.026, "Risk-Aware Allocator (<5 ms / query)",
              fc=SAGE_FILL, ec=SAGE_EDGE, tc=SAGE_DEEP, fs=7.5)
    # Utility box
    card(ax, 0.472, 0.132, 0.276, 0.054, fc=SAGE_FILL, ec=SAGE_EDGE, lw=0.8, r=0.008, pad=0.001, zorder=4)
    ax.text(0.610, 0.168, r"$\max_{P}\; U(P) = \overline{\hat{\mu}} - \lambda\sum_v \max(0,\; \gamma\hat{\sigma}_v - \hat{\mu}_v)$",
            ha="center", va="center", fontsize=7.2, color=INK, zorder=5)
    ax.text(0.610, 0.143, "Penalizes red downside tails before spending labels",
            ha="center", va="center", fontsize=6.3, style="italic", color=SAGE_DEEP, zorder=5)
    # Two solver chips
    card(ax, 0.472, 0.046, 0.132, 0.072, fc=CORAL_FILL, ec=CORAL_EDGE, lw=0.85, r=0.008, pad=0.001, zorder=4)
    ax.text(0.538, 0.100, "RIPPLE-Greedy", ha="center", va="center", fontsize=7.1, fontweight="bold", color=CORAL_DEEP, zorder=5)
    ax.text(0.538, 0.068, "Nonlinear GATv2 step\n(multi-tag SQL)", ha="center", va="center", fontsize=6.2, color=INK, linespacing=1.18, zorder=5)
    card(ax, 0.616, 0.046, 0.132, 0.072, fc=BLUE_FILL, ec=BLUE_EDGE, lw=0.85, r=0.008, pad=0.001, zorder=4)
    ax.text(0.682, 0.100, "RIPPLE-IP (0–1 ILP)", ha="center", va="center", fontsize=7.1, fontweight="bold", color=BLUE_DEEP, zorder=5)
    ax.text(0.682, 0.068, "Global set-cover ILP\n(disjoint ScienceQA)", ha="center", va="center", fontsize=6.2, color=INK, linespacing=1.18, zorder=5)

    # Cyclic loop arrows:
    # 1) Forecaster outputs (bottom-right of Forecaster) -> Allocator (top of Allocator)
    arrow(ax, (0.678, 0.256), (0.678, 0.224), color=CORAL_EDGE, lw=1.6, ms=9.5, zorder=8)
    # 2) Allocator (left) -> Candidate Plan P (right) [propose updated P]
    arrow(ax, (0.458, 0.120), (0.418, 0.120), color=SAGE_EDGE, lw=1.6, ms=9.5, zorder=8)
    ax.text(0.438, 0.144, "Update\n$P$", ha="center", va="center", fontsize=6.4, fontweight="bold", color=SAGE_DEEP, zorder=8)
    # 3) Candidate Plan P (top-center) -> Forecaster (bottom-left) [evaluate candidate P]
    arrow(ax, (0.275, 0.224), (0.275, 0.256), color=AMBER_EDGE, lw=1.6, ms=9.5, zorder=8)
    ax.text(0.326, 0.236, "Zero-SFT eval", ha="center", va="center", fontsize=6.4, style="italic", color=AMBER_DEEP, zorder=8)

    # =========================================================================
    # FAR-RIGHT EXIT: One-Shot Optimal Execution & Student Fine-Tuning
    # =========================================================================
    # Exit arrow from Allocator -> Right Execution Column
    arrow(ax, (0.762, 0.120), (0.794, 0.120), color=BLUE_DEEP, lw=1.75, ms=10.5, zorder=8)
    ax.text(0.778, 0.146, r"$P^*$", ha="center", va="center", fontsize=8.5, fontweight="bold", color=BLUE_DEEP, zorder=9)

    card(ax, 0.796, 0.032, 0.190, 0.488, fc="white", ec=SAGE_EDGE, lw=1.1, r=0.014, zorder=3)
    tab_label(ax, 0.891, 0.520, 0.165, 0.026, "One-Shot Execution", fc=SAGE_FILL, ec=SAGE_EDGE, tc=SAGE_DEEP, fs=7.6)

    # Bottom -> Up flow inside Right Exit (or Top -> Down from P* cleanly!)
    # Actually let's flow UPWARD cleanly from P* at y=0.120 -> Mixed Dataset -> LoRA SFT -> Balanced Mastery at top!
    # Step E1 (bottom): Execute P* Mixed Annotation
    card(ax, 0.808, 0.052, 0.166, 0.122, fc=GRAY_FILL, ec=GRAY_EDGE, lw=0.85, r=0.009, pad=0.001, zorder=4)
    ax.text(0.891, 0.162, r"1. Annotate by $P^*$", ha="center", va="top", fontsize=7.2, fontweight="bold", color=INK, zorder=5)
    # Dot grid showing mostly Teacher (coral) + targeted Human (blue)
    hl_opt = {
        (0, 0): BLUE_EDGE, (0, 1): BLUE_EDGE, (1, 0): BLUE_EDGE, (1, 1): BLUE_EDGE,
        (0, 2): CORAL_EDGE, (0, 3): CORAL_EDGE, (0, 4): CORAL_EDGE, (0, 5): CORAL_EDGE,
        (1, 2): CORAL_EDGE, (1, 3): CORAL_EDGE, (1, 4): CORAL_EDGE, (1, 5): CORAL_EDGE,
        (2, 0): CORAL_EDGE, (2, 1): CORAL_EDGE, (2, 2): CORAL_EDGE, (2, 3): CORAL_EDGE, (2, 4): CORAL_EDGE, (2, 5): CORAL_EDGE,
    }
    draw_dot_pool(ax, 0.855, 0.092, cols=6, rows=3, dx=0.014, dy=0.015, highlight=hl_opt, zorder=5)
    ax.text(0.891, 0.062, "20% Human + 80% Teacher", ha="center", va="bottom", fontsize=6.4, color=MUTED, zorder=5)

    # Step E2 (middle): LoRA Fine-Tune Student
    arrow(ax, (0.891, 0.177), (0.891, 0.214), color=BLUE_DEEP, lw=1.4, ms=9.0, zorder=7)
    card(ax, 0.808, 0.217, 0.166, 0.095, fc=BLUE_FILL, ec=BLUE_EDGE, lw=0.95, r=0.009, pad=0.001, zorder=4)
    ax.text(0.891, 0.294, "2. Student LoRA SFT", ha="center", va="top", fontsize=7.3, fontweight="bold", color=BLUE_DEEP, zorder=5)
    ax.text(0.891, 0.252, "Qwen2.5-3B-Instruct\n($r=16, \\alpha=32$, 2 epochs)",
            ha="center", va="center", fontsize=6.5, color=INK, linespacing=1.22, zorder=5)

    # Step E3 (top): Verified Outcome
    arrow(ax, (0.891, 0.315), (0.891, 0.352), color=SAGE_DEEP, lw=1.4, ms=9.0, zorder=7)
    card(ax, 0.808, 0.355, 0.166, 0.145, fc=SAGE_FILL, ec=SAGE_EDGE, lw=0.95, r=0.009, pad=0.001, zorder=4)
    ax.text(0.891, 0.489, "3. Protected Mastery", ha="center", va="top", fontsize=7.3, fontweight="bold", color=SAGE_DEEP, zorder=5)
    # Clean paired mini bars
    for i, (lbl, bv, av) in enumerate(zip(["Flt", "Str", "Dst"], [0.58, 0.22, 0.18], [0.66, 0.56, 0.52])):
        bx = 0.822 + i * 0.048
        ax.add_patch(Rectangle((bx, 0.415), 0.015, 0.052 * bv, facecolor="#CBD5E1", edgecolor="none", zorder=5))
        ax.add_patch(Rectangle((bx + 0.017, 0.415), 0.015, 0.052 * av, facecolor=SAGE_EDGE, edgecolor="none", zorder=5))
        ax.text(bx + 0.016, 0.409, lbl, ha="center", va="top", fontsize=6.2, color=INK, zorder=5)
    ax.text(0.891, 0.376, "SQL: 46.57% EX @ 20%\n0.00 damaged @ 50%",
            ha="center", va="center", fontsize=6.3, fontweight="bold", color=SAGE_DEEP, linespacing=1.22, zorder=5)

    plt.tight_layout(pad=0.08)
    pdf_p = OUT_DIR / "fig_ripple_framework.pdf"
    png_p = OUT_DIR / "fig_ripple_framework.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved Illustrator-style {pdf_p} and {png_p}")


if __name__ == "__main__":
    main()

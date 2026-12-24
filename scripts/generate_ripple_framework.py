#!/usr/bin/env python3
"""Generate an ACL/NeurIPS-grade vector System Framework Diagram for RIPPLE.

All visual geometry is aspect-ratio compensated so graph nodes and ripple rings
render as exact geometric circles, with zero glyph warnings and zero overlaps.
"""

from __future__ import annotations

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, Ellipse, FancyArrowPatch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper" / "acl2027" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Palette (Colorblind-safe ACL academic palette)
NAVY = "#0B3C6D"
NAVY_BG = "#EEF4FA"
CRIMSON = "#B81D33"
CRIMSON_BG = "#FDF2F4"
EMERALD = "#157A42"
EMERALD_BG = "#EDF7F1"
AMBER = "#C8760E"
AMBER_BG = "#FEF7EC"
SLATE = "#334155"
SLATE_BG = "#F8FAFC"
BORDER_GRAY = "#CBD5E1"
TEXT_DARK = "#1E293B"
TEXT_MUTED = "#475569"

FIG_W, FIG_H = 13.8, 5.45
XLIM, YLIM = 1.0, 0.65
# Aspect factor so width=2*r, height=2*r*ASPECT produces an exact circle on screen
ASPECT = (FIG_W / XLIM) / (FIG_H / YLIM)


def rounded_box(ax, x, y, w, h, fc="white", ec=BORDER_GRAY, lw=1.1, r=0.012, ls="-", zorder=2, alpha=1.0, pad=0.003):
    p = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={pad},rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder, alpha=alpha,
    )
    ax.add_patch(p)
    return p


def banner(ax, x, y, w, h, text, fc=NAVY, tc="white", fs=9.2, zorder=5):
    rounded_box(ax, x, y, w, h, fc=fc, ec=fc, lw=0.6, r=0.009, pad=0.002, zorder=zorder)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            color=tc, fontsize=fs, fontweight="bold", zorder=zorder + 1)


def arrow(ax, p1, p2, color=SLATE, lw=1.45, rad=0.0, ls="-", ms=10.5, zorder=8):
    a = FancyArrowPatch(
        p1, p2,
        arrowstyle=f"-|>,head_length={ms*0.55},head_width={ms*0.32}",
        color=color, linewidth=lw, linestyle=ls,
        connectionstyle=f"arc3,rad={rad}", zorder=zorder,
    )
    ax.add_patch(a)
    return a


def draw_circle(ax, cx, cy, r_x, **kwargs):
    e = Ellipse((cx, cy), width=2.0 * r_x, height=2.0 * r_x * ASPECT, **kwargs)
    ax.add_patch(e)
    return e


def draw_mini_graph(ax, cx, cy, scale=1.0, show_ripples=False, zorder=5):
    """Draw a crisp directed signed capability subgraph with true circular nodes."""
    dx_s = 0.056 * scale
    dy_s = 0.039 * scale
    pts = {
        "Filter":   (cx - dx_s, cy + dy_s),
        "Agg":      (cx - dx_s, cy - dy_s),
        "Join":     (cx,        cy),
        "String":   (cx + dx_s, cy + dy_s),
        "Distinct": (cx + dx_s, cy - dy_s),
    }
    node_colors = {
        "Filter":   (CRIMSON if show_ripples else NAVY),
        "Agg":      (AMBER if show_ripples else NAVY),
        "Join":     NAVY,
        "String":   CRIMSON,
        "Distinct": CRIMSON,
    }
    short = {"Filter": "Flt", "Agg": "Agg", "Join": "Join", "String": "Str", "Distinct": "Dst"}

    # Ripple rings radiating from noisy source node
    r_x = 0.0135 * scale
    if show_ripples:
        sx, sy = pts["Filter"]
        for mult, alp in [(1.55, 0.42), (2.20, 0.25), (2.85, 0.13)]:
            draw_circle(ax, sx, sy, r_x * mult, facecolor="none", edgecolor=CRIMSON,
                        linewidth=1.15, linestyle="--", alpha=alp, zorder=zorder - 1)

    edges = [
        ("Filter", "String", CRIMSON, "-", 0.14),
        ("Filter", "Distinct", CRIMSON, "-", -0.09),
        ("Agg", "String", CRIMSON, "--", 0.09),
        ("Join", "Distinct", CRIMSON, "-", 0.12),
        ("Filter", "Join", EMERALD, "-", 0.08),
        ("Agg", "Join", EMERALD, "-", -0.08),
    ]
    for u, v, col, ls, rad in edges:
        x1, y1 = pts[u]
        x2, y2 = pts[v]
        # Account for aspect ratio when trimming to ellipse boundary
        vx, vy = (x2 - x1), (y2 - y1) / ASPECT
        dist = math.hypot(vx, vy)
        ux, uy = vx / dist, vy / dist
        p_start = (x1 + ux * r_x * 1.18, y1 + uy * r_x * ASPECT * 1.18)
        p_end   = (x2 - ux * r_x * 1.24, y2 - uy * r_x * ASPECT * 1.24)
        arrow(ax, p_start, p_end, color=col, lw=1.15, rad=rad, ls=ls, ms=8.0, zorder=zorder)

    for k, (nx, ny) in pts.items():
        draw_circle(ax, nx, ny, r_x, facecolor="white", edgecolor=node_colors[k],
                    linewidth=1.65, zorder=zorder + 1)
        ax.text(nx, ny, short[k], ha="center", va="center", fontsize=6.9,
                fontweight="bold", color=node_colors[k], zorder=zorder + 2)


def draw_gaussian_card(ax, x, y, w, h, label, mu_norm, sig_norm, damaged=False, zorder=5):
    """Draw a mini predictive Gaussian N(mu_v, sigma_v^2) with shaded red downside risk tail."""
    rounded_box(ax, x, y, w, h, fc="white", ec=CRIMSON if damaged else NAVY, lw=0.95, r=0.008, pad=0.002, zorder=zorder)
    ax.text(x + 0.005, y + h - 0.006, label, ha="left", va="top", fontsize=7.0,
            fontweight="bold", color=CRIMSON if damaged else NAVY, zorder=zorder + 2)

    px0, px1 = x + 0.007, x + w - 0.007
    py0, py1 = y + 0.014, y + h - 0.028
    zero_x = px0 + 0.50 * (px1 - px0)
    ax.plot([zero_x, zero_x], [py0, py1], color="#94A3B8", lw=0.8, ls=":", zorder=zorder + 1)
    ax.plot([px0, px1], [py0, py0], color="#CBD5E1", lw=0.7, zorder=zorder + 1)
    ax.text(zero_x, py0 - 0.003, "0", ha="center", va="top", fontsize=6.0, color="#64748B", zorder=zorder + 2)

    xs = np.linspace(-3.0, 3.0, 120)
    ys = np.exp(-0.5 * ((xs - mu_norm) / sig_norm) ** 2)
    xs_map = px0 + ((xs + 3.0) / 6.0) * (px1 - px0)
    ys_map = py0 + ys * (py1 - py0) * 0.90

    col = CRIMSON if damaged else EMERALD
    ax.plot(xs_map, ys_map, color=col, lw=1.4, zorder=zorder + 2)
    ax.fill_between(xs_map, py0, ys_map, color=col, alpha=0.13, zorder=zorder + 1)
    if damaged:
        neg_mask = xs <= 0.0
        ax.fill_between(xs_map[neg_mask], py0, ys_map[neg_mask], color=CRIMSON, alpha=0.36, zorder=zorder + 2)
    tag = r"$\hat{\mu}_v\!-\!\gamma\hat{\sigma}_v\!<\!0$" if damaged else r"$\hat{\mu}_v\!>\!0$"
    ax.text(x + w - 0.004, y + h - 0.006, tag, ha="right", va="top", fontsize=6.3,
            color=CRIMSON if damaged else EMERALD, zorder=zorder + 2)


def main() -> None:
    fig, ax = plt.subplots(figsize=(FIG_W, FIG_H))
    ax.set_xlim(0.0, XLIM)
    ax.set_ylim(0.0, YLIM)
    ax.axis("off")

    # =========================================================================
    # STAGE CONTAINERS (elevated slightly to leave clean bottom feedback channel)
    # =========================================================================
    y_bot = 0.056
    h_box = 0.576
    rounded_box(ax, 0.010, y_bot, 0.265, h_box, fc=SLATE_BG, ec="#94A3B8", lw=1.1, ls="--", r=0.015, zorder=1)
    banner(ax, 0.018, 0.588, 0.249, 0.036, "(1) Pre-Annotation Profiling & Plan (§4.1)", fc=NAVY, fs=8.8)

    rounded_box(ax, 0.305, y_bot, 0.365, h_box, fc="#FFF9FA", ec="#E2A3AD", lw=1.2, ls="--", r=0.015, zorder=1)
    banner(ax, 0.313, 0.588, 0.349, 0.036, "(2) RIPPLE Consequence Forecaster: Signed GATv2 (§4.2)", fc=CRIMSON, fs=8.8)

    rounded_box(ax, 0.700, y_bot, 0.290, h_box, fc="#F5FBF7", ec="#86C5A1", lw=1.2, ls="--", r=0.015, zorder=1)
    banner(ax, 0.708, 0.588, 0.274, 0.036, "(3) Risk-Aware Budget Allocation (§4.3)", fc=EMERALD, fs=8.8)

    # =========================================================================
    # STAGE 1: Pre-Annotation Inputs (3 visual cards)
    # =========================================================================
    # Card 1A: Capability Graph + Init Mastery
    rounded_box(ax, 0.020, 0.405, 0.245, 0.168, fc="white", ec=NAVY, lw=1.1, r=0.011, zorder=3)
    ax.text(0.028, 0.565, r"Capability Graph $G=(V,E)$ & $M_0$", ha="left", va="top",
            fontsize=8.3, fontweight="bold", color=NAVY, zorder=4)
    draw_mini_graph(ax, 0.104, 0.481, scale=0.90, show_ripples=False, zorder=5)
    ax.text(0.220, 0.538, r"Init $M_0$", ha="center", va="center", fontsize=7.2, fontweight="bold", color=SLATE, zorder=5)
    for idx, val in enumerate([0.76, 0.68, 0.52, 0.34, 0.24]):
        by = 0.512 - idx * 0.020
        ax.add_patch(patches.Rectangle((0.188, by), 0.064, 0.011, facecolor="#E2E8F0", edgecolor="none", zorder=4))
        ax.add_patch(patches.Rectangle((0.188, by), 0.064 * val, 0.011, facecolor=NAVY, alpha=0.88, edgecolor="none", zorder=5))
    ax.text(0.1425, 0.411, "V1 Structural (16 edges) / V2 Skill-it! (107 signed)",
            ha="center", va="bottom", fontsize=6.7, color=TEXT_MUTED, zorder=5)

    # Card 1B: Sampled Error Profile
    rounded_box(ax, 0.020, 0.232, 0.245, 0.156, fc="white", ec=CRIMSON, lw=1.1, r=0.011, zorder=3)
    ax.text(0.028, 0.380, r"Sampled Error Profile $\hat{E}^{(m)}$", ha="left", va="top",
            fontsize=8.3, fontweight="bold", color=CRIMSON, zorder=4)
    rounded_box(ax, 0.028, 0.276, 0.088, 0.074, fc=CRIMSON_BG, ec=CRIMSON, lw=0.85, r=0.008, pad=0.002, zorder=4)
    ax.text(0.072, 0.328, r"Audit $m$ / node", ha="center", va="center", fontsize=7.0, fontweight="bold", color=CRIMSON, zorder=5)
    ax.text(0.072, 0.296, "Teacher (7B)\nvs. Human", ha="center", va="center", fontsize=6.5, color=TEXT_DARK, linespacing=1.18, zorder=5)
    arrow(ax, (0.119, 0.313), (0.143, 0.313), color=CRIMSON, lw=1.2, ms=8.5, zorder=6)
    for idx, (lbl, ev, col) in enumerate([("Arith", 0.76, CRIMSON), ("Date", 0.71, CRIMSON), ("Str", 0.58, AMBER), ("Dst", 0.44, NAVY)]):
        by = 0.336 - idx * 0.020
        ax.text(0.146, by + 0.005, lbl, ha="left", va="center", fontsize=6.5, color=TEXT_DARK, zorder=5)
        ax.add_patch(patches.Rectangle((0.180, by), 0.076, 0.010, facecolor="#F1F5F9", edgecolor="none", zorder=4))
        ax.add_patch(patches.Rectangle((0.180, by), 0.076 * ev, 0.010, facecolor=col, alpha=0.88, edgecolor="none", zorder=5))
    rounded_box(ax, 0.029, 0.240, 0.227, 0.024, fc="#FFF1F2", ec="#F43F5E", lw=0.7, r=0.006, pad=0.002, zorder=5)
    ax.text(0.1425, 0.252, r"Strict Anti-Leakage: No full truth  |  $B_{\mathrm{audit}}\!\subset\! B$",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=CRIMSON, zorder=6)

    # Card 1C: Candidate Annotation Plan P
    rounded_box(ax, 0.020, 0.070, 0.245, 0.146, fc="white", ec=SLATE, lw=1.1, r=0.011, zorder=3)
    ax.text(0.028, 0.208, r"Candidate Plan $P=\{(n_v^{\mathrm{H}}, n_v^{\mathrm{T}})\}_{v\in V}$", ha="left", va="top",
            fontsize=8.1, fontweight="bold", color=SLATE, zorder=4)
    # Clean legend below title with generous vertical gap
    ax.add_patch(patches.Rectangle((0.042, 0.172), 0.013, 0.009, facecolor=NAVY, zorder=5))
    ax.text(0.059, 0.1765, r"Human $n_v^{\mathrm{H}}$", ha="left", va="center", fontsize=6.7, color=NAVY, zorder=5)
    ax.add_patch(patches.Rectangle((0.145, 0.172), 0.013, 0.009, facecolor="#F87171", zorder=5))
    ax.text(0.162, 0.1765, r"Teacher $n_v^{\mathrm{T}}$", ha="left", va="center", fontsize=6.7, color=CRIMSON, zorder=5)
    for idx, (lbl, hf) in enumerate([("Flt", 0.15), ("Agg", 0.20), ("Str", 0.85), ("Dst", 0.90)]):
        bx = 0.042 + idx * 0.052
        bh = 0.070
        ax.add_patch(patches.Rectangle((bx, 0.092), 0.032, bh * hf, facecolor=NAVY, alpha=0.88, edgecolor="white", lw=0.5, zorder=5))
        ax.add_patch(patches.Rectangle((bx, 0.092 + bh * hf), 0.032, bh * (1 - hf), facecolor="#F87171", alpha=0.85, edgecolor="white", lw=0.5, zorder=5))
        ax.text(bx + 0.016, 0.085, lbl, ha="center", va="top", fontsize=6.6, color=TEXT_DARK, zorder=5)

    # =========================================================================
    # STAGE 2: RIPPLE Consequence Forecaster (3 crisp neural blocks)
    # =========================================================================
    # Step 2A: Node Feature Assembly (cleanly separated pills)
    rounded_box(ax, 0.318, 0.480, 0.339, 0.093, fc="white", ec=SLATE, lw=1.05, r=0.010, zorder=3)
    ax.text(0.326, 0.565, "A. Pre-Annotation Node Feature Assembly", ha="left", va="top",
            fontsize=8.1, fontweight="bold", color=TEXT_DARK, zorder=4)
    pills = [
        (0.326, 0.493, 0.042, r"$M_{0,v}$", NAVY_BG, NAVY),
        (0.375, 0.493, 0.058, r"$h_v, t_v, \tau_v$", SLATE_BG, SLATE),
        (0.440, 0.493, 0.068, r"$\hat{e}_v, w_v, \hat{\mathbf{c}}_v$", CRIMSON_BG, CRIMSON),
        (0.515, 0.493, 0.056, r"$\mathbf{e}_v^{\mathrm{id}}\!\in\!\mathbb{R}^{16}$", AMBER_BG, AMBER),
    ]
    for px, py, pw, ptxt, pfc, pec in pills:
        rounded_box(ax, px, py, pw, 0.042, fc=pfc, ec=pec, lw=0.85, r=0.006, pad=0.002, zorder=5)
        ax.text(px + pw / 2, py + 0.021, ptxt, ha="center", va="center", fontsize=7.0, color=pec, fontweight="bold", zorder=6)
    arrow(ax, (0.574, 0.514), (0.592, 0.514), color=SLATE, lw=1.1, ms=8.0, zorder=6)
    rounded_box(ax, 0.594, 0.491, 0.056, 0.046, fc=NAVY_BG, ec=NAVY, lw=0.9, r=0.007, pad=0.002, zorder=5)
    ax.text(0.622, 0.514, "Proj+LN\n" + r"$\mathbf{h}_v^{(0)}\!\in\!\mathbb{R}^{64}$",
            ha="center", va="center", fontsize=6.4, color=NAVY, fontweight="bold", linespacing=1.18, zorder=6)

    # Step 2B: Signed Residual GATv2
    rounded_box(ax, 0.318, 0.275, 0.339, 0.180, fc="white", ec=CRIMSON, lw=1.25, r=0.011, zorder=3)
    ax.text(0.326, 0.447, "B. Signed Residual GATv2 Spillover Propagation (2 Layers, 35.8K Params)",
            ha="left", va="top", fontsize=7.9, fontweight="bold", color=CRIMSON, zorder=4)
    draw_mini_graph(ax, 0.402, 0.354, scale=0.95, show_ripples=True, zorder=5)
    ax.text(0.402, 0.283, r"Wrong-label ripple: Flt/Agg $\rightarrow$ Str/Dst", ha="center", va="bottom",
            fontsize=6.8, style="italic", color=CRIMSON, zorder=5)
    rounded_box(ax, 0.488, 0.378, 0.158, 0.042, fc=CRIMSON_BG, ec=CRIMSON, lw=0.9, r=0.007, pad=0.002, zorder=4)
    ax.text(0.567, 0.399, r"Edge-Bias Attn: $\alpha_{ij}^{(h)} + \phi_h(A_{ij})$",
            ha="center", va="center", fontsize=6.9, color=CRIMSON, fontweight="bold", zorder=5)
    rounded_box(ax, 0.488, 0.330, 0.158, 0.036, fc=SLATE_BG, ec=SLATE, lw=0.85, r=0.007, pad=0.002, zorder=4)
    ax.text(0.567, 0.348, r"Residual + LN + GELU ($\times 2$)",
            ha="center", va="center", fontsize=6.9, color=TEXT_DARK, zorder=5)
    rounded_box(ax, 0.488, 0.285, 0.158, 0.034, fc=NAVY_BG, ec=NAVY, lw=0.85, r=0.007, pad=0.002, zorder=4)
    ax.text(0.567, 0.302, r"Concat Global Context $[\mathbf{h}_v^{(2)} \| \mathbf{g}]$",
            ha="center", va="center", fontsize=6.8, color=NAVY, fontweight="bold", zorder=5)
    arrow(ax, (0.567, 0.376), (0.567, 0.368), color=SLATE, lw=1.0, ms=7, zorder=6)
    arrow(ax, (0.567, 0.328), (0.567, 0.321), color=SLATE, lw=1.0, ms=7, zorder=6)

    # Step 2C: Calibrated Distributional Forecast
    rounded_box(ax, 0.318, 0.070, 0.339, 0.180, fc="white", ec=NAVY, lw=1.1, r=0.011, zorder=3)
    ax.text(0.326, 0.242, r"C. Calibrated Distributional Forecast $\hat{\Delta}_v \sim \mathcal{N}(\hat{\mu}_v, (\alpha\hat{\sigma}_v)^2)$",
            ha="left", va="top", fontsize=7.9, fontweight="bold", color=NAVY, zorder=4)
    ax.text(0.326, 0.219, r"Gaussian NLL training + conformal variance scaling $\alpha$ (90% PI coverage)",
            ha="left", va="top", fontsize=6.7, color=TEXT_MUTED, zorder=4)
    draw_gaussian_card(ax, 0.326, 0.082, 0.102, 0.116, "String Ops", -1.15, 0.68, damaged=True, zorder=5)
    draw_gaussian_card(ax, 0.436, 0.082, 0.102, 0.116, "Distinct", -1.35, 0.62, damaged=True, zorder=5)
    draw_gaussian_card(ax, 0.546, 0.082, 0.102, 0.116, "Subquery", +1.05, 0.60, damaged=False, zorder=5)

    arrow(ax, (0.488, 0.478), (0.488, 0.458), color=SLATE, lw=1.35, ms=9.5, zorder=7)
    arrow(ax, (0.488, 0.273), (0.488, 0.253), color=CRIMSON, lw=1.35, ms=9.5, zorder=7)

    # =========================================================================
    # STAGE 3: Risk-Aware Allocation & Execution
    # =========================================================================
    # Step 3A: Risk-Aware Utility & Solvers
    rounded_box(ax, 0.710, 0.376, 0.270, 0.197, fc="white", ec=EMERALD, lw=1.2, r=0.011, zorder=3)
    ax.text(0.718, 0.565, "Risk-Aware Utility & Net Budget", ha="left", va="top",
            fontsize=8.2, fontweight="bold", color=EMERALD, zorder=4)
    rounded_box(ax, 0.718, 0.474, 0.254, 0.064, fc=EMERALD_BG, ec=EMERALD, lw=0.85, r=0.008, pad=0.002, zorder=4)
    ax.text(0.845, 0.520, r"$\max_{P}\; U(P)=\overline{\hat{\mu}} - \lambda\sum_v \max(0,\; \gamma\hat{\sigma}_v - \hat{\mu}_v)$",
            ha="center", va="center", fontsize=7.2, color=TEXT_DARK, zorder=5)
    ax.text(0.845, 0.486, r"s.t.  $\sum_v n_v^{\mathrm{H}} \leq B_{\mathrm{eff}} = B - B_{\mathrm{audit}}$",
            ha="center", va="center", fontsize=7.1, color=EMERALD, fontweight="bold", zorder=5)
    rounded_box(ax, 0.718, 0.388, 0.122, 0.074, fc="#FFF5F6", ec=CRIMSON, lw=0.95, r=0.008, pad=0.002, zorder=4)
    ax.text(0.779, 0.447, "RIPPLE-Greedy", ha="center", va="center", fontsize=7.3, fontweight="bold", color=CRIMSON, zorder=5)
    ax.text(0.779, 0.413, "Exact nonlinear\nmulti-tag queries", ha="center", va="center", fontsize=6.4, color=TEXT_DARK, linespacing=1.18, zorder=5)
    rounded_box(ax, 0.850, 0.388, 0.122, 0.074, fc=NAVY_BG, ec=NAVY, lw=0.95, r=0.008, pad=0.002, zorder=4)
    ax.text(0.911, 0.447, "RIPPLE-IP", ha="center", va="center", fontsize=7.3, fontweight="bold", color=NAVY, zorder=5)
    ax.text(0.911, 0.413, "Exact 0–1 ILP\ndisjoint topics", ha="center", va="center", fontsize=6.4, color=TEXT_DARK, linespacing=1.18, zorder=5)

    # Step 3B: Optimal Plan Execution & Fine-Tuning (using math \rightarrow!)
    rounded_box(ax, 0.710, 0.214, 0.270, 0.136, fc="white", ec=NAVY, lw=1.1, r=0.011, zorder=3)
    ax.text(0.718, 0.342, r"Execute Optimal Plan $P^*$ & LoRA SFT", ha="left", va="top",
            fontsize=8.1, fontweight="bold", color=NAVY, zorder=4)
    rounded_box(ax, 0.718, 0.274, 0.120, 0.042, fc=NAVY_BG, ec=NAVY, lw=0.85, r=0.007, pad=0.002, zorder=4)
    ax.text(0.778, 0.295, "High-Spillover Nodes\n" + r"$\rightarrow$ Human Gold", ha="center", va="center", fontsize=6.5, color=NAVY, fontweight="bold", linespacing=1.18, zorder=5)
    rounded_box(ax, 0.718, 0.224, 0.120, 0.042, fc=AMBER_BG, ec=AMBER, lw=0.85, r=0.007, pad=0.002, zorder=4)
    ax.text(0.778, 0.245, "Low-Risk Nodes\n" + r"$\rightarrow$ Teacher (7B)", ha="center", va="center", fontsize=6.5, color=AMBER, fontweight="bold", linespacing=1.18, zorder=5)
    arrow(ax, (0.841, 0.295), (0.865, 0.276), color=NAVY, lw=1.15, ms=8.0, zorder=6)
    arrow(ax, (0.841, 0.245), (0.865, 0.264), color=AMBER, lw=1.15, ms=8.0, zorder=6)
    rounded_box(ax, 0.867, 0.232, 0.105, 0.076, fc=SLATE_BG, ec=SLATE, lw=1.0, r=0.008, pad=0.002, zorder=4)
    ax.text(0.9195, 0.270, "LoRA SFT\nStudent\n(Qwen-3B)", ha="center", va="center", fontsize=6.9, color=TEXT_DARK, fontweight="bold", linespacing=1.20, zorder=5)

    # Step 3C: Verified Post-Training Outcome (clean spacing, zero overlap!)
    rounded_box(ax, 0.710, 0.070, 0.270, 0.122, fc="white", ec=EMERALD, lw=1.15, r=0.011, zorder=3)
    ax.text(0.718, 0.184, r"Balanced Mastery $M(P^*)$", ha="left", va="top",
            fontsize=8.0, fontweight="bold", color=EMERALD, zorder=4)
    # Mini legend on top-right of 3C
    ax.add_patch(patches.Rectangle((0.866, 0.173), 0.010, 0.008, facecolor="#CBD5E1", zorder=5))
    ax.text(0.879, 0.177, "LLM", ha="left", va="center", fontsize=6.2, color=TEXT_MUTED, zorder=5)
    ax.add_patch(patches.Rectangle((0.912, 0.173), 0.010, 0.008, facecolor=EMERALD, zorder=5))
    ax.text(0.925, 0.177, "RIPPLE", ha="left", va="center", fontsize=6.2, color=EMERALD, fontweight="bold", zorder=5)

    for idx, (c, bv, av) in enumerate(zip(["Flt", "Agg", "Str", "Dst"], [0.60, 0.55, 0.22, 0.20], [0.68, 0.64, 0.56, 0.54])):
        bx = 0.730 + idx * 0.060
        ax.add_patch(patches.Rectangle((bx, 0.112), 0.018, 0.050 * bv, facecolor="#CBD5E1", edgecolor="none", zorder=4))
        ax.add_patch(patches.Rectangle((bx + 0.020, 0.112), 0.018, 0.050 * av, facecolor=EMERALD, alpha=0.88, edgecolor="none", zorder=5))
        ax.text(bx + 0.019, 0.107, c, ha="center", va="top", fontsize=6.4, color=TEXT_DARK, zorder=5)
    rounded_box(ax, 0.720, 0.075, 0.250, 0.020, fc=EMERALD_BG, ec="#86C5A1", lw=0.7, r=0.005, pad=0.001, zorder=5)
    ax.text(0.845, 0.085, "Peak EX @ 20% budget  |  0.00 damaged @ 50%",
            ha="center", va="center", fontsize=6.4, fontweight="bold", color=EMERALD, zorder=6)

    arrow(ax, (0.845, 0.373), (0.845, 0.353), color=EMERALD, lw=1.35, ms=9.5, zorder=7)
    arrow(ax, (0.845, 0.211), (0.845, 0.195), color=NAVY, lw=1.35, ms=9.5, zorder=7)

    # =========================================================================
    # INTER-STAGE DATA FLOW ARROWS + CLEAN BOTTOM SEARCH CHANNEL
    # =========================================================================
    arrow(ax, (0.268, 0.495), (0.315, 0.518), color=NAVY, lw=1.55, ms=10.5, zorder=9)
    arrow(ax, (0.268, 0.312), (0.315, 0.375), color=CRIMSON, lw=1.55, ms=10.5, zorder=9)
    arrow(ax, (0.268, 0.145), (0.315, 0.305), color=SLATE, lw=1.55, ms=10.5, zorder=9)

    arrow(ax, (0.660, 0.165), (0.707, 0.465), color=CRIMSON, lw=1.65, rad=-0.11, ms=10.5, zorder=9)
    ax.text(0.684, 0.330, "Fast\n<5 ms\nquery", ha="center", va="center", fontsize=6.7,
            fontweight="bold", color=CRIMSON,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#E2A3AD", "lw": 0.8}, zorder=10)

    # Clean orthogonal bottom feedback channel (Stage 3 solver -> Candidate Plan P)
    # Draw path: (0.710, 0.420) -> left edge of Stage 3 -> down to y=0.022 -> left to x=0.1425 -> up to Card 1C bottom (0.068)
    ax.plot([0.692, 0.692, 0.1425], [0.435, 0.022, 0.022], color="#64748B", lw=1.25, ls="--", zorder=2)
    ax.plot([0.692, 0.708], [0.435, 0.435], color="#64748B", lw=1.25, ls="--", zorder=2)
    arrow(ax, (0.1425, 0.022), (0.1425, 0.067), color="#64748B", lw=1.25, ls="--", ms=9.0, zorder=8)
    ax.text(0.420, 0.022, "Pre-Annotation Candidate Plan Exploration Loop (Zero Retraining Required)",
            ha="center", va="center", fontsize=7.3, style="italic", color=SLATE,
            bbox={"boxstyle": "round,pad=0.22", "facecolor": "white", "edgecolor": "#CBD5E1", "lw": 0.8}, zorder=9)

    plt.tight_layout(pad=0.08)
    pdf_p = OUT_DIR / "fig_ripple_framework.pdf"
    png_p = OUT_DIR / "fig_ripple_framework.png"
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"[DONE] Saved {pdf_p} and {png_p}")


if __name__ == "__main__":
    main()

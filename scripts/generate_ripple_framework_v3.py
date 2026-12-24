#!/usr/bin/env python3
"""
Generate publication-grade vector framework diagram for RIPPLE (ACL 2027).
Strictly aligned with paper/acl2027_v10/main.tex and auto-research skill guidelines:
- Clean flat vector style on pure white background, no top banner title.
- Color-blind-friendly restrained pastel palette.
- Exact paper notation and equations (GATv2 edge-biased attention, conformal
  Gaussian head, risk-aware utility U(P), offline intervention bank).
- Outputs vector PDF and high-DPI PNG preview.
"""

import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Rectangle

# Global publication typography
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "stixsans",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

# Color-blind-friendly restrained academic palette
C_WHITE = "#FFFFFF"
C_TEXT = "#1E293B"
C_SUB = "#475569"
C_MUTED = "#64748B"

# Stage 1: Slate Blue (Inputs)
S1_BG = "#F4F7FB"
S1_HDR = "#E3ECF5"
S1_EDGE = "#5B7C99"
S1_TITLE = "#1E3A5F"

# Stage 2: Indigo Accent (Core Forecaster)
S2_BG = "#F5F5FC"
S2_HDR = "#E5E7F9"
S2_EDGE = "#4C56A8"
S2_SUB_EDGE = "#7B84C7"
S2_TITLE = "#232B6B"
S2_EQ_BG = "#EEF0FB"

# Stage 3: Sage Teal (Allocation & Execution)
S3_BG = "#F2F9F6"
S3_HDR = "#DFF1EA"
S3_EDGE = "#2E7D68"
S3_TITLE = "#184E40"
S3_EQ_BG = "#EBF6F1"

# Offline Bank: Neutral Cool Gray
OFF_BG = "#F6F7F9"
OFF_EDGE = "#7B8794"
OFF_TITLE = "#334155"

# Semantic accents (Okabe-Ito inspired, color-blind safe)
C_NEG = "#C44536"   # Vermilion / coral for negative spillover / damage risk
C_POS = "#1E7F6B"   # Teal / green for positive transfer / gain
C_NEU = "#2B5C8F"   # Deep blue for neutral / human
C_AMB = "#C87D28"   # Amber for teacher / calibration


def rounded_box(ax, x, y, w, h, fc=C_WHITE, ec=S1_EDGE, lw=1.0, r=0.10, ls="-", zorder=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=zorder
    )
    ax.add_patch(patch)
    return patch


def stage_panel(ax, x, y, w, h, title, bg, hdr, ec, title_color, lw=1.35, r=0.14):
    """Draw a clean stage container with an integrated rounded top header strip."""
    # Main body
    rounded_box(ax, x, y, w, h, fc=bg, ec=ec, lw=lw, r=r, zorder=1)
    # Header fill clipped cleanly inside top
    hdr_h = 0.44
    # Rounded top strip
    rounded_box(ax, x + 0.015, y + h - hdr_h, w - 0.03, hdr_h - 0.015,
                fc=hdr, ec="none", lw=0, r=r * 0.85, zorder=2)
    # Square off bottom corners of header strip
    ax.add_patch(Rectangle(
        (x + 0.015, y + h - hdr_h), w - 0.03, hdr_h * 0.42,
        facecolor=hdr, edgecolor="none", zorder=2
    ))
    # Subtle separator line under header
    ax.plot([x + 0.02, x + w - 0.02], [y + h - hdr_h, y + h - hdr_h],
            color=ec, lw=0.75, alpha=0.55, zorder=3)
    # Re-stroke outer border on top so corners stay crisp
    rounded_box(ax, x, y, w, h, fc="none", ec=ec, lw=lw, r=r, zorder=4)
    ax.text(
        x + w / 2, y + h - hdr_h / 2 - 0.005, title,
        ha="center", va="center", fontsize=11.0, fontweight="bold",
        color=title_color, zorder=5
    )


def arrow(ax, x1, y1, x2, y2, color="#334155", lw=1.35, ls="-", rad=0.0,
          head=11, zorder=6, shrinkA=0, shrinkB=0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=5.5,head_width=3.2",
        connectionstyle=f"arc3,rad={rad}",
        color=color, linewidth=lw, linestyle=ls,
        mutation_scale=head / 10.0,
        shrinkA=shrinkA, shrinkB=shrinkB,
        zorder=zorder
    )
    ax.add_patch(arr)
    return arr


def accent_card(ax, x, y, w, h, title, subtitle, accent_color, ec="#CBD5E1",
                title_size=9.3, sub_size=7.7, r=0.08):
    """White card with a clean colored left accent stripe (no cartoon icons)."""
    rounded_box(ax, x, y, w, h, fc=C_WHITE, ec=ec, lw=0.9, r=r, zorder=3)
    # Left accent bar
    bar_w = 0.075
    rounded_box(ax, x + 0.012, y + 0.06, bar_w, h - 0.12,
                fc=accent_color, ec="none", lw=0, r=0.03, zorder=4)
    tx = x + 0.18
    ax.text(tx, y + h * 0.65, title, ha="left", va="center",
            fontsize=title_size, fontweight="bold", color=C_TEXT, zorder=5)
    ax.text(tx, y + h * 0.28, subtitle, ha="left", va="center",
            fontsize=sub_size, color=C_SUB, zorder=5)


def draw_signed_graph(ax, cx, cy, w, h):
    """Draw a clean geometric capability graph with signed spillover edges."""
    # Node positions relative to (cx, cy)
    nodes = {
        "u":  (cx - 0.68, cy + 0.28, "Source\n$u$",   C_AMB, "#FEF3C7"),
        "v1": (cx + 0.02, cy + 0.48, "$v_1$",         C_NEG, "#FDECEC"),
        "v2": (cx + 0.72, cy + 0.20, "$v_2$",         C_NEG, "#FDECEC"),
        "v3": (cx - 0.36, cy - 0.34, "$v_3$",         C_POS, "#E6F5F0"),
        "v4": (cx + 0.42, cy - 0.34, "$v_4$",         C_NEU, "#EAF1F8"),
    }
    rad_node = 0.21

    # Directed signed edges: (src, dst, sign, rad)
    edges = [
        ("u",  "v1", -1,  0.14),
        ("u",  "v2", -1, -0.06),
        ("u",  "v3", +1, -0.14),
        ("v1", "v2", -1,  0.12),
        ("v3", "v4", +1,  0.10),
        ("v4", "v2", -1, -0.14),
    ]
    for s, d, sign, rad in edges:
        x1, y1 = nodes[s][0], nodes[s][1]
        x2, y2 = nodes[d][0], nodes[d][1]
        ec = C_NEG if sign < 0 else C_POS
        ls = "-" if sign < 0 else "--"
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            arrowstyle="-|>,head_length=4.5,head_width=2.6",
            connectionstyle=f"arc3,rad={rad}",
            color=ec, linewidth=1.25, linestyle=ls,
            shrinkA=13.5, shrinkB=13.5, zorder=4
        )
        ax.add_patch(arr)

    # Nodes on top
    for key, (nx, ny, lbl, ec, fc) in nodes.items():
        r_cur = rad_node * (1.18 if key == "u" else 0.92)
        circ = Circle((nx, ny), r_cur, facecolor=fc, edgecolor=ec, linewidth=1.45, zorder=5)
        ax.add_patch(circ)
        fs = 6.9 if key == "u" else 8.2
        ax.text(nx, ny, lbl, ha="center", va="center",
                fontsize=fs, fontweight="bold", color=C_TEXT, zorder=6, linespacing=0.95)

    # Compact inline legend directly under graph (centered in box)
    ly = cy - 0.69
    ax.plot([cx - 1.02, cx - 0.80], [ly, ly], color=C_NEG, lw=1.45, ls="-", zorder=5)
    ax.text(cx - 0.75, ly, r"Spillover ($A_{ij}<0$)", ha="left", va="center",
            fontsize=7.0, color=C_SUB, zorder=5)
    ax.plot([cx + 0.06, cx + 0.28], [ly, ly], color=C_POS, lw=1.45, ls="--", zorder=5)
    ax.text(cx + 0.33, ly, r"Transfer ($A_{ij}>0$)", ha="left", va="center",
            fontsize=7.0, color=C_SUB, zorder=5)


def draw_gaussian_and_pi(ax, x, y, w, h):
    """Draw two crisp mini-plots inside the Conformal Gaussian Head:
    Top: Calibrated predictive PDFs (gain vs. damage risk).
    Bottom: Per-capability 90% prediction intervals around Delta=0.
    """
    # --- Top mini-plot: Predictive PDFs ---
    px0, px1 = x + 0.13, x + w - 0.13
    py0, py1 = y + h * 0.56, y + h - 0.02
    pw, ph = px1 - px0, py1 - py0

    # Baseline axis & zero dashed line
    ax.plot([px0, px1], [py0, py0], color="#94A3B8", lw=0.8, zorder=4)
    xz = px0 + pw * 0.52
    ax.plot([xz, xz], [py0, py1 - 0.04], color="#64748B", lw=0.8, ls=":", zorder=4)
    ax.text(xz, py0 - 0.06, r"$0$", ha="center", va="top", fontsize=7.0, color=C_MUTED, zorder=5)

    xs = np.linspace(-3.2, 3.2, 160)
    # Damage distribution (negative mean)
    y_neg = np.exp(-0.5 * ((xs + 1.05) / 0.78) ** 2)
    # Gain distribution (positive mean)
    y_pos = np.exp(-0.5 * ((xs - 1.15) / 0.68) ** 2) * 0.92

    x_mapped = px0 + (xs + 3.2) / 6.4 * pw
    y_neg_m = py0 + y_neg * (ph * 0.76)
    y_pos_m = py0 + y_pos * (ph * 0.76)

    ax.fill_between(x_mapped, py0, y_neg_m, where=(x_mapped <= xz),
                    color=C_NEG, alpha=0.22, zorder=4)
    ax.plot(x_mapped, y_neg_m, color=C_NEG, lw=1.35, zorder=5)

    ax.fill_between(x_mapped, py0, y_pos_m, where=(x_mapped >= xz),
                    color=C_POS, alpha=0.18, zorder=4)
    ax.plot(x_mapped, y_pos_m, color=C_POS, lw=1.35, zorder=5)

    ax.text(px0 + pw * 0.18, py1 - 0.02, r"$\mu_v<0$", ha="center", va="top",
            fontsize=7.5, fontweight="bold", color=C_NEG, zorder=6)
    ax.text(px0 + pw * 0.84, py1 - 0.02, r"$\mu_v>0$", ha="center", va="top",
            fontsize=7.5, fontweight="bold", color=C_POS, zorder=6)

    # --- Bottom mini-plot: 90% PI error bars ---
    bx0, bx1 = px0 + 0.04, px1
    by0, by1 = y + 0.16, y + h * 0.44
    bw, bh = bx1 - bx0, by1 - by0
    bz = by0 + bh * 0.50

    ax.plot([bx0, bx1], [bz, bz], color="#64748B", lw=0.8, ls=":", zorder=4)
    ax.text(bx0 - 0.03, bz, r"$0$", ha="right", va="center", fontsize=6.8, color=C_MUTED, zorder=5)

    pts = [
        (0.16, -0.30, 0.24, C_NEG),
        (0.39, -0.16, 0.22, C_NEG),
        (0.62, +0.20, 0.20, C_POS),
        (0.85, +0.34, 0.22, C_POS),
    ]
    for fx, mu, err, col in pts:
        cx_p = bx0 + fx * bw
        cy_p = bz + mu * bh
        eh = err * bh
        ax.plot([cx_p, cx_p], [cy_p - eh, cy_p + eh], color=col, lw=1.3, zorder=5)
        ax.plot([cx_p - 0.045, cx_p + 0.045], [cy_p - eh, cy_p - eh], color=col, lw=1.0, zorder=5)
        ax.plot([cx_p - 0.045, cx_p + 0.045], [cy_p + eh, cy_p + eh], color=col, lw=1.0, zorder=5)
        ax.scatter([cx_p], [cy_p], s=19, color=col, zorder=6)

    ax.text(x + w * 0.50, by0 - 0.06, r"90% PI: $\mu_v \pm 1.645\,\hat{\sigma}_v$",
            ha="center", va="top", fontsize=7.4, color=C_SUB, zorder=5)


def build_figure(out_pdf, out_png):
    fig, ax = plt.subplots(figsize=(14.0, 5.95), dpi=300)
    ax.set_xlim(0.0, 14.0)
    ax.set_ylim(0.0, 5.95)
    ax.axis("off")
    fig.patch.set_facecolor(C_WHITE)

    # =========================================================================
    # STAGE 1: PRE-ANNOTATION INPUTS
    # =========================================================================
    s1_x, s1_y, s1_w, s1_h = 0.06, 1.12, 3.18, 4.76
    stage_panel(ax, s1_x, s1_y, s1_w, s1_h,
                "1. Pre-Annotation Inputs", S1_BG, S1_HDR, S1_EDGE, S1_TITLE)

    card_x = s1_x + 0.15
    card_w = s1_w - 0.30
    card_h = 0.88
    gap = 0.16
    top_y = s1_y + s1_h - 0.62 - card_h

    s1_cards = [
        (r"Capability Graph $G=(V, A)$",
         "V1 syntactic/co-domain or V2 signed links", S1_EDGE),
        (r"Initial Student Accuracy $M_0$",
         r"Per-capability baseline $M_{0,v}$ before SFT", C_NEU),
        (r"Sampled Teacher Audit ($m$/node)",
         r"Est. error $\hat{e}_v$ & types (no full-pool truth)", C_AMB),
        (r"Candidate Plan $P$",
         r"Human vs. LLM labels ($|\mathcal{D}_{\mathrm{H}}(P)| \leq B_{\mathrm{eff}}$)", C_POS),
    ]
    for idx, (t, sub, acc) in enumerate(s1_cards):
        cy = top_y - idx * (card_h + gap)
        accent_card(ax, card_x, cy, card_w, card_h, t, sub, acc,
                    ec="#B9C9DA", title_size=9.4, sub_size=7.7)

    # =========================================================================
    # STAGE 2: RIPPLE PROBABILISTIC GRAPH FORECASTER (Core Novelty)
    # =========================================================================
    s2_x, s2_y, s2_w, s2_h = 3.58, 1.12, 6.08, 4.76
    stage_panel(ax, s2_x, s2_y, s2_w, s2_h,
                "2. RIPPLE Probabilistic Graph Forecaster",
                S2_BG, S2_HDR, S2_EDGE, S2_TITLE, lw=1.65)

    mod_y = s2_y + 0.20
    mod_h = s2_h - 0.82  # 3.94

    # --- Module 2a: Node & Plan Encoder ---
    m1_x, m1_w = s2_x + 0.15, 1.38
    rounded_box(ax, m1_x, mod_y, m1_w, mod_h, fc=C_WHITE, ec=S2_SUB_EDGE, lw=1.05, r=0.09, zorder=3)
    ax.text(m1_x + m1_w / 2, mod_y + mod_h - 0.24, "Plan Encoder",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=S2_TITLE, zorder=5)
    ax.plot([m1_x + 0.10, m1_x + m1_w - 0.10], [mod_y + mod_h - 0.45, mod_y + mod_h - 0.45],
            color="#D4D8F0", lw=0.8, zorder=4)

    pills = [
        (r"$M_{0,v}$", "Init. accuracy", "#EEF2F7", "#94A3B8"),
        (r"$h_v,\, t_v,\, f_v$", "Plan counts & frac.", "#EAF4F1", "#7FB7A6"),
        (r"$\hat{e}_v,\, w_v,\, \hat{c}_v$", "Audit error profile", "#FDF4E7", "#D9A462"),
        (r"$\mathbf{e}_v \in \mathbb{R}^{16}$", "Capability ID emb.", "#EEF0FB", "#8B93D1"),
    ]
    pill_h = 0.61
    pill_gap = 0.13
    p_top = mod_y + mod_h - 0.60 - pill_h
    for i, (sym, desc, pfc, pec) in enumerate(pills):
        py = p_top - i * (pill_h + pill_gap)
        rounded_box(ax, m1_x + 0.10, py, m1_w - 0.20, pill_h,
                    fc=pfc, ec=pec, lw=0.8, r=0.06, zorder=4)
        ax.text(m1_x + m1_w / 2, py + pill_h * 0.65, sym,
                ha="center", va="center", fontsize=8.6, fontweight="bold", color=C_TEXT, zorder=5)
        ax.text(m1_x + m1_w / 2, py + pill_h * 0.24, desc,
                ha="center", va="center", fontsize=7.1, color=C_SUB, zorder=5)

    ax.text(m1_x + m1_w / 2, mod_y + 0.20, r"Concat $\rightarrow h_v^{(0)}$",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=S2_TITLE, zorder=5)

    # --- Module 2b: 2x Residual GATv2 ---
    m2_x, m2_w = m1_x + m1_w + 0.24, 2.40
    rounded_box(ax, m2_x, mod_y, m2_w, mod_h, fc=C_WHITE, ec=S2_EDGE, lw=1.3, r=0.09, zorder=3)
    ax.text(m2_x + m2_w / 2, mod_y + mod_h - 0.22, r"2$\times$ Residual GATv2",
            ha="center", va="center", fontsize=9.6, fontweight="bold", color=S2_TITLE, zorder=5)
    ax.text(m2_x + m2_w / 2, mod_y + mod_h - 0.45, "Edge-Biased Spillover Message Passing",
            ha="center", va="center", fontsize=7.4, color=C_SUB, zorder=5)
    ax.plot([m2_x + 0.10, m2_x + m2_w - 0.10], [mod_y + mod_h - 0.60, mod_y + mod_h - 0.60],
            color="#D4D8F0", lw=0.8, zorder=4)

    # Signed capability graph illustration
    draw_signed_graph(ax, m2_x + m2_w / 2, mod_y + 2.48, m2_w - 0.24, 1.50)

    # Equation box inside Module 2b
    eq_y, eq_h = mod_y + 0.14, 1.18
    rounded_box(ax, m2_x + 0.10, eq_y, m2_w - 0.20, eq_h,
                fc=S2_EQ_BG, ec="#BFC5E8", lw=0.85, r=0.07, zorder=4)
    ax.text(m2_x + m2_w / 2, eq_y + eq_h * 0.79,
            r"$z_{ij} = W_d h_i + W_s h_j$",
            ha="center", va="center", fontsize=8.5, color=C_TEXT, zorder=5)
    ax.text(m2_x + m2_w / 2, eq_y + eq_h * 0.47,
            r"$e_{ij} = a^\top\mathrm{LeakyReLU}(z_{ij}) + b A_{ij} + c$",
            ha="center", va="center", fontsize=8.3, color=S2_TITLE, zorder=5)
    ax.text(m2_x + m2_w / 2, eq_y + eq_h * 0.16,
            r"4 heads $\cdot$ GELU $\cdot$ ResNorm $\rightarrow h_v^{(2)} \in \mathbb{R}^{64}$",
            ha="center", va="center", fontsize=7.2, color=C_SUB, zorder=5)

    # --- Module 2c: Conformal Gaussian Head ---
    m3_x, m3_w = m2_x + m2_w + 0.24, 1.52
    rounded_box(ax, m3_x, mod_y, m3_w, mod_h, fc=C_WHITE, ec=S2_SUB_EDGE, lw=1.05, r=0.09, zorder=3)
    ax.text(m3_x + m3_w / 2, mod_y + mod_h - 0.22, "Conformal Head",
            ha="center", va="center", fontsize=9.5, fontweight="bold", color=S2_TITLE, zorder=5)
    ax.plot([m3_x + 0.10, m3_x + m3_w - 0.10], [mod_y + mod_h - 0.43, mod_y + mod_h - 0.43],
            color="#D4D8F0", lw=0.8, zorder=4)

    # Readout badge
    rounded_box(ax, m3_x + 0.09, mod_y + mod_h - 0.94, m3_w - 0.18, 0.41,
                fc=S2_EQ_BG, ec="#BFC5E8", lw=0.75, r=0.06, zorder=4)
    ax.text(m3_x + m3_w / 2, mod_y + mod_h - 0.735,
            r"$[h_v^{(2)} \,\|\, \bar{h}_G] \rightarrow (\mu_v, \sigma_v)$",
            ha="center", va="center", fontsize=8.0, color=S2_TITLE, zorder=5)

    # Mini plots for predictive PDF and 90% PI
    draw_gaussian_and_pi(ax, m3_x, mod_y + 0.56, m3_w, mod_h - 1.58)

    # Bottom calibrated scale
    rounded_box(ax, m3_x + 0.10, mod_y + 0.12, m3_w - 0.20, 0.34,
                fc="#FDF6EC", ec="#D9A462", lw=0.8, r=0.06, zorder=4)
    ax.text(m3_x + m3_w / 2, mod_y + 0.29,
            r"Calibrated $\hat{\sigma}_v = \alpha\sigma_v$",
            ha="center", va="center", fontsize=8.1, fontweight="bold", color="#8A5212", zorder=5)

    # Internal Stage 2 arrows
    mid_y = mod_y + mod_h * 0.52
    arrow(ax, m1_x + m1_w + 0.02, mid_y, m2_x - 0.02, mid_y, color=S2_EDGE, lw=1.45)
    arrow(ax, m2_x + m2_w + 0.02, mid_y, m3_x - 0.02, mid_y, color=S2_EDGE, lw=1.45)

    # =========================================================================
    # STAGE 3: RISK-AWARE ALLOCATION & EXECUTION
    # =========================================================================
    s3_x, s3_y, s3_w, s3_h = 10.26, 1.12, 3.68, 4.76
    stage_panel(ax, s3_x, s3_y, s3_w, s3_h,
                "3. Risk-Aware Allocation & Execution", S3_BG, S3_HDR, S3_EDGE, S3_TITLE)

    c3_x = s3_x + 0.15
    c3_w = s3_w - 0.30

    # --- Card 3a: Budget-Constrained Allocator ---
    a_y, a_h = 3.30, 2.02
    rounded_box(ax, c3_x, a_y, c3_w, a_h, fc=C_WHITE, ec=S3_EDGE, lw=1.2, r=0.09, zorder=3)
    ax.text(c3_x + c3_w / 2, a_y + a_h - 0.20,
            r"Budgeted Allocator  ($B_{\mathrm{eff}} = B - B_{\mathrm{audit}}$)",
            ha="center", va="center", fontsize=9.0, fontweight="bold", color=S3_TITLE, zorder=5)
    ax.text(c3_x + c3_w / 2, a_y + a_h - 0.42,
            "Scores candidate plans in 3.0 ms (CPU, no retraining)",
            ha="center", va="center", fontsize=7.3, color=C_SUB, zorder=5)

    # Utility equation box
    u_y, u_h = a_y + 0.75, 0.72
    rounded_box(ax, c3_x + 0.09, u_y, c3_w - 0.18, u_h,
                fc=S3_EQ_BG, ec="#A5D2C3", lw=0.85, r=0.07, zorder=4)
    ax.text(c3_x + c3_w / 2, u_y + u_h * 0.56,
            r"$U(P) = |V|^{-1}\!\sum_v \mu_v(P) - \lambda\!\sum_v [\gamma\hat{\sigma}_v(P) - \mu_v(P)]_+$",
            ha="center", va="center", fontsize=8.3, color=C_TEXT, zorder=5)
    ax.text(c3_x + c3_w / 2, u_y + u_h * 0.14,
            r"Mean gain $-$ conservative downside risk ($\lambda=2, \gamma=0.5$)",
            ha="center", va="center", fontsize=6.9, color=S3_TITLE, zorder=5)

    # Two solver pills side-by-side
    sw = (c3_w - 0.30) / 2
    sh = 0.51
    sy = a_y + 0.13
    rounded_box(ax, c3_x + 0.09, sy, sw, sh, fc="#F0F7F4", ec="#7FB7A6", lw=0.85, r=0.06, zorder=4)
    ax.text(c3_x + 0.09 + sw / 2, sy + sh * 0.65, "RIPPLE-Greedy",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=S3_TITLE, zorder=5)
    ax.text(c3_x + 0.09 + sw / 2, sy + sh * 0.24, "Marginal gain / item",
            ha="center", va="center", fontsize=7.0, color=C_SUB, zorder=5)

    sx2 = c3_x + 0.21 + sw
    rounded_box(ax, sx2, sy, sw, sh, fc="#F0F7F4", ec="#7FB7A6", lw=0.85, r=0.06, zorder=4)
    ax.text(sx2 + sw / 2, sy + sh * 0.65, "RIPPLE-IP",
            ha="center", va="center", fontsize=8.3, fontweight="bold", color=S3_TITLE, zorder=5)
    ax.text(sx2 + sw / 2, sy + sh * 0.24, "Binary integer prog.",
            ha="center", va="center", fontsize=7.0, color=C_SUB, zorder=5)

    # Down arrow: Selected Plan P*
    arrow(ax, s3_x + s3_w / 2, a_y - 0.02, s3_x + s3_w / 2, 2.93, color=S3_EDGE, lw=1.5)
    ax.text(s3_x + s3_w / 2 + 0.12, 3.11, r"Selected Plan $P^*$",
            ha="left", va="center", fontsize=8.3, fontweight="bold", color=S3_TITLE, zorder=6)

    # --- Card 3b: Mixed Annotation & Student LoRA SFT ---
    b_y, b_h = 2.18, 0.72
    accent_card(ax, c3_x, b_y, c3_w, b_h,
                "One-Shot Annotation & LoRA Fine-Tuning",
                r"Human gold ($P^*$) + LLM teacher $\rightarrow$ student LoRA SFT",
                S3_EDGE, ec="#A5D2C3", title_size=8.9, sub_size=7.6)

    # Down arrow
    arrow(ax, s3_x + s3_w / 2, b_y - 0.02, s3_x + s3_w / 2, 1.94, color=S3_EDGE, lw=1.45)

    # --- Card 3c: Updated Capability Mastery ---
    c_y, c_h = 1.26, 0.65
    accent_card(ax, c3_x, c_y, c3_w, c_h,
                r"Post-SFT Capability Mastery $M(P^*)$",
                r"Realized response $\Delta(P^*; s) = M(P^*; s) - M_0$",
                C_POS, ec="#A5D2C3", title_size=8.9, sub_size=7.6)

    # =========================================================================
    # INTER-STAGE ARROWS
    # =========================================================================
    # Stage 1 -> Stage 2
    arrow(ax, s1_x + s1_w + 0.02, 3.50, s2_x - 0.02, 3.50, color=S1_EDGE, lw=1.65)

    # Stage 2 -> Stage 3 (forward forecast)
    fwd_y = 4.64
    arrow(ax, s2_x + s2_w + 0.02, fwd_y, s3_x - 0.02, fwd_y, color=S2_EDGE, lw=1.65)
    ax.text((s2_x + s2_w + s3_x) / 2, fwd_y + 0.15, r"$(\mu_v, \hat{\sigma}_v)$",
            ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=S2_TITLE, zorder=6)

    # Stage 3 -> Stage 2 (dashed candidate evaluation loop)
    bwd_y = 3.84
    arrow(ax, s3_x - 0.02, bwd_y, s2_x + s2_w + 0.02, bwd_y,
          color=S3_EDGE, lw=1.3, ls="--")
    ax.text((s2_x + s2_w + s3_x) / 2, bwd_y - 0.11, "Score\nnext $P$",
            ha="center", va="top", fontsize=7.6, color=S3_TITLE, linespacing=1.05, zorder=6)

    # =========================================================================
    # BOTTOM STRIP: OFFLINE INTERVENTION BANK & CALIBRATION
    # =========================================================================
    off_x, off_y, off_w, off_h = s2_x, 0.10, s2_w, 0.62
    rounded_box(ax, off_x, off_y, off_w, off_h,
                fc=OFF_BG, ec=OFF_EDGE, lw=1.15, r=0.09, ls="-", zorder=2)
    ax.text(off_x + off_w / 2, off_y + off_h * 0.66,
            r"Offline Intervention Bank $\{(P, \Delta(P; s))\}$ (past label-source SFT runs)",
            ha="center", va="center", fontsize=8.9, fontweight="bold", color=OFF_TITLE, zorder=5)
    ax.text(off_x + off_w / 2, off_y + off_h * 0.25,
            r"Fit Gaussian NLL $\mathbb{E}_{P,v}[\log\sigma_v + r_v^2 / 2]$ on training plans  $\cdot$  Set conformal scale $\alpha$ on held-out calibration fold",
            ha="center", va="center", fontsize=7.7, color=C_SUB, zorder=5)

    # Dashed upward arrow from Offline Bank to Forecaster
    cx_off = off_x + off_w / 2
    arrow(ax, cx_off, off_y + off_h + 0.02, cx_off, s2_y - 0.02,
          color=OFF_EDGE, lw=1.4, ls="--")
    ax.text(cx_off + 0.12, (off_y + off_h + s2_y) / 2,
            "Offline fit & calibrate", ha="left", va="center",
            fontsize=7.9, fontstyle="italic", color=OFF_TITLE, zorder=5)

    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, format="pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_png, format="png", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"Saved:\n  PDF: {out_pdf}\n  PNG: {out_png}")


if __name__ == "__main__":
    out_pdf = "paper/acl2027_v10/original_figures/framework_v3.pdf"
    out_png = "paper/acl2027_v10/original_figures/framework_v3.png"
    build_figure(out_pdf, out_png)

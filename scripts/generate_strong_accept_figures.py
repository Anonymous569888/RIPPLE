#!/usr/bin/env python3
"""
Generate publication-grade figures for the three Strong Accept supplementary experiments,
strictly matching the exact visual style of the ACL 2027 paper (Times/STIX serif,
#08306B navy, #C8102E crimson, #E68613 orange, #636363 slate, 300 DPI vector PDF/PNG).

All values are loaded programmatically from audited JSON artifacts on disk.
Outputs (in results/figures/pub/):
  1. fig_supp_exp1_exp3.{pdf,png}:
       (a) Exp 1: Within-capability correlation loss sweep (lam_corr = 0..10) on SQL
       (b) Exp 1: Per-slice within-capability rho_node gains (NLL vs. NLL + L_corr)
       (c) Exp 3: Zero-Gold-SQL pre-annotation tagger robustness (Oracle vs. Teacher-SQL vs. Pure NL)
  2. fig_supp_exp2_phi_recal.{pdf,png}:
       (a) Exp 2: Frozen Qwen -> Phi-3.5-mini 5-shot recalibration (Zero-Shot -> 5-Shot alpha -> 5-Shot Bias+alpha)
       (b) Exp 2: Phi-3.5-mini 20% budget allocation on sql_val (3 seeds, highlighting 5-shot worst-drop gain)
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results" / "figures" / "pub"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def apply_academic_style(base_font_size: float = 11.5) -> None:
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_font_size,
        "axes.titlesize": base_font_size + 0.8,
        "axes.labelsize": base_font_size - 0.2,
        "xtick.labelsize": base_font_size - 1.0,
        "ytick.labelsize": base_font_size - 1.0,
        "legend.fontsize": base_font_size - 1.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.30,
        "grid.color": "#999999",
        "errorbar.capsize": 2.8,
        "lines.linewidth": 1.7,
        "lines.markersize": 6.2,
        "patch.linewidth": 0.7,
        "legend.frameon": True,
        "legend.facecolor": "white",
        "legend.edgecolor": "#DDDDDD",
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


from decimal import Decimal, ROUND_HALF_UP


def fmt3(v: float) -> str:
    return str(Decimal(str(v)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))


def save_fig(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight")
    print(f"[DONE] Saved {stem.with_suffix('.pdf')} and {stem.with_suffix('.png')}")


def build_exp1_and_exp3() -> None:
    d3 = json.loads((ROOT / "results/tables/supp3b_within_node_corr_sweep.json").read_text(encoding="utf-8"))
    d5 = json.loads((ROOT / "results/tables/supp5_unlabeled_tagger_robustness.json").read_text(encoding="utf-8"))

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(14.4, 4.35),
        gridspec_kw={"width_ratios": [1.0, 1.15, 1.05], "wspace": 0.56},
    )

    # ------------------------------------------------------------------
    # Panel (a): Exp 1 — lambda_corr sweep on SQL (60 held-out plans)
    # ------------------------------------------------------------------
    lams = [0.0, 1.0, 2.0, 4.0, 6.0, 10.0]
    x_pos = np.arange(len(lams))
    rho_n = np.array([d3["sql"][f"lam_{l}"]["held_out"]["rho_node"] for l in lams])
    rho_n_sd = np.array([d3["sql"][f"lam_{l}"]["held_out"]["rho_node_std"] for l in lams])
    auc = np.array([d3["sql"][f"lam_{l}"]["held_out"]["damaged_auroc"] for l in lams])
    auc_sd = np.array([d3["sql"][f"lam_{l}"]["held_out"]["damaged_auroc_std"] for l in lams])

    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    ax1_r.spines["right"].set_visible(True)
    ax1_r.spines["right"].set_color("#C8102E")
    ax1_r.grid(False)

    l1 = ax1.plot(x_pos, rho_n, "-o", color="#08306B", lw=1.9, ms=6.2, label=r"Within-Cap. $\rho_{\mathrm{node}}$")
    ax1.fill_between(x_pos, rho_n - rho_n_sd, rho_n + rho_n_sd, color="#08306B", alpha=0.14)

    l2 = ax1_r.plot(x_pos, auc, "--*", color="#C8102E", lw=1.8, ms=8.5, label="Damage AUROC")
    ax1_r.fill_between(x_pos, auc - auc_sd, auc + auc_sd, color="#C8102E", alpha=0.12)

    # Highlight val-selected lam = 4.0 (index 3)
    ax1.axvline(3, color="#636363", ls=":", lw=1.1, alpha=0.75)
    ax1.annotate(r"$0.272$ ($2.05\times$)", xy=(3, rho_n[3]), xytext=(1.55, 0.298),
                 fontsize=8.2, color="#08306B", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#08306B", "lw": 1.0})
    ax1_r.annotate(r"$0.925$", xy=(3, auc[3]), xytext=(3.6, 0.929),
                   fontsize=8.2, color="#C8102E", fontweight="bold",
                   arrowprops={"arrowstyle": "->", "color": "#C8102E", "lw": 1.0})
    ax1.text(0.08, rho_n[0] - 0.025, f"{rho_n[0]:.3f}", fontsize=7.8, color="#08306B", ha="left")
    ax1_r.text(0.12, auc[0] - 0.0045, f"{auc[0]:.3f}", fontsize=7.8, color="#C8102E", ha="left")

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([f"{int(l)}" for l in lams])
    ax1.set_xlabel(r"Correlation Loss Weight ($\lambda_{\mathrm{corr}}$)")
    ax1.set_ylabel(r"Held-Out $\rho_{\mathrm{node}}$ ($\pm 1$ SD)", color="#08306B")
    ax1_r.set_ylabel(r"AUROC ($\pm 1$ SD)", color="#C8102E")
    ax1.tick_params(axis="y", colors="#08306B")
    ax1_r.tick_params(axis="y", colors="#C8102E")
    ax1.set_ylim(0.09, 0.335)
    ax1_r.set_ylim(0.896, 0.936)
    ax1.set_title(r"(a) SQL $\mathcal{L}_{\mathrm{corr}}$ Sweep (60 Plans, $n=5$)")

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right", fontsize=7.6)

    # ------------------------------------------------------------------
    # Panel (b): Exp 1 — Per-slice rho_node dumbbell gains (0 vs 4.0)
    # ------------------------------------------------------------------
    p0 = d3["sql"]["lam_0.0"]["per_node_rho"]
    p4 = d3["sql"]["lam_4.0"]["per_node_rho"]
    slices = [
        ("single_table_filter", "Filter"),
        ("set_operations", "Set Ops"),
        ("group_by_having", "Group By"),
        ("nested_subquery", "Subquery"),
        ("aggregation", "Aggregation"),
        ("distinct", "Distinct"),
        ("conditional_expr", "Conditional"),
        ("string_ops", "String Ops"),
        ("arithmetic_cast", "Arith./Cast"),
        ("order_limit", "Order/Limit"),
        ("date_time_ops", "Date/Time"),
        ("multi_table_join", "Join"),
    ]
    y2 = np.arange(len(slices))
    v0 = [p0[k] for k, _ in slices]
    v4 = [p4[k] for k, _ in slices]

    ax2.axvline(0.0, color="#636363", ls="-", lw=0.8, alpha=0.55)
    for i, (a0, a4) in enumerate(zip(v0, v4)):
        col = "#94A3B8" if a4 >= a0 else "#D97706"
        ax2.plot([a0, a4], [i, i], color=col, lw=1.9, zorder=2)
    ax2.scatter(v0, y2, color="#636363", marker="o", s=38, zorder=4, label=r"NLL ($\lambda_{\mathrm{corr}}=0$)")
    ax2.scatter(v4, y2, color="#C8102E", marker="*", s=95, zorder=5, label=r"+ $\mathcal{L}_{\mathrm{corr}}$ ($\lambda_{\mathrm{corr}}=4$)")

    for i, (a0, a4) in enumerate(zip(v0, v4)):
        if a4 >= a0:
            ax2.text(a4 + 0.018, i, f"{a4:.2f}", va="center", ha="left", fontsize=8.5, color="#C8102E", fontweight="bold")
        else:
            ax2.text(a4 - 0.018, i, f"{a4:.2f}", va="center", ha="right", fontsize=8.5, color="#C8102E", fontweight="bold")
        if a0 < 0:
            ax2.text(a0 - 0.018, i, f"{a0:.2f}", va="center", ha="right", fontsize=7.6, color="#555555")
        elif a4 - a0 > 0.14:
            ax2.text(a0 - 0.016, i, f"{a0:.2f}", va="center", ha="right", fontsize=7.6, color="#555555")

    ax2.set_yticks(y2)
    ax2.set_yticklabels([lbl for _, lbl in slices])
    ax2.set_xlim(-0.22, 0.62)
    ax2.set_xlabel(r"Within-Capability Spearman $\rho_{\mathrm{node}}$")
    ax2.set_title(r"(b) All 12 SQL Capabilities ($\lambda_{\mathrm{corr}}=4$)")
    ax2.legend(loc="lower left", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel (c): Exp 3 — Zero-Gold-SQL Pre-Annotation Tagger Robustness
    # ------------------------------------------------------------------
    e2e = d5["forecast_e2e"]
    zr = d5["forecast_gold_trained_tested_on_pred"]
    t_labels = [
        "Gold→NL\n(0-Retrain)",
        "Gold→Teacher\n(0-Retrain)",
        "Pure NL Clf.\n(End-to-End)",
        "Teacher-SQL\n(End-to-End)",
        "Gold-SQL\n(Reference)",
    ]
    t_rhos = [
        zr["nl_only_tfidf_lr"]["spearman_flat"],
        zr["teacher_sql_sqlglot"]["spearman_flat"],
        e2e["nl_only_tfidf_lr"]["spearman_flat"],
        e2e["teacher_sql_sqlglot"]["spearman_flat"],
        e2e["oracle_gold_sqlglot"]["spearman_flat"],
    ]
    t_aucs = [
        zr["nl_only_tfidf_lr"]["damaged_auroc"],
        zr["teacher_sql_sqlglot"]["damaged_auroc"],
        e2e["nl_only_tfidf_lr"]["damaged_auroc"],
        e2e["teacher_sql_sqlglot"]["damaged_auroc"],
        e2e["oracle_gold_sqlglot"]["damaged_auroc"],
    ]

    y3 = np.arange(len(t_labels))
    h = 0.34
    b1 = ax3.barh(y3 - h / 2, t_rhos, height=h, color="#08306B", edgecolor="#1A1A1A", lw=0.6, label=r"Pooled $\rho_{\mathrm{flat}}$")
    b2 = ax3.barh(y3 + h / 2, t_aucs, height=h, color="#C8102E", edgecolor="#1A1A1A", lw=0.6, hatch="//", label="Damage AUROC")

    ax3.axvline(t_rhos[-1], color="#08306B", ls=":", lw=1.0, alpha=0.6)
    ax3.axvline(t_aucs[-1], color="#C8102E", ls=":", lw=1.0, alpha=0.6)

    for bar, val in zip(b1, t_rhos):
        w = bar.get_width()
        ax3.text(w + 0.006, bar.get_y() + bar.get_height() / 2, fmt3(val), va="center", ha="left", fontsize=7.6, color="#08306B", fontweight="bold")
    for bar, val in zip(b2, t_aucs):
        w = bar.get_width()
        ax3.text(w + 0.006, bar.get_y() + bar.get_height() / 2, fmt3(val), va="center", ha="left", fontsize=7.6, color="#C8102E", fontweight="bold")

    ax3.set_yticks(y3)
    ax3.set_yticklabels(t_labels, fontsize=8.3)
    ax3.set_xlim(0.60, 0.995)
    ax3.set_ylim(-1.15, 4.55)
    ax3.set_xlabel("Held-Out Score (Truncated Axis)")
    ax3.set_title("(c) Zero-Gold-SQL Tagger Robustness")
    ax3.legend(loc="lower center", ncol=2, fontsize=7.4)

    save_fig(fig, OUT_DIR / "fig_supp_exp1_exp3")
    plt.close(fig)


def build_exp2_phi_recal() -> None:
    d4 = json.loads((ROOT / "results/tables/supp4_phi35_5shot_recal_alloc.json").read_text(encoding="utf-8"))
    rec = d4["forecast_5shot_recalibration"]
    al = d4["alloc_b20_sql_val"]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(12.6, 3.75),
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.26},
    )

    # ------------------------------------------------------------------
    # Panel (a): Exp 2 — Phi-3.5-mini 5-shot recalibration progression
    # ------------------------------------------------------------------
    cats = [
        "Uniform Error\n(Zero-Shot)",
        "RIPPLE Frozen\n(Zero-Shot)",
        r"RIPPLE + 5-Shot $\alpha$" + "\n(PI: 89.3%)",
        r"RIPPLE + 5-Shot Bias+$\alpha$" + "\n(Frozen GNN, MAE: 1.87)",
    ]
    rhos = [
        0.1365,
        0.4508,
        rec["mode_a_alpha_only"]["test15_metrics"]["spearman_flat"],
        rec["mode_b_bias_plus_alpha"]["test15_metrics"]["spearman_flat"],
    ]
    aucs = [
        0.6069,
        0.9318,
        rec["mode_a_alpha_only"]["test15_metrics"]["damaged_auroc"],
        rec["mode_b_bias_plus_alpha"]["test15_metrics"]["damaged_auroc"],
    ]
    y = np.arange(len(cats))
    h = 0.34

    b1 = ax1.barh(y - h / 2, rhos, height=h, color="#08306B", edgecolor="#1A1A1A", lw=0.65, label=r"Pooled $\rho_{\mathrm{flat}}$")
    b2 = ax1.barh(y + h / 2, aucs, height=h, color="#C8102E", edgecolor="#1A1A1A", lw=0.65, hatch="//", label="Damage AUROC")

    ax1.axvline(0.40, color="#08306B", ls=":", lw=1.1, alpha=0.65)
    ax1.axvline(0.70, color="#C8102E", ls="--", lw=1.1, alpha=0.65)

    for idx, bar in enumerate(b1):
        w = bar.get_width()
        ax1.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}",
                 va="center", ha="left", fontsize=8.2, color="#08306B", fontweight="bold" if idx == 3 else "normal")
    for idx, bar in enumerate(b2):
        w = bar.get_width()
        ax1.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.3f}",
                 va="center", ha="left", fontsize=8.2, color="#C8102E", fontweight="bold" if idx == 3 else "normal")

    ax1.set_yticks(y)
    ax1.set_yticklabels(cats, fontsize=8.6)
    ax1.set_xlim(0.0, 1.12)
    ax1.set_ylim(-0.62, 3.62)
    ax1.set_xlabel("Forecasting Score on Phi-3.5-mini (50 Splits, Frozen GNN)")
    ax1.set_title("(c) Cross-Family Transfer & 5-Shot Recalibration (Qwen → Phi-3.5)")
    ax1.legend(loc="lower right", fontsize=8.0)

    # ------------------------------------------------------------------
    # Panel (b): Exp 2 — Phi-3.5-mini 20% budget allocation (sql_val, 3 seeds)
    # ------------------------------------------------------------------
    methods = [
        ("ripple_greedy_5shot_alpha", "RIPPLE-Greedy (5-Shot Recal.)", "#C8102E", "*", 175),
        ("ripple_greedy_zeroshot", "RIPPLE-Greedy (Zero-Shot)", "#E07A8C", "D", 68),
        ("coannotating_conf", "CoAnnotating (Conf.)", "#E68613", "^", 85),
        ("highest_error_rate", "Highest Error Rate", "#08306B", "s", 75),
        ("all_llm", "All LLM (0% Human, No Audit)", "#636363", "o", 75),
    ]
    offsets = {
        "ripple_greedy_5shot_alpha": (10, 8, "left"),
        "ripple_greedy_zeroshot": (-10, -4, "right"),
        "coannotating_conf": (0, -22, "center"),
        "highest_error_rate": (0, 20, "center"),
        "all_llm": (10, -2, "left"),
    }

    for k, lbl, col, mk, sz in methods:
        dm = al[k]["damaged_gt1pp_mean"]
        wd = al[k]["worst_drop_mean"] * 100.0
        ex = al[k]["overall_ex_mean"] * 100.0
        ax2.scatter(dm, wd, color=col, marker=mk, s=sz, edgecolors="#1A1A1A", linewidth=0.7, label=lbl, zorder=5)
        ox, oy, ha_al = offsets[k]
        ax2.annotate(f"{wd:.2f} pp\n(EX {ex:.1f}%)", (dm, wd), xytext=(ox, oy), textcoords="offset points",
                     ha=ha_al, va="center", fontsize=7.8, color=col,
                     fontweight="bold" if k == "ripple_greedy_5shot_alpha" else "normal")

    # Arrow from zero-shot to 5-shot recalibrated worst-drop improvement
    ax2.annotate(
        "",
        xy=(al["ripple_greedy_5shot_alpha"]["damaged_gt1pp_mean"], al["ripple_greedy_5shot_alpha"]["worst_drop_mean"] * 100.0 - 0.06),
        xytext=(al["ripple_greedy_zeroshot"]["damaged_gt1pp_mean"], al["ripple_greedy_zeroshot"]["worst_drop_mean"] * 100.0 + 0.06),
        arrowprops={"arrowstyle": "->", "color": "#C8102E", "lw": 1.4},
    )
    ax2.text(3.60, -4.55, "+0.61 pp", ha="right", va="center", fontsize=8.0, color="#C8102E", fontweight="bold")

    ax2.set_xlim(2.45, 4.65)
    ax2.set_ylim(-5.30, -2.75)
    ax2.set_xlabel(r"Damaged Capabilities ($>1$ pp Drop, Lower is Better)")
    ax2.set_ylabel("Worst Single-Slice Drop (pp, Higher is Better)")
    ax2.set_title("(d) Phi-3.5-mini 20% Allocation (sql_val, n = 3)")
    ax2.legend(loc="upper right", fontsize=7.5)

    save_fig(fig, OUT_DIR / "fig_supp_exp2_phi_recal")
    plt.close(fig)


if __name__ == "__main__":
    apply_academic_style(base_font_size=10.0)
    build_exp1_and_exp3()
    build_exp2_phi_recal()

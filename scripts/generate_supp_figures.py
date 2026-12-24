#!/usr/bin/env python3
"""Generate publication-grade figures for Supplementary Experiments 1 & 2
strictly following the auto-research visualization standard (plot_style.py).

- Fig 7 (Supp Exp 1): (a) Horizontal component ablation dot+errorbar plot +
                      (b) Intervention sample-efficiency learning curve (N=40..240)
- Fig 8 (Supp Exp 2): (a) Zero-shot cross-family forecasting comparison (Qwen2.5-3B vs Phi-3.5-mini) +
                      (b) Zero-shot 20% budget allocation trade-off on Phi-3.5-mini
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

def apply_academic_style(base_font_size: float = 10.5) -> None:
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "STIXGeneral", "Liberation Serif", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": base_font_size,
        "axes.titlesize": base_font_size + 1.0,
        "axes.labelsize": base_font_size,
        "xtick.labelsize": base_font_size - 1.0,
        "ytick.labelsize": base_font_size - 1.0,
        "legend.fontsize": base_font_size - 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.linestyle": "--",
        "grid.alpha": 0.30,
        "grid.color": "#999999",
        "errorbar.capsize": 2.8,
        "lines.linewidth": 1.6,
        "lines.markersize": 6.0,
        "patch.linewidth": 0.7,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })

def add_caveat_box(ax, text: str, loc=(0.02, 0.97)) -> None:
    ax.text(loc[0], loc[1], text, transform=ax.transAxes, va="top", ha="left", fontsize=8.0,
            bbox={"boxstyle": "round,pad=0.32", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.92})

def save_figure(fig, out_stem: Path, dpi: int = 300):
    pdf_p, png_p = out_stem.with_suffix(".pdf"), out_stem.with_suffix(".png")
    fig.savefig(pdf_p, bbox_inches="tight")
    fig.savefig(png_p, dpi=dpi, bbox_inches="tight")
    return pdf_p, png_p

OUT_DIR = ROOT / "results" / "figures" / "pub"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def fig7_supp1() -> None:
    d = json.loads((ROOT / "results/tables/supp1_ablations_and_sample_curve.json").read_text(encoding="utf-8"))
    abl = d["sql_arch_ablations"]
    sc = d["sql_sample_efficiency"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel (a): Horizontal Cleveland dot + ±1 SD errorbar chart (Spearman rho & AUROC)
    order = [
        ("wo_NodeEmb", "w/o Node Emb"),
        ("wo_GlobalContext", "w/o Global Context"),
        ("wo_EdgeBias", "w/o Edge-Bias"),
        ("OneLayer_GATv2", "1-Layer GATv2"),
        ("RIPPLE_Full", "RIPPLE (Full)"),
    ]
    y = np.arange(len(order))
    rhos = [abl[k]["spearman_flat"] for k, _ in order]
    rho_sd = [abl[k]["spearman_flat_std"] for k, _ in order]
    aucs = [abl[k]["damaged_auroc"] for k, _ in order]
    auc_sd = [abl[k]["damaged_auroc_std"] for k, _ in order]
    labels = [lbl for _, lbl in order]

    # Reference vertical lines at RIPPLE Full
    ax1.axvline(abl["RIPPLE_Full"]["spearman_flat"], color="#08306B", ls=":", lw=1.1, alpha=0.55)
    ax1.axvline(abl["RIPPLE_Full"]["damaged_auroc"], color="#C8102E", ls=":", lw=1.1, alpha=0.55)

    ax1.errorbar(rhos, y - 0.12, xerr=rho_sd, fmt="o", color="#08306B", markersize=6.8,
                 linewidth=1.5, capsize=3.2, label=r"Spearman $\rho$ ($\pm 1$ SD)")
    ax1.errorbar(aucs, y + 0.12, xerr=auc_sd, fmt="*", color="#C8102E", markersize=9.0,
                 linewidth=1.5, capsize=3.2, label=r"Damaged AUROC ($\pm 1$ SD)")

    for i, (r, rs, a, asd) in enumerate(zip(rhos, rho_sd, aucs, auc_sd)):
        ax1.text(r - rs - 0.005, i - 0.14, f"{r:.4f}", ha="right", va="center", fontsize=8.0, color="#08306B",
                 fontweight="bold" if i in (0, 4) else "normal")
        if i == 0:
            ax1.text(a, i + 0.30, f"{a:.4f}", ha="center", va="bottom", fontsize=8.0, color="#C8102E", fontweight="bold")
        else:
            ax1.text(a + asd + 0.005, i + 0.14, f"{a:.4f}", ha="left", va="center", fontsize=8.0, color="#C8102E",
                     fontweight="bold" if i == 4 else "normal")

    # Highlight key drops
    ax1.annotate(r"$-0.036\,\rho$, $10\times$ SD", xy=(rhos[0], 0 - 0.05), xytext=(0.688, 0.68),
                 fontsize=7.9, color="#08306B", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#08306B", "lw": 1.0})
    ax1.annotate(r"$5.3\times$ AUROC SD", xy=(aucs[1], 1 + 0.12), xytext=(0.810, 1.55),
                 fontsize=7.9, color="#C8102E", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#C8102E", "lw": 1.0})

    ax1.set_yticks(y)
    ax1.set_yticklabels(labels)
    ax1.set_xlim(0.675, 0.965)
    ax1.set_ylim(-0.75, 4.6)
    ax1.set_xlabel("Metric Score on 60 Held-Out SQL Plans (n = 5 seeds)")
    ax1.set_title("(a) RIPPLE Architecture Component Ablation")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.2)

    # Panel (b): Intervention Sample-Efficiency Curve (N=40..240) with shaded ±1 SD bands
    ns = [40, 80, 120, 180, 240]
    s_rho = np.array([sc[f"N={n}"]["spearman_flat"] for n in ns])
    s_rho_sd = np.array([sc[f"N={n}"]["spearman_flat_std"] for n in ns])
    s_auc = np.array([sc[f"N={n}"]["damaged_auroc"] for n in ns])
    s_auc_sd = np.array([sc[f"N={n}"]["damaged_auroc_std"] for n in ns])

    ax2.plot(ns, s_rho, "-o", color="#08306B", lw=2.0, markersize=6.5, label=r"Spearman $\rho$ ($\pm 1$ SD)")
    ax2.fill_between(ns, s_rho - s_rho_sd, s_rho + s_rho_sd, color="#08306B", alpha=0.14)
    ax2.plot(ns, s_auc, "--*", color="#C8102E", lw=2.0, markersize=8.5, label=r"Damaged AUROC ($\pm 1$ SD)")
    ax2.fill_between(ns, s_auc - s_auc_sd, s_auc + s_auc_sd, color="#C8102E", alpha=0.14)

    for n, r, a in zip(ns, s_rho, s_auc):
        ax2.annotate(f"{r:.3f}", (n, r), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.0, color="#08306B")
        ax2.annotate(f"{a:.3f}", (n, a), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.0, color="#C8102E")

    ax2.annotate("N=40 (1/6 plans):\n98.6% of full-240", xy=(40, s_auc[0]), xytext=(72, 0.842),
                 fontsize=8.0, color="#C8102E", fontweight="bold",
                 arrowprops={"arrowstyle": "->", "color": "#C8102E", "lw": 1.1})
    ax2.set_xticks(ns)
    ax2.set_xlim(25, 255)
    ax2.set_ylim(0.725, 0.945)
    ax2.set_xlabel("Number of Training Intervention Plans (N)")
    ax2.set_ylabel("Held-Out Metric Value (Truncated Axis)")
    ax2.set_title("(b) Intervention Sample Efficiency (SQL, n = 5 seeds)")
    ax2.legend(loc="center right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.2)

    plt.tight_layout()
    pdf_p, png_p = save_figure(fig, OUT_DIR / "fig7_supp1_ablations_and_sample_curve")
    plt.close(fig)
    print(f"[DONE] Saved {pdf_p} and {png_p}")


def fig8_supp2() -> None:
    d_phi = json.loads((ROOT / "results/tables/supp2_cross_student_phi35_mini.json").read_text(encoding="utf-8"))
    d_sql = json.loads((ROOT / "results/tables/t6_consequence_comparison_60plans.json").read_text(encoding="utf-8"))["models"]
    d_abl = json.loads((ROOT / "results/tables/t6_ablations_60plans.json").read_text(encoding="utf-8"))

    fc = d_phi["zeroshot_forecast_20plans"]
    al = d_phi["zeroshot_alloc_b20_val"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.5), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Panel (c): Grouped Horizontal Bar / Dual-Encoding Comparison (Zero-Shot Cross-Family Transfer)
    cats = ["Fair Uniform-Error\n(SQL 60-Plan Ref.)", "RIPPLE Zero-Shot\n(Phi-3.5-mini, 3.8B)", "RIPPLE In-Family\n(Qwen2.5-3B, 60 Plans)"]
    y = np.arange(len(cats))
    rhos = [
        d_abl["fair_uniform_error_baseline"]["spearman_flat"],
        fc["spearman_flat"],
        d_sql["Model_C_GNN_V2_SkillIt"]["spearman_flat"],
    ]
    aucs = [
        d_abl["fair_uniform_error_baseline"]["damaged_auroc"],
        fc["damaged_auroc"],
        d_sql["Model_C_GNN_V2_SkillIt"]["damaged_auroc"],
    ]

    h = 0.33
    b1 = ax1.barh(y - h / 2, rhos, height=h, color="#08306B", edgecolor="#1A1A1A", lw=0.7, hatch="", label=r"Spearman $\rho$")
    b2 = ax1.barh(y + h / 2, aucs, height=h, color="#C8102E", edgecolor="#1A1A1A", lw=0.7, hatch="//", label="Damaged-Node AUROC")

    ax1.axvline(0.40, color="#08306B", ls=":", lw=1.2, alpha=0.65, label=r"H1 $\rho$ Threshold (0.40)")
    ax1.axvline(0.70, color="#C8102E", ls="--", lw=1.2, alpha=0.65, label="H1 AUROC Threshold (0.70)")

    for bar in b1:
        w = bar.get_width()
        ax1.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=8.3, color="#08306B", fontweight="bold")
    for bar in b2:
        w = bar.get_width()
        ax1.text(w + 0.015, bar.get_y() + bar.get_height() / 2, f"{w:.4f}", va="center", ha="left", fontsize=8.3, color="#C8102E", fontweight="bold")

    ax1.set_yticks(y)
    ax1.set_yticklabels(cats)
    ax1.set_xlim(0.0, 1.12)
    ax1.set_ylim(-0.98, 2.65)
    ax1.set_xlabel("Forecasting Metric Value")
    ax1.set_title("(c) Zero-Shot Cross-Family Forecasting (No Retraining)")
    ax1.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.6)
    ax1.text(0.02, 0.03, "Uncalibrated Phi-3.5:\n90% PI = 44.6%, MAE = 0.036", transform=ax1.transAxes,
             va="bottom", ha="left", fontsize=7.8,
             bbox={"boxstyle": "round,pad=0.30", "facecolor": "white", "edgecolor": "#CCCCCC", "alpha": 0.95})

    # Panel (b): Zero-Shot 20% Budget Allocation on Phi-3.5-mini (Overall EX vs Damaged Nodes)
    methods = [
        ("ripple_greedy_zeroshot", "RIPPLE-Greedy (Zero-Shot)", "#C8102E", "*", 155),
        ("highest_error_rate", "Highest Error Rate", "#08306B", "s", 85),
        ("coannotating_conf", "CoAnnotating (Conf.)", "#E68613", "^", 95),
        ("all_llm", "All LLM (0% Human)", "#636363", "o", 80),
    ]
    offsets = {
        "ripple_greedy_zeroshot": (-12, 10, "right"),
        "highest_error_rate": (12, 0, "left"),
        "coannotating_conf": (12, 6, "left"),
        "all_llm": (12, 4, "left"),
    }
    for k, lbl, col, mk, sz in methods:
        dm = al[k]["damaged_nodes_mean"]
        ex = al[k]["overall_ex_mean"] * 100.0
        ex_sd = al[k]["overall_ex_std"] * 100.0
        ax2.errorbar(dm, ex, yerr=ex_sd, fmt="none", ecolor=col, elinewidth=1.3, capsize=3.0, alpha=0.75, zorder=3)
        ax2.scatter(dm, ex, color=col, marker=mk, s=sz, edgecolors="#1A1A1A", linewidth=0.7, label=lbl, zorder=5)
        ox, oy, ha_align = offsets[k]
        ax2.annotate(f"{ex:.2f}%\n({dm:.2f} dmg)", (dm, ex), xytext=(ox, oy), textcoords="offset points",
                     ha=ha_align, va="center", fontsize=8.0, color=col, fontweight="bold" if k == "ripple_greedy_zeroshot" else "normal")

    # Highlight -1.00 damaged node reduction vs Highest Error Rate
    ax2.annotate("", xy=(al["ripple_greedy_zeroshot"]["damaged_nodes_mean"] + 0.08, al["ripple_greedy_zeroshot"]["overall_ex_mean"] * 100.0),
                 xytext=(al["highest_error_rate"]["damaged_nodes_mean"] - 0.08, al["highest_error_rate"]["overall_ex_mean"] * 100.0),
                 arrowprops={"arrowstyle": "->", "color": "#C8102E", "lw": 1.3, "ls": "--"})
    ax2.text(4.50, 40.22, r"$-1.00$ damaged node", ha="center", va="top", fontsize=8.0, color="#C8102E", fontweight="bold")

    ax2.set_xlim(2.95, 5.75)
    ax2.set_ylim(39.0, 42.6)
    ax2.set_xlabel("Damaged Capability Nodes (out of 12, Lower is Better)")
    ax2.set_ylabel("Validation Overall EX (%, ±1 SD)")
    ax2.set_title("(d) Zero-Shot 20% Budget Allocation on Phi-3.5-mini (n = 3)")
    ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=7.8)
    add_caveat_box(ax2, "Better = Top-Left\n(Higher EX, Fewer Damaged)", loc=(0.03, 0.22))

    plt.tight_layout()
    pdf_p, png_p = save_figure(fig, OUT_DIR / "fig8_supp2_cross_student_phi35")
    plt.close(fig)
    print(f"[DONE] Saved {pdf_p} and {png_p}")


if __name__ == "__main__":
    apply_academic_style(base_font_size=10.5)
    fig7_supp1()
    fig8_supp2()

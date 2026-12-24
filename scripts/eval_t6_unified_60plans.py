#!/usr/bin/env python3
"""Compute unified 60/60 held-out plan T6 consequence forecasting metrics on CPU.

Strictly read-only with respect to frozen checkpoints and locked sql_test.jsonl.
Produces:
- results/tables/t6_consequence_comparison_60plans.json
- results/tables/t6_ablations_60plans.json
And updates paper/acl2027/figures/fig3_exp3_t6_consequence_models.pdf (and results/figures/pub/fig3_*).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS
from src.consequence.models import ModelALinearSurrogate, ModelBAdditiveDecomposed
from scripts.run_t6_consequence_models import (
    eval_predictions,
    load_graph_adj,
    load_sampled_error_profile,
    load_t5_dataset,
    predict_gnn,
    train_gnn,
)


def within_node_spearman(mu: np.ndarray, y_true: np.ndarray) -> float:
    vals = []
    for v in range(y_true.shape[1]):
        if np.std(y_true[:, v]) > 1e-8 and np.std(mu[:, v]) > 1e-8:
            r = spearmanr(mu[:, v], y_true[:, v]).statistic
            if not np.isnan(r):
                vals.append(float(r))
    return round(float(np.mean(vals)), 4)


def run_fair_uniform(Xu_tr: np.ndarray, Y_tr: np.ndarray, Xu_va: np.ndarray, Y_va: np.ndarray, Xu_ho: np.ndarray, Y_ho: np.ndarray):
    reg = Ridge(alpha=10.0)
    reg.fit(Xu_tr.reshape(-1, Xu_tr.shape[-1]), Y_tr.reshape(-1))
    pred_tr = reg.predict(Xu_tr.reshape(-1, Xu_tr.shape[-1])).reshape(Y_tr.shape)
    res_std = np.maximum(1e-3, np.std(Y_tr - pred_tr, axis=0))
    pred_va = reg.predict(Xu_va.reshape(-1, Xu_va.shape[-1])).reshape(Y_va.shape)
    sig_va = np.tile(res_std[None, :], (len(Y_va), 1))
    z = np.abs(Y_va - pred_va) / np.maximum(1e-6, sig_va)
    cal = max(0.25, float(np.quantile(z, 0.90)) / 1.64485)
    mu_ho = reg.predict(Xu_ho.reshape(-1, Xu_ho.shape[-1])).reshape(Y_ho.shape)
    sig_ho = np.tile(res_std[None, :] * cal, (len(Y_ho), 1))
    return eval_predictions(mu_ho, sig_ho, Y_ho), mu_ho


def main() -> None:
    seeds = [42, 43, 44, 45, 46]
    init_d = json.loads((ROOT / "experiments/m1_init_mastery_qwen25_3b_val/summary.json").read_text())
    init_m = np.array([init_d["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)

    err_rate, err_types = load_sampled_error_profile(
        ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/error_profile/estimated_profile_m25.json"
    )
    adj_v1 = load_graph_adj(ROOT / "data/processed/sql_capability_graph_v1_structural.json")
    adj_v2 = load_graph_adj(ROOT / "data/processed/sql_capability_graph_v2_skillit.json")

    ds = load_t5_dataset(
        ROOT / "experiments/interventions/t5_plans_index.json",
        ROOT / "experiments/interventions/evals",
        init_m, err_rate, err_types, uniform_error=False,
    )
    ds_u = load_t5_dataset(
        ROOT / "experiments/interventions/t5_plans_index.json",
        ROOT / "experiments/interventions/evals",
        init_m, err_rate, err_types, uniform_error=True,
    )

    X_all, Y_all = ds["train"]["X"], ds["train"]["Y"]
    Xu_all = ds_u["train"]["X"]
    n_tr = int(0.83 * len(X_all))
    X_tr, Y_tr, X_va, Y_va = X_all[:n_tr], Y_all[:n_tr], X_all[n_tr:], Y_all[n_tr:]
    Xu_tr, Xu_va = Xu_all[:n_tr], Xu_all[n_tr:]

    X_ho = np.concatenate([ds["held_out_combo"]["X"], ds["held_out_budget"]["X"]], axis=0)
    Y_ho = np.concatenate([ds["held_out_combo"]["Y"], ds["held_out_budget"]["Y"]], axis=0)
    Xu_ho = np.concatenate([ds_u["held_out_combo"]["X"], ds_u["held_out_budget"]["X"]], axis=0)
    assert len(X_ho) == 60, f"Expected 60 held-out plans, got {len(X_ho)}"

    results: Dict[str, Dict] = {}

    # 1. Fair Uniform-Error Baseline
    fair_m, mu_fair = run_fair_uniform(Xu_tr, Y_tr, Xu_va, Y_va, Xu_ho, Y_ho)
    results["Fair_UniformError"] = fair_m

    # 2. Model A: Linear
    ma = ModelALinearSurrogate(alpha=10.0)
    ma.fit(X_tr, Y_tr)
    ma.calibrate(X_va, Y_va)
    mu_a, sig_a = ma.predict(X_ho)
    results["Model_A_Linear"] = eval_predictions(mu_a, sig_a, Y_ho)

    # 3. Model B: Additive V1 & V2
    for gname, adj in [("V1_Structural", adj_v1), ("V2_SkillIt", adj_v2)]:
        mb = ModelBAdditiveDecomposed(adj=adj, alpha=5.0)
        mb.fit(X_tr, Y_tr)
        mb.calibrate(X_va, Y_va)
        results[f"Model_B_Additive_{gname}"] = eval_predictions(*mb.predict(X_ho), Y_ho)

    # 4. Model C: RIPPLE GNN V1 & V2 (5 seeds)
    mu_c_v2_seeds = []
    for gname, adj in [("V1_Structural", adj_v1), ("V2_SkillIt", adj_v2)]:
        seed_ms = []
        for s in seeds:
            gnn = train_gnn(X_tr, Y_tr, X_va, Y_va, adj, seed=s)
            mu_h, sig_h = predict_gnn(gnn, X_ho, adj)
            seed_ms.append(eval_predictions(mu_h, sig_h, Y_ho))
            if gname == "V2_SkillIt":
                mu_c_v2_seeds.append(mu_h)
        agg = {k: round(float(np.mean([m[k] for m in seed_ms])), 4) for k in seed_ms[0]}
        for k in ("spearman_flat", "spearman_per_plan", "damaged_auroc", "pi90_coverage", "mae"):
            agg[f"{k}_std"] = round(float(np.std([m[k] for m in seed_ms])), 4)
        results[f"Model_C_GNN_{gname}"] = agg

    # 5. m in {10, 25, 50} ablation on all 60 plans (5 seeds)
    m_ablation = {}
    for m_val in (10, 25, 50):
        er, et = load_sampled_error_profile(
            ROOT / f"experiments/teacher/t3_full_pool_qwen25_7b/error_profile/estimated_profile_m{m_val}.json"
        )
        dsm = load_t5_dataset(
            ROOT / "experiments/interventions/t5_plans_index.json",
            ROOT / "experiments/interventions/evals",
            init_m, er, et, uniform_error=False,
        )
        Xm_all, Ym_all = dsm["train"]["X"], dsm["train"]["Y"]
        Xm_ho = np.concatenate([dsm["held_out_combo"]["X"], dsm["held_out_budget"]["X"]], axis=0)
        Ym_ho = np.concatenate([dsm["held_out_combo"]["Y"], dsm["held_out_budget"]["Y"]], axis=0)
        sms = []
        for s in seeds:
            gnn = train_gnn(Xm_all[:n_tr], Ym_all[:n_tr], Xm_all[n_tr:], Ym_all[n_tr:], adj_v2, seed=s)
            sms.append(eval_predictions(*predict_gnn(gnn, Xm_ho, adj_v2), Ym_ho))
        m_ablation[f"m={m_val}"] = {
            "spearman_flat": round(float(np.mean([x["spearman_flat"] for x in sms])), 4),
            "spearman_flat_std": round(float(np.std([x["spearman_flat"] for x in sms])), 4),
            "damaged_auroc": round(float(np.mean([x["damaged_auroc"] for x in sms])), 4),
            "damaged_auroc_std": round(float(np.std([x["damaged_auroc"] for x in sms])), 4),
            "pi90_coverage": round(float(np.mean([x["pi90_coverage"] for x in sms])), 4),
            "mae": round(float(np.mean([x["mae"] for x in sms])), 4),
        }

    # Within-node Spearman across 60 plans
    wn_c = round(float(np.mean([within_node_spearman(mu_h, Y_ho) for mu_h in mu_c_v2_seeds])), 4)
    abl_out = {
        "n_held_out_plans": 60,
        "m_ablation_model_c_v2": m_ablation,
        "fair_uniform_error_baseline": fair_m,
        "within_node_spearman": {
            "fair_uniform_error": within_node_spearman(mu_fair, Y_ho),
            "model_a_linear": within_node_spearman(mu_a, Y_ho),
            "model_c_gnn_v2": wn_c,
        },
    }

    p_cmp = ROOT / "results/tables/t6_consequence_comparison_60plans.json"
    p_abl = ROOT / "results/tables/t6_ablations_60plans.json"
    p_cmp.write_text(json.dumps({"n_held_out_plans": 60, "models": results}, indent=2), encoding="utf-8")
    p_abl.write_text(json.dumps(abl_out, indent=2), encoding="utf-8")
    print("Saved:", p_cmp, p_abl)
    print(json.dumps(results, indent=2))
    print(json.dumps(abl_out, indent=2))

    # Regenerate Fig 3 cleanly with unified 60/60 SQL + ScienceQA numbers
    sqa_cmp = json.loads((ROOT / "results/tables/t8_scienceqa_consequence_comparison.json").read_text())
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["DejaVu Serif", "Times New Roman"],
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "font.size": 9.5,
    })

    models_plot = [
        ("Fair Uniform-Error", results["Fair_UniformError"]["spearman_flat"], sqa_cmp["Fair_UniformError"]["spearman_flat"],
         results["Fair_UniformError"]["damaged_auroc"], sqa_cmp["Fair_UniformError"]["damaged_auroc"]),
        ("Model B: Additive", results["Model_B_Additive_V1_Structural"]["spearman_flat"], sqa_cmp["Model_B_Additive"]["spearman_flat"],
         results["Model_B_Additive_V1_Structural"]["damaged_auroc"], sqa_cmp["Model_B_Additive"]["damaged_auroc"]),
        ("Model A: Linear", results["Model_A_Linear"]["spearman_flat"], sqa_cmp["Model_A_Linear"]["spearman_flat"],
         results["Model_A_Linear"]["damaged_auroc"], sqa_cmp["Model_A_Linear"]["damaged_auroc"]),
        ("RIPPLE (GNN, Ours)", results["Model_C_GNN_V2_SkillIt"]["spearman_flat"], sqa_cmp["Model_C_GNN"]["spearman_flat"],
         results["Model_C_GNN_V1_Structural"]["damaged_auroc"], sqa_cmp["Model_C_GNN"]["damaged_auroc"]),
    ]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 4.3), gridspec_kw={"width_ratios": [1.25, 1.25, 0.95]})
    y = np.arange(len(models_plot))
    lbls = [m[0] for m in models_plot]

    for i, (_, s_sql, s_sqa, _, _) in enumerate(models_plot):
        ax1.plot([s_sql, s_sqa], [i, i], color="#AAAAAA", linewidth=2.0, zorder=2)
    ax1.scatter([m[1] for m in models_plot], y, color="#08306B", s=75, marker="o", label="Text-to-SQL (60 held-out plans)", zorder=4)
    ax1.scatter([m[2] for m in models_plot], y, color="#C8102E", s=85, marker="D", label="ScienceQA (12 held-out plans)", zorder=4)
    ax1.axvline(0.40, color="#1B8A2F", linestyle=":", linewidth=1.4, label="H1 Threshold (0.40)")
    for i, (_, s_sql, s_sqa, _, _) in enumerate(models_plot):
        ax1.annotate(f"{s_sql:.3f}", (s_sql, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.2, color="#08306B", fontweight="bold" if i == 3 else "normal")
        ax1.annotate(f"{s_sqa:.3f}", (s_sqa, i), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.2, color="#C8102E", fontweight="bold" if i == 3 else "normal")
    ax1.set_yticks(y)
    ax1.set_yticklabels(lbls)
    ax1.set_xlim(-0.02, 0.94)
    ax1.set_ylim(-0.55, 3.65)
    ax1.set_xlabel("Spearman Rank Correlation (ρ)")
    ax1.set_title("(a) Consequence Ranking (Spearman ρ)")
    ax1.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    for i, (_, _, _, a_sql, a_sqa) in enumerate(models_plot):
        ax2.plot([a_sql, a_sqa], [i, i], color="#AAAAAA", linewidth=2.0, zorder=2)
    ax2.scatter([m[3] for m in models_plot], y, color="#08306B", s=75, marker="o", label="Text-to-SQL", zorder=4)
    ax2.scatter([m[4] for m in models_plot], y, color="#C8102E", s=85, marker="D", label="ScienceQA", zorder=4)
    ax2.axvline(0.70, color="#1B8A2F", linestyle=":", linewidth=1.4, label="H1 Threshold (0.70)")
    for i, (_, _, _, a_sql, a_sqa) in enumerate(models_plot):
        ax2.annotate(f"{a_sql:.3f}", (a_sql, i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.2, color="#08306B", fontweight="bold" if i == 3 else "normal")
        ax2.annotate(f"{a_sqa:.3f}", (a_sqa, i), xytext=(0, -15), textcoords="offset points", ha="center", fontsize=8.2, color="#C8102E", fontweight="bold" if i == 3 else "normal")
    ax2.set_yticks(y)
    ax2.set_yticklabels([])
    ax2.set_xlim(0.45, 0.99)
    ax2.set_ylim(-0.55, 3.65)
    ax2.set_xlabel("Damaged-Node Detection AUROC")
    ax2.set_title("(b) Damaged-Node Detection (AUROC)")
    ax2.legend(loc="lower right", fontsize=7.8, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    ms = [10, 25, 50]
    m_sp = [m_ablation[f"m={m}"]["spearman_flat"] for m in ms]
    m_au = [m_ablation[f"m={m}"]["damaged_auroc"] for m in ms]
    ax3.plot(ms, m_sp, "-o", color="#08306B", linewidth=2.0, markersize=6.5, label="Spearman ρ")
    ax3.plot(ms, m_au, "--*", color="#C8102E", linewidth=2.0, markersize=8.5, label="Damaged AUROC")
    for m, s, a in zip(ms, m_sp, m_au):
        ax3.annotate(f"{s:.4f}", (m, s), xytext=(0, -14), textcoords="offset points", ha="center", fontsize=8.0, color="#08306B")
        ax3.annotate(f"{a:.4f}", (m, a), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8.0, color="#C8102E")
    ax3.set_xticks(ms)
    ax3.set_xlim(5, 55)
    ax3.set_ylim(0.72, 0.96)
    ax3.set_xlabel("Sample Size per Node (m)")
    ax3.set_ylabel("Metric Value (Truncated Axis)")
    ax3.set_title("(c) RIPPLE Sensitivity to m (SQL)")
    ax3.legend(loc="center right", fontsize=8.0, frameon=True, facecolor="white", edgecolor="#DDDDDD")

    plt.tight_layout()
    for out_pdf in (
        ROOT / "paper/acl2027/figures/fig3_exp3_t6_consequence_models.pdf",
        ROOT / "results/figures/pub/fig3_exp3_t6_consequence_models.pdf",
    ):
        fig.savefig(out_pdf, bbox_inches="tight", dpi=300)
    fig.savefig(ROOT / "results/figures/pub/fig3_exp3_t6_consequence_models.png", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("Updated Fig 3 PDF and PNG.")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Read-only CPU paired plan-level cluster bootstrap and Wilcoxon significance tests for H1.

Evaluates:
1. Text-to-SQL (60 held-out plans, 720 plan-node pairs, 5 GNN seeds):
   - RIPPLE GNN (V1 & V2) vs. Fair Uniform-Error
   - RIPPLE GNN (V2) vs. Model A Linear
2. ScienceQA (12 held-out plans, 144 plan-node pairs, 5 GNN seeds):
   - RIPPLE GNN (V1) vs. Fair Uniform-Error
   - RIPPLE GNN (V1) vs. Model A Linear

Strictly read-only on archived intervention evaluations; never touches locked sql_test.jsonl.
Outputs: results/tables/h1_significance_tests.json
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.stats import spearmanr, wilcoxon
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS
from src.consequence.models import ModelALinearSurrogate, build_node_features
from scripts.run_t6_consequence_models import (
    eval_predictions,
    load_graph_adj,
    load_sampled_error_profile,
    load_t5_dataset,
    predict_gnn,
    train_gnn,
)
from scripts.run_t8_scienceqa_experiments import (
    SQA_DATA,
    SQA_ROOT,
    SQA_TOPICS,
    load_sqa_adj,
    load_sqa_topic_vec,
)


def per_plan_spearman(mu: np.ndarray, y: np.ndarray) -> np.ndarray:
    vals = []
    for i in range(len(y)):
        r = spearmanr(mu[i], y[i]).statistic
        vals.append(0.0 if np.isnan(r) else float(r))
    return np.array(vals, dtype=np.float64)


def paired_cluster_bootstrap(
    mu_a: np.ndarray,
    mu_b: np.ndarray,
    y: np.ndarray,
    n_boot: int = 10000,
    seed: int = 20261202,
) -> Dict[str, Dict[str, float]]:
    """Plan-level paired cluster bootstrap for delta(A - B) on rho_flat, rho_plan, and AUROC."""
    rng = np.random.default_rng(seed)
    n_plans = len(y)

    # Observed differences
    obs_rho_a = float(spearmanr(mu_a.reshape(-1), y.reshape(-1)).statistic)
    obs_rho_b = float(spearmanr(mu_b.reshape(-1), y.reshape(-1)).statistic)
    obs_drho = obs_rho_a - obs_rho_b

    pp_a = per_plan_spearman(mu_a, y)
    pp_b = per_plan_spearman(mu_b, y)
    obs_dplan = float(np.mean(pp_a - pp_b))

    yb = (y.reshape(-1) < 0.0).astype(np.int32)
    obs_auc_a = float(roc_auc_score(yb, -mu_a.reshape(-1)))
    obs_auc_b = float(roc_auc_score(yb, -mu_b.reshape(-1)))
    obs_dauc = obs_auc_a - obs_auc_b

    drhos = np.empty(n_boot, dtype=np.float64)
    dplans = np.empty(n_boot, dtype=np.float64)
    daucs = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = rng.integers(0, n_plans, size=n_plans)
        ya = y[idx].reshape(-1)
        ma = mu_a[idx].reshape(-1)
        mb = mu_b[idx].reshape(-1)
        ra = spearmanr(ma, ya).statistic
        rb = spearmanr(mb, ya).statistic
        drhos[b] = (0.0 if np.isnan(ra) else ra) - (0.0 if np.isnan(rb) else rb)
        dplans[b] = float(np.mean(pp_a[idx] - pp_b[idx]))
        ybin = (ya < 0.0).astype(np.int32)
        if 0 < ybin.sum() < len(ybin):
            daucs[b] = float(roc_auc_score(ybin, -ma) - roc_auc_score(ybin, -mb))
        else:
            daucs[b] = np.nan

    daucs_valid = daucs[~np.isnan(daucs)]

    def _summarize(obs: float, arr: np.ndarray) -> Dict[str, float]:
        # Two-sided bootstrap p-value with +1 smoothing
        p_two = float(2.0 * min(np.mean(arr <= 0.0), np.mean(arr >= 0.0)))
        p_two = min(1.0, max(p_two, 1.0 / (len(arr) + 1.0)))
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return {
            "delta": round(float(obs), 4),
            "ci95_low": round(float(lo), 4),
            "ci95_high": round(float(hi), 4),
            "p_boot_two_sided": round(float(p_two), 6),
            "frac_positive": round(float(np.mean(arr > 0.0)), 6),
        }

    # Paired Wilcoxon signed-rank on per-plan Spearman
    w_stat, w_p = wilcoxon(pp_a, pp_b, alternative="two-sided", zero_method="wilcox")

    return {
        "rho_flat": _summarize(obs_drho, drhos),
        "rho_plan": {
            **_summarize(obs_dplan, dplans),
            "wilcoxon_stat": round(float(w_stat), 4),
            "wilcoxon_p_two_sided": float(f"{w_p:.3e}"),
        },
        "auroc": _summarize(obs_dauc, daucs_valid),
    }


def eval_sql_h1() -> Dict:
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
    Xu_tr = Xu_all[:n_tr]
    X_ho = np.concatenate([ds["held_out_combo"]["X"], ds["held_out_budget"]["X"]], axis=0)
    Y_ho = np.concatenate([ds["held_out_combo"]["Y"], ds["held_out_budget"]["Y"]], axis=0)
    Xu_ho = np.concatenate([ds_u["held_out_combo"]["X"], ds_u["held_out_budget"]["X"]], axis=0)
    assert len(X_ho) == 60

    reg_u = Ridge(alpha=10.0).fit(Xu_tr.reshape(-1, Xu_tr.shape[-1]), Y_tr.reshape(-1))
    mu_u = reg_u.predict(Xu_ho.reshape(-1, Xu_ho.shape[-1])).reshape(Y_ho.shape)

    ma = ModelALinearSurrogate(alpha=10.0)
    ma.fit(X_tr, Y_tr)
    ma.calibrate(X_va, Y_va)
    mu_a, _ = ma.predict(X_ho)

    preds_v1, preds_v2 = [], []
    for s in seeds:
        g1 = train_gnn(X_tr, Y_tr, X_va, Y_va, adj_v1, seed=s)
        preds_v1.append(predict_gnn(g1, X_ho, adj_v1)[0])
        g2 = train_gnn(X_tr, Y_tr, X_va, Y_va, adj_v2, seed=s)
        preds_v2.append(predict_gnn(g2, X_ho, adj_v2)[0])

    mu_v1 = np.mean(preds_v1, axis=0)
    mu_v2 = np.mean(preds_v2, axis=0)

    return {
        "n_plans": 60,
        "n_plan_node_pairs": int(Y_ho.size),
        "n_bootstrap": 10000,
        "RIPPLE_V2_vs_Uniform": paired_cluster_bootstrap(mu_v2, mu_u, Y_ho),
        "RIPPLE_V1_vs_Uniform": paired_cluster_bootstrap(mu_v1, mu_u, Y_ho),
        "RIPPLE_V2_vs_Linear": paired_cluster_bootstrap(mu_v2, mu_a, Y_ho),
    }


def eval_scienceqa_h1() -> Dict:
    # Reproduce exact split & plans from run_t8_scienceqa_experiments.py (read-only)
    train_recs = [json.loads(l) for l in (SQA_DATA / "sqa_train_noimg.jsonl").read_text().splitlines() if l.strip()]
    t_preds = {r["id"]: r for r in (json.loads(l) for l in (SQA_ROOT / "teacher_full_train/predictions.jsonl").read_text().splitlines() if l.strip())}
    usable = [r for r in train_recs if r["id"] in t_preds and r["topic"] in SQA_TOPICS]
    by_topic = defaultdict(list)
    for r in usable:
        by_topic[r["topic"]].append(r)

    init_vec = load_sqa_topic_vec(SQA_ROOT / "student_init_val/summary.json")
    est_prof = json.loads((SQA_ROOT / "error_profile/estimated_profile_m25.json").read_text())
    err_rate = np.array([float(est_prof[t]) for t in SQA_TOPICS], dtype=np.float32)
    err_types = np.zeros((len(SQA_TOPICS), 1), dtype=np.float32)
    adj = load_sqa_adj()

    rng = random.Random(20261124)
    for t in SQA_TOPICS:
        cands = list(by_topic[t])
        rng.shuffle(cands)

    int_dir = SQA_ROOT / "interventions"
    held_out_budgets = [0.10, 0.30, 0.50]
    train_budgets = [0.20, 0.40, 0.60, 0.80, 1.0]
    sqa_plans = []
    for i in range(60):
        is_ho = i >= 48
        b = held_out_budgets[(i - 48) % 3] if is_ho else train_budgets[i % len(train_budgets)]
        k_t = max(0, min(len(SQA_TOPICS), int(round((1.0 - b) * len(SQA_TOPICS)))))
        t_nodes = set(rng.sample(SQA_TOPICS, k_t))
        hc = np.zeros(len(SQA_TOPICS), dtype=np.float32)
        tc = np.zeros(len(SQA_TOPICS), dtype=np.float32)
        for ti, t in enumerate(SQA_TOPICS):
            cands = list(by_topic[t])
            rng.shuffle(cands)
            sub = cands[:45]
            if t in t_nodes:
                tc[ti] += len(sub)
            else:
                hc[ti] += len(sub)
        sqa_plans.append({"plan_id": f"sqa_plan_{i:02d}", "split": "held_out" if is_ho else "train", "hc": hc, "tc": tc})

    X_tr_l, Y_tr_l, X_ho_l, Y_ho_l, Xu_tr_l, Xu_ho_l = [], [], [], [], [], []
    for p in sqa_plans:
        vecs = [
            load_sqa_topic_vec(int_dir / f"evals/{p['plan_id']}_s{s}/summary.json")
            for s in [42, 43]
            if (int_dir / f"evals/{p['plan_id']}_s{s}/summary.json").exists()
        ]
        y = np.stack(vecs).mean(axis=0) - init_vec
        x = build_node_features(init_vec, p["hc"], p["tc"], err_rate, err_types, False)
        xu = build_node_features(init_vec, p["hc"], p["tc"], err_rate, err_types, True)
        if p["split"] == "train":
            X_tr_l.append(x); Y_tr_l.append(y); Xu_tr_l.append(xu)
        else:
            X_ho_l.append(x); Y_ho_l.append(y); Xu_ho_l.append(xu)

    X_tr, Y_tr = np.stack(X_tr_l), np.stack(Y_tr_l)
    X_ho, Y_ho = np.stack(X_ho_l), np.stack(Y_ho_l)
    Xu_tr, Xu_ho = np.stack(Xu_tr_l), np.stack(Xu_ho_l)
    n_t = int(0.8 * len(X_tr))

    reg_u = Ridge(alpha=10.0).fit(Xu_tr[:n_t].reshape(-1, Xu_tr.shape[-1]), Y_tr[:n_t].reshape(-1))
    mu_u = reg_u.predict(Xu_ho.reshape(-1, Xu_ho.shape[-1])).reshape(Y_ho.shape)

    ma = ModelALinearSurrogate(alpha=10.0)
    ma.fit(X_tr[:n_t], Y_tr[:n_t])
    ma.calibrate(X_tr[n_t:], Y_tr[n_t:])
    mu_a, _ = ma.predict(X_ho)

    preds_gnn = []
    for s in [42, 43, 44, 45, 46]:
        g = train_gnn(X_tr[:n_t], Y_tr[:n_t], X_tr[n_t:], Y_tr[n_t:], adj, seed=s)
        preds_gnn.append(predict_gnn(g, X_ho, adj)[0])
    mu_g = np.mean(preds_gnn, axis=0)

    # Sanity check against archived ScienceQA numbers
    m_u = eval_predictions(mu_u, np.full_like(mu_u, 0.02), Y_ho)
    m_a = eval_predictions(mu_a, np.full_like(mu_a, 0.02), Y_ho)
    m_g = eval_predictions(mu_g, np.full_like(mu_g, 0.02), Y_ho)

    return {
        "n_plans": int(len(Y_ho)),
        "n_plan_node_pairs": int(Y_ho.size),
        "n_bootstrap": 10000,
        "reproduced_check": {
            "Uniform_rho_auc": [m_u["spearman_flat"], m_u["damaged_auroc"]],
            "Linear_rho_auc": [m_a["spearman_flat"], m_a["damaged_auroc"]],
            "RIPPLE_V1_ens_rho_auc": [m_g["spearman_flat"], m_g["damaged_auroc"]],
        },
        "RIPPLE_V1_vs_Uniform": paired_cluster_bootstrap(mu_g, mu_u, Y_ho),
        "RIPPLE_V1_vs_Linear": paired_cluster_bootstrap(mu_g, mu_a, Y_ho),
    }


def main() -> None:
    out = {
        "description": "Paired plan-level cluster bootstrap (10,000 resamples) and Wilcoxon signed-rank tests for H1 (read-only CPU).",
        "sql_60plans": eval_sql_h1(),
        "scienceqa_12plans": eval_scienceqa_h1(),
    }
    p = ROOT / "results/tables/h1_significance_tests.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved {p}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

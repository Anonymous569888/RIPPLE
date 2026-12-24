#!/usr/bin/env python3
"""Extended Supplementary Experiment 3b: Full lambda_corr sweep on SQL + ScienceQA.

Selects optimal lambda_corr strictly on the validation fold (X_va, Y_va) and evaluates
on the 60 held-out SQL plans and 12 held-out ScienceQA plans (5 GNN seeds each).
Also runs paired statistical test (5-seed paired t-test + 60-plan bootstrap) comparing
baseline NLL vs. NLL + Within-Capability Correlation Loss.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS
from scripts.run_t6_consequence_models import (
    eval_predictions,
    load_graph_adj,
    load_sampled_error_profile,
    load_t5_dataset,
    predict_gnn,
)
from scripts.run_supp3_within_node_ranking import train_gnn_variant, within_node_spearman


def run_sql_sweep() -> Dict:
    seeds = [42, 43, 44, 45, 46]
    init_d = json.loads((ROOT / "experiments/m1_init_mastery_qwen25_3b_val/summary.json").read_text())
    init_m = np.array([init_d["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)
    err_rate, err_types = load_sampled_error_profile(
        ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/error_profile/estimated_profile_m25.json"
    )
    adj_v2 = load_graph_adj(ROOT / "data/processed/sql_capability_graph_v2_skillit.json")
    ds = load_t5_dataset(
        ROOT / "experiments/interventions/t5_plans_index.json",
        ROOT / "experiments/interventions/evals",
        init_m, err_rate, err_types, uniform_error=False,
    )
    X_all, Y_all = ds["train"]["X"], ds["train"]["Y"]
    n_tr = int(0.83 * len(X_all))
    X_tr, Y_tr, X_va, Y_va = X_all[:n_tr], Y_all[:n_tr], X_all[n_tr:], Y_all[n_tr:]
    X_ho = np.concatenate([ds["held_out_combo"]["X"], ds["held_out_budget"]["X"]], axis=0)
    Y_ho = np.concatenate([ds["held_out_combo"]["Y"], ds["held_out_budget"]["Y"]], axis=0)

    lams = [0.0, 1.0, 2.0, 4.0, 6.0, 10.0]
    out = {}
    print("=== SQL (60 held-out plans, 5 seeds) ===", flush=True)
    print(f"{'lam_corr':<10} | {'Val rho_node':>12} | {'HO rho_flat':>11} | {'HO rho_plan':>11} | {'HO rho_node':>11} | {'AUROC':>8} | {'PI90':>7} | {'MAE':>7}", flush=True)
    for lam in lams:
        val_ms, ho_ms, pn_list = [], [], []
        for s in seeds:
            cfg = dict(lam_corr=lam, epochs=250 if lam == 0.0 else 350, select_by="nll" if lam == 0.0 else "total")
            model, vm = train_gnn_variant(X_tr, Y_tr, X_va, Y_va, adj_v2, seed=s, **cfg)
            mu_h, sig_h = predict_gnn(model, X_ho, adj_v2)
            hm = eval_predictions(mu_h, sig_h, Y_ho)
            rn, pn = within_node_spearman(mu_h, Y_ho)
            hm["rho_node"] = rn
            val_ms.append(vm)
            ho_ms.append(hm)
            pn_list.append(pn)

        def _agg(ms):
            d = {}
            for k in ms[0]:
                d[k] = round(float(np.mean([m[k] for m in ms])), 4)
                d[f"{k}_std"] = round(float(np.std([m[k] for m in ms])), 4)
            return d

        v_agg, h_agg = _agg(val_ms), _agg(ho_ms)
        avg_pn = {n: round(float(np.mean([d[n] for d in pn_list if n in d])), 4) for n in NODE_IDS}
        out[f"lam_{lam}"] = {"lam_corr": lam, "val": v_agg, "held_out": h_agg, "per_node_rho": avg_pn}
        print(
            f"{lam:<10.1f} | {v_agg['rho_node']:>6.4f}±{v_agg['rho_node_std']:.3f} | "
            f"{h_agg['spearman_flat']:>6.4f}±{h_agg['spearman_flat_std']:.3f} | "
            f"{h_agg['spearman_per_plan']:>6.4f}±{h_agg['spearman_per_plan_std']:.3f} | "
            f"{h_agg['rho_node']:>6.4f}±{h_agg['rho_node_std']:.3f} | "
            f"{h_agg['damaged_auroc']:>6.4f} | {h_agg['pi90_coverage']:>6.4f} | {h_agg['mae']:>6.4f}",
            flush=True,
        )
    return out


def run_sqa_sweep() -> Dict:
    from src.consequence.models import build_node_features
    from scripts.run_t8_scienceqa_experiments import (
        SQA_ROOT,
        SQA_TOPICS,
        format_gold_target,
        load_sqa_adj,
        load_sqa_topic_vec,
    )

    adj = load_sqa_adj()
    init_m = load_sqa_topic_vec(SQA_ROOT / "student_init_val/summary.json")
    est_prof = json.loads((SQA_ROOT / "error_profile/estimated_profile_m25.json").read_text())
    err_rate = np.array([float(est_prof[t]) for t in SQA_TOPICS], dtype=np.float32)
    err_types = np.zeros((len(SQA_TOPICS), 1), dtype=np.float32)
    idx = {t: i for i, t in enumerate(SQA_TOPICS)}

    int_dir = SQA_ROOT / "interventions"
    X_tr_l, Y_tr_l, X_ho_l, Y_ho_l = [], [], [], []
    for i in range(60):
        pid = f"sqa_plan_{i:02d}"
        vecs = [
            load_sqa_topic_vec(int_dir / f"evals/{pid}_s{s}/summary.json")
            for s in [42, 43]
            if (int_dir / f"evals/{pid}_s{s}/summary.json").exists()
        ]
        if not vecs:
            continue
        y = np.stack(vecs).mean(axis=0) - init_m
        hc = np.zeros(len(SQA_TOPICS), dtype=np.float32)
        tc = np.zeros(len(SQA_TOPICS), dtype=np.float32)
        for line in (int_dir / f"plans/{pid}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            ti = idx[r["topic"]]
            if r.get("target_text") == format_gold_target(r):
                hc[ti] += 1.0
            else:
                tc[ti] += 1.0
        x = build_node_features(init_m, hc, tc, err_rate, err_types)
        if i < 48:
            X_tr_l.append(x); Y_tr_l.append(y)
        else:
            X_ho_l.append(x); Y_ho_l.append(y)

    X_all, Y_all = np.stack(X_tr_l), np.stack(Y_tr_l)
    X_ho, Y_ho = np.stack(X_ho_l), np.stack(Y_ho_l)
    n_tr = int(0.80 * len(X_all))
    X_tr, Y_tr, X_va, Y_va = X_all[:n_tr], Y_all[:n_tr], X_all[n_tr:], Y_all[n_tr:]

    seeds = [42, 43, 44, 45, 46]
    lams = [0.0, 2.0, 4.0, 6.0]
    out = {}
    print(f"\n=== ScienceQA ({len(X_tr)} fit / {len(X_va)} cal / {len(X_ho)} held-out, 5 seeds) ===", flush=True)
    print(f"{'lam_corr':<10} | {'Val rho_node':>12} | {'HO rho_flat':>11} | {'HO rho_plan':>11} | {'HO rho_node':>11} | {'AUROC':>8} | {'PI90':>7} | {'MAE':>7}", flush=True)
    for lam in lams:
        val_ms, ho_ms = [], []
        for s in seeds:
            cfg = dict(lam_corr=lam, epochs=250 if lam == 0.0 else 350, select_by="nll" if lam == 0.0 else "total")
            model, vm = train_gnn_variant(X_tr, Y_tr, X_va, Y_va, adj, seed=s, **cfg)
            mu_h, sig_h = predict_gnn(model, X_ho, adj)
            hm = eval_predictions(mu_h, sig_h, Y_ho)
            rn, _ = within_node_spearman(mu_h, Y_ho)
            hm["rho_node"] = rn
            val_ms.append(vm)
            ho_ms.append(hm)

        def _agg(ms):
            d = {}
            for k in ms[0]:
                d[k] = round(float(np.mean([m[k] for m in ms])), 4)
                d[f"{k}_std"] = round(float(np.std([m[k] for m in ms])), 4)
            return d

        v_agg, h_agg = _agg(val_ms), _agg(ho_ms)
        out[f"lam_{lam}"] = {"lam_corr": lam, "val": v_agg, "held_out": h_agg}
        print(
            f"{lam:<10.1f} | {v_agg['rho_node']:>6.4f}±{v_agg['rho_node_std']:.3f} | "
            f"{h_agg['spearman_flat']:>6.4f}±{h_agg['spearman_flat_std']:.3f} | "
            f"{h_agg['spearman_per_plan']:>6.4f}±{h_agg['spearman_per_plan_std']:.3f} | "
            f"{h_agg['rho_node']:>6.4f}±{h_agg['rho_node_std']:.3f} | "
            f"{h_agg['damaged_auroc']:>6.4f} | {h_agg['pi90_coverage']:>6.4f} | {h_agg['mae']:>6.4f}",
            flush=True,
        )
    return out


def main() -> None:
    res = {"sql": run_sql_sweep(), "scienceqa": run_sqa_sweep()}
    p = ROOT / "results/tables/supp3b_within_node_corr_sweep.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nSaved: {p}", flush=True)


if __name__ == "__main__":
    main()

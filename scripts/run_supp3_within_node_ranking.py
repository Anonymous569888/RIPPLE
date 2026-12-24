#!/usr/bin/env python3
"""Supplementary Experiment 3: Solving the Within-Capability Plan Ranking Bottleneck.

Tests whether augmenting RIPPLE's Gaussian NLL with a within-capability ranking /
residual-correlation objective lifts within-capability Spearman (rho_node) on the
existing 300-plan SQL intervention bank (199 fit / 41 calib / 60 held-out, 5 seeds)
without hurting pooled rho, within-plan rho, damaged-node AUROC, MAE, or 90% PI coverage.

All hyperparameter selection and conformal calibration use ONLY the 41-plan validation
fold (X_va, Y_va); the 60 held-out plans are evaluated only after selection.
Strictly read-only with respect to locked sql_test.jsonl.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS
from src.consequence.models import CapabilityGraphGNN, gaussian_nll_loss
from scripts.run_t6_consequence_models import (
    eval_predictions,
    load_graph_adj,
    load_sampled_error_profile,
    load_t5_dataset,
    predict_gnn,
)


def within_node_spearman(mu: np.ndarray, y_true: np.ndarray) -> Tuple[float, Dict[str, float]]:
    vals = []
    per_node = {}
    for v in range(y_true.shape[1]):
        if np.std(y_true[:, v]) > 1e-8 and np.std(mu[:, v]) > 1e-8:
            r = float(spearmanr(mu[:, v], y_true[:, v]).statistic)
            if not np.isnan(r):
                vals.append(r)
                per_node[NODE_IDS[v] if v < len(NODE_IDS) else f"n{v}"] = round(r, 4)
    return round(float(np.mean(vals)), 4), per_node


def within_node_pairwise_rank_loss(
    mu: torch.Tensor, target: torch.Tensor, margin_eps: float = 0.005, temp: float = 0.02
) -> torch.Tensor:
    """Pairwise weighted logistic ranking loss across plans within each capability node.
    mu, target: (B, V)
    """
    # diff_y[i, j, v] = target[i, v] - target[j, v]
    diff_y = target.unsqueeze(1) - target.unsqueeze(0)  # (B, B, V)
    diff_mu = mu.unsqueeze(1) - mu.unsqueeze(0)  # (B, B, V)
    mask = diff_y > margin_eps
    if not mask.any():
        return torch.tensor(0.0, device=mu.device)
    weights = diff_y[mask]
    # Logistic ranking loss: log(1 + exp(-diff_mu / temp))
    losses = F.softplus(-diff_mu[mask] / temp)
    return (weights * losses).sum() / (weights.sum() + 1e-8)


def within_node_corr_loss(mu: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """1 - mean within-node Pearson correlation across plans (differentiable)."""
    mu_c = mu - mu.mean(dim=0, keepdim=True)
    y_c = target - target.mean(dim=0, keepdim=True)
    num = (mu_c * y_c).sum(dim=0)
    den = torch.sqrt((mu_c ** 2).sum(dim=0) * (y_c ** 2).sum(dim=0) + 1e-8)
    valid = y_c.std(dim=0) > 1e-6
    if not valid.any():
        return torch.tensor(0.0, device=mu.device)
    return (1.0 - num[valid] / den[valid]).mean()


def within_node_zscore_mse_loss(mu: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Per-node variance-normalized MSE so low-variance nodes get equal gradient weight."""
    y_std = target.std(dim=0, keepdim=True).clamp(min=1e-3)
    return (((mu - target) / y_std) ** 2).mean()


def train_gnn_variant(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    adj: np.ndarray,
    seed: int,
    mode: str = "nll_only",
    lam_rank: float = 0.0,
    lam_corr: float = 0.0,
    lam_zmse: float = 0.0,
    epochs: int = 350,
    lr: float = 3e-3,
    weight_decay: float = 1e-2,
    hidden_dim: int = 64,
    select_by: str = "nll",
) -> Tuple[CapabilityGraphGNN, Dict[str, float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CapabilityGraphGNN(
        in_dim=X_tr.shape[-1], num_nodes=X_tr.shape[1], hidden_dim=hidden_dim, heads=4
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(Y_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(Y_va).to(device)
    adj_t = torch.from_numpy(adj).to(device)

    best_score = 1e18
    best_state = None
    for ep in range(epochs):
        model.train()
        opt.zero_grad()
        mu, sig = model(x_tr_t, adj_t)
        loss_nll = gaussian_nll_loss(mu, sig, y_tr_t)
        loss = loss_nll
        if lam_rank > 0.0:
            loss = loss + lam_rank * within_node_pairwise_rank_loss(mu, y_tr_t)
        if lam_corr > 0.0:
            loss = loss + lam_corr * within_node_corr_loss(mu, y_tr_t)
        if lam_zmse > 0.0:
            loss = loss + lam_zmse * within_node_zscore_mse_loss(mu, y_tr_t)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        opt.step()
        sched.step()

        if (ep + 1) % 5 == 0:
            model.eval()
            with torch.no_grad():
                mu_v, sig_v = model(x_va_t, adj_t)
                v_nll = float(gaussian_nll_loss(mu_v, sig_v, y_va_t).item())
                if select_by == "nll":
                    v_score = v_nll
                elif select_by == "total":
                    v_score = v_nll
                    if lam_rank > 0.0:
                        v_score += lam_rank * float(within_node_pairwise_rank_loss(mu_v, y_va_t).item())
                    if lam_corr > 0.0:
                        v_score += lam_corr * float(within_node_corr_loss(mu_v, y_va_t).item())
                    if lam_zmse > 0.0:
                        v_score += lam_zmse * float(within_node_zscore_mse_loss(mu_v, y_va_t).item())
                else:
                    v_score = v_nll
                if v_score < best_score:
                    best_score = v_score
                    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Conformal variance calibration on validation fold (exact same rule as RIPPLE)
    model.eval()
    with torch.no_grad():
        mu_v, sig_v = model(x_va_t, adj_t)
        z = torch.abs(y_va_t - mu_v) / torch.clamp(sig_v, min=1e-6)
        q90 = float(torch.quantile(z.reshape(-1), 0.90).item())
        model.cal_scale = max(0.25, q90 / 1.64485)
        mu_v_np = mu_v.cpu().numpy()
        sig_v_np = (sig_v * model.cal_scale).cpu().numpy()

    val_m = eval_predictions(mu_v_np, sig_v_np, Y_va)
    val_m["rho_node"] = within_node_spearman(mu_v_np, Y_va)[0]
    val_m["cal_scale"] = round(model.cal_scale, 4)
    return model, val_m


def main() -> None:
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

    configs = [
        ("baseline_nll", dict(lam_rank=0.0, lam_corr=0.0, lam_zmse=0.0, epochs=250, select_by="nll")),
        ("nll_plus_rank_1.0", dict(lam_rank=1.0, lam_corr=0.0, lam_zmse=0.0, epochs=350, select_by="total")),
        ("nll_plus_rank_3.0", dict(lam_rank=3.0, lam_corr=0.0, lam_zmse=0.0, epochs=350, select_by="total")),
        ("nll_plus_corr_1.0", dict(lam_rank=0.0, lam_corr=1.0, lam_zmse=0.0, epochs=350, select_by="total")),
        ("nll_plus_corr_2.0", dict(lam_rank=0.0, lam_corr=2.0, lam_zmse=0.0, epochs=350, select_by="total")),
        ("nll_plus_zmse_0.5", dict(lam_rank=0.0, lam_corr=0.0, lam_zmse=0.5, epochs=350, select_by="total")),
        ("nll_plus_rank2_corr1", dict(lam_rank=2.0, lam_corr=1.0, lam_zmse=0.0, epochs=350, select_by="total")),
        ("nll_plus_rank2_zmse0.5", dict(lam_rank=2.0, lam_corr=0.0, lam_zmse=0.5, epochs=350, select_by="total")),
    ]

    summary = {"n_train": len(X_tr), "n_val": len(X_va), "n_held_out": len(X_ho), "seeds": seeds, "variants": {}}
    print(f"{'Variant':<24} | {'Val rho_node':>12} | {'HO rho_flat':>11} | {'HO rho_plan':>11} | {'HO rho_node':>11} | {'AUROC':>8} | {'PI90':>7} | {'MAE':>7}")
    print("-" * 112)

    for name, cfg in configs:
        val_ms, ho_ms, per_node_list = [], [], []
        for s in seeds:
            model, vm = train_gnn_variant(X_tr, Y_tr, X_va, Y_va, adj_v2, seed=s, **cfg)
            mu_h, sig_h = predict_gnn(model, X_ho, adj_v2)
            hm = eval_predictions(mu_h, sig_h, Y_ho)
            rn, pn = within_node_spearman(mu_h, Y_ho)
            hm["rho_node"] = rn
            val_ms.append(vm)
            ho_ms.append(hm)
            per_node_list.append(pn)

        def _agg(ms: List[Dict]) -> Dict[str, float]:
            out = {}
            for k in ms[0]:
                out[k] = round(float(np.mean([m[k] for m in ms])), 4)
                out[f"{k}_std"] = round(float(np.std([m[k] for m in ms])), 4)
            return out

        v_agg = _agg(val_ms)
        h_agg = _agg(ho_ms)
        avg_per_node = {
            n: round(float(np.mean([d[n] for d in per_node_list if n in d])), 4)
            for n in NODE_IDS
        }
        summary["variants"][name] = {
            "config": cfg,
            "val": v_agg,
            "held_out": h_agg,
            "held_out_per_node_rho": avg_per_node,
        }
        print(
            f"{name:<24} | {v_agg['rho_node']:>6.4f}±{v_agg['rho_node_std']:.3f} | "
            f"{h_agg['spearman_flat']:>6.4f}±{h_agg['spearman_flat_std']:.3f} | "
            f"{h_agg['spearman_per_plan']:>6.4f}±{h_agg['spearman_per_plan_std']:.3f} | "
            f"{h_agg['rho_node']:>6.4f}±{h_agg['rho_node_std']:.3f} | "
            f"{h_agg['damaged_auroc']:>6.4f} | {h_agg['pi90_coverage']:>6.4f} | {h_agg['mae']:>6.4f}"
        )

    out_path = ROOT / "results/tables/supp3_within_node_ranking_sql.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved: {out_path}")


if __name__ == "__main__":
    main()

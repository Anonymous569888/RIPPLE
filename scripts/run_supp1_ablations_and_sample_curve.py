#!/usr/bin/env python3
"""Supplementary Experiment 1 (CPU/Fast):
1. RIPPLE (CapabilityGraphGNN) Architecture Component Ablations on SQL (60 held-out plans, 5 seeds)
   and ScienceQA (12 held-out plans, 5 seeds):
   - Full RIPPLE (2-layer residual GATv2 + Edge-Bias + Global Context + Node Emb)
   - w/o Edge-Bias (removes signed edge-weight bias phi_h(A_ij))
   - w/o Global Context (removes global mean-pool vector g)
   - 1-Layer GATv2 (single hop instead of 2-hop propagation)
   - w/o Node Emb (removes 16-d learned node ID embedding)
2. Intervention Sample-Efficiency Curve on SQL:
   Train Full RIPPLE on N_train in {40, 80, 120, 180, 240} plans (5 seeds each),
   evaluated on the exact same 60 strictly held-out plans.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS
from src.consequence.models import GATv2Layer, gaussian_nll_loss
from scripts.run_t6_consequence_models import (
    eval_predictions,
    load_graph_adj,
    load_sampled_error_profile,
    load_t5_dataset,
)


class AblatedGATv2Layer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1, use_edge_bias: bool = True):
        super().__init__()
        self.heads = heads
        self.head_dim = out_dim // heads
        self.use_edge_bias = use_edge_bias
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(1, heads, 1, 1, self.head_dim))
        self.edge_proj = nn.Linear(1, heads) if use_edge_bias else None
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.attn)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        B, V, _ = x.shape
        h_src = self.lin_src(x).view(B, V, self.heads, self.head_dim).permute(0, 2, 1, 3)
        h_dst = self.lin_dst(x).view(B, V, self.heads, self.head_dim).permute(0, 2, 1, 3)
        pair = F.leaky_relu(h_dst.unsqueeze(3) + h_src.unsqueeze(2), negative_slope=0.2)
        scores = (pair * self.attn).sum(dim=-1)
        eye = torch.eye(V, device=x.device, dtype=adj.dtype)
        mask = (adj.abs() > 1e-8) | (eye > 0)
        if self.use_edge_bias and self.edge_proj is not None:
            e_bias = self.edge_proj(adj.unsqueeze(-1)).permute(2, 0, 1).unsqueeze(0)
            scores = scores + e_bias
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        alpha = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(alpha, h_src).permute(0, 2, 1, 3).contiguous().view(B, V, self.heads * self.head_dim)
        return out + self.bias


class AblatedRIPPLEGNN(nn.Module):
    def __init__(
        self,
        in_dim: int,
        num_nodes: int,
        hidden_dim: int = 64,
        heads: int = 4,
        dropout: float = 0.15,
        use_edge_bias: bool = True,
        use_global: bool = True,
        num_layers: int = 2,
        use_node_emb: bool = True,
    ):
        super().__init__()
        self.use_global = use_global
        self.num_layers = num_layers
        self.use_node_emb = use_node_emb
        emb_dim = 16 if use_node_emb else 0
        self.node_emb = nn.Embedding(num_nodes, 16) if use_node_emb else None
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim + emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gnn1 = AblatedGATv2Layer(hidden_dim, hidden_dim, heads=heads, dropout=dropout, use_edge_bias=use_edge_bias)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.gnn2 = AblatedGATv2Layer(hidden_dim, hidden_dim, heads=heads, dropout=dropout, use_edge_bias=use_edge_bias) if num_layers >= 2 else None
        self.norm2 = nn.LayerNorm(hidden_dim) if num_layers >= 2 else None
        self.global_proj = nn.Linear(hidden_dim, hidden_dim) if use_global else None
        feat_dim = hidden_dim * 2 if use_global else hidden_dim
        self.head_mu = nn.Sequential(nn.Linear(feat_dim, hidden_dim), nn.GELU(), nn.Linear(hidden_dim, 1))
        self.head_log_sigma = nn.Sequential(nn.Linear(feat_dim, hidden_dim // 2), nn.GELU(), nn.Linear(hidden_dim // 2, 1))
        self.cal_scale = 1.0

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, V, _ = x.shape
        if self.use_node_emb and self.node_emb is not None:
            node_ids = torch.arange(V, device=x.device).unsqueeze(0).expand(B, V)
            h = self.in_proj(torch.cat([x, self.node_emb(node_ids)], dim=-1))
        else:
            h = self.in_proj(x)
        h = self.norm1(h + F.gelu(self.gnn1(h, adj)))
        if self.num_layers >= 2 and self.gnn2 is not None and self.norm2 is not None:
            h = self.norm2(h + F.gelu(self.gnn2(h, adj)))
        if self.use_global and self.global_proj is not None:
            g = self.global_proj(h.mean(dim=1, keepdim=True)).expand(B, V, -1)
            feat = torch.cat([h, g], dim=-1)
        else:
            feat = h
        mu = self.head_mu(feat).squeeze(-1)
        log_sigma = torch.clamp(self.head_log_sigma(feat).squeeze(-1), min=-5.0, max=0.5)
        sigma = F.softplus(log_sigma) + 1e-3
        return mu, sigma * self.cal_scale


def run_variant(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    X_ho: np.ndarray,
    Y_ho: np.ndarray,
    adj: np.ndarray,
    seeds: List[int],
    **kwargs,
) -> Dict[str, float]:
    metrics = []
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tr_t, y_tr_t = torch.from_numpy(X_tr).to(device), torch.from_numpy(Y_tr).to(device)
    x_va_t, y_va_t = torch.from_numpy(X_va).to(device), torch.from_numpy(Y_va).to(device)
    x_ho_t = torch.from_numpy(X_ho).to(device)
    adj_t = torch.from_numpy(adj).to(device)
    for s in seeds:
        torch.manual_seed(s)
        np.random.seed(s)
        model = AblatedRIPPLEGNN(in_dim=X_tr.shape[-1], num_nodes=X_tr.shape[1], **kwargs).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=250)

        best_loss = 1e18
        best_state = None
        for ep in range(250):
            model.train()
            opt.zero_grad()
            mu, sig = model(x_tr_t, adj_t)
            loss = gaussian_nll_loss(mu, sig, y_tr_t)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            if (ep + 1) % 5 == 0:
                model.eval()
                with torch.no_grad():
                    mu_v, sig_v = model(x_va_t, adj_t)
                    v_loss = float(gaussian_nll_loss(mu_v, sig_v, y_va_t).item())
                    if v_loss < best_loss:
                        best_loss = v_loss
                        best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        model.eval()
        with torch.no_grad():
            mu_v, sig_v = model(x_va_t, adj_t)
            z = torch.abs(y_va_t - mu_v) / torch.clamp(sig_v, min=1e-6)
            q90 = float(torch.quantile(z.reshape(-1), 0.90).item())
            model.cal_scale = max(0.25, q90 / 1.64485)
            mu_h, sig_h = model(x_ho_t, adj_t)
        metrics.append(eval_predictions(mu_h.cpu().numpy(), sig_h.cpu().numpy(), Y_ho))

    out = {}
    for k in metrics[0]:
        vals = [m[k] for m in metrics]
        out[k] = round(float(np.mean(vals)), 4)
        out[f"{k}_std"] = round(float(np.std(vals)), 4)
    return out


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
    X_tr, Y_tr = X_all[:n_tr], Y_all[:n_tr]
    X_va, Y_va = X_all[n_tr:], Y_all[n_tr:]
    X_ho = np.concatenate([ds["held_out_combo"]["X"], ds["held_out_budget"]["X"]], axis=0)
    Y_ho = np.concatenate([ds["held_out_combo"]["Y"], ds["held_out_budget"]["Y"]], axis=0)

    # 1. Architecture ablations on SQL
    variants = {
        "RIPPLE_Full": dict(use_edge_bias=True, use_global=True, num_layers=2, use_node_emb=True),
        "wo_EdgeBias": dict(use_edge_bias=False, use_global=True, num_layers=2, use_node_emb=True),
        "wo_GlobalContext": dict(use_edge_bias=True, use_global=False, num_layers=2, use_node_emb=True),
        "OneLayer_GATv2": dict(use_edge_bias=True, use_global=True, num_layers=1, use_node_emb=True),
        "wo_NodeEmb": dict(use_edge_bias=True, use_global=True, num_layers=2, use_node_emb=False),
    }
    sql_ablations = {}
    for name, kw in variants.items():
        res = run_variant(X_tr, Y_tr, X_va, Y_va, X_ho, Y_ho, adj_v2, seeds, **kw)
        sql_ablations[name] = res
        print(f"[SQL Ablation] {name:18s}: rho={res['spearman_flat']:.4f}±{res['spearman_flat_std']:.4f}, "
              f"AUROC={res['damaged_auroc']:.4f}±{res['damaged_auroc_std']:.4f}, MAE={res['mae']:.4f}", flush=True)

    # 2. Intervention Sample-Efficiency Learning Curve on SQL
    sample_curve = {}
    rng = np.random.RandomState(2026)
    perm = rng.permutation(len(X_all))
    for n_sub in [40, 80, 120, 180, 240]:
        sub_idx = perm[:n_sub]
        k_tr = max(25, int(0.83 * n_sub))
        Xs_tr, Ys_tr = X_all[sub_idx[:k_tr]], Y_all[sub_idx[:k_tr]]
        Xs_va, Ys_va = X_all[sub_idx[k_tr:]], Y_all[sub_idx[k_tr:]]
        res = run_variant(Xs_tr, Ys_tr, Xs_va, Ys_va, X_ho, Y_ho, adj_v2, seeds,
                          use_edge_bias=True, use_global=True, num_layers=2, use_node_emb=True)
        sample_curve[f"N={n_sub}"] = res
        print(f"[SQL Sample Curve] N={n_sub:3d}: rho={res['spearman_flat']:.4f}±{res['spearman_flat_std']:.4f}, "
              f"AUROC={res['damaged_auroc']:.4f}±{res['damaged_auroc_std']:.4f}, MAE={res['mae']:.4f}", flush=True)

    out_path = ROOT / "results/tables/supp1_ablations_and_sample_curve.json"
    out_path.write_text(json.dumps({"sql_arch_ablations": sql_ablations, "sql_sample_efficiency": sample_curve}, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_path}")


if __name__ == "__main__":
    main()

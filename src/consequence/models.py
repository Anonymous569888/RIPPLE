"""Consequence Models A, B, C (Taskbook Section 5.5) with strict anti-leakage guarantees.

All models take ONLY pre-annotation information:
- Capability graph adjacency A (Version 1 structural OR Version 2 Skill-it!)
- Student initial mastery vector M_0 (|V|,)
- Pre-annotation m-sampled Teacher error profile E_hat (|V|, D_err)  [NEVER full-pool truth!]
- Candidate annotation plan P: per-node human counts & teacher counts (|V|, 2)

All models output a per-node predictive distribution (mean mu_v, std sigma_v),
calibrated on the validation split via variance scaling (NLL / 90% PI coverage).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import Ridge


def build_node_features(
    init_mastery: np.ndarray,
    plan_human_counts: np.ndarray,
    plan_teacher_counts: np.ndarray,
    sampled_error_rate: np.ndarray,
    sampled_error_types: np.ndarray,
    uniform_error_ablation: bool = False,
) -> np.ndarray:
    """Build (|V|, F) node feature matrix strictly from pre-annotation inputs.

    If uniform_error_ablation=True, replaces per-node error rates with their global mean
    (for the Hypothesis H1 uniform-error baseline comparison).
    """
    total = np.maximum(1.0, plan_human_counts + plan_teacher_counts)
    total_all = max(1.0, float(np.sum(plan_human_counts + plan_teacher_counts)))
    h_frac = plan_human_counts / total_all
    t_frac = plan_teacher_counts / total_all
    t_share = plan_teacher_counts / total

    err_rate = sampled_error_rate.copy()
    err_types = sampled_error_types.copy()
    if uniform_error_ablation:
        err_rate = np.full_like(err_rate, float(np.mean(err_rate)))
        err_types = np.tile(np.mean(err_types, axis=0, keepdims=True), (len(err_rate), 1))

    expected_wrong = t_frac * err_rate
    feats = np.concatenate(
        [
            init_mastery[:, None],
            h_frac[:, None],
            t_frac[:, None],
            t_share[:, None],
            err_rate[:, None],
            expected_wrong[:, None],
            err_types,
        ],
        axis=1,
    )
    return feats.astype(np.float32)


class ModelALinearSurrogate:
    """Version A (Datamodels-style): Linear surrogate predicting per-node delta mean & residual std."""

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha
        self.reg = Ridge(alpha=alpha)
        self.res_std: np.ndarray | None = None
        self.cal_scale: float = 1.0

    def _flatten(self, X: np.ndarray) -> np.ndarray:
        # X: (N, V, F) -> (N, V*F)
        return X.reshape(X.shape[0], -1)

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray, Y_std_train: np.ndarray | None = None) -> None:
        Xf = self._flatten(X_train)
        self.reg.fit(Xf, Y_train)
        pred = self.reg.predict(Xf)
        resid = Y_train - pred
        self.res_std = np.maximum(1e-3, np.std(resid, axis=0))

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        mu = self.reg.predict(self._flatten(X))
        assert self.res_std is not None
        sigma = np.tile(self.res_std[None, :] * self.cal_scale, (len(X), 1))
        return mu, sigma

    def calibrate(self, X_val: np.ndarray, Y_val: np.ndarray, target_coverage: float = 0.90) -> float:
        mu, sigma = self.predict(X_val)
        z = np.abs(Y_val - mu) / np.maximum(1e-6, sigma)
        # 90% Gaussian quantile is 1.64485
        q_emp = float(np.quantile(z, target_coverage))
        self.cal_scale *= max(0.25, q_emp / 1.64485)
        return self.cal_scale


class ModelBAdditiveDecomposed:
    """Version B (Additive 3-Source Decomposition): Forgetting + Clean Transfer + Wrong-Label Spillover."""

    def __init__(self, adj: np.ndarray, alpha: float = 5.0):
        self.adj = adj.astype(np.float32)  # (V, V) row-normalized or empirical weight matrix
        self.alpha = alpha
        self.models: list[Ridge] = []
        self.res_std: np.ndarray | None = None
        self.cal_scale: float = 1.0

    def _decompose_features(self, X: np.ndarray) -> np.ndarray:
        # X: (N, V, F), where cols 0=M0, 1=h_frac, 2=t_frac, 3=t_share, 4=err_rate, 5=expected_wrong
        N, V, _ = X.shape
        A = self.adj  # (V, V)
        M0 = X[:, :, 0]
        h_frac = X[:, :, 1]
        t_frac = X[:, :, 2]
        err_rate = X[:, :, 4]
        exp_wrong = X[:, :, 5]

        # 1. Forgetting term features: initial mastery * (1 - local coverage), total update mass
        local_cov = h_frac + t_frac
        forget_f = np.stack([M0, M0 * (1.0 - local_cov), local_cov], axis=-1)  # (N, V, 3)

        # 2. Clean transfer term: neighbor human & correct-teacher mass propagated via graph A
        clean_mass = h_frac + t_frac * (1.0 - err_rate)
        nbr_clean = np.einsum("ij,nj->ni", A.T, clean_mass)  # incoming transfer to node i
        transfer_f = np.stack([clean_mass, nbr_clean], axis=-1)  # (N, V, 2)

        # 3. Wrong-label term: own expected wrong mass + graph-propagated neighbor wrong mass
        nbr_wrong = np.einsum("ij,nj->ni", A.T, exp_wrong)
        nbr_wrong_2hop = np.einsum("ij,nj->ni", (A.T @ A.T), exp_wrong)
        wrong_f = np.stack([exp_wrong, err_rate, nbr_wrong, nbr_wrong_2hop], axis=-1)  # (N, V, 4)

        return np.concatenate([forget_f, transfer_f, wrong_f], axis=-1)  # (N, V, 9)

    def fit(self, X_train: np.ndarray, Y_train: np.ndarray, Y_std_train: np.ndarray | None = None) -> None:
        F_dec = self._decompose_features(X_train)  # (N, V, 9)
        V = X_train.shape[1]
        self.models = []
        preds = np.zeros_like(Y_train)
        for v in range(V):
            reg = Ridge(alpha=self.alpha)
            reg.fit(F_dec[:, v, :], Y_train[:, v])
            self.models.append(reg)
            preds[:, v] = reg.predict(F_dec[:, v, :])
        self.res_std = np.maximum(1e-3, np.std(Y_train - preds, axis=0))

    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        F_dec = self._decompose_features(X)
        N, V, _ = F_dec.shape
        mu = np.zeros((N, V), dtype=np.float32)
        for v in range(V):
            mu[:, v] = self.models[v].predict(F_dec[:, v, :])
        assert self.res_std is not None
        sigma = np.tile(self.res_std[None, :] * self.cal_scale, (N, 1))
        return mu, sigma

    def calibrate(self, X_val: np.ndarray, Y_val: np.ndarray, target_coverage: float = 0.90) -> float:
        mu, sigma = self.predict(X_val)
        z = np.abs(Y_val - mu) / np.maximum(1e-6, sigma)
        q_emp = float(np.quantile(z, target_coverage))
        self.cal_scale *= max(0.25, q_emp / 1.64485)
        return self.cal_scale


class GATv2Layer(nn.Module):
    """Lightweight pure-PyTorch GATv2 layer supporting weighted directed capability graphs."""

    def __init__(self, in_dim: int, out_dim: int, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        assert out_dim % heads == 0
        self.heads = heads
        self.head_dim = out_dim // heads
        self.lin_src = nn.Linear(in_dim, out_dim, bias=False)
        self.lin_dst = nn.Linear(in_dim, out_dim, bias=False)
        self.attn = nn.Parameter(torch.empty(1, heads, 1, 1, self.head_dim))
        self.edge_proj = nn.Linear(1, heads)
        self.bias = nn.Parameter(torch.zeros(out_dim))
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.attn)

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        # x: (B, V, in_dim), adj: (V, V) with edge weights (0 = no edge)
        B, V, _ = x.shape
        h_src = self.lin_src(x).view(B, V, self.heads, self.head_dim).permute(0, 2, 1, 3)  # (B, H, V, D)
        h_dst = self.lin_dst(x).view(B, V, self.heads, self.head_dim).permute(0, 2, 1, 3)

        # Pairwise GATv2 attention: LeakyReLU(h_dst_i + h_src_j)
        pair = F.leaky_relu(h_dst.unsqueeze(3) + h_src.unsqueeze(2), negative_slope=0.2)  # (B, H, V, V, D)
        scores = (pair * self.attn).sum(dim=-1)  # (B, H, V, V)

        # Add signed edge-weight bias & mask non-edges (always include self-loop)
        eye = torch.eye(V, device=x.device, dtype=adj.dtype)
        mask = (adj.abs() > 1e-8) | (eye > 0)
        e_bias = self.edge_proj(adj.unsqueeze(-1)).permute(2, 0, 1).unsqueeze(0)  # (1, H, V, V)
        scores = scores + e_bias
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)

        alpha = F.softmax(scores, dim=-1)
        alpha = self.dropout(alpha)
        out = torch.matmul(alpha, h_src)  # (B, H, V, D)
        out = out.permute(0, 2, 1, 3).contiguous().view(B, V, self.heads * self.head_dim)
        return out + self.bias


class CapabilityGraphGNN(nn.Module):
    """Version C (Main Method): Lightweight 2-layer GATv2 with heteroscedastic distributional output (<100K params)."""

    def __init__(self, in_dim: int, num_nodes: int, hidden_dim: int = 64, heads: int = 4, dropout: float = 0.15):
        super().__init__()
        self.node_emb = nn.Embedding(num_nodes, 16)
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim + 16, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        self.gnn1 = GATv2Layer(hidden_dim, hidden_dim, heads=heads, dropout=dropout)
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.gnn2 = GATv2Layer(hidden_dim, hidden_dim, heads=heads, dropout=dropout)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.global_proj = nn.Linear(hidden_dim, hidden_dim)
        self.head_mu = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )
        self.head_log_sigma = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.cal_scale = 1.0

    def forward(self, x: torch.Tensor, adj: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B, V, _ = x.shape
        node_ids = torch.arange(V, device=x.device).unsqueeze(0).expand(B, V)
        h = self.in_proj(torch.cat([x, self.node_emb(node_ids)], dim=-1))
        h = self.norm1(h + F.gelu(self.gnn1(h, adj)))
        h = self.norm2(h + F.gelu(self.gnn2(h, adj)))
        g = self.global_proj(h.mean(dim=1, keepdim=True)).expand(B, V, -1)
        feat = torch.cat([h, g], dim=-1)
        mu = self.head_mu(feat).squeeze(-1)
        log_sigma = torch.clamp(self.head_log_sigma(feat).squeeze(-1), min=-5.0, max=0.5)
        sigma = F.softplus(log_sigma) + 1e-3
        return mu, sigma * self.cal_scale


def gaussian_nll_loss(mu: torch.Tensor, sigma: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    var = sigma ** 2
    return 0.5 * (torch.log(2.0 * math.pi * var) + ((target - mu) ** 2) / var).mean()

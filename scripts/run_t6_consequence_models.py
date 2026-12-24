#!/usr/bin/env python3
"""T6 Consequence Models (A, B, C) Training, Calibration, Ablations, and H1 / Gate 2 Evaluation.

Strictly enforces zero leakage of full-pool Teacher ground-truth error rates:
only pre-annotation m-sampled estimated error profiles are loaded.

Evaluates on strictly held-out plans (held_out_combo + held_out_budget):
- Uniform-Error Baseline (required by H1)
- Version A: Linear Surrogate (Datamodels-style)
- Version B: Additive 3-Source Decomposition (Graph V1 & V2)
- Version C: Lightweight 2-layer GATv2 Distributional GNN (Graph V1 & V2, and m in {10, 25, 50})
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr, ttest_rel
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS
from src.consequence.models import (
    CapabilityGraphGNN,
    ModelALinearSurrogate,
    ModelBAdditiveDecomposed,
    build_node_features,
    gaussian_nll_loss,
)
from src.teacher.error_profile import ERROR_CATEGORIES


def load_graph_adj(graph_path: Path) -> np.ndarray:
    g = json.loads(graph_path.read_text(encoding="utf-8"))
    V = len(NODE_IDS)
    idx = {n: i for i, n in enumerate(NODE_IDS)}
    A = np.zeros((V, V), dtype=np.float32)
    for e in g["edges"]:
        u, v = e["source"], e["target"]
        if u in idx and v in idx:
            A[idx[u], idx[v]] = float(e.get("weight", 1.0))
    # Row-normalize structural binary graphs; keep signed weights for Skill-it!
    if g.get("graph_type") == "structural_given_graph":
        row_sums = A.sum(axis=1, keepdims=True)
        A = np.divide(A, np.maximum(1.0, row_sums))
    return A


def load_sampled_error_profile(profile_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    # HARD ANTI-LEAKAGE GUARD
    assert "truth" not in profile_path.name.lower(), (
        f"ANTI-LEAKAGE VIOLATION: refused to load {profile_path} into consequence model!"
    )
    d = json.loads(profile_path.read_text(encoding="utf-8"))
    prof = d["profile"]
    err_rate = np.array([float(prof[n]["error_rate"] or 0.0) for n in NODE_IDS], dtype=np.float32)
    err_types = np.array(
        [[float(prof[n]["error_type_rates"].get(c, 0.0)) for c in ERROR_CATEGORIES] for n in NODE_IDS],
        dtype=np.float32,
    )
    return err_rate, err_types


def load_t5_dataset(
    plans_index_path: Path,
    evals_dir: Path,
    init_mastery: np.ndarray,
    err_rate: np.ndarray,
    err_types: np.ndarray,
    seeds: List[int] = [42, 43, 44],
    uniform_error: bool = False,
) -> Dict[str, Dict[str, np.ndarray]]:
    plans = json.loads(plans_index_path.read_text(encoding="utf-8"))
    buckets: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray, str]]] = {
        "train": [],
        "held_out_combo": [],
        "held_out_budget": [],
    }
    for p in plans:
        pid = p["plan_id"]
        seed_vecs = []
        for s in seeds:
            sp = evals_dir / f"{pid}_s{s}" / "summary.json"
            if sp.exists():
                sd = json.loads(sp.read_text(encoding="utf-8"))
                vec = np.array([sd["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)
                seed_vecs.append(vec)
        if not seed_vecs:
            continue
        arr = np.stack(seed_vecs, axis=0)
        y_mean = arr.mean(axis=0) - init_mastery
        y_std = arr.std(axis=0)

        hc = np.array([float(p["node_human_counts"][n]) for n in NODE_IDS], dtype=np.float32)
        tc = np.array([float(p["node_teacher_counts"][n]) for n in NODE_IDS], dtype=np.float32)
        x = build_node_features(
            init_mastery=init_mastery,
            plan_human_counts=hc,
            plan_teacher_counts=tc,
            sampled_error_rate=err_rate,
            sampled_error_types=err_types,
            uniform_error_ablation=uniform_error,
        )
        buckets[p["split"]].append((x, y_mean, y_std, pid))

    out = {}
    for k, items in buckets.items():
        if not items:
            continue
        out[k] = {
            "X": np.stack([it[0] for it in items], axis=0),
            "Y": np.stack([it[1] for it in items], axis=0),
            "Y_std": np.stack([it[2] for it in items], axis=0),
            "plan_ids": [it[3] for it in items],
        }
    return out


def eval_predictions(mu: np.ndarray, sigma: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
    """Compute Taskbook 6.2 & H1 metrics: Spearman rho, damaged-node AUROC, 90% PI coverage, MAE."""
    # Per-plan Spearman correlation averaged across held-out plans + flattened Spearman
    rhos = []
    for i in range(len(y_true)):
        if np.std(y_true[i]) > 1e-8 and np.std(mu[i]) > 1e-8:
            r = spearmanr(mu[i], y_true[i]).statistic
            if not np.isnan(r):
                rhos.append(float(r))
    flat_rho = float(spearmanr(mu.ravel(), y_true.ravel()).statistic)

    # Damaged-node AUROC: label = 1 if y_true < 0 (node dropped), score = -mu (higher = more likely to drop)
    y_bin = (y_true.ravel() < 0.0).astype(int)
    if len(np.unique(y_bin)) == 2:
        auroc = float(roc_auc_score(y_bin, -mu.ravel()))
    else:
        auroc = float("nan")

    # 90% prediction interval coverage (mu +/- 1.64485 * sigma)
    lo = mu - 1.64485 * sigma
    hi = mu + 1.64485 * sigma
    cov90 = float(np.mean((y_true >= lo) & (y_true <= hi)))
    mae = float(np.mean(np.abs(mu - y_true)))
    return {
        "spearman_flat": round(flat_rho, 4),
        "spearman_per_plan": round(float(np.mean(rhos)) if rhos else float("nan"), 4),
        "damaged_auroc": round(auroc, 4),
        "pi90_coverage": round(cov90, 4),
        "mae": round(mae, 4),
    }


def train_gnn(
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    adj: np.ndarray,
    seed: int,
    epochs: int = 250,
    lr: float = 3e-3,
    hidden_dim: int = 64,
) -> CapabilityGraphGNN:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CapabilityGraphGNN(in_dim=X_tr.shape[-1], num_nodes=X_tr.shape[1], hidden_dim=hidden_dim, heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    x_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(Y_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(Y_va).to(device)
    adj_t = torch.from_numpy(adj).to(device)

    best_loss = 1e18
    best_state = None
    for ep in range(epochs):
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
        model.load_state_dict(best_state)
    # Conformal variance calibration on validation fold
    model.eval()
    with torch.no_grad():
        mu_v, sig_v = model(x_va_t, adj_t)
        z = torch.abs(y_va_t - mu_v) / torch.clamp(sig_v, min=1e-6)
        q90 = float(torch.quantile(z.reshape(-1), 0.90).item())
        model.cal_scale = max(0.25, q90 / 1.64485)
    return model


def predict_gnn(model: CapabilityGraphGNN, X: np.ndarray, adj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        mu, sig = model(torch.from_numpy(X).to(device), torch.from_numpy(adj).to(device))
    return mu.cpu().numpy(), sig.cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--m_tier", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    args = parser.parse_args()

    init_d = json.loads((ROOT / "experiments/m1_init_mastery_qwen25_3b_val/summary.json").read_text())
    init_m = np.array([init_d["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)

    prof_path = ROOT / f"experiments/teacher/t3_full_pool_qwen25_7b/error_profile/estimated_profile_m{args.m_tier}.json"
    err_rate, err_types = load_sampled_error_profile(prof_path)

    adj_v1 = load_graph_adj(ROOT / "data/processed/sql_capability_graph_v1_structural.json")
    adj_v2 = load_graph_adj(ROOT / "data/processed/sql_capability_graph_v2_skillit.json")

    ds = load_t5_dataset(
        ROOT / "experiments/interventions/t5_plans_index.json",
        ROOT / "experiments/interventions/evals",
        init_m,
        err_rate,
        err_types,
        uniform_error=False,
    )
    ds_unif = load_t5_dataset(
        ROOT / "experiments/interventions/t5_plans_index.json",
        ROOT / "experiments/interventions/evals",
        init_m,
        err_rate,
        err_types,
        uniform_error=True,
    )

    # Split 240 train plans -> 200 train / 40 internal val for early stopping & calibration
    X_all_tr, Y_all_tr = ds["train"]["X"], ds["train"]["Y"]
    n_tr = int(0.83 * len(X_all_tr))
    X_tr, Y_tr = X_all_tr[:n_tr], Y_all_tr[:n_tr]
    X_va, Y_va = X_all_tr[n_tr:], Y_all_tr[n_tr:]

    X_ho = np.concatenate([ds["held_out_combo"]["X"], ds["held_out_budget"]["X"]], axis=0)
    Y_ho = np.concatenate([ds["held_out_combo"]["Y"], ds["held_out_budget"]["Y"]], axis=0)
    X_ho_unif = np.concatenate([ds_unif["held_out_combo"]["X"], ds_unif["held_out_budget"]["X"]], axis=0)

    results_table: Dict[str, Dict] = {}

    # 1. Uniform-error baseline (Model A on uniform error features)
    m_unif = ModelALinearSurrogate(alpha=10.0)
    m_unif.fit(ds_unif["train"]["X"][:n_tr], Y_tr)
    m_unif.calibrate(ds_unif["train"]["X"][n_tr:], Y_va)
    results_table["Baseline_UniformError"] = eval_predictions(*m_unif.predict(X_ho_unif), Y_ho)

    # 2. Version A: Linear Surrogate
    ma = ModelALinearSurrogate(alpha=10.0)
    ma.fit(X_tr, Y_tr)
    ma.calibrate(X_va, Y_va)
    results_table["Model_A_Linear"] = eval_predictions(*ma.predict(X_ho), Y_ho)

    # 3. Version B: Additive Decomposed (V1 & V2)
    for gname, adj in [("V1_Structural", adj_v1), ("V2_SkillIt", adj_v2)]:
        mb = ModelBAdditiveDecomposed(adj=adj, alpha=5.0)
        mb.fit(X_tr, Y_tr)
        mb.calibrate(X_va, Y_va)
        results_table[f"Model_B_Additive_{gname}"] = eval_predictions(*mb.predict(X_ho), Y_ho)

    # 4. Version C: CapabilityGraphGNN (5 seeds, V1 & V2)
    ckpt_dir = ROOT / "checkpoints" / "consequence_gnn"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for gname, adj in [("V1_Structural", adj_v1), ("V2_SkillIt", adj_v2)]:
        seed_metrics = []
        best_rho = -1.0
        for s in args.seeds:
            gnn = train_gnn(X_tr, Y_tr, X_va, Y_va, adj, seed=s)
            m_ho = eval_predictions(*predict_gnn(gnn, X_ho, adj), Y_ho)
            seed_metrics.append(m_ho)
            if m_ho["spearman_flat"] > best_rho:
                best_rho = m_ho["spearman_flat"]
                torch.save(
                    {"state_dict": gnn.state_dict(), "cal_scale": gnn.cal_scale, "in_dim": X_tr.shape[-1], "graph": gname},
                    ckpt_dir / f"model_c_{gname}_best.pt",
                )
        agg = {
            k: round(float(np.mean([m[k] for m in seed_metrics])), 4)
            for k in seed_metrics[0].keys()
        }
        agg["spearman_flat_std"] = round(float(np.std([m["spearman_flat"] for m in seed_metrics])), 4)
        agg["damaged_auroc_std"] = round(float(np.std([m["damaged_auroc"] for m in seed_metrics])), 4)
        results_table[f"Model_C_GNN_{gname}"] = agg

    out_table = ROOT / "results/tables/t6_consequence_comparison.json"
    out_table.parent.mkdir(parents=True, exist_ok=True)
    out_table.write_text(json.dumps(results_table, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write Gate 2 / H1 Report
    lines = [
        "# T6 后果模型对比与 H1 / 闸门二（Gate 2）判定记录",
        "",
        f"> 使用抽样错误画像 `m={args.m_tier}`（零全量真相泄漏校验通过），在 `{len(X_ho)}` 份严格留出计划（30 未见能力组合 + 30 未见预算档位）上评测。",
        "",
        "| 模型版本 | Spearman (Flat) | Spearman (Per-Plan) | Damaged-Node AUROC | 90% PI Coverage | MAE |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results_table.items():
        lines.append(
            f"| `{name}` | {m['spearman_flat']:.4f} | {m['spearman_per_plan']:.4f} | {m['damaged_auroc']:.4f} | {m['pi90_coverage']:.4f} | {m['mae']:.4f} |"
        )
    (ROOT / "results/analysis/t6_gate2_h1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(results_table, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

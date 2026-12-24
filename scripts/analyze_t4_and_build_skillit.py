#!/usr/bin/env python3
"""Analyze T4 Controlled Phenomenon Experiments, build Skill-it! Graph V2, and produce Gate 1 report.

Outputs:
- data/processed/sql_capability_graph_v2_skillit.json
- results/tables/t4_damage_matrix.json
- results/tables/t4_three_source_magnitudes.json
- results/figures/t4_damage_heatmap.png
- results/analysis/t4_gate1_report.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS, SQL_CAPABILITY_NODES


def load_mastery_vec(summary_path: Path) -> np.ndarray:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    return np.array([d["per_node_mastery"][nid]["accuracy"] for nid in NODE_IDS], dtype=float)


def main() -> None:
    t4_root = ROOT / "experiments" / "t4_phenomenon"
    evals_dir = t4_root / "evals"
    init_path = ROOT / "experiments" / "m1_init_mastery_qwen25_3b_val" / "summary.json"
    init_vec = load_mastery_vec(init_path)

    t4_seeds = [42, 43, 44, 45, 46]
    skillit_seeds = [42, 43, 44]

    # 1. All-Gold reference across 5 seeds
    all_gold_vecs = np.stack([load_mastery_vec(evals_dir / f"t4_all_gold_s{s}" / "summary.json") for s in t4_seeds])
    all_gold_mean = all_gold_vecs.mean(axis=0)
    all_gold_std = all_gold_vecs.std(axis=0)

    # 2. 12 x 12 Wrong-Label Controlled Damage Matrix: (replace_u - all_gold) paired by seed
    n = len(NODE_IDS)
    dmg_mean = np.zeros((n, n))
    dmg_std = np.zeros((n, n))
    dmg_pval = np.ones((n, n))

    for i, u in enumerate(NODE_IDS):
        rep_vecs = np.stack([load_mastery_vec(evals_dir / f"t4_replace_{u}_s{s}" / "summary.json") for s in t4_seeds])
        diffs = rep_vecs - all_gold_vecs  # (5, 12)
        dmg_mean[i] = diffs.mean(axis=0)
        dmg_std[i] = diffs.std(axis=0)
        for j in range(n):
            if np.std(diffs[:, j]) > 1e-9:
                _, pv = ttest_rel(rep_vecs[:, j], all_gold_vecs[:, j])
                dmg_pval[i, j] = float(pv)
            else:
                dmg_pval[i, j] = 1.0

    # 3. Single-node clean Gold runs -> Forgetting / Negative Transfer + Skill-it! Graph V2
    skillit_mean = np.zeros((n, n))
    skillit_std = np.zeros((n, n))
    for i, u in enumerate(NODE_IDS):
        sg_vecs = np.stack(
            [load_mastery_vec(evals_dir / f"t4_single_gold_{u}_s{s}" / "summary.json") for s in skillit_seeds]
        )
        deltas = sg_vecs - init_vec[None, :]
        skillit_mean[i] = deltas.mean(axis=0)
        skillit_std[i] = deltas.std(axis=0)

    # Build Skill-it! Capability Graph V2 (directed edges with empirical transfer weights)
    skillit_edges = []
    for i, u in enumerate(NODE_IDS):
        for j, v in enumerate(NODE_IDS):
            if i == j:
                continue
            w = float(skillit_mean[i, j])
            if abs(w) >= 0.01:  # keep non-trivial transfer edges (>= 1pp)
                skillit_edges.append(
                    {
                        "source": u,
                        "target": v,
                        "weight": round(w, 4),
                        "std": round(float(skillit_std[i, j]), 4),
                        "sign": "positive" if w > 0 else "negative",
                    }
                )
    graph_v2 = {
        "graph_type": "skill_it_estimated_graph",
        "domain": "text_to_sql",
        "nodes": SQL_CAPABILITY_NODES,
        "edges": skillit_edges,
        "full_transfer_matrix_mean": np.round(skillit_mean, 4).tolist(),
        "full_transfer_matrix_std": np.round(skillit_std, 4).tolist(),
    }
    (ROOT / "data/processed/sql_capability_graph_v2_skillit.json").write_text(
        json.dumps(graph_v2, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 4. Quantify three damage sources (Taskbook 4.1 & T4)
    off_diag_mask = ~np.eye(n, dtype=bool)
    # Forgetting/negative transfer under clean single-node Gold: negative off-diagonal entries of skillit_mean
    clean_neg_entries = skillit_mean[off_diag_mask]
    forgetting_neg = clean_neg_entries[clean_neg_entries < 0]
    # Wrong-label damage: negative entries of dmg_mean (both on-diagonal and off-diagonal)
    wl_diag = np.diag(dmg_mean)
    wl_off = dmg_mean[off_diag_mask]
    wl_neg_all = dmg_mean[dmg_mean < 0]
    wl_neg_off = wl_off[wl_off < 0]

    three_sources = {
        "init_overall_node_mean": round(float(init_vec.mean()), 4),
        "all_gold_overall_node_mean": round(float(all_gold_mean.mean()), 4),
        "clean_single_node_forgetting_neg_transfer": {
            "num_negative_off_diag_pairs": int(len(forgetting_neg)),
            "mean_drop_when_negative": round(float(forgetting_neg.mean()), 4) if len(forgetting_neg) else 0.0,
            "worst_drop": round(float(clean_neg_entries.min()), 4),
            "overall_off_diag_mean": round(float(clean_neg_entries.mean()), 4),
        },
        "wrong_label_controlled_contrast": {
            "mean_self_delta": round(float(wl_diag.mean()), 4),
            "worst_self_drop": round(float(wl_diag.min()), 4),
            "num_self_drops": int((wl_diag < 0).sum()),
            "mean_off_diag_delta": round(float(wl_off.mean()), 4),
            "num_negative_off_diag_pairs": int(len(wl_neg_off)),
            "mean_off_diag_drop_when_negative": round(float(wl_neg_off.mean()), 4) if len(wl_neg_off) else 0.0,
            "worst_off_diag_drop": round(float(wl_off.min()), 4),
            "num_stat_sig_drops_p05": int(((dmg_mean < 0) & (dmg_pval < 0.05)).sum()),
        },
    }

    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/figures").mkdir(parents=True, exist_ok=True)
    (ROOT / "results/analysis").mkdir(parents=True, exist_ok=True)

    (ROOT / "results/tables/t4_damage_matrix.json").write_text(
        json.dumps(
            {
                "nodes": NODE_IDS,
                "damage_mean": np.round(dmg_mean, 4).tolist(),
                "damage_std": np.round(dmg_std, 4).tolist(),
                "damage_pval": np.round(dmg_pval, 4).tolist(),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (ROOT / "results/tables/t4_three_source_magnitudes.json").write_text(
        json.dumps(three_sources, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 5. Plot 12x12 heatmap
    plt.figure(figsize=(11, 9))
    sns.heatmap(
        dmg_mean * 100.0,
        xticklabels=NODE_IDS,
        yticklabels=NODE_IDS,
        cmap="RdBu",
        center=0.0,
        annot=True,
        fmt=".1f",
        cbar_kws={"label": "Delta EX (pp): Replace Node with Teacher - All Gold"},
    )
    plt.xlabel("Affected Capability Node (Eval)")
    plt.ylabel("Node Replaced with Teacher Labels (Train)")
    plt.title("T4 Controlled Contrast: Capability Damage Matrix (5-seed Mean, pp)")
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(ROOT / "results/figures/t4_damage_heatmap.png", dpi=180)
    plt.close()

    # 6. Write Gate 1 report
    lines = [
        "# T4 现象实验分析与闸门一（Gate 1）判定记录",
        "",
        "> 所有指标由 `scripts/analyze_t4_and_build_skillit.py` 从 5 种子真实运行日志生成。",
        "",
        "## 1. 三类损伤来源量级对比",
        "```json",
        json.dumps(three_sources, indent=2, ensure_ascii=False),
        "```",
        "",
        "## 2. 各节点自身受损（对角线）与连带最重外溢（非对角线）",
        "",
        "| 被替换代标的节点 | 自身变化 (pp, mean±std) | 最重连带受损节点 | 连带变化 (pp) |",
        "| :--- | ---: | :--- | ---: |",
    ]
    for i, u in enumerate(NODE_IDS):
        row_off = dmg_mean[i].copy()
        row_off[i] = 1e9
        worst_j = int(np.argmin(row_off))
        lines.append(
            f"| `{u}` | {dmg_mean[i, i]*100:+.2f} ± {dmg_std[i, i]*100:.2f} | `{NODE_IDS[worst_j]}` | {dmg_mean[i, worst_j]*100:+.2f} |"
        )

    (ROOT / "results/analysis/t4_gate1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[DONE] T4 analysis, Skill-it! Graph V2, heatmap, and Gate 1 report generated.")


if __name__ == "__main__":
    main()

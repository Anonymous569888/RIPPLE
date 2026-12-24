#!/usr/bin/env python3
"""Analyze T7 Budget Allocation & 6 Mandatory Baselines, produce budget curves, paired tests, and Gate 3 / H2 record."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS


def cohens_d(x: np.ndarray, y: np.ndarray) -> float:
    diff = x - y
    sd = float(np.std(diff, ddof=1)) if len(diff) > 1 else 0.0
    return round(float(np.mean(diff) / sd), 4) if sd > 1e-9 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval_split", choices=["val", "test"], default="val")
    parser.add_argument("--init_summary", default=str(ROOT / "experiments/m1_init_mastery_qwen25_3b_val/summary.json"))
    args = parser.parse_args()

    out_root = ROOT / "experiments" / "allocation" / args.eval_split
    jobs = json.loads((out_root / "t7_jobs.json").read_text(encoding="utf-8"))
    init_d = json.loads(Path(args.init_summary).read_text(encoding="utf-8"))
    init_vec = np.array([init_d["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=float)

    by_mb: Dict[tuple, List[Dict]] = defaultdict(list)
    for j in jobs:
        sp = Path(j["output_dir"]) / "summary.json"
        if not sp.exists():
            continue
        sd = json.loads(sp.read_text(encoding="utf-8"))
        vec = np.array([sd["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=float)
        # Damaged node = drops relative to initial mastery (or > 1pp drop)
        damaged = int((vec < init_vec).sum())
        damaged_1pp = int((vec < init_vec - 0.01).sum())
        by_mb[(j["method"], float(j["budget_tier"]))].append(
            {
                "seed": j["seed"],
                "overall_ex": float(sd["overall_ex"]),
                "node_mean_ex": float(vec.mean()),
                "damaged_nodes": damaged,
                "damaged_nodes_1pp": damaged_1pp,
                "worst_node_ex": float(vec.min()),
            }
        )

    table: Dict[str, Dict] = {}
    for (m, b), rows in sorted(by_mb.items()):
        rows.sort(key=lambda r: r["seed"])
        key = f"{m}@b{int(round(b * 100))}"
        table[key] = {
            "method": m,
            "budget": b,
            "n_seeds": len(rows),
            "overall_ex_mean": round(float(np.mean([r["overall_ex"] for r in rows])), 4),
            "overall_ex_std": round(float(np.std([r["overall_ex"] for r in rows])), 4),
            "node_mean_ex": round(float(np.mean([r["node_mean_ex"] for r in rows])), 4),
            "damaged_nodes_mean": round(float(np.mean([r["damaged_nodes"] for r in rows])), 2),
            "damaged_nodes_std": round(float(np.std([r["damaged_nodes"] for r in rows])), 2),
            "damaged_nodes_1pp_mean": round(float(np.mean([r["damaged_nodes_1pp"] for r in rows])), 2),
            "worst_node_ex_mean": round(float(np.mean([r["worst_node_ex"] for r in rows])), 4),
        }

    # Dedicated paired comparison: Consequence (Greedy & IP) vs Highest-Error-Rate-First (CRITICAL BASELINE)
    critical_cmp = {}
    for b in [0.10, 0.20, 0.30, 0.50]:
        bt = f"b{int(round(b * 100))}"
        err_rows = sorted(by_mb.get(("highest_error_rate", b), []), key=lambda r: r["seed"])
        if not err_rows:
            continue
        for prop in ["consequence_greedy", "consequence_ip"]:
            p_rows = sorted(by_mb.get((prop, b), []), key=lambda r: r["seed"])
            if len(p_rows) != len(err_rows) or not p_rows:
                continue
            ex_p = np.array([r["overall_ex"] for r in p_rows])
            ex_e = np.array([r["overall_ex"] for r in err_rows])
            dm_p = np.array([r["damaged_nodes"] for r in p_rows])
            dm_e = np.array([r["damaged_nodes"] for r in err_rows])
            wn_p = np.array([r["worst_node_ex"] for r in p_rows])
            wn_e = np.array([r["worst_node_ex"] for r in err_rows])

            pv_ex = float(ttest_rel(ex_p, ex_e).pvalue) if np.std(ex_p - ex_e) > 1e-9 else 1.0
            pv_dm = float(ttest_rel(dm_p, dm_e).pvalue) if np.std(dm_p - dm_e) > 1e-9 else 1.0
            critical_cmp[f"{prop}_vs_highest_error_rate@{bt}"] = {
                "delta_overall_ex": round(float(np.mean(ex_p - ex_e)), 4),
                "p_overall_ex": round(pv_ex, 4),
                "d_overall_ex": cohens_d(ex_p, ex_e),
                "delta_damaged_nodes": round(float(np.mean(dm_p - dm_e)), 2),
                "p_damaged_nodes": round(pv_dm, 4),
                "d_damaged_nodes": cohens_d(dm_p, dm_e),
                "delta_worst_node_ex": round(float(np.mean(wn_p - wn_e)), 4),
            }

    out_json = ROOT / f"results/tables/t7_allocation_{args.eval_split}.json"
    out_json.write_text(json.dumps({"summary_table": table, "critical_comparison": critical_cmp}, indent=2, ensure_ascii=False), encoding="utf-8")

    # Plot budget curves (overall EX & damaged nodes)
    budgets = [0.10, 0.20, 0.30, 0.50]
    methods_plot = [
        ("random_human", "Random Human", "--o"),
        ("coannotating_conf", "CoAnnotating (Conf)", "--s"),
        ("weakest_node_first", "Weakest Node First", "--^"),
        ("highest_error_rate", "Highest Error Rate (Key Baseline)", "-d"),
        ("consequence_greedy", "Ours: Consequence Greedy", "-o"),
        ("consequence_ip", "Ours: Consequence IP", "-*"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for m, label, style in methods_plot:
        xs, ys_ex, ys_dm = [], [], []
        for b in budgets:
            k = f"{m}@b{int(round(b * 100))}"
            if k in table:
                xs.append(b * 100)
                ys_ex.append(table[k]["overall_ex_mean"] * 100)
                ys_dm.append(table[k]["damaged_nodes_mean"])
        if xs:
            axes[0].plot(xs, ys_ex, style, label=label, linewidth=2)
            axes[1].plot(xs, ys_dm, style, label=label, linewidth=2)

    if "all_llm@b0" in table:
        axes[0].axhline(table["all_llm@b0"]["overall_ex_mean"] * 100, color="gray", linestyle=":", label="All LLM (0%)")
        axes[1].axhline(table["all_llm@b0"]["damaged_nodes_mean"], color="gray", linestyle=":", label="All LLM (0%)")
    if "all_human@b100" in table:
        axes[0].axhline(table["all_human@b100"]["overall_ex_mean"] * 100, color="black", linestyle="-.", label="All Human (100%)")
        axes[1].axhline(table["all_human@b100"]["damaged_nodes_mean"], color="black", linestyle="-.", label="All Human (100%)")

    axes[0].set_title(f"Overall EX vs Human Budget ({args.eval_split.upper()})")
    axes[0].set_xlabel("Human Annotation Budget (%)")
    axes[0].set_ylabel("Overall Execution Accuracy (%)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].set_title(f"Damaged Capability Nodes vs Human Budget ({args.eval_split.upper()})")
    axes[1].set_xlabel("Human Annotation Budget (%)")
    axes[1].set_ylabel("Damaged Nodes Count (lower is better)")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    fig_path = ROOT / f"results/figures/t7_budget_curves_{args.eval_split}.png"
    plt.savefig(fig_path, dpi=180)
    plt.close()

    # Write Gate 3 / H2 Markdown report
    lines = [
        f"# T7 人工预算分配与 6 基线对比报告（`{args.eval_split.upper()}`）",
        "",
        "| 方法 | 预算 | Overall EX (mean±std) | Damaged Nodes | Worst-Node EX |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ]
    for k, v in table.items():
        lines.append(
            f"| `{v['method']}` | {int(round(v['budget']*100))}% | {v['overall_ex_mean']*100:.2f} ± {v['overall_ex_std']*100:.2f}% | {v['damaged_nodes_mean']:.2f} ± {v['damaged_nodes_std']:.2f} | {v['worst_node_ex_mean']*100:.2f}% |"
        )
    lines.extend(["", "## 重点对照：本方法（Consequence Greedy / IP）vs 按错误率分配（Highest Error Rate）", "", "```json", json.dumps(critical_cmp, indent=2, ensure_ascii=False), "```"])
    rep_path = ROOT / f"results/analysis/t7_gate3_h2_report_{args.eval_split}.md"
    rep_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Saved {out_json}, {fig_path}, {rep_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Pre-annotation sampled error profile estimator (T3).

Strictly separates:
1. Full-pool ground-truth error profile (ONLY for research analysis & evaluation; NEVER fed to consequence models).
2. Pre-annotation m-sample estimated error profile per capability node (the ONLY error input allowed for consequence models).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS

ERROR_CATEGORIES = [
    "syntax_error",
    "schema_error",
    "function_error",
    "runtime_error",
    "timeout",
    "empty_result",
    "wrong_result",
]


def compute_node_error_profile(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    by_node: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        for cap in r.get("capabilities", []):
            by_node[cap].append(r)

    profile: Dict[str, Dict[str, Any]] = {}
    for nid in NODE_IDS:
        items = by_node.get(nid, [])
        n = len(items)
        if n == 0:
            profile[nid] = {
                "count": 0,
                "error_rate": None,
                "accuracy": None,
                "error_type_rates": {c: 0.0 for c in ERROR_CATEGORIES},
            }
            continue
        wrong = [it for it in items if not it.get("is_correct", False)]
        err_rate = len(wrong) / n
        cat_counts = Counter(it.get("error_category", "wrong_result") for it in wrong)
        profile[nid] = {
            "count": n,
            "error_rate": round(err_rate, 4),
            "accuracy": round(1.0 - err_rate, 4),
            "error_type_rates": {c: round(cat_counts[c] / n, 4) for c in ERROR_CATEGORIES},
        }
    return profile


def estimate_sampled_profile(
    records: List[Dict[str, Any]],
    m: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """Sample up to m items per capability node (without replacement) and estimate error profile.

    Tracks exact unique items inspected so total human audit cost is accounted for in budget.
    """
    rng = random.Random(seed)
    by_node: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        for cap in r.get("capabilities", []):
            by_node[cap].append(r)

    sampled_uids = set()
    est_profile: Dict[str, Dict[str, Any]] = {}
    for nid in NODE_IDS:
        items = by_node.get(nid, [])
        k = min(m, len(items))
        chosen = rng.sample(items, k) if k > 0 else []
        for it in chosen:
            sampled_uids.add(it["uid"])
        if k == 0:
            est_profile[nid] = {
                "sampled_m": 0,
                "error_rate": None,
                "error_type_rates": {c: 0.0 for c in ERROR_CATEGORIES},
            }
            continue
        wrong = [it for it in chosen if not it.get("is_correct", False)]
        cat_counts = Counter(it.get("error_category", "wrong_result") for it in wrong)
        est_profile[nid] = {
            "sampled_m": k,
            "error_rate": round(len(wrong) / k, 4),
            "error_type_rates": {c: round(cat_counts[c] / k, 4) for c in ERROR_CATEGORIES},
        }

    return {
        "m_per_node": m,
        "seed": seed,
        "unique_human_audit_items": len(sampled_uids),
        "profile": est_profile,
    }


def compare_profiles(truth: Dict[str, Dict[str, Any]], est: Dict[str, Dict[str, Any]]) -> Dict[str, float]:
    t_vals, e_vals = [], []
    for nid in NODE_IDS:
        tv = truth[nid]["error_rate"]
        ev = est[nid]["error_rate"]
        if tv is not None and ev is not None:
            t_vals.append(tv)
            e_vals.append(ev)
    t_arr = np.array(t_vals, dtype=float)
    e_arr = np.array(e_vals, dtype=float)
    mae = float(np.mean(np.abs(t_arr - e_arr)))
    rmse = float(np.sqrt(np.mean((t_arr - e_arr) ** 2)))
    max_err = float(np.max(np.abs(t_arr - e_arr)))
    rho = float(spearmanr(t_arr, e_arr).statistic) if len(t_arr) >= 3 else float("nan")
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "max_abs_err": round(max_err, 4),
        "spearman_rho": round(rho, 4) if not np.isnan(rho) else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions_jsonl", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--m_tiers", type=int, nargs="+", default=[10, 25, 50])
    parser.add_argument("--num_trials", type=int, default=20)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in Path(args.predictions_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    full_truth = compute_node_error_profile(records)
    (out_dir / "full_truth_ONLY_FOR_EVAL.json").write_text(
        json.dumps(
            {
                "WARNING": "FULL GROUND-TRUTH ERROR PROFILE — NEVER PASS TO CONSEQUENCE MODELS",
                "num_records": len(records),
                "profile": full_truth,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    tier_reports = {}
    for m in args.m_tiers:
        maes, rmses, rhos, audit_costs = [], [], [], []
        first_est = None
        for t in range(args.num_trials):
            est_obj = estimate_sampled_profile(records, m=m, seed=1000 + t)
            if first_est is None:
                first_est = est_obj
            cmp = compare_profiles(full_truth, est_obj["profile"])
            maes.append(cmp["mae"])
            rmses.append(cmp["rmse"])
            if cmp["spearman_rho"] is not None:
                rhos.append(cmp["spearman_rho"])
            audit_costs.append(est_obj["unique_human_audit_items"])

        (out_dir / f"estimated_profile_m{m}.json").write_text(
            json.dumps(first_est, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        tier_reports[f"m={m}"] = {
            "mean_unique_audit_items": round(float(np.mean(audit_costs)), 1),
            "mae_mean": round(float(np.mean(maes)), 4),
            "mae_std": round(float(np.std(maes)), 4),
            "rmse_mean": round(float(np.mean(rmses)), 4),
            "spearman_mean": round(float(np.mean(rhos)), 4) if rhos else None,
        }

    (out_dir / "estimation_gap_summary.json").write_text(
        json.dumps(tier_reports, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(tier_reports, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

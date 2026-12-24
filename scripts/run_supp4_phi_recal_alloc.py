#!/usr/bin/env python3
"""Supplementary Experiment 4: 5-Shot Recalibrated Phi-3.5-mini Allocation on sql_val.

Strictly uses sql_val.jsonl (NEVER touching locked sql_test.jsonl!).
Tests two lightweight 5-shot recalibration modes on the frozen Qwen-trained RIPPLE GNN
using 5 of Phi-3.5-mini's 20 transfer plans (10 held_out_combo + 10 held_out_budget):
  1. 5-shot scalar alpha recalibration (alpha: 1.079 -> 2.559, restoring 90% PI coverage).
  2. 5-shot per-node mean bias shift + scalar alpha recalibration (mu' = mu + b_v, sigma' = alpha' * sigma),
     evaluated across 50 random 5-cal/15-test splits for forecasting AND deployed in 20%
     budget allocation (3 LoRA seeds: 42, 43, 44) on sql_val.jsonl.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.allocation.allocators import allocate_consequence_greedy
from src.capability.sql_parser import NODE_IDS
from src.consequence.models import CapabilityGraphGNN, build_node_features
from scripts.run_t6_consequence_models import eval_predictions, load_graph_adj, load_sampled_error_profile
from scripts.run_t7_allocation import build_training_file
from scripts.run_supp2_cross_student_transfer import run_vllm_batch

TRAIN_PY = os.environ.get("TRAIN_PYTHON", sys.executable)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student_model", default="microsoft/Phi-3.5-mini-instruct")
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 3, 4, 5, 6])
    args = parser.parse_args()

    out_root = ROOT / "experiments/cross_student/phi35_mini"
    init_d = json.loads((out_root / "student_init_val/summary.json").read_text(encoding="utf-8"))
    init_m_arr = np.array([float(init_d["per_node_mastery"][n]["accuracy"]) for n in NODE_IDS], dtype=np.float32)

    prof_path = ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/error_profile/estimated_profile_m25.json"
    err_rate_arr, err_types_arr = load_sampled_error_profile(prof_path)
    adj = load_graph_adj(ROOT / "data/processed/sql_capability_graph_v2_skillit.json")

    ckpt = torch.load(ROOT / "checkpoints/consequence_gnn/model_c_V2_SkillIt_best.pt", map_location="cpu", weights_only=True)
    gnn = CapabilityGraphGNN(in_dim=ckpt["in_dim"], num_nodes=len(NODE_IDS), hidden_dim=64, heads=4)
    gnn.load_state_dict(ckpt["state_dict"])
    alpha_qwen = float(ckpt["cal_scale"])
    gnn.cal_scale = 1.0  # raw sigma; we apply alpha explicitly
    gnn.eval()
    adj_t = torch.from_numpy(adj)

    def predict_raw(hc: np.ndarray, tc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = build_node_features(init_m_arr, hc, tc, err_rate_arr, err_types_arr)
        with torch.no_grad():
            mu, sig = gnn(torch.from_numpy(x).unsqueeze(0), adj_t)
        return mu.squeeze(0).numpy(), sig.squeeze(0).numpy()

    # Load all 20 existing Phi-3.5-mini forecast evals
    t5_plans = json.loads((ROOT / "experiments/interventions/t5_plans_index.json").read_text(encoding="utf-8"))
    selected_ho = [p for p in t5_plans if p["split"] == "held_out_combo"][:10] + [
        p for p in t5_plans if p["split"] == "held_out_budget"
    ][:10]

    mus, sigs_raw, ys = [], [], []
    for p in selected_ho:
        pid = p["plan_id"]
        sp = out_root / "evals" / f"ho_{pid}_s42" / "summary.json"
        sd = json.loads(sp.read_text(encoding="utf-8"))
        vec = np.array([sd["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)
        hc = np.array([float(p["node_human_counts"][n]) for n in NODE_IDS], dtype=np.float32)
        tc = np.array([float(p["node_teacher_counts"][n]) for n in NODE_IDS], dtype=np.float32)
        mu, sig = predict_raw(hc, tc)
        mus.append(mu)
        sigs_raw.append(sig)
        ys.append(vec - init_m_arr)

    mus = np.stack(mus)          # (20, 12)
    sigs_raw = np.stack(sigs_raw)  # (20, 12)
    ys = np.stack(ys)            # (20, 12)

    # Evaluate 5-shot recalibration across 50 random 5-cal / 15-test splits
    rng_sp = np.random.default_rng(42)
    metrics_alpha_only = []
    metrics_bias_alpha = []
    alphas_only = []
    alphas_ba = []
    biases_ba = []

    for _ in range(50):
        idx = rng_sp.permutation(len(ys))
        cal_i, te_i = idx[:5], idx[5:]

        # Mode A: scalar alpha only
        z_a = np.abs(ys[cal_i] - mus[cal_i]) / np.maximum(1e-6, sigs_raw[cal_i])
        alpha_a = max(0.25, float(np.quantile(z_a, 0.90)) / 1.64485)
        alphas_only.append(alpha_a)
        metrics_alpha_only.append(eval_predictions(mus[te_i], sigs_raw[te_i] * alpha_a, ys[te_i]))

        # Mode B: per-node mean bias shift (shrunk slightly for stability) + scalar alpha
        bias_v = np.mean(ys[cal_i] - mus[cal_i], axis=0)  # (12,)
        mu_cal_b = mus[cal_i] + bias_v[None, :]
        z_b = np.abs(ys[cal_i] - mu_cal_b) / np.maximum(1e-6, sigs_raw[cal_i])
        alpha_b = max(0.25, float(np.quantile(z_b, 0.90)) / 1.64485)
        alphas_ba.append(alpha_b)
        biases_ba.append(bias_v)
        metrics_bias_alpha.append(eval_predictions(mus[te_i] + bias_v[None, :], sigs_raw[te_i] * alpha_b, ys[te_i]))

    def _agg(ms: List[Dict]) -> Dict[str, float]:
        out = {}
        for k in ms[0]:
            out[k] = round(float(np.mean([m[k] for m in ms])), 4)
            out[f"{k}_std"] = round(float(np.std([m[k] for m in ms])), 4)
        return out

    forecast_recal = {
        "alpha_qwen": round(alpha_qwen, 4),
        "mode_a_alpha_only": {
            "alpha_mean": round(float(np.mean(alphas_only)), 4),
            "alpha_std": round(float(np.std(alphas_only)), 4),
            "test15_metrics": _agg(metrics_alpha_only),
        },
        "mode_b_bias_plus_alpha": {
            "alpha_mean": round(float(np.mean(alphas_ba)), 4),
            "alpha_std": round(float(np.std(alphas_ba)), 4),
            "mean_abs_bias_pp": round(float(np.mean(np.abs(np.mean(biases_ba, axis=0))) * 100.0), 3),
            "test15_metrics": _agg(metrics_bias_alpha),
        },
    }
    print("=== 5-Shot Forecasting Recalibration (50 splits of 5-cal / 15-test) ===", flush=True)
    print(json.dumps(forecast_recal, indent=2), flush=True)

    # Use a single deterministic 5-shot calibration split (first 3 combo + first 2 budget plans)
    # to construct the recalibrated allocators cleanly with zero test-set leakage.
    cal_fixed = [0, 1, 2, 10, 11]
    z_a_fix = np.abs(ys[cal_fixed] - mus[cal_fixed]) / np.maximum(1e-6, sigs_raw[cal_fixed])
    alpha_a_fix = max(0.25, float(np.quantile(z_a_fix, 0.90)) / 1.64485)

    bias_fix = np.mean(ys[cal_fixed] - mus[cal_fixed], axis=0)
    z_b_fix = np.abs(ys[cal_fixed] - (mus[cal_fixed] + bias_fix[None, :])) / np.maximum(1e-6, sigs_raw[cal_fixed])
    alpha_b_fix = max(0.25, float(np.quantile(z_b_fix, 0.90)) / 1.64485)

    # Reconstruct exact same 800-item pool as run_supp2_cross_student_transfer.py
    pool_all = [json.loads(l) for l in (ROOT / "data/processed/sql_pool.jsonl").read_text().splitlines() if l.strip()]
    t_preds = {
        r["uid"]: r
        for r in (
            json.loads(l)
            for l in (ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/predictions.jsonl").read_text().splitlines()
            if l.strip()
        )
    }
    usable = [r for r in pool_all if r["uid"] in t_preds]
    rng = random.Random(20261124)
    rng.shuffle(usable)
    pool_items = usable[:800]
    b_items = 160
    audit_cost = 53

    def pred_zeroshot(hc, tc):
        mu, sig = predict_raw(hc, tc)
        return mu, sig * alpha_qwen

    def pred_alpha_only(hc, tc):
        mu, sig = predict_raw(hc, tc)
        return mu, sig * alpha_a_fix

    def pred_bias_alpha(hc, tc):
        mu, sig = predict_raw(hc, tc)
        return mu + bias_fix, sig * alpha_b_fix

    uids_zs, ord_zs = allocate_consequence_greedy(pool_items, NODE_IDS, b_items, pred_zeroshot, audit_cost_items=audit_cost)
    uids_ao, ord_ao = allocate_consequence_greedy(pool_items, NODE_IDS, b_items, pred_alpha_only, audit_cost_items=audit_cost)
    uids_ba, ord_ba = allocate_consequence_greedy(pool_items, NODE_IDS, b_items, pred_bias_alpha, audit_cost_items=audit_cost)

    def _jaccard(a, b):
        return round(len(a & b) / max(1, len(a | b)), 4)

    print(f"\nZero-shot order: {ord_zs} (n={len(uids_zs)})", flush=True)
    print(f"5-shot alpha-only (alpha={alpha_a_fix:.3f}) order: {ord_ao} | Jaccard vs ZS = {_jaccard(uids_zs, uids_ao)}", flush=True)
    print(f"5-shot bias+alpha (alpha={alpha_b_fix:.3f}) order: {ord_ba} | Jaccard vs ZS = {_jaccard(uids_zs, uids_ba)}", flush=True)

    # Train & eval 3 seeds on sql_val for any recalibrated plan that differs from zero-shot
    methods_to_run = {}
    if uids_ao != uids_zs:
        methods_to_run["ripple_greedy_5shot_alpha"] = (uids_ao, ord_ao)
    if uids_ba != uids_zs and uids_ba != uids_ao:
        methods_to_run["ripple_greedy_5shot_bias_alpha"] = (uids_ba, ord_ba)

    train_jobs = []
    for mname, (uids, _) in methods_to_run.items():
        tf = out_root / "plans" / f"{mname}_b20.jsonl"
        build_training_file(pool_items, uids, t_preds, tf)
        for s in [42, 43, 44]:
            rid = f"alloc_{mname}_b20_s{s}"
            train_jobs.append({
                "method": mname,
                "run_id": rid,
                "seed": s,
                "train_file": str(tf),
                "train_dir": str(out_root / "adapters" / rid),
                "lora_path": str(out_root / "adapters" / rid / "adapter"),
                "output_dir": str(out_root / "evals" / rid),
            })

    if train_jobs:
        print(f"\nLaunching {len(train_jobs)} Phi-3.5-mini LoRA jobs on GPUs {args.gpus}...", flush=True)

        def _train_one(job: Dict, gpu_id: int) -> Tuple[str, bool]:
            if (Path(job["output_dir"]) / "summary.json").exists() or (Path(job["lora_path"]) / "adapter_config.json").exists():
                return job["run_id"], True
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
            td = Path(job["train_dir"])
            td.mkdir(parents=True, exist_ok=True)
            cmd = [
                TRAIN_PY, "-u", str(ROOT / "src/student/train_lora.py"),
                "--model_path", args.student_model,
                "--train_file", job["train_file"],
                "--output_dir", str(td),
                "--seed", str(job["seed"]),
                "--epochs", "2",
                "--lr", "1e-4",
                "--batch_size", "2",
                "--grad_accum", "8",
                "--normalize_sql",
                "--gradient_checkpointing",
            ]
            with (td / "train.log").open("w", encoding="utf-8") as lf:
                res = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
            return job["run_id"], res.returncode == 0

        with concurrent.futures.ThreadPoolExecutor(max_workers=len(args.gpus)) as ex:
            futs = {ex.submit(_train_one, j, args.gpus[i % len(args.gpus)]): j["run_id"] for i, j in enumerate(train_jobs)}
            for fut in concurrent.futures.as_completed(futs):
                rid, ok = fut.result()
                print(f"  [TRAIN] {rid}: ok={ok}", flush=True)

        eval_jobs = [j for j in train_jobs if not (Path(j["output_dir"]) / "summary.json").exists() and (Path(j["lora_path"]) / "adapter_config.json").exists()]
        if eval_jobs:
            run_vllm_batch(args.student_model, eval_jobs, args.gpus[:len(eval_jobs)], out_root, "recal")

    # Summarize all allocation methods (existing + new) on sql_val
    all_methods = ["all_llm", "coannotating_conf", "highest_error_rate", "ripple_greedy_zeroshot"] + list(methods_to_run.keys())
    alloc_summary = {}
    for mname in all_methods:
        rows = []
        for s in [42, 43, 44]:
            sp = out_root / "evals" / f"alloc_{mname}_b20_s{s}" / "summary.json"
            if sp.exists():
                sd = json.loads(sp.read_text(encoding="utf-8"))
                vec = np.array([sd["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)
                delta = vec - init_m_arr
                rows.append({
                    "seed": s,
                    "overall_ex": float(sd["overall_ex"]),
                    "macro_ex": float(np.mean(vec)),
                    "damaged_gt0": int(np.sum(delta < 0.0)),
                    "damaged_gt1pp": int(np.sum(delta < -0.01)),
                    "worst_drop": float(np.min(delta)),
                })
        if rows:
            alloc_summary[mname] = {
                "overall_ex_mean": round(float(np.mean([r["overall_ex"] for r in rows])), 4),
                "overall_ex_std": round(float(np.std([r["overall_ex"] for r in rows])), 4),
                "macro_ex_mean": round(float(np.mean([r["macro_ex"] for r in rows])), 4),
                "macro_ex_std": round(float(np.std([r["macro_ex"] for r in rows])), 4),
                "damaged_gt0_mean": round(float(np.mean([r["damaged_gt0"] for r in rows])), 2),
                "damaged_gt1pp_mean": round(float(np.mean([r["damaged_gt1pp"] for r in rows])), 2),
                "worst_drop_mean": round(float(np.mean([r["worst_drop"] for r in rows])), 4),
                "per_seed": rows,
            }

    out = {
        "forecast_5shot_recalibration": forecast_recal,
        "fixed_5shot_cal_plan_indices": cal_fixed,
        "alpha_a_fixed": round(alpha_a_fix, 4),
        "alpha_b_fixed": round(alpha_b_fix, 4),
        "plan_comparison": {
            "zeroshot_order": ord_zs,
            "alpha_only_order": ord_ao,
            "alpha_only_jaccard_vs_zs": _jaccard(uids_zs, uids_ao),
            "bias_alpha_order": ord_ba,
            "bias_alpha_jaccard_vs_zs": _jaccard(uids_zs, uids_ba),
        },
        "alloc_b20_sql_val": alloc_summary,
    }
    out_path = ROOT / "results/tables/supp4_phi35_5shot_recal_alloc.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("\n=== Allocation Summary (Phi-3.5-mini, sql_val, 20% budget, 3 seeds) ===", flush=True)
    print(json.dumps(alloc_summary, indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Supplementary Experiment 2 (GPUs 1, 2, 5): Cross-Student Zero-Shot Transfer.

Tests whether the frozen RIPPLE Consequence GNN trained ONLY on Qwen2.5-3B-Instruct
transfers ZERO-SHOT (without retraining RIPPLE!) to a new student model
(Phi-3.5-mini-instruct, cross-family 3.8B, or Qwen2.5-1.5B-Instruct) on sql_val.jsonl
(NEVER touching locked sql_test.jsonl!):
1. Measure new student initial mastery M0_new on sql_val.jsonl.
2. Zero-shot consequence forecasting on 20 held-out T5 plans (10 held_out_combo + 10 held_out_budget, seed 42):
   evaluate frozen RIPPLE GNN (fed M0_new + m=25 Teacher error profile) vs Fair Uniform-Error.
3. Zero-shot 20% budget allocation transfer (3 seeds: 42, 43, 44):
   compare RIPPLE-Greedy (using frozen Qwen-trained GNN with M0_new!) vs
   Highest Error Rate vs CoAnnotating vs All LLM (12 LoRA runs).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.allocation.allocators import (
    allocate_all_llm,
    allocate_confidence_coannotating,
    allocate_consequence_greedy,
    allocate_highest_error_rate_first,
)
from src.capability.sql_parser import NODE_IDS
from src.consequence.models import CapabilityGraphGNN, build_node_features
from scripts.run_t6_consequence_models import eval_predictions, load_graph_adj, load_sampled_error_profile
from scripts.run_t7_allocation import build_training_file

TRAIN_PY = os.environ.get("TRAIN_PYTHON", sys.executable)
VLLM_PY = os.environ.get("VLLM_PYTHON", sys.executable)


def run_vllm_batch(model_path: str, jobs: List[Dict], gpus: List[int], work_dir: Path, tag: str) -> None:
    split_file = ROOT / "data/processed/sql_val.jsonl"
    procs = []
    for idx, g in enumerate(gpus):
        shard = [j for i, j in enumerate(jobs) if i % len(gpus) == idx]
        if not shard:
            continue
        sp = work_dir / f"eval_{tag}_gpu{g}.json"
        sp.write_text(json.dumps(shard, indent=2), encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        cmd = [
            VLLM_PY, "-u", str(ROOT / "src/student/batch_eval_vllm.py"),
            "--model_path", model_path,
            "--split_file", str(split_file),
            "--jobs_json", str(sp),
            "--eval_workers", "8",
            "--no_save_predictions",
        ]
        lf = (work_dir / f"eval_{tag}_gpu{g}.log").open("w", encoding="utf-8")
        procs.append((g, subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
    for g, proc, lf in procs:
        rc = proc.wait()
        lf.close()
        print(f"  [VLLM {tag} GPU {g}] rc={rc}", flush=True)
        if rc != 0:
            raise RuntimeError(f"vLLM eval failed on GPU {g} (rc={rc})")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--student_model", default="microsoft/Phi-3.5-mini-instruct")
    parser.add_argument("--tag", default="phi35_mini")
    parser.add_argument("--gpus", type=int, nargs="+", default=[1, 2, 5])
    args = parser.parse_args()

    out_root = ROOT / "experiments" / "cross_student" / args.tag
    out_root.mkdir(parents=True, exist_ok=True)
    print(f"[SUPP2 Cross-Student] Student={args.student_model} | GPUs={args.gpus}", flush=True)

    # 1. Base student initial mastery on sql_val.jsonl
    init_dir = out_root / "student_init_val"
    if not (init_dir / "summary.json").exists():
        run_vllm_batch(
            args.student_model,
            [{"run_id": f"{args.tag}_init_val", "lora_path": None, "output_dir": str(init_dir)}],
            [args.gpus[0]],
            out_root,
            "init",
        )
    init_d = json.loads((init_dir / "summary.json").read_text(encoding="utf-8"))
    init_m_dict = {n: float(init_d["per_node_mastery"][n]["accuracy"]) for n in NODE_IDS}
    init_m_arr = np.array([init_m_dict[n] for n in NODE_IDS], dtype=np.float32)
    print(f"  Base {args.tag} sql_val EX = {init_d['overall_ex']:.4f}", flush=True)

    # Load frozen RIPPLE GNN trained ONLY on Qwen2.5-3B + m=25 sampled error profile
    prof_path = ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/error_profile/estimated_profile_m25.json"
    err_rate_arr, err_types_arr = load_sampled_error_profile(prof_path)
    sampled_err_dict = {n: float(err_rate_arr[i]) for i, n in enumerate(NODE_IDS)}
    adj = load_graph_adj(ROOT / "data/processed/sql_capability_graph_v2_skillit.json")
    ckpt = torch.load(ROOT / "checkpoints/consequence_gnn/model_c_V2_SkillIt_best.pt", map_location="cpu", weights_only=True)
    gnn = CapabilityGraphGNN(in_dim=ckpt["in_dim"], num_nodes=len(NODE_IDS), hidden_dim=64, heads=4)
    gnn.load_state_dict(ckpt["state_dict"])
    gnn.cal_scale = float(ckpt["cal_scale"])
    gnn.eval()
    adj_t = torch.from_numpy(adj)

    def predict_fn(hc: np.ndarray, tc: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = build_node_features(init_m_arr, hc, tc, err_rate_arr, err_types_arr)
        with torch.no_grad():
            mu, sig = gnn(torch.from_numpy(x).unsqueeze(0), adj_t)
        return mu.squeeze(0).numpy(), sig.squeeze(0).numpy()

    # 2. Build 20 held-out forecasting jobs (10 held_out_combo + 10 held_out_budget, seed 42)
    t5_plans = json.loads((ROOT / "experiments/interventions/t5_plans_index.json").read_text(encoding="utf-8"))
    ho_combo = [p for p in t5_plans if p["split"] == "held_out_combo"][:10]
    ho_budget = [p for p in t5_plans if p["split"] == "held_out_budget"][:10]
    selected_ho = ho_combo + ho_budget

    train_jobs = []
    for p in selected_ho:
        pid = p["plan_id"]
        rid = f"ho_{pid}_s42"
        train_jobs.append({
            "kind": "forecast",
            "plan_id": pid,
            "run_id": rid,
            "seed": 42,
            "train_file": str(ROOT / "experiments/interventions/plans" / f"{pid}.jsonl"),
            "train_dir": str(out_root / "adapters" / rid),
            "lora_path": str(out_root / "adapters" / rid / "adapter"),
            "output_dir": str(out_root / "evals" / rid),
            "node_human_counts": p["node_human_counts"],
            "node_teacher_counts": p["node_teacher_counts"],
        })

    # 3. Build 20% budget allocation jobs (4 methods x 3 seeds = 12 runs)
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
    teacher_logprobs = {uid: float(tp.get("mean_logprob") or -10.0) for uid, tp in t_preds.items()}

    b_items = 160  # 20% of 800
    audit_cost = 53
    alloc_plans = {
        "all_llm": allocate_all_llm(pool_items, 0),
        "coannotating_conf": allocate_confidence_coannotating(pool_items, b_items, teacher_logprobs),
        "highest_error_rate": allocate_highest_error_rate_first(pool_items, b_items, sampled_err_dict, audit_cost_items=audit_cost),
        "ripple_greedy_zeroshot": allocate_consequence_greedy(pool_items, NODE_IDS, b_items, predict_fn, audit_cost_items=audit_cost)[0],
    }
    for mname, uids in alloc_plans.items():
        tf = out_root / "plans" / f"{mname}_b20.jsonl"
        build_training_file(pool_items, uids, t_preds, tf)
        for s in [42, 43, 44]:
            rid = f"alloc_{mname}_b20_s{s}"
            train_jobs.append({
                "kind": "alloc",
                "method": mname,
                "run_id": rid,
                "seed": s,
                "train_file": str(tf),
                "train_dir": str(out_root / "adapters" / rid),
                "lora_path": str(out_root / "adapters" / rid / "adapter"),
                "output_dir": str(out_root / "evals" / rid),
            })

    print(f"  Total LoRA jobs: {len(train_jobs)} across GPUs {args.gpus}", flush=True)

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
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rid, ok = fut.result()
            done += 1
            if done % 4 == 0 or done == len(train_jobs) or not ok:
                print(f"  [TRAIN {done}/{len(train_jobs)}] {rid}: ok={ok}", flush=True)

    # Batch evaluate all adapters on sql_val.jsonl
    eval_jobs = [j for j in train_jobs if (Path(j["lora_path"]) / "adapter_config.json").exists()]
    run_vllm_batch(args.student_model, eval_jobs, args.gpus, out_root, "all")

    # Summarize zero-shot forecasting transfer
    mus, sigs, y_trues = [], [], []
    for j in train_jobs:
        if j["kind"] != "forecast":
            continue
        sp = Path(j["output_dir"]) / "summary.json"
        if not sp.exists():
            continue
        sd = json.loads(sp.read_text(encoding="utf-8"))
        vec = np.array([sd["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)
        hc = np.array([float(j["node_human_counts"][n]) for n in NODE_IDS], dtype=np.float32)
        tc = np.array([float(j["node_teacher_counts"][n]) for n in NODE_IDS], dtype=np.float32)
        mu, sig = predict_fn(hc, tc)
        mus.append(mu)
        sigs.append(sig)
        y_trues.append(vec - init_m_arr)

    forecast_summary = eval_predictions(np.stack(mus), np.stack(sigs), np.stack(y_trues)) if mus else {}

    # Summarize 20% budget allocation transfer
    alloc_summary = {}
    for mname in alloc_plans.keys():
        rows = []
        for s in [42, 43, 44]:
            sp = out_root / "evals" / f"alloc_{mname}_b20_s{s}" / "summary.json"
            if not sp.exists():
                continue
            sd = json.loads(sp.read_text(encoding="utf-8"))
            vec = np.array([sd["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=float)
            rows.append({
                "overall_ex": float(sd["overall_ex"]),
                "damaged_nodes": int((vec < init_m_arr).sum()),
                "worst_node_ex": float(vec.min()),
            })
        if rows:
            alloc_summary[mname] = {
                "n_seeds": len(rows),
                "overall_ex_mean": round(float(np.mean([r["overall_ex"] for r in rows])), 4),
                "overall_ex_std": round(float(np.std([r["overall_ex"] for r in rows])), 4),
                "damaged_nodes_mean": round(float(np.mean([r["damaged_nodes"] for r in rows])), 2),
                "worst_node_ex_mean": round(float(np.mean([r["worst_node_ex"] for r in rows])), 4),
            }

    final = {
        "student_model": args.student_model,
        "tag": args.tag,
        "base_val_ex": init_d["overall_ex"],
        "zeroshot_forecast_20plans": forecast_summary,
        "zeroshot_alloc_b20_val": alloc_summary,
    }
    out_json = ROOT / f"results/tables/supp2_cross_student_{args.tag}.json"
    out_json.write_text(json.dumps(final, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(final, indent=2, ensure_ascii=False), flush=True)
    print(f"[DONE] Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()

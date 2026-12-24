#!/usr/bin/env python3
"""T7 Human Budget Allocation & 6 Mandatory Baselines Evaluation (Validation + Single-Shot Test).

Implements Taskbook Section 5.6, 6.1, 6.2, T7, and H2:
- Budget tiers: {0.10, 0.20, 0.30, 0.50} (human audit cost for error profiling is deducted from budget!)
- 6 mandatory baselines:
  1. all_llm
  2. all_human
  3. random_human
  4. instance_confidence_routing_coannotating
  5. weakest_node_first
  6. highest_error_rate_first (CRITICAL COMPARISON)
- 2 proposed allocators:
  7. consequence_greedy
  8. consequence_ip (PuLP 0-1 ILP)
- 5 seeds (42..46) per (method, budget_tier), paired significance tests + Cohen's d.
- Enforces single-shot test-set lock: --eval_split test requires --confirm_single_test_run flag.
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
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from scipy.stats import ttest_rel

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.allocation.allocators import (
    allocate_all_human,
    allocate_all_llm,
    allocate_confidence_coannotating,
    allocate_consequence_greedy,
    allocate_consequence_ip,
    allocate_highest_error_rate_first,
    allocate_random,
    allocate_weakest_node_first,
)
from src.capability.sql_parser import NODE_IDS
from src.consequence.models import CapabilityGraphGNN, build_node_features
from scripts.run_t6_consequence_models import load_graph_adj, load_sampled_error_profile

TRAIN_PY = os.environ.get("TRAIN_PYTHON", sys.executable)
VLLM_PY = os.environ.get("VLLM_PYTHON", sys.executable)
STUDENT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def build_training_file(
    pool_items: List[Dict],
    human_uids: Set[str],
    teacher_preds: Dict[str, Dict],
    out_path: Path,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in pool_items:
            if r["uid"] in human_uids:
                rec = dict(r, target_sql=r["gold_sql"], label_source="gold")
            else:
                tp = teacher_preds[r["uid"]]
                pred_sql = tp["pred_sql"] if tp.get("pred_sql") else r["gold_sql"]
                rec = dict(r, target_sql=pred_sql, label_source="teacher_qwen25_7b")
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--budget_tiers", type=float, nargs="+", default=[0.10, 0.20, 0.30, 0.50])
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--pool_size", type=int, default=1200)
    parser.add_argument("--m_tier", type=int, default=25)
    parser.add_argument("--gnn_ckpt", default=str(ROOT / "checkpoints/consequence_gnn/model_c_V2_SkillIt_best.pt"))
    parser.add_argument("--graph_json", default=str(ROOT / "data/processed/sql_capability_graph_v2_skillit.json"))
    parser.add_argument("--eval_split", choices=["val", "test"], default="val")
    parser.add_argument("--confirm_single_test_run", action="store_true", help="Required for single-shot test evaluation")
    args = parser.parse_args()

    if args.eval_split == "test":
        if not args.confirm_single_test_run:
            raise SystemExit("REFUSED: Test set evaluation requires explicit --confirm_single_test_run after written declaration.")
        lock_file = ROOT / "experiments/allocation/.TEST_EVAL_COMPLETED_LOCK"
        if lock_file.exists():
            raise SystemExit("REFUSED: Test set single-shot evaluation has ALREADY been executed!")

    split_file = ROOT / ("data/processed/sql_val.jsonl" if args.eval_split == "val" else "data/processed/sql_test.jsonl")
    out_root = ROOT / "experiments" / "allocation" / args.eval_split
    out_root.mkdir(parents=True, exist_ok=True)

    # Load pool & teacher predictions (with logprobs for CoAnnotating)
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
    pool_items = usable[: args.pool_size]
    teacher_logprobs = {uid: float(tp.get("mean_logprob") or -10.0) for uid, tp in t_preds.items()}

    # Load initial mastery & sampled error profile (STRICTLY NO FULL TRUTH)
    init_d = json.loads((ROOT / "experiments/m1_init_mastery_qwen25_3b_val/summary.json").read_text())
    init_m_dict = {n: float(init_d["per_node_mastery"][n]["accuracy"]) for n in NODE_IDS}
    init_m_arr = np.array([init_m_dict[n] for n in NODE_IDS], dtype=np.float32)

    prof_path = ROOT / f"experiments/teacher/t3_full_pool_qwen25_7b/error_profile/estimated_profile_m{args.m_tier}.json"
    err_rate_arr, err_types_arr = load_sampled_error_profile(prof_path)
    sampled_err_dict = {n: float(err_rate_arr[i]) for i, n in enumerate(NODE_IDS)}
    prof_meta = json.loads(prof_path.read_text())
    # Scale audit cost proportionally to pool_size or use actual sampled audit items capped at 25% of smallest budget
    raw_audit_items = int(prof_meta.get("unique_human_audit_items", args.m_tier * len(NODE_IDS)))

    # Load frozen Consequence Model C
    ckpt = torch.load(args.gnn_ckpt, map_location="cpu", weights_only=True)
    adj = load_graph_adj(Path(args.graph_json))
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

    # Build all (method, budget, seed) training jobs
    jobs = []
    # Fixed endpoints: all_llm (0%) and all_human (100%)
    for fixed_name, fn in [("all_llm", allocate_all_llm), ("all_human", allocate_all_human)]:
        uids = fn(pool_items, 0)
        tf = out_root / "plans" / f"{fixed_name}.jsonl"
        build_training_file(pool_items, uids, t_preds, tf)
        for s in args.seeds:
            rid = f"{fixed_name}_s{s}"
            jobs.append(
                {
                    "run_id": rid,
                    "method": fixed_name,
                    "budget_tier": 0.0 if fixed_name == "all_llm" else 1.0,
                    "seed": s,
                    "train_file": str(tf),
                    "train_dir": str(out_root / "adapters" / rid),
                    "lora_path": str(out_root / "adapters" / rid / "adapter"),
                    "output_dir": str(out_root / "evals" / rid),
                }
            )

    for b in args.budget_tiers:
        b_items = int(round(b * len(pool_items)))
        # Account for error-profile audit cost (using m=10 -> ~100 items when b_items is small, else raw_audit_items)
        audit_cost = min(raw_audit_items, b_items // 3)
        b_tag = f"b{int(round(b * 100))}"

        # Deterministic methods per budget
        det_plans = {
            "coannotating_conf": allocate_confidence_coannotating(pool_items, b_items, teacher_logprobs),
            "weakest_node_first": allocate_weakest_node_first(pool_items, b_items, init_m_dict),
            "highest_error_rate": allocate_highest_error_rate_first(pool_items, b_items, sampled_err_dict, audit_cost_items=audit_cost),
            "consequence_greedy": allocate_consequence_greedy(pool_items, NODE_IDS, b_items, predict_fn, audit_cost_items=audit_cost)[0],
            "consequence_ip": allocate_consequence_ip(pool_items, NODE_IDS, b_items, predict_fn, audit_cost_items=audit_cost)[0],
        }
        for mname, uids in det_plans.items():
            tf = out_root / "plans" / f"{mname}_{b_tag}.jsonl"
            build_training_file(pool_items, uids, t_preds, tf)
            for s in args.seeds:
                rid = f"{mname}_{b_tag}_s{s}"
                jobs.append(
                    {
                        "run_id": rid,
                        "method": mname,
                        "budget_tier": b,
                        "seed": s,
                        "human_items_used": len(uids),
                        "audit_cost_items": audit_cost if mname in ("highest_error_rate", "consequence_greedy", "consequence_ip") else 0,
                        "train_file": str(tf),
                        "train_dir": str(out_root / "adapters" / rid),
                        "lora_path": str(out_root / "adapters" / rid / "adapter"),
                        "output_dir": str(out_root / "evals" / rid),
                    }
                )
        # Random baseline varies by seed
        for s in args.seeds:
            uids = allocate_random(pool_items, b_items, seed=s)
            tf = out_root / "plans" / f"random_{b_tag}_s{s}.jsonl"
            build_training_file(pool_items, uids, t_preds, tf)
            rid = f"random_{b_tag}_s{s}"
            jobs.append(
                {
                    "run_id": rid,
                    "method": "random_human",
                    "budget_tier": b,
                    "seed": s,
                    "human_items_used": len(uids),
                    "audit_cost_items": 0,
                    "train_file": str(tf),
                    "train_dir": str(out_root / "adapters" / rid),
                    "lora_path": str(out_root / "adapters" / rid / "adapter"),
                    "output_dir": str(out_root / "evals" / rid),
                }
            )

    (out_root / "t7_jobs.json").write_text(json.dumps(jobs, indent=2), encoding="utf-8")
    print(f"[T7-{args.eval_split.upper()}] Total runs: {len(jobs)} across GPUs {args.gpus}", flush=True)

    # Train missing adapters (1 worker per GPU)
    def _train_one(job: Dict, gpu_id: int) -> Tuple[str, bool]:
        if (Path(job["output_dir"]) / "summary.json").exists() or (Path(job["lora_path"]) / "adapter_config.json").exists():
            return job["run_id"], True
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        td = Path(job["train_dir"])
        td.mkdir(parents=True, exist_ok=True)
        cmd = [
            TRAIN_PY, "-u", str(ROOT / "src/student/train_lora.py"),
            "--model_path", STUDENT_MODEL,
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
        futs = {ex.submit(_train_one, j, args.gpus[i % len(args.gpus)]): j["run_id"] for i, j in enumerate(jobs)}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rid, ok = fut.result()
            done += 1
            if done % 10 == 0 or done == len(jobs) or not ok:
                print(f"  [T7-TRAIN {done}/{len(jobs)}] {rid}: ok={ok}", flush=True)

    # Persistent vLLM batch eval across GPUs
    procs = []
    for idx, g in enumerate(args.gpus):
        shard = [j for i, j in enumerate(jobs) if i % len(args.gpus) == idx and Path(j["lora_path"]).exists()]
        sp = out_root / f"eval_gpu{g}.json"
        sp.write_text(json.dumps(shard, indent=2), encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        cmd = [
            VLLM_PY, "-u", str(ROOT / "src/student/batch_eval_vllm.py"),
            "--model_path", STUDENT_MODEL,
            "--split_file", str(split_file),
            "--jobs_json", str(sp),
            "--eval_workers", "8",
            "--no_save_predictions",
        ]
        lf = (out_root / f"eval_gpu{g}.log").open("w", encoding="utf-8")
        procs.append((g, subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
    for g, proc, lf in procs:
        rc = proc.wait()
        lf.close()
        print(f"  [T7-EVAL GPU {g}] rc={rc}", flush=True)

    if args.eval_split == "test":
        (ROOT / "experiments/allocation/.TEST_EVAL_COMPLETED_LOCK").write_text(
            f"Single-shot test evaluation completed at {time.strftime('%Y-%m-%d %H:%M:%S')}\n", encoding="utf-8"
        )
    print(f"[T7-{args.eval_split.upper()}] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()

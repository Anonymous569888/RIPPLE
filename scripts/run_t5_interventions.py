#!/usr/bin/env python3
"""T5 Intervention Dataset Generator (300+ Annotation Plans x 3 Seeds).

Strictly enforces Taskbook 5.4 & T5 held-out rules:
- 240 training plans + 30 held-out-combination plans + 30 held-out-budget plans = 300 plans.
- Verifies zero leakage of held-out capability combinations or held-out budget tiers into training.
- Runs real LoRA fine-tuning + persistent vLLM validation evaluation for every (plan, seed).
- Resumable: skips already-evaluated runs automatically.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS

TRAIN_PY = os.environ.get("TRAIN_PYTHON", sys.executable)
VLLM_PY = os.environ.get("VLLM_PYTHON", sys.executable)
STUDENT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

HELD_OUT_BUDGETS = [0.10, 0.30, 0.50]
TRAIN_BUDGETS = [0.25, 0.40, 0.60, 0.75, 0.90, 1.0]

# 3 held-out capability pairs that are NEVER jointly assigned to Teacher in training plans
HELD_OUT_TEACHER_PAIRS = [
    ("date_time_ops", "multi_table_join"),
    ("arithmetic_cast", "aggregation"),
    ("conditional_expr", "single_table_filter"),
]


def _violates_held_out_pairs(teacher_nodes: Set[str]) -> bool:
    for a, b in HELD_OUT_TEACHER_PAIRS:
        if a in teacher_nodes and b in teacher_nodes:
            return True
    return False


def generate_300_plans(
    pool_path: Path,
    teacher_preds_path: Path,
    out_root: Path,
    n_per_plan: int = 600,
    seed: int = 20261124,
) -> List[Dict]:
    out_root.mkdir(parents=True, exist_ok=True)
    plans_dir = out_root / "plans"
    plans_dir.mkdir(parents=True, exist_ok=True)
    index_path = out_root / "t5_plans_index.json"
    if index_path.exists():
        return json.loads(index_path.read_text(encoding="utf-8"))

    pool = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    t_preds = {
        r["uid"]: r
        for r in (json.loads(l) for l in teacher_preds_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }
    usable = [r for r in pool if r["uid"] in t_preds]
    by_node: Dict[str, List[Dict]] = defaultdict(list)
    for r in usable:
        for c in r["capabilities"]:
            by_node[c].append(r)

    rng = random.Random(seed)
    plans_meta: List[Dict] = []

    def _build_plan_spec(plan_id: str, split_tag: str, budget_ratio: float, forced_pair: Tuple[str, str] | None = None) -> Dict:
        # Decide node-level human vs teacher allocation matching approximate budget_ratio
        # Each node gets a human_fraction in [0, 1] and sample count weight
        k_teacher_nodes = max(1, min(len(NODE_IDS) - 1, int(round((1.0 - budget_ratio) * len(NODE_IDS)))))
        if budget_ratio == 0.0:
            teacher_nodes = set(NODE_IDS)
        elif budget_ratio == 1.0:
            teacher_nodes = set()
        elif forced_pair is not None:
            teacher_nodes = set(forced_pair)
            others = [n for n in NODE_IDS if n not in teacher_nodes]
            rng.shuffle(others)
            for n in others[: max(0, k_teacher_nodes - len(teacher_nodes))]:
                teacher_nodes.add(n)
        else:
            # Sample teacher_nodes without violating HELD_OUT_TEACHER_PAIRS
            for _ in range(200):
                cand = set(rng.sample(NODE_IDS, k_teacher_nodes))
                if not _violates_held_out_pairs(cand):
                    teacher_nodes = cand
                    break
            else:
                # Fallback: pick non-conflicting subset
                teacher_nodes = set()
                for n in rng.sample(NODE_IDS, len(NODE_IDS)):
                    if len(teacher_nodes) >= k_teacher_nodes:
                        break
                    if not _violates_held_out_pairs(teacher_nodes | {n}):
                        teacher_nodes.add(n)

        # Sample n_per_plan examples with diverse Dirichlet-like node mixture weights
        weights = [rng.gammavariate(1.5, 1.0) for _ in NODE_IDS]
        w_sum = sum(weights)
        quotas = {nid: max(15, int(round(n_per_plan * w / w_sum))) for nid, w in zip(NODE_IDS, weights)}

        chosen: Dict[str, Dict] = {}
        for nid in rng.sample(NODE_IDS, len(NODE_IDS)):
            cands = [r for r in by_node[nid] if r["uid"] not in chosen]
            rng.shuffle(cands)
            for r in cands[: quotas[nid]]:
                chosen[r["uid"]] = r
                if len(chosen) >= n_per_plan:
                    break
            if len(chosen) >= n_per_plan:
                break
        if len(chosen) < n_per_plan:
            rest = [r for r in usable if r["uid"] not in chosen]
            rng.shuffle(rest)
            for r in rest[: n_per_plan - len(chosen)]:
                chosen[r["uid"]] = r

        # Assign label source per item: if any of item's capabilities is in teacher_nodes -> teacher, else gold
        # Adjust to match target budget_ratio closely
        records = []
        node_human_counts = {n: 0 for n in NODE_IDS}
        node_teacher_counts = {n: 0 for n in NODE_IDS}
        n_human = 0
        for r in chosen.values():
            caps = set(r["capabilities"])
            if budget_ratio == 0.0:
                use_human = False
            elif budget_ratio == 1.0:
                use_human = True
            else:
                use_human = len(caps & teacher_nodes) == 0
            if use_human:
                n_human += 1
                rec = dict(r, target_sql=r["gold_sql"], label_source="gold")
                for c in r["capabilities"]:
                    node_human_counts[c] += 1
            else:
                tp = t_preds[r["uid"]]
                pred_sql = tp["pred_sql"] if tp.get("pred_sql") else r["gold_sql"]
                rec = dict(r, target_sql=pred_sql, label_source="teacher_qwen25_7b")
                for c in r["capabilities"]:
                    node_teacher_counts[c] += 1
            records.append(rec)

        plan_file = plans_dir / f"{plan_id}.jsonl"
        with plan_file.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        return {
            "plan_id": plan_id,
            "split": split_tag,
            "target_budget_tier": budget_ratio,
            "actual_human_ratio": round(n_human / max(1, len(records)), 4),
            "num_examples": len(records),
            "teacher_nodes": sorted(teacher_nodes),
            "node_human_counts": node_human_counts,
            "node_teacher_counts": node_teacher_counts,
            "plan_file": str(plan_file),
        }

    # 240 training plans
    for i in range(240):
        b = TRAIN_BUDGETS[i % len(TRAIN_BUDGETS)]
        plans_meta.append(_build_plan_spec(f"plan_{i:03d}", "train", b, forced_pair=None))

    # 30 held-out capability combination plans (using train budgets, forced held-out teacher pairs)
    for i in range(30):
        b = TRAIN_BUDGETS[(i + 1) % (len(TRAIN_BUDGETS) - 2) + 1]  # strictly in (0, 1)
        pair = HELD_OUT_TEACHER_PAIRS[i % len(HELD_OUT_TEACHER_PAIRS)]
        plans_meta.append(_build_plan_spec(f"plan_{240 + i:03d}", "held_out_combo", b, forced_pair=pair))

    # 30 held-out budget tier plans (strictly unseen budget tiers {0.10, 0.30, 0.50})
    for i in range(30):
        b = HELD_OUT_BUDGETS[i % len(HELD_OUT_BUDGETS)]
        plans_meta.append(_build_plan_spec(f"plan_{270 + i:03d}", "held_out_budget", b, forced_pair=None))

    # Strict leakage assertions
    for p in plans_meta:
        if p["split"] == "train":
            assert p["target_budget_tier"] not in HELD_OUT_BUDGETS, f"Budget leakage in {p['plan_id']}"
            assert not _violates_held_out_pairs(set(p["teacher_nodes"])), f"Combo leakage in {p['plan_id']}"

    index_path.write_text(json.dumps(plans_meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[T5-PREP] Generated {len(plans_meta)} plans with strict held-out verification PASS.", flush=True)
    return plans_meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--workers_per_gpu", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--start_plan", type=int, default=0)
    parser.add_argument("--end_plan", type=int, default=300)
    parser.add_argument("--chunk_size", type=int, default=30, help="Train chunk_size plans then batch-eval & clean adapters to save disk")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--only_prepare", action="store_true")
    args = parser.parse_args()

    out_root = ROOT / "experiments" / "interventions"
    plans = generate_300_plans(
        pool_path=ROOT / "data/processed/sql_pool.jsonl",
        teacher_preds_path=ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/predictions.jsonl",
        out_root=out_root,
    )
    if args.only_prepare:
        return

    selected_plans = plans[args.start_plan : args.end_plan]
    gpu_slots = [g for _ in range(args.workers_per_gpu) for g in args.gpus]

    def _train_one(job: Dict, gpu_id: int) -> Tuple[str, bool, float]:
        eval_summary = Path(job["output_dir"]) / "summary.json"
        if eval_summary.exists():
            return job["run_id"], True, 0.0
        adapter_cfg = Path(job["lora_path"]) / "adapter_config.json"
        if adapter_cfg.exists():
            return job["run_id"], True, 0.0
        t0 = time.time()
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        out_dir = Path(job["train_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            TRAIN_PY, "-u", str(ROOT / "src/student/train_lora.py"),
            "--model_path", STUDENT_MODEL,
            "--train_file", job["train_file"],
            "--output_dir", str(out_dir),
            "--seed", str(job["seed"]),
            "--epochs", str(args.epochs),
            "--lr", str(args.lr),
            "--batch_size", "2",
            "--grad_accum", "8",
            "--normalize_sql",
            "--gradient_checkpointing",
        ]
        with (out_dir / "train.log").open("w", encoding="utf-8") as lf:
            res = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        return job["run_id"], res.returncode == 0, round(time.time() - t0, 1)

    # Process in chunks so disk stays clean and progress is continuously checkpointed
    for c_start in range(0, len(selected_plans), args.chunk_size):
        chunk = selected_plans[c_start : c_start + args.chunk_size]
        jobs = []
        for p in chunk:
            for s in args.seeds:
                rid = f"{p['plan_id']}_s{s}"
                jobs.append(
                    {
                        "run_id": rid,
                        "train_file": p["plan_file"],
                        "train_dir": str(out_root / "adapters" / rid),
                        "lora_path": str(out_root / "adapters" / rid / "adapter"),
                        "output_dir": str(out_root / "evals" / rid),
                        "seed": s,
                    }
                )
        pending_eval = [j for j in jobs if not (Path(j["output_dir"]) / "summary.json").exists()]
        if not pending_eval:
            print(f"[T5] Chunk {c_start}..{c_start+len(chunk)-1} already complete, skipping.", flush=True)
            continue

        print(f"[T5] Chunk {c_start}..{c_start+len(chunk)-1}: training {len(pending_eval)} runs across {gpu_slots}...", flush=True)
        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_slots)) as ex:
            futs = {ex.submit(_train_one, j, gpu_slots[i % len(gpu_slots)]): j["run_id"] for i, j in enumerate(pending_eval)}
            for fut in concurrent.futures.as_completed(futs):
                rid, ok, sec = fut.result()
                done += 1
                if done % 10 == 0 or done == len(pending_eval) or not ok:
                    print(f"  [T5-TRAIN {done}/{len(pending_eval)}] {rid}: ok={ok} ({sec}s)", flush=True)

        # Batch evaluate this chunk across GPUs with persistent vLLM
        eval_procs = []
        for idx, g in enumerate(args.gpus):
            shard = [j for i, j in enumerate(pending_eval) if i % len(args.gpus) == idx and Path(j["lora_path"]).exists()]
            if not shard:
                continue
            sp = out_root / f"eval_chunk_{c_start}_gpu{g}.json"
            sp.write_text(json.dumps(shard, indent=2), encoding="utf-8")
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(g)
            cmd = [
                VLLM_PY, "-u", str(ROOT / "src/student/batch_eval_vllm.py"),
                "--model_path", STUDENT_MODEL,
                "--split_file", str(ROOT / "data/processed/sql_val.jsonl"),
                "--jobs_json", str(sp),
                "--eval_workers", "8",
                "--no_save_predictions",
            ]
            lf = (out_root / f"eval_chunk_{c_start}_gpu{g}.log").open("w", encoding="utf-8")
            eval_procs.append((g, subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
        for g, proc, lf in eval_procs:
            rc = proc.wait()
            lf.close()
            print(f"  [T5-EVAL chunk {c_start} GPU {g}] rc={rc}", flush=True)

    print("[T5] Selected range complete!", flush=True)


if __name__ == "__main__":
    main()

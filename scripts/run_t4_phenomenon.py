#!/usr/bin/env python3
"""T4 Controlled Phenomenon Experiments & Skill-it! Capability Graph V2 Builder.

Prepares deterministic training manifests and executes:
1. t4_all_gold (5 seeds: 42..46): balanced 800-example Gold SQL reference.
2. t4_replace_<node> (12 nodes x 5 seeds = 60 runs): identical 800 examples, replacing ONLY
   examples carrying <node> with Teacher (Qwen2.5-7B-Instruct) predictions.
3. t4_single_gold_<node> (12 nodes x 3 seeds = 36 runs): clean Gold examples of <node> alone,
   yielding both forgetting/negative-transfer baselines (T4) AND Skill-it! graph edges (T2 V2).

Runs LoRA trainings in parallel across specified GPUs (2 workers per 48GB 4090), then evaluates
all adapters via persistent vLLM 0.30.0 batch_eval_vllm.py.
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
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS

TRAIN_PY = os.environ.get("TRAIN_PYTHON", sys.executable)
VLLM_PY = os.environ.get("VLLM_PYTHON", sys.executable)
STUDENT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def prepare_t4_manifests(
    pool_path: Path,
    teacher_preds_path: Path,
    out_root: Path,
    n_base: int = 800,
    n_single: int = 200,
    seed: int = 20261124,
) -> Dict:
    out_root.mkdir(parents=True, exist_ok=True)
    manifests_dir = out_root / "manifests"
    manifests_dir.mkdir(parents=True, exist_ok=True)

    pool = [json.loads(l) for l in pool_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    t_preds = {
        r["uid"]: r
        for r in (json.loads(l) for l in teacher_preds_path.read_text(encoding="utf-8").splitlines() if l.strip())
    }

    # Keep pool items that have teacher predictions
    usable = [r for r in pool if r["uid"] in t_preds]
    rng = random.Random(seed)
    by_node: Dict[str, List[Dict]] = defaultdict(list)
    for r in usable:
        for c in r["capabilities"]:
            by_node[c].append(r)

    # Balanced base set of n_base examples (prioritizing rarest capability nodes first)
    selected: Dict[str, Dict] = {}
    per_node_quota = max(60, n_base // len(NODE_IDS))
    for nid in sorted(NODE_IDS, key=lambda k: len(by_node[k])):
        cands = [r for r in by_node[nid] if r["uid"] not in selected]
        rng.shuffle(cands)
        for r in cands[:per_node_quota]:
            selected[r["uid"]] = r
            if len(selected) >= n_base:
                break
        if len(selected) >= n_base:
            break
    if len(selected) < n_base:
        rest = [r for r in usable if r["uid"] not in selected]
        rng.shuffle(rest)
        for r in rest[: n_base - len(selected)]:
            selected[r["uid"]] = r

    base_records = list(selected.values())
    print(f"[T4-PREP] Selected {len(base_records)} balanced base examples.", flush=True)

    def _write_plan(path: Path, recs: List[Dict]) -> None:
        with path.open("w", encoding="utf-8") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    plan_files: Dict[str, str] = {}

    # 1. All-Gold reference
    all_gold = [dict(r, target_sql=r["gold_sql"], label_source="gold") for r in base_records]
    p_gold = manifests_dir / "plan_all_gold.jsonl"
    _write_plan(p_gold, all_gold)
    plan_files["all_gold"] = str(p_gold)

    # 2. Per-node controlled replacement (identical base_records, ONLY node u replaced with Teacher pred)
    replacement_stats = {}
    for nid in NODE_IDS:
        replaced_recs = []
        n_rep = 0
        n_rep_wrong = 0
        for r in base_records:
            if nid in r["capabilities"]:
                tp = t_preds[r["uid"]]
                pred_sql = tp["pred_sql"] if tp.get("pred_sql") else r["gold_sql"]
                replaced_recs.append(dict(r, target_sql=pred_sql, label_source=f"teacher_replace_{nid}"))
                n_rep += 1
                if not tp.get("is_correct", False):
                    n_rep_wrong += 1
            else:
                replaced_recs.append(dict(r, target_sql=r["gold_sql"], label_source="gold"))
        p_rep = manifests_dir / f"plan_replace_{nid}.jsonl"
        _write_plan(p_rep, replaced_recs)
        plan_files[f"replace_{nid}"] = str(p_rep)
        replacement_stats[nid] = {
            "replaced_count": n_rep,
            "replaced_wrong_count": n_rep_wrong,
            "replaced_error_rate": round(n_rep_wrong / max(1, n_rep), 4),
        }

    # 3. Single-node clean Gold (for forgetting/negative-transfer & Skill-it! Graph V2)
    for nid in NODE_IDS:
        cands = list(by_node[nid])
        rng.shuffle(cands)
        chosen = [dict(r, target_sql=r["gold_sql"], label_source=f"single_gold_{nid}") for r in cands[:n_single]]
        p_sg = manifests_dir / f"plan_single_gold_{nid}.jsonl"
        _write_plan(p_sg, chosen)
        plan_files[f"single_gold_{nid}"] = str(p_sg)

    meta = {
        "n_base": len(base_records),
        "n_single": n_single,
        "seed": seed,
        "replacement_stats": replacement_stats,
        "plan_files": plan_files,
    }
    (out_root / "t4_manifests_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def run_train_job(job: Dict, gpu_id: int) -> Tuple[str, bool, float]:
    out_dir = Path(job["train_dir"])
    if (out_dir / "adapter" / "adapter_config.json").exists():
        return job["run_id"], True, 0.0
    t0 = time.time()
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    cmd = [
        TRAIN_PY,
        "-u",
        str(ROOT / "src/student/train_lora.py"),
        "--model_path",
        STUDENT_MODEL,
        "--train_file",
        job["train_file"],
        "--output_dir",
        str(out_dir),
        "--seed",
        str(job["seed"]),
        "--epochs",
        str(job["epochs"]),
        "--lr",
        str(job["lr"]),
        "--batch_size",
        "4",
        "--grad_accum",
        "4",
        "--normalize_sql",
        "--gradient_checkpointing",
    ]
    log_path = out_dir / "train.log"
    out_dir.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as lf:
        res = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
    return job["run_id"], res.returncode == 0, round(time.time() - t0, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    parser.add_argument("--workers_per_gpu", type=int, default=2)
    parser.add_argument("--t4_seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    parser.add_argument("--skillit_seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--only_prepare", action="store_true")
    args = parser.parse_args()

    out_root = ROOT / "experiments" / "t4_phenomenon"
    meta = prepare_t4_manifests(
        pool_path=ROOT / "data/processed/sql_pool.jsonl",
        teacher_preds_path=ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/predictions.jsonl",
        out_root=out_root,
    )
    if args.only_prepare:
        print("[T4] Manifests prepared only.")
        return

    jobs = []
    # All-gold reference (5 seeds)
    for s in args.t4_seeds:
        rid = f"t4_all_gold_s{s}"
        jobs.append(
            {
                "run_id": rid,
                "train_file": meta["plan_files"]["all_gold"],
                "train_dir": str(out_root / "adapters" / rid),
                "lora_path": str(out_root / "adapters" / rid / "adapter"),
                "output_dir": str(out_root / "evals" / rid),
                "seed": s,
                "epochs": args.epochs,
                "lr": args.lr,
            }
        )
    # 12 node replacements x 5 seeds
    for nid in NODE_IDS:
        for s in args.t4_seeds:
            rid = f"t4_replace_{nid}_s{s}"
            jobs.append(
                {
                    "run_id": rid,
                    "train_file": meta["plan_files"][f"replace_{nid}"],
                    "train_dir": str(out_root / "adapters" / rid),
                    "lora_path": str(out_root / "adapters" / rid / "adapter"),
                    "output_dir": str(out_root / "evals" / rid),
                    "seed": s,
                    "epochs": args.epochs,
                    "lr": args.lr,
                }
            )
    # 12 single-node clean Gold x 3 seeds (forgetting/neg-transfer + Skill-it! V2)
    for nid in NODE_IDS:
        for s in args.skillit_seeds:
            rid = f"t4_single_gold_{nid}_s{s}"
            jobs.append(
                {
                    "run_id": rid,
                    "train_file": meta["plan_files"][f"single_gold_{nid}"],
                    "train_dir": str(out_root / "adapters" / rid),
                    "lora_path": str(out_root / "adapters" / rid / "adapter"),
                    "output_dir": str(out_root / "evals" / rid),
                    "seed": s,
                    "epochs": args.epochs,
                    "lr": args.lr,
                }
            )

    eval_jobs_path = out_root / "t4_eval_jobs.json"
    eval_jobs_path.write_text(json.dumps(jobs, indent=2, ensure_ascii=False), encoding="utf-8")

    # Build GPU slots (e.g. [2, 3, 2, 3])
    gpu_slots = [g for _ in range(args.workers_per_gpu) for g in args.gpus]
    print(f"[T4] Launching {len(jobs)} LoRA training jobs across slots {gpu_slots}...", flush=True)

    done = 0
    failed = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpu_slots)) as ex:
        futs = {}
        for i, job in enumerate(jobs):
            gpu = gpu_slots[i % len(gpu_slots)]
            futs[ex.submit(run_train_job, job, gpu)] = job["run_id"]
        for fut in concurrent.futures.as_completed(futs):
            rid, ok, sec = fut.result()
            done += 1
            if not ok:
                failed.append(rid)
            if done % 5 == 0 or done == len(jobs) or not ok:
                print(f"  [TRAIN {done}/{len(jobs)}] {rid}: ok={ok} ({sec}s) failed={len(failed)}", flush=True)

    if failed:
        print(f"[WARN] Failed training jobs ({len(failed)}): {failed[:10]}", flush=True)

    # Split eval jobs across available GPUs and run batch_eval_vllm.py in parallel!
    print(f"[T4] Evaluating trained adapters with persistent vLLM across GPUs {args.gpus}...", flush=True)
    eval_procs = []
    for idx, g in enumerate(args.gpus):
        shard = [j for i, j in enumerate(jobs) if i % len(args.gpus) == idx and Path(j["lora_path"]).exists()]
        shard_path = out_root / f"t4_eval_jobs_gpu{g}.json"
        shard_path.write_text(json.dumps(shard, indent=2, ensure_ascii=False), encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        cmd = [
            VLLM_PY,
            "-u",
            str(ROOT / "src/student/batch_eval_vllm.py"),
            "--model_path",
            STUDENT_MODEL,
            "--split_file",
            str(ROOT / "data/processed/sql_val.jsonl"),
            "--jobs_json",
            str(shard_path),
            "--eval_workers",
            "8",
            "--no_save_predictions",
        ]
        log_f = (out_root / f"eval_gpu{g}.log").open("w", encoding="utf-8")
        eval_procs.append((g, subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT), log_f))

    for g, proc, lf in eval_procs:
        rc = proc.wait()
        lf.close()
        print(f"  [EVAL GPU {g}] exited with code {rc}", flush=True)

    print("[T4] ALL DONE!", flush=True)


if __name__ == "__main__":
    main()

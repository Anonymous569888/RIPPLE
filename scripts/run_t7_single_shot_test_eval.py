#!/usr/bin/env python3
"""Single-Shot SQL Test Set Evaluation for Frozen T7 Adapters.

All 130 T7 LoRA adapters in experiments/allocation/val/adapters/ were trained strictly
on sql_pool.jsonl (using validation initial mastery and m=25 sampled error profile,
zero access to sql_test.jsonl). This script evaluates the base Student (lora_path=None)
and all 130 frozen adapters ONCE on data/processed/sql_test.jsonl across GPUs via
persistent vLLM, then writes .TEST_EVAL_COMPLETED_LOCK to prevent any second test run.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VLLM_PY = os.environ.get("VLLM_PYTHON", sys.executable)
STUDENT_MODEL = "Qwen/Qwen2.5-3B-Instruct"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", default=[0, 1, 5])
    parser.add_argument("--confirm_single_test_run", action="store_true")
    args = parser.parse_args()

    if not args.confirm_single_test_run:
        raise SystemExit("REFUSED: Requires explicit --confirm_single_test_run after written declaration.")

    lock_file = ROOT / "experiments/allocation/.TEST_EVAL_COMPLETED_LOCK"
    if lock_file.exists():
        raise SystemExit(f"REFUSED: Test set single-shot evaluation already completed ({lock_file.read_text().strip()}).")

    val_jobs_path = ROOT / "experiments/allocation/val/t7_jobs.json"
    if not val_jobs_path.exists():
        raise SystemExit(f"Missing {val_jobs_path}")

    val_jobs = json.loads(val_jobs_path.read_text(encoding="utf-8"))
    out_root = ROOT / "experiments/allocation/test"
    out_root.mkdir(parents=True, exist_ok=True)

    test_jobs = []
    missing = []
    for j in val_jobs:
        lp = Path(j["lora_path"])
        if not (lp / "adapter_config.json").exists():
            missing.append(j["run_id"])
            continue
        tj = dict(j)
        tj["output_dir"] = str(out_root / "evals" / j["run_id"])
        test_jobs.append(tj)

    if missing:
        raise SystemExit(f"REFUSED: {len(missing)} frozen adapters are missing: {missing[:5]}")

    (out_root / "t7_jobs.json").write_text(json.dumps(test_jobs, indent=2), encoding="utf-8")

    # Include base Student initial mastery on sql_test.jsonl
    all_eval_jobs = [
        {
            "run_id": "student_init_test",
            "lora_path": None,
            "output_dir": str(out_root / "evals" / "student_init_test"),
        }
    ] + test_jobs

    split_file = ROOT / "data/processed/sql_test.jsonl"
    print(f"[T7-TEST-SINGLE-SHOT] Evaluating {len(all_eval_jobs)} models on {split_file} across GPUs {args.gpus}", flush=True)

    procs = []
    for idx, g in enumerate(args.gpus):
        shard = [j for i, j in enumerate(all_eval_jobs) if i % len(args.gpus) == idx]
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

    all_ok = True
    for g, proc, lf in procs:
        rc = proc.wait()
        lf.close()
        print(f"  [T7-TEST-EVAL GPU {g}] rc={rc}", flush=True)
        if rc != 0:
            all_ok = False

    if not all_ok:
        raise SystemExit("ERROR: One or more GPU evaluation shards failed!")

    lock_file.write_text(
        f"Single-shot SQL test set evaluation completed at {time.strftime('%Y-%m-%d %H:%M:%S')} "
        f"({len(all_eval_jobs)} models evaluated on {split_file})\n",
        encoding="utf-8",
    )
    print(f"[T7-TEST-SINGLE-SHOT] COMPLETED & LOCKED ({lock_file})", flush=True)


if __name__ == "__main__":
    main()

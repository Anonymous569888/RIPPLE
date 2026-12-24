#!/usr/bin/env python3
"""Persistent-engine multi-LoRA batch evaluator using vLLM 0.30.0.

Boots vLLM ONCE with enable_lora=True, then evaluates N LoRA adapters (plus optional base model)
at ~11 seconds/adapter for 1,283 SQL validation examples.
Run with <vllm-env>/bin/python.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.capability.sql_executor import evaluate_prediction
from src.student.eval_sql_vllm import (
    NODE_IDS,
    build_sql_prompt,
    extract_sql_from_response,
    get_git_commit,
    load_schema_ddl,
)


def _eval_worker(args: Tuple[int, str, str, str]) -> Tuple[int, bool, str, Optional[str]]:
    idx, db_path, pred_sql, gold_sql = args
    ok, cat, detail = evaluate_prediction(db_path, pred_sql, gold_sql, timeout_sec=10.0)
    return idx, ok, cat, detail


def evaluate_outputs(
    records: List[Dict[str, Any]],
    raw_outputs: List[str],
    eval_workers: int,
    out_dir: Path,
    meta: Dict[str, Any],
    save_predictions: bool = True,
) -> Dict[str, Any]:
    t_eval = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_sqls = [extract_sql_from_response(o) for o in raw_outputs]
    tasks = [(i, records[i]["db_path"], pred_sqls[i], records[i]["gold_sql"]) for i in range(len(records))]

    results: List[Optional[Tuple[bool, str, Optional[str]]]] = [None] * len(records)
    with concurrent.futures.ProcessPoolExecutor(max_workers=eval_workers) as ex:
        for idx, ok, cat, detail in ex.map(_eval_worker, tasks, chunksize=16):
            results[idx] = (ok, cat, detail)

    total_correct = 0
    error_counts = Counter()
    node_total = Counter()
    node_correct = Counter()
    dataset_total = Counter()
    dataset_correct = Counter()

    pred_file = out_dir / "predictions.jsonl"
    f_out = pred_file.open("w", encoding="utf-8") if save_predictions else None
    try:
        for i, r in enumerate(records):
            ok, cat, detail = results[i]  # type: ignore
            if ok:
                total_correct += 1
            error_counts[cat] += 1
            dataset_total[r["dataset"]] += 1
            if ok:
                dataset_correct[r["dataset"]] += 1
            for cap in r.get("capabilities", []):
                node_total[cap] += 1
                if ok:
                    node_correct[cap] += 1
            if f_out is not None:
                f_out.write(
                    json.dumps(
                        {
                            "uid": r["uid"],
                            "dataset": r["dataset"],
                            "db_id": r["db_id"],
                            "capabilities": r.get("capabilities", []),
                            "gold_sql": r["gold_sql"],
                            "pred_sql": pred_sqls[i],
                            "is_correct": ok,
                            "error_category": cat,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        if f_out is not None:
            f_out.close()

    per_node_mastery = {
        nid: {
            "correct": node_correct[nid],
            "total": node_total[nid],
            "accuracy": round(node_correct[nid] / node_total[nid], 4) if node_total[nid] > 0 else None,
        }
        for nid in NODE_IDS
    }

    summary = {
        **meta,
        "num_examples": len(records),
        "overall_ex": round(total_correct / max(1, len(records)), 4),
        "overall_correct": total_correct,
        "by_dataset": {
            ds: {
                "correct": dataset_correct[ds],
                "total": dataset_total[ds],
                "ex": round(dataset_correct[ds] / max(1, dataset_total[ds]), 4),
            }
            for ds in sorted(dataset_total.keys())
        },
        "per_node_mastery": per_node_mastery,
        "error_categories": dict(error_counts.most_common()),
        "sql_exec_sec": round(time.time() - t_eval, 1),
        "git_commit": get_git_commit(),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--jobs_json", required=True, help="JSON list of {run_id, lora_path, output_dir}")
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--eval_workers", type=int, default=8)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--no_save_predictions", action="store_true", default=False)
    args = parser.parse_args()

    jobs = json.loads(Path(args.jobs_json).read_text(encoding="utf-8"))
    # Skip already completed jobs
    pending = [j for j in jobs if not (Path(j["output_dir"]) / "summary.json").exists()]
    print(f"[BATCH-vLLM] Total jobs={len(jobs)}, pending={len(pending)}", flush=True)
    if not pending:
        return

    records = [
        json.loads(line)
        for line in Path(args.split_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    schema_cache: Dict[str, str] = {}
    for r in records:
        p = r["db_path"]
        if p not in schema_cache:
            schema_cache[p] = load_schema_ddl(p)

    llm = LLM(
        model=args.model_path,
        dtype="bfloat16",
        trust_remote_code=True,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=4096,
        enable_lora=True,
        max_lora_rank=32,
        max_loras=4,
    )
    tokenizer = llm.get_tokenizer()
    prompts = [
        tokenizer.apply_chat_template(
            build_sql_prompt(r, schema_cache[r["db_path"]]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in records
    ]
    sampling = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens)

    for idx, job in enumerate(pending, 1):
        t0 = time.time()
        lora_path = job.get("lora_path")
        lora_req = LoRARequest(job["run_id"], idx, lora_path) if lora_path else None
        outputs = llm.generate(prompts, sampling, lora_request=lora_req)
        gen_sec = round(time.time() - t0, 1)
        raw_outputs = [o.outputs[0].text for o in outputs]
        summary = evaluate_outputs(
            records=records,
            raw_outputs=raw_outputs,
            eval_workers=args.eval_workers,
            out_dir=Path(job["output_dir"]),
            meta={
                "engine": "vllm_0.30.0_batch",
                "run_id": job["run_id"],
                "model_path": args.model_path,
                "lora_path": lora_path,
                "split_file": args.split_file,
                "generation_sec": gen_sec,
            },
            save_predictions=not args.no_save_predictions,
        )
        print(
            f"  [{idx}/{len(pending)}] {job['run_id']}: EX={summary['overall_ex']:.4f} "
            f"(gen={gen_sec}s, exec={summary['sql_exec_sec']}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()

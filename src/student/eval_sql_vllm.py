#!/usr/bin/env python3
"""High-throughput vLLM 0.30.0 offline batch inference & SQLite evaluator for Text-to-SQL.

Run with <vllm-env>/bin/python.
Supports:
- Base model or PEFT LoRA adapter (via vLLM native LoRARequest)
- Greedy decoding (temperature=0.0) + mean token logprob extraction (for CoAnnotating confidence baseline)
- Parallel read-only SQLite execution evaluation and per-capability mastery computation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import re
import sqlite3
import subprocess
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

NODE_IDS = [
    "single_table_filter",
    "aggregation",
    "group_by_having",
    "order_limit",
    "multi_table_join",
    "nested_subquery",
    "set_operations",
    "string_ops",
    "date_time_ops",
    "conditional_expr",
    "arithmetic_cast",
    "distinct",
]


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_schema_ddl(db_path: str, max_chars: int = 10000) -> str:
    try:
        uri = f"file:{Path(db_path).resolve()}?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        cur = conn.cursor()
        cur.execute("SELECT sql FROM sqlite_master WHERE type='table' AND sql IS NOT NULL;")
        ddls = [row[0].strip() for row in cur.fetchall() if row[0]]
        conn.close()
        text = ";\n".join(ddls)
        if len(text) > max_chars:
            text = text[:max_chars] + "\n-- [schema truncated]"
        return text
    except Exception as exc:
        return f"-- schema unavailable: {exc}"


def build_sql_prompt(rec: Dict[str, Any], schema_ddl: str) -> List[Dict[str, str]]:
    user_parts = [
        "You are a SQLite expert. Given the database schema and a question, write a single valid SQLite SQL query that answers the question.",
        "Return ONLY the SQL query inside a ```sql ... ``` code block, with no extra explanation.",
        "",
        "### Database Schema:",
        schema_ddl,
        "",
        f"### Question:\n{rec['question']}",
    ]
    if rec.get("evidence"):
        user_parts.append(f"\n### External Knowledge / Hint:\n{rec['evidence']}")
    return [
        {"role": "system", "content": "You convert natural language questions into accurate SQLite SQL queries."},
        {"role": "user", "content": "\n".join(user_parts)},
    ]


def extract_sql_from_response(text: str) -> str:
    if not text:
        return ""
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    sql = m.group(1).strip() if m else text.strip()
    sql = re.sub(r"^(?:sql|query)\s*:\s*", "", sql, flags=re.IGNORECASE).strip()
    if ";" in sql:
        parts = [p.strip() for p in sql.split(";") if p.strip()]
        if parts:
            sql = parts[0]
    return sql


def _eval_worker(args: Tuple[int, str, str, str]) -> Tuple[int, bool, str, Optional[str]]:
    idx, db_path, pred_sql, gold_sql = args
    ok, cat, detail = evaluate_prediction(db_path, pred_sql, gold_sql, timeout_sec=10.0)
    return idx, ok, cat, detail


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--split_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--eval_workers", type=int, default=8)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85)
    parser.add_argument("--record_logprobs", action="store_true", default=False)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [
        json.loads(line)
        for line in Path(args.split_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        records = records[: args.max_samples]

    print(f"[vLLM-EVAL] Loaded {len(records)} examples from {args.split_file}", flush=True)

    schema_cache: Dict[str, str] = {}
    for r in records:
        p = r["db_path"]
        if p not in schema_cache:
            schema_cache[p] = load_schema_ddl(p)

    llm_kwargs: Dict[str, Any] = {
        "model": args.model_path,
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "max_model_len": 4096,
    }
    lora_req = None
    if args.lora_path:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32
        lora_req = LoRARequest("student_lora", 1, args.lora_path)

    llm = LLM(**llm_kwargs)
    tokenizer = llm.get_tokenizer()

    prompts = [
        tokenizer.apply_chat_template(
            build_sql_prompt(r, schema_cache[r["db_path"]]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in records
    ]

    sampling = SamplingParams(
        temperature=0.0,
        max_tokens=args.max_new_tokens,
        logprobs=1 if args.record_logprobs else None,
    )

    outputs = llm.generate(prompts, sampling, lora_request=lora_req)
    gen_sec = time.time() - t0
    print(f"[vLLM-EVAL] Generation finished in {gen_sec:.1f}s. Executing SQL against SQLite...", flush=True)

    raw_outputs: List[str] = []
    mean_logprobs: List[Optional[float]] = []
    for out in outputs:
        comp = out.outputs[0]
        raw_outputs.append(comp.text)
        if args.record_logprobs and comp.logprobs:
            lps = []
            for tok_dict in comp.logprobs:
                if tok_dict:
                    first_lp = next(iter(tok_dict.values())).logprob
                    lps.append(float(first_lp))
            mean_logprobs.append(round(sum(lps) / len(lps), 5) if lps else None)
        else:
            mean_logprobs.append(None)

    pred_sqls = [extract_sql_from_response(o) for o in raw_outputs]
    eval_tasks = [(i, records[i]["db_path"], pred_sqls[i], records[i]["gold_sql"]) for i in range(len(records))]

    results: List[Optional[Tuple[bool, str, Optional[str]]]] = [None] * len(records)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.eval_workers) as ex:
        for idx, ok, cat, detail in ex.map(_eval_worker, eval_tasks, chunksize=16):
            results[idx] = (ok, cat, detail)

    total_correct = 0
    error_counts = Counter()
    node_total = Counter()
    node_correct = Counter()
    dataset_total = Counter()
    dataset_correct = Counter()

    pred_path = out_dir / "predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as f:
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
            f.write(
                json.dumps(
                    {
                        "uid": r["uid"],
                        "dataset": r["dataset"],
                        "db_id": r["db_id"],
                        "capabilities": r.get("capabilities", []),
                        "gold_sql": r["gold_sql"],
                        "pred_sql": pred_sqls[i],
                        "mean_logprob": mean_logprobs[i],
                        "is_correct": ok,
                        "error_category": cat,
                        "error_detail": detail,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    per_node_mastery = {
        nid: {
            "correct": node_correct[nid],
            "total": node_total[nid],
            "accuracy": round(node_correct[nid] / node_total[nid], 4) if node_total[nid] > 0 else None,
        }
        for nid in NODE_IDS
    }

    summary = {
        "engine": "vllm_0.30.0",
        "model_path": args.model_path,
        "lora_path": args.lora_path,
        "split_file": args.split_file,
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
        "elapsed_sec": round(time.time() - t0, 1),
        "generation_sec": round(gen_sec, 1),
        "git_commit": get_git_commit(),
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[DONE] Overall EX = {summary['overall_ex']:.4f} ({total_correct}/{len(records)}) "
        f"| gen={summary['generation_sec']}s total={summary['elapsed_sec']}s | saved to {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()

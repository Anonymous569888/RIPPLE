#!/usr/bin/env python3
"""Evaluate a Student (or Teacher) LLM on frozen Text-to-SQL splits and compute per-capability mastery.

Supports base models and LoRA adapters, batched bfloat16 inference, read-only SQLite execution,
and deterministic JSON/JSONL logging for full reproducibility.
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.capability.sql_executor import evaluate_prediction
from src.capability.sql_parser import NODE_IDS


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def load_schema_ddl(db_path: str, max_chars: int = 10000) -> str:
    """Extract CREATE TABLE DDL statements from a SQLite DB in read-only mode."""
    try:
        uri = f"file:{Path(db_path).resolve()}?mode=ro"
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
    # Prefer ```sql ... ``` block
    m = re.search(r"```(?:sql|sqlite)?\s*(.*?)```", text, flags=re.IGNORECASE | re.DOTALL)
    if m:
        sql = m.group(1).strip()
    else:
        sql = text.strip()
    # Strip leading prefixes like "SQL:" or trailing explanations after first semicolon
    sql = re.sub(r"^(?:sql|query)\s*:\s*", "", sql, flags=re.IGNORECASE).strip()
    if ";" in sql:
        # Take first non-empty statement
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
    parser.add_argument("--model_path", required=True, help="Local HF model directory")
    parser.add_argument("--lora_path", default=None, help="Optional PEFT LoRA adapter directory")
    parser.add_argument("--split_file", required=True, help="Input JSONL split (e.g. data/processed/sql_val.jsonl)")
    parser.add_argument("--output_dir", required=True, help="Directory for predictions.jsonl and summary.json")
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_samples", type=int, default=0, help="0 = all samples")
    parser.add_argument("--eval_workers", type=int, default=16)
    args = parser.parse_args()

    t0 = time.time()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in Path(args.split_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    if args.max_samples > 0:
        records = records[: args.max_samples]

    print(f"[EVAL] Loaded {len(records)} examples from {args.split_file}")

    # Cache schemas per db_path
    schema_cache: Dict[str, str] = {}
    for r in records:
        p = r["db_path"]
        if p not in schema_cache:
            schema_cache[p] = load_schema_ddl(p)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    if args.lora_path:
        from peft import PeftModel

        print(f"[EVAL] Loading LoRA adapter from {args.lora_path}")
        model = PeftModel.from_pretrained(model, args.lora_path)
    model.eval()

    prompts = [
        tokenizer.apply_chat_template(
            build_sql_prompt(r, schema_cache[r["db_path"]]),
            tokenize=False,
            add_generation_prompt=True,
        )
        for r in records
    ]

    raw_outputs: List[str] = []
    for i in tqdm(range(0, len(prompts), args.batch_size), desc="Generating SQL"):
        batch_prompts = prompts[i : i + args.batch_size]
        enc = tokenizer(
            batch_prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=2048,
        ).to(model.device)
        input_len = enc["input_ids"].shape[1]
        with torch.no_grad():
            gen = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        for seq in gen:
            decoded = tokenizer.decode(seq[input_len:], skip_special_tokens=True)
            raw_outputs.append(decoded)

    gen_sec = time.time() - t0
    print(f"[EVAL] Generation finished in {gen_sec:.1f}s. Executing SQL against SQLite...")

    pred_sqls = [extract_sql_from_response(o) for o in raw_outputs]
    eval_tasks = [(i, records[i]["db_path"], pred_sqls[i], records[i]["gold_sql"]) for i in range(len(records))]

    results: List[Optional[Tuple[bool, str, Optional[str]]]] = [None] * len(records)
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.eval_workers) as ex:
        for idx, ok, cat, detail in ex.map(_eval_worker, eval_tasks, chunksize=16):
            results[idx] = (ok, cat, detail)

    # Aggregate overall and per-capability mastery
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
                        "raw_output": raw_outputs[i],
                        "is_correct": ok,
                        "error_category": cat,
                        "error_detail": detail,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    per_node_mastery = {}
    for nid in NODE_IDS:
        n_tot = node_total[nid]
        n_cor = node_correct[nid]
        per_node_mastery[nid] = {
            "correct": n_cor,
            "total": n_tot,
            "accuracy": round(n_cor / n_tot, 4) if n_tot > 0 else None,
        }

    summary = {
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
    print(f"[DONE] Overall EX = {summary['overall_ex']:.4f} ({total_correct}/{len(records)}) | saved to {summary_path}")


if __name__ == "__main__":
    main()

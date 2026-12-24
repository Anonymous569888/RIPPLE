#!/usr/bin/env python3
"""Minimal, reproducible LoRA fine-tuning script for Student LLM on Text-to-SQL (Pilot / T4 / T5).

Takes a JSONL training plan file (each line has question, db_path, evidence, target_sql, label_source),
trains a LoRA adapter with fixed seed and bfloat16 precision, and logs full training metadata.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Trainer,
    TrainingArguments,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import normalize_sql
from src.student.eval_sql import build_sql_prompt, get_git_commit, load_schema_ddl


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SQLSFTDataset(Dataset):
    def __init__(
        self,
        records: List[Dict],
        tokenizer,
        schema_cache: Dict[str, str],
        max_length: int = 1536,
        do_normalize_sql: bool = True,
    ):
        self.samples = []
        for r in records:
            prompt_msgs = build_sql_prompt(r, schema_cache[r["db_path"]])
            prompt_text = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True
            )
            target_sql = r.get("target_sql", r["gold_sql"])
            if do_normalize_sql:
                target_sql = normalize_sql(target_sql)
            completion_text = f"```sql\n{target_sql}\n```{tokenizer.eos_token}"

            prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
            comp_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]

            # Truncate prompt from the middle/end if needed so completion is preserved
            max_prompt = max_length - len(comp_ids)
            if max_prompt < 64:
                comp_ids = comp_ids[: max_length // 2]
                max_prompt = max_length - len(comp_ids)
            if len(prompt_ids) > max_prompt:
                prompt_ids = prompt_ids[:max_prompt]

            input_ids = prompt_ids + comp_ids
            labels = [-100] * len(prompt_ids) + comp_ids
            attention_mask = [1] * len(input_ids)
            self.samples.append(
                {
                    "input_ids": input_ids,
                    "labels": labels,
                    "attention_mask": attention_mask,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict:
        return self.samples[idx]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", required=True)
    parser.add_argument("--train_file", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--grad_accum", type=int, default=4)
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument("--max_length", type=int, default=2560)
    parser.add_argument("--normalize_sql", action="store_true", default=True)
    parser.add_argument("--no_normalize_sql", action="store_false", dest="normalize_sql")
    parser.add_argument("--gradient_checkpointing", action="store_true", default=True)
    args = parser.parse_args()

    t0 = time.time()
    seed_everything(args.seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    records = [json.loads(line) for line in Path(args.train_file).read_text(encoding="utf-8").splitlines() if line.strip()]
    schema_cache: Dict[str, str] = {}
    for r in records:
        p = r["db_path"]
        if p not in schema_cache:
            schema_cache[p] = load_schema_ddl(p)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )
    model.config.use_cache = False

    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    target_mods = (
        ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]
        if getattr(model.config, "model_type", "") == "phi3"
        else ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    )
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_mods,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    train_ds = SQLSFTDataset(
        records,
        tokenizer,
        schema_cache,
        max_length=args.max_length,
        do_normalize_sql=args.normalize_sql,
    )
    collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True, label_pad_token_id=-100)

    train_args = TrainingArguments(
        output_dir=str(out_dir / "trainer_tmp"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=True,
        logging_steps=10,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
        dataloader_num_workers=2,
        remove_unused_columns=False,
    )

    trainer = Trainer(
        model=model,
        args=train_args,
        train_dataset=train_ds,
        data_collator=collator,
    )
    train_res = trainer.train()

    adapter_dir = out_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)

    meta = {
        "model_path": args.model_path,
        "train_file": args.train_file,
        "num_train_examples": len(records),
        "seed": args.seed,
        "epochs": args.epochs,
        "lr": args.lr,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "train_loss": float(train_res.training_loss),
        "elapsed_sec": round(time.time() - t0, 1),
        "peak_gpu_mem_mb": round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0,
        "adapter_dir": str(adapter_dir),
        "git_commit": get_git_commit(),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[DONE] LoRA saved to {adapter_dir} | loss={meta['train_loss']:.4f} | time={meta['elapsed_sec']}s | peak_mem={meta['peak_gpu_mem_mb']}MB")


if __name__ == "__main__":
    main()

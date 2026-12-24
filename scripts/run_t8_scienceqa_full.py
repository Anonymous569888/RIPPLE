#!/usr/bin/env python3
"""T8 ScienceQA Cross-Domain Full Pipeline (Text-Only, No-Image Subset).

Executes the unified core pipeline from Taskbook T8:
- Stage 1 (init_and_teacher): Student initial mastery (val) + Teacher full-pool labeling (train, with logprobs) + m-sample error profiles.
- Stage 2 (phenomenon): Controlled contrast on top-12 ScienceQA topics (All-Gold vs per-topic Teacher replacement, 3 seeds) -> damage matrix.
- Stage 3 (interventions_and_t6): Compact intervention suite (60 plans x 2 seeds: 48 train + 12 held-out) + Consequence Models A/B/C.
- Stage 4 (allocation): Budget allocation (Greedy + IP) vs all 6 mandatory baselines on ScienceQA test set.

Strictly uses GPUs passed via --gpus (default [2, 3]).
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
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_t8_scienceqa import CHOICE_LETTERS, build_sqa_prompt, parse_sqa_answer

TRAIN_PY = os.environ.get("TRAIN_PYTHON", sys.executable)
VLLM_PY = os.environ.get("VLLM_PYTHON", sys.executable)
STUDENT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
TEACHER_MODEL = "Qwen/Qwen2.5-7B-Instruct"

SQA_ROOT = ROOT / "experiments" / "scienceqa"
SQA_DATA = ROOT / "data" / "processed" / "scienceqa"


def vllm_eval_sqa_worker(
    model_path: str,
    split_file: str,
    jobs_json: str,
    record_logprobs: bool = False,
) -> None:
    """Runs inside VLLM_PY to evaluate base model or batch of LoRAs on ScienceQA."""
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    jobs = json.loads(Path(jobs_json).read_text(encoding="utf-8"))
    pending = [j for j in jobs if not (Path(j["output_dir"]) / "summary.json").exists()]
    if not pending:
        return

    records = [json.loads(l) for l in Path(split_file).read_text(encoding="utf-8").splitlines() if l.strip()]
    has_lora = any(j.get("lora_path") for j in pending)
    llm_kwargs: Dict[str, Any] = {
        "model": model_path,
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "gpu_memory_utilization": 0.85,
        "max_model_len": 2048,
    }
    if has_lora:
        llm_kwargs["enable_lora"] = True
        llm_kwargs["max_lora_rank"] = 32
        llm_kwargs["max_loras"] = 4

    llm = LLM(**llm_kwargs)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template(build_sqa_prompt(r), tokenize=False, add_generation_prompt=True) for r in records]
    sampling = SamplingParams(temperature=0.0, max_tokens=256, logprobs=1 if record_logprobs else None)

    for idx, job in enumerate(pending, 1):
        t0 = time.time()
        lp = job.get("lora_path")
        lreq = LoRARequest(job["run_id"], idx, lp) if lp else None
        outs = llm.generate(prompts, sampling, lora_request=lreq)
        gen_sec = round(time.time() - t0, 1)

        out_dir = Path(job["output_dir"])
        out_dir.mkdir(parents=True, exist_ok=True)
        tot_cor = 0
        topic_tot = Counter()
        topic_cor = Counter()
        save_preds = job.get("save_predictions", False)
        pf = (out_dir / "predictions.jsonl").open("w", encoding="utf-8") if save_preds else None
        try:
            for r, o in zip(records, outs):
                comp = o.outputs[0]
                text = comp.text
                pred_idx = parse_sqa_answer(text, len(r["choices"]))
                ok = pred_idx == int(r["answer"])
                if ok:
                    tot_cor += 1
                t = r.get("topic") or "unknown"
                topic_tot[t] += 1
                if ok:
                    topic_cor[t] += 1
                mlp = None
                if record_logprobs and comp.logprobs:
                    lps = [float(next(iter(td.values())).logprob) for td in comp.logprobs if td]
                    mlp = round(sum(lps) / len(lps), 5) if lps else None
                if pf is not None:
                    pf.write(
                        json.dumps(
                            {
                                "id": r["id"],
                                "topic": t,
                                "gold_answer": int(r["answer"]),
                                "pred_answer": pred_idx,
                                "pred_text": text,
                                "mean_logprob": mlp,
                                "is_correct": ok,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
        finally:
            if pf is not None:
                pf.close()

        per_topic = {
            t: {"correct": topic_cor[t], "total": topic_tot[t], "accuracy": round(topic_cor[t] / topic_tot[t], 4)}
            for t in sorted(topic_tot.keys())
        }
        summary = {
            "run_id": job["run_id"],
            "model_path": model_path,
            "lora_path": lp,
            "split_file": split_file,
            "num_examples": len(records),
            "overall_acc": round(tot_cor / max(1, len(records)), 4),
            "overall_correct": tot_cor,
            "per_topic_mastery": per_topic,
            "generation_sec": gen_sec,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [SQA-EVAL {idx}/{len(pending)}] {job['run_id']}: acc={summary['overall_acc']:.4f} ({gen_sec}s)", flush=True)


def train_sqa_lora_worker(
    model_path: str,
    train_file: str,
    output_dir: str,
    seed: int,
    epochs: int = 2,
    lr: float = 1e-4,
) -> None:
    """Runs inside TRAIN_PY to train a LoRA adapter on ScienceQA."""
    import torch
    from peft import LoraConfig, get_peft_model
    from torch.utils.data import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records = [json.loads(l) for l in Path(train_file).read_text(encoding="utf-8").splitlines() if l.strip()]

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = get_peft_model(
        model,
        LoraConfig(
            r=16, lora_alpha=32, lora_dropout=0.05,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            bias="none", task_type="CAUSAL_LM",
        ),
    )

    class SQADataset(Dataset):
        def __init__(self, recs):
            self.items = []
            for r in recs:
                pt = tok.apply_chat_template(build_sqa_prompt(r), tokenize=False, add_generation_prompt=True)
                ct = f"{r['target_text']}{tok.eos_token}"
                pids = tok(pt, add_special_tokens=False)["input_ids"][:1024]
                cids = tok(ct, add_special_tokens=False)["input_ids"][:256]
                self.items.append({"input_ids": pids + cids, "labels": [-100] * len(pids) + cids, "attention_mask": [1] * (len(pids) + len(cids))})

        def __len__(self):
            return len(self.items)

        def __getitem__(self, i):
            return self.items[i]

    ds = SQADataset(records)
    args = TrainingArguments(
        output_dir=str(out_dir / "trainer_tmp"),
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        bf16=True,
        logging_steps=20,
        save_strategy="no",
        report_to="none",
        seed=seed,
        data_seed=seed,
        remove_unused_columns=False,
    )
    Trainer(model=model, args=args, train_dataset=ds, data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100)).train()
    ad = out_dir / "adapter"
    model.save_pretrained(ad)
    tok.save_pretrained(ad)


def run_init_and_teacher(gpus: List[int]) -> None:
    SQA_ROOT.mkdir(parents=True, exist_ok=True)
    init_jobs = [{"run_id": "sqa_student_init_val", "lora_path": None, "output_dir": str(SQA_ROOT / "student_init_val"), "save_predictions": False}]
    teach_jobs = [{"run_id": "sqa_teacher_full_train", "lora_path": None, "output_dir": str(SQA_ROOT / "teacher_full_train"), "save_predictions": True}]
    p_init = SQA_ROOT / "jobs_init.json"
    p_teach = SQA_ROOT / "jobs_teacher.json"
    p_init.write_text(json.dumps(init_jobs, indent=2), encoding="utf-8")
    p_teach.write_text(json.dumps(teach_jobs, indent=2), encoding="utf-8")

    g0 = gpus[0]
    g1 = gpus[1] if len(gpus) > 1 else gpus[0]
    env0, env1 = os.environ.copy(), os.environ.copy()
    env0["CUDA_VISIBLE_DEVICES"] = str(g0)
    env1["CUDA_VISIBLE_DEVICES"] = str(g1)

    c0 = [VLLM_PY, "-u", __file__, "--internal_vllm_eval", "--model_path", STUDENT_MODEL, "--split_file", str(SQA_DATA / "sqa_validation_noimg.jsonl"), "--jobs_json", str(p_init)]
    c1 = [VLLM_PY, "-u", __file__, "--internal_vllm_eval", "--model_path", TEACHER_MODEL, "--split_file", str(SQA_DATA / "sqa_train_noimg.jsonl"), "--jobs_json", str(p_teach), "--record_logprobs"]

    print(f"[T8-S1] Launching Student init (GPU {g0}) and Teacher full train labeling (GPU {g1})...", flush=True)
    p0 = subprocess.Popen(c0, env=env0)
    p1 = subprocess.Popen(c1, env=env1)
    assert p0.wait() == 0 and p1.wait() == 0, "T8 Stage 1 failed!"

    # Compute ScienceQA pre-annotation m-sample error profiles (m in {10, 25, 50})
    preds = [json.loads(l) for l in (SQA_ROOT / "teacher_full_train/predictions.jsonl").read_text().splitlines() if l.strip()]
    by_t = defaultdict(list)
    for r in preds:
        by_t[r["topic"]].append(r)
    truth = {t: round(1.0 - sum(x["is_correct"] for x in items) / len(items), 4) for t, items in sorted(by_t.items())}
    ep_dir = SQA_ROOT / "error_profile"
    ep_dir.mkdir(parents=True, exist_ok=True)
    (ep_dir / "full_truth_ONLY_FOR_EVAL.json").write_text(json.dumps(truth, indent=2), encoding="utf-8")
    gap_summary = {}
    for m in [10, 25, 50]:
        maes = []
        first_est = None
        for trial in range(20):
            rng = random.Random(2000 + trial)
            est = {}
            for t, items in sorted(by_t.items()):
                k = min(m, len(items))
                ch = rng.sample(items, k)
                est[t] = round(1.0 - sum(x["is_correct"] for x in ch) / k, 4)
            if first_est is None:
                first_est = est
            maes.append(float(np.mean([abs(truth[t] - est[t]) for t in truth])))
        (ep_dir / f"estimated_profile_m{m}.json").write_text(json.dumps(first_est, indent=2), encoding="utf-8")
        gap_summary[f"m={m}"] = {"mae_mean": round(float(np.mean(maes)), 4), "mae_std": round(float(np.std(maes)), 4)}
    (ep_dir / "estimation_gap_summary.json").write_text(json.dumps(gap_summary, indent=2), encoding="utf-8")
    print("[T8-S1] DONE! Error profile gap:", json.dumps(gap_summary), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["init_and_teacher"], default="init_and_teacher")
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    # Internal worker hooks
    parser.add_argument("--internal_vllm_eval", action="store_true")
    parser.add_argument("--internal_train", action="store_true")
    parser.add_argument("--model_path", default="")
    parser.add_argument("--split_file", default="")
    parser.add_argument("--jobs_json", default="")
    parser.add_argument("--record_logprobs", action="store_true")
    parser.add_argument("--train_file", default="")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.internal_vllm_eval:
        vllm_eval_sqa_worker(args.model_path, args.split_file, args.jobs_json, record_logprobs=args.record_logprobs)
        return
    if args.internal_train:
        train_sqa_lora_worker(args.model_path, args.train_file, args.output_dir, seed=args.seed)
        return
    if args.stage == "init_and_teacher":
        run_init_and_teacher(args.gpus)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Evaluate frozen base Qwen2.5-3B-Instruct on ScienceQA test set (sqa_test_noimg.jsonl)
with exact vLLM greedy decoding (temperature=0.0, max_tokens=256) matching student_init_val,
then recompute same-split damaged-topic counts (>1 pp drop below base test accuracy).

Outputs:
- experiments/scienceqa/student_init_test/summary.json
- results/tables/t8_scienceqa_allocation_test_samesplit.json
"""

from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_t8_scienceqa import build_sqa_prompt, parse_sqa_answer

SQA_TOPICS = json.loads((ROOT / "results/tables/t8_scienceqa_damage_matrix.json").read_text())["topics"]


def main() -> None:
    t0 = time.time()
    out_dir = ROOT / "experiments/scienceqa/student_init_test"
    sum_path = out_dir / "summary.json"

    if not sum_path.exists():
        from vllm import LLM, SamplingParams

        model_path = "Qwen/Qwen2.5-3B-Instruct"
        recs = [
            json.loads(l)
            for l in (ROOT / "data/processed/scienceqa/sqa_test_noimg.jsonl").read_text().splitlines()
            if l.strip()
        ]
        llm = LLM(
            model=model_path,
            dtype="bfloat16",
            trust_remote_code=True,
            gpu_memory_utilization=0.85,
            max_model_len=2048,
        )
        tok = llm.get_tokenizer()
        prompts = [
            tok.apply_chat_template(build_sqa_prompt(r), tokenize=False, add_generation_prompt=True)
            for r in recs
        ]
        sampling = SamplingParams(temperature=0.0, max_tokens=256)
        outs = llm.generate(prompts, sampling)

        tot_cor = 0
        topic_tot = Counter()
        topic_cor = Counter()
        for r, o in zip(recs, outs):
            text = o.outputs[0].text
            pred_idx = parse_sqa_answer(text, len(r["choices"]))
            ok = int(pred_idx == int(r["answer"]))
            tot_cor += ok
            t = r.get("topic") or "unknown"
            topic_tot[t] += 1
            topic_cor[t] += ok

        per_topic = {
            t: {"n": topic_tot[t], "accuracy": round(topic_cor[t] / max(1, topic_tot[t]), 4)}
            for t in sorted(topic_tot)
        }
        summary = {
            "engine": "vllm",
            "split": "sqa_test_noimg.jsonl",
            "num_examples": len(recs),
            "overall_acc": round(tot_cor / len(recs), 4),
            "per_topic_mastery": per_topic,
            "elapsed_sec": round(time.time() - t0, 1),
        }
        out_dir.mkdir(parents=True, exist_ok=True)
        sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[SQA-INIT-TEST] Done in {time.time() - t0:.1f}s! overall_acc={summary['overall_acc']}", flush=True)
    else:
        summary = json.loads(sum_path.read_text(encoding="utf-8"))
        print(f"[SQA-INIT-TEST] Loaded cached overall_acc={summary['overall_acc']}", flush=True)

    per_topic = summary["per_topic_mastery"]
    init_test_vec = {t: per_topic[t]["accuracy"] for t in SQA_TOPICS}
    alloc_ev = ROOT / "experiments/scienceqa/allocation_test/evals"
    old_tab = json.loads((ROOT / "results/tables/t8_scienceqa_allocation_test.json").read_text())
    new_tab = {}
    for key, old_row in old_tab.items():
        m, btag = key.split("@")
        m_dir = "random" if m == "random_human" else m
        dmgs_1pp, dmgs_strict, accs, mins = [], [], [], []
        for s in [42, 43, 44]:
            cands = list(alloc_ev.glob(f"sqa_alloc_{m_dir}_{btag}_s{s}/summary.json")) + list(
                alloc_ev.glob(f"sqa_alloc_{m_dir}_s{s}/summary.json")
            )
            assert cands, f"Missing {m_dir} {btag} s{s}"
            ev = json.loads(cands[0].read_text())
            accs.append(ev["overall_acc"])
            pt = ev["per_topic_mastery"]
            dmgs_1pp.append(sum(1 for t in SQA_TOPICS if pt[t]["accuracy"] < init_test_vec[t] - 0.01))
            dmgs_strict.append(sum(1 for t in SQA_TOPICS if pt[t]["accuracy"] < init_test_vec[t]))
            mins.append(min(pt[t]["accuracy"] for t in SQA_TOPICS))
        new_tab[key] = {
            **old_row,
            "damaged_nodes_samesplit_1pp_mean": round(float(np.mean(dmgs_1pp)), 2),
            "damaged_nodes_samesplit_1pp_std": round(float(np.std(dmgs_1pp)), 2),
            "damaged_nodes_samesplit_strict_mean": round(float(np.mean(dmgs_strict)), 2),
            "worst_node_acc_mean": round(float(np.mean(mins)), 4),
        }
        print(
            f"{key:26s}: Acc={np.mean(accs)*100:.2f}% | Old(vs_val)={old_row['damaged_nodes_mean']:.2f}"
            f" -> SameSplit_1pp={np.mean(dmgs_1pp):.2f} (strict={np.mean(dmgs_strict):.2f})"
        )

    out_p = ROOT / "results/tables/t8_scienceqa_allocation_test_samesplit.json"
    out_p.write_text(json.dumps(new_tab, indent=2), encoding="utf-8")
    print(f"[DONE] Saved {out_p}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""T8 Cross-Domain Experiment: ScienceQA (Text-Only, No-Image Subset).

Mirrors the unified SQL core pipeline (Taskbook Section 5.1, 5.2 & T8):
1. Builds ScienceQA capability graph V1 (topics connected by shared subject/category)
   and freezes no-image train/val/test JSONL splits.
2. Evaluates Student (Qwen2.5-3B-Instruct) initial mastery & Teacher (Qwen2.5-7B-Instruct)
   full-pool labeling + m-sample error profiles via vLLM 0.30.0.
3. Supports phenomenon experiment (T4), compact intervention suite + consequence models A/B/C (T6),
   and budget allocation vs all 6 mandatory baselines (T7) using the exact same metric definitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

CHOICE_LETTERS = ["A", "B", "C", "D", "E", "F"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_scienceqa_splits() -> Dict[str, Any]:
    raw_dir = ROOT / "data/raw/scienceqa"
    proc_dir = ROOT / "data/processed/scienceqa"
    proc_dir.mkdir(parents=True, exist_ok=True)

    topic_subject: Dict[str, Counter] = defaultdict(Counter)
    topic_categories: Dict[str, set] = defaultdict(set)
    split_counts = {}

    for split in ["train", "validation", "test"]:
        in_p = raw_dir / f"{split}.jsonl"
        out_p = proc_dir / f"sqa_{split}_noimg.jsonl"
        recs = []
        with in_p.open("r", encoding="utf-8") as fin:
            for line in fin:
                r = json.loads(line)
                if r.get("has_image"):
                    continue
                t = r.get("topic") or "unknown"
                if r.get("subject"):
                    topic_subject[t][r["subject"]] += 1
                if r.get("category"):
                    topic_categories[t].add(r["category"])
                recs.append(r)
        with out_p.open("w", encoding="utf-8") as fout:
            for r in recs:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
        split_counts[split] = {"count": len(recs), "sha256": sha256_file(out_p), "path": str(out_p)}

    topics = sorted(topic_subject.keys())
    # Build Version 1 structural capability graph: connect topics sharing same subject or category
    edges = []
    for i, u in enumerate(topics):
        sub_u = topic_subject[u].most_common(1)[0][0]
        for j, v in enumerate(topics):
            if i == j:
                continue
            sub_v = topic_subject[v].most_common(1)[0][0]
            shared_cat = len(topic_categories[u] & topic_categories[v]) > 0
            if sub_u == sub_v or shared_cat:
                edges.append(
                    {
                        "source": u,
                        "target": v,
                        "relation": "same_category" if shared_cat else "same_subject",
                        "weight": 1.0 if shared_cat else 0.5,
                    }
                )

    graph = {
        "graph_type": "structural_given_graph",
        "domain": "scienceqa_text_only",
        "nodes": [{"id": t, "subject": topic_subject[t].most_common(1)[0][0]} for t in topics],
        "edges": edges,
    }
    gp = proc_dir / "sqa_capability_graph_v1_structural.json"
    gp.write_text(json.dumps(graph, indent=2, ensure_ascii=False), encoding="utf-8")

    manifest = {
        "domain": "scienceqa_no_image",
        "num_topics": len(topics),
        "topics": topics,
        "splits": split_counts,
        "graph_v1_sha256": sha256_file(gp),
    }
    (ROOT / "data/manifests/scienceqa_noimg_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[SQA-PREP] Prepared {len(topics)} topics, {len(edges)} structural edges, splits={ {k: v['count'] for k, v in split_counts.items()} }")
    return manifest


def build_sqa_prompt(rec: Dict[str, Any]) -> List[Dict[str, str]]:
    choices_str = "\n".join(f"{CHOICE_LETTERS[i]}. {c}" for i, c in enumerate(rec["choices"]))
    parts = [f"Question: {rec['question']}"]
    if rec.get("hint"):
        parts.append(f"Context: {rec['hint']}")
    parts.append(f"Choices:\n{choices_str}")
    parts.append("Explain briefly and end with 'Answer: <LETTER>' (e.g., Answer: A).")
    return [
        {"role": "system", "content": "You are a helpful science tutor. Answer multiple-choice science questions accurately."},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_sqa_answer(text: str, num_choices: int) -> Optional[int]:
    if not text:
        return None
    m = re.search(r"Answer\s*:\s*([A-F])\b", text, flags=re.IGNORECASE)
    if m:
        idx = CHOICE_LETTERS.index(m.group(1).upper())
        return idx if idx < num_choices else None
    # Fallback: last standalone capital letter A-F
    letters = re.findall(r"\b([A-F])\b", text)
    if letters:
        idx = CHOICE_LETTERS.index(letters[-1])
        return idx if idx < num_choices else None
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=["prepare"], default="prepare")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare_scienceqa_splits()


if __name__ == "__main__":
    main()

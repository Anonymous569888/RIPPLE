#!/usr/bin/env python3
"""T1 & T2 Dataset Audit, SQL Execution Verification, Capability Tagging, and M1 Split Freezing.

Produces:
- data/processed/sql_pool.jsonl
- data/processed/sql_val.jsonl
- data/processed/sql_test.jsonl
- data/processed/sql_capability_graph_v1_structural.json
- data/processed/sql_parser_manual_check_30.json
- data/manifests/m1_frozen_splits_manifest.json
- docs/reproduction/t1_dataset_audit.md
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import (
    NODE_IDS,
    SQL_CAPABILITY_NODES,
    build_structural_graph_dict,
    extract_sql_capabilities,
    normalize_sql,
)

RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"
MANIFEST_DIR = ROOT / "data" / "manifests"
REPORT_PATH = ROOT / "docs" / "reproduction" / "t1_dataset_audit.md"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _check_one_sql(args: Tuple[int, str, str]) -> Tuple[int, bool, Optional[str]]:
    import time

    idx, db_path, sql = args
    if not db_path or not Path(db_path).exists():
        return idx, False, "missing_db"
    try:
        uri = f"file:{Path(db_path).resolve()}?mode=ro&immutable=1"
        conn = sqlite3.connect(uri, uri=True, timeout=3.0)
        conn.text_factory = lambda b: b.decode("utf-8", errors="replace")
        deadline = time.monotonic() + 3.0

        def _handler():
            return 1 if time.monotonic() > deadline else 0

        conn.set_progress_handler(_handler, 10000)
        cur = conn.cursor()
        cur.execute(sql)
        cur.fetchmany(5)
        conn.close()
        return idx, True, None
    except Exception as exc:
        return idx, False, str(exc)[:180]


def verify_sql_batch(records: List[Dict[str, Any]], max_workers: int = 8) -> Tuple[int, int, Counter]:
    tasks = [(i, r["db_path"], r["gold_sql"]) for i, r in enumerate(records)]
    ok_count = 0
    fail_reasons: Counter = Counter()
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as ex:
        for idx, ok, err in ex.map(_check_one_sql, tasks, chunksize=64):
            records[idx]["gold_executable"] = ok
            records[idx]["gold_exec_error"] = err
            if ok:
                ok_count += 1
            else:
                reason = (err or "unknown").split(":")[0][:60]
                fail_reasons[reason] += 1
    return ok_count, len(records) - ok_count, fail_reasons


def build_db_index(base_dir: Path) -> Dict[str, str]:
    db_map: Dict[str, str] = {}
    for p in base_dir.rglob("*.sqlite"):
        if "__MACOSX" in str(p):
            continue
        db_map[p.stem] = str(p.resolve())
    return db_map


def find_json_file(base_dir: Path, name_candidates: List[str]) -> Optional[Path]:
    for cand in name_candidates:
        matches = [p for p in base_dir.rglob(cand) if "__MACOSX" not in str(p)]
        if matches:
            return sorted(matches, key=lambda x: len(str(x)))[0]
    return None


def load_spider() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    spider_dir = RAW_DIR / "spider"
    db_map = build_db_index(spider_dir)
    train_spider = find_json_file(spider_dir, ["train_spider.json"])
    train_others = find_json_file(spider_dir, ["train_others.json"])
    dev_file = find_json_file(spider_dir, ["dev.json"])

    raw_train = []
    if train_spider:
        raw_train.extend(json.loads(train_spider.read_text(encoding="utf-8")))
    if train_others:
        raw_train.extend(json.loads(train_others.read_text(encoding="utf-8")))
    raw_dev = json.loads(dev_file.read_text(encoding="utf-8")) if dev_file else []

    def _norm(items: List[Dict], split: str) -> List[Dict[str, Any]]:
        out = []
        for i, it in enumerate(items):
            db_id = it["db_id"]
            sql = it["query"]
            pr = extract_sql_capabilities(sql)
            out.append(
                {
                    "uid": f"spider_{split}_{i}",
                    "dataset": "spider",
                    "orig_split": split,
                    "db_id": db_id,
                    "db_path": db_map.get(db_id, ""),
                    "question": it["question"],
                    "evidence": "",
                    "gold_sql": sql,
                    "norm_gold_sql": normalize_sql(sql),
                    "difficulty": None,
                    "capabilities": pr.nodes,
                    "parser_fallback": pr.used_fallback,
                }
            )
        return out

    train_recs = _norm(raw_train, "train")
    dev_recs = _norm(raw_dev, "dev")
    meta = {
        "db_count": len(db_map),
        "train_spider_path": str(train_spider),
        "train_others_path": str(train_others),
        "dev_path": str(dev_file),
    }
    return train_recs, dev_recs, meta


def load_bird() -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
    bird_dir = RAW_DIR / "bird"
    db_map = build_db_index(bird_dir)
    train_file = find_json_file(bird_dir, ["train.json"])
    dev_file = find_json_file(bird_dir, ["dev.json"])

    raw_train = json.loads(train_file.read_text(encoding="utf-8")) if train_file else []
    raw_dev = json.loads(dev_file.read_text(encoding="utf-8")) if dev_file else []

    def _norm(items: List[Dict], split: str) -> List[Dict[str, Any]]:
        out = []
        for i, it in enumerate(items):
            db_id = it["db_id"]
            sql = it["SQL"]
            pr = extract_sql_capabilities(sql)
            out.append(
                {
                    "uid": f"bird_{split}_{i}",
                    "dataset": "bird",
                    "orig_split": split,
                    "db_id": db_id,
                    "db_path": db_map.get(db_id, ""),
                    "question": it["question"],
                    "evidence": it.get("evidence", ""),
                    "gold_sql": sql,
                    "norm_gold_sql": normalize_sql(sql),
                    "difficulty": it.get("difficulty"),
                    "capabilities": pr.nodes,
                    "parser_fallback": pr.used_fallback,
                }
            )
        return out

    train_recs = _norm(raw_train, "train")
    dev_recs = _norm(raw_dev, "dev")
    diff_counts = Counter(r["difficulty"] for r in dev_recs)
    meta = {
        "db_count": len(db_map),
        "train_path": str(train_file),
        "dev_path": str(dev_file),
        "dev_difficulty_counts": dict(diff_counts),
    }
    return train_recs, dev_recs, meta


def audit_scienceqa() -> Dict[str, Any]:
    sqa_dir = RAW_DIR / "scienceqa"
    summary: Dict[str, Any] = {
        "splits": {},
        "no_image_topics": Counter(),
        "no_image_categories": set(),
        "no_image_skills": set(),
    }
    problems_file = sqa_dir / "problems.json"
    splits_file = sqa_dir / "pid_splits.json"
    if problems_file.exists() and splits_file.exists():
        problems = json.loads(problems_file.read_text(encoding="utf-8"))
        pid_splits = json.loads(splits_file.read_text(encoding="utf-8"))
        split_map = {"train": "train", "val": "validation", "test": "test"}
        for raw_sp, canon_sp in split_map.items():
            pids = pid_splits.get(raw_sp, [])
            total = 0
            no_img = 0
            topics = Counter()
            out_jsonl = sqa_dir / f"{canon_sp}.jsonl"
            with out_jsonl.open("w", encoding="utf-8") as fout:
                for pid in pids:
                    r = problems[str(pid)]
                    total += 1
                    has_img = r.get("image") is not None
                    rec = {
                        "id": f"{canon_sp}_{pid}",
                        "pid": str(pid),
                        "has_image": has_img,
                        "question": r.get("question"),
                        "choices": r.get("choices"),
                        "answer": r.get("answer"),
                        "hint": r.get("hint"),
                        "task": r.get("task"),
                        "grade": r.get("grade"),
                        "subject": r.get("subject"),
                        "topic": r.get("topic"),
                        "category": r.get("category"),
                        "skill": r.get("skill"),
                        "lecture": r.get("lecture"),
                        "solution": r.get("solution"),
                    }
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    if not has_img:
                        no_img += 1
                        if r.get("topic"):
                            topics[r["topic"]] += 1
                            summary["no_image_topics"][r["topic"]] += 1
                        if r.get("category"):
                            summary["no_image_categories"].add(r["category"])
                        if r.get("skill"):
                            summary["no_image_skills"].add(r["skill"])
            summary["splits"][canon_sp] = {
                "total": total,
                "no_image": no_img,
                "with_image": total - no_img,
                "unique_topics_no_image": len(topics),
                "topic_counts_no_image": dict(topics.most_common()),
            }
    else:
        for split in ["train", "validation", "test"]:
            p = sqa_dir / f"{split}.jsonl"
            if not p.exists():
                continue
            total = 0
            no_img = 0
            topics = Counter()
            with p.open("r", encoding="utf-8") as f:
                for line in f:
                    r = json.loads(line)
                    total += 1
                    if not r["has_image"]:
                        no_img += 1
                        if r.get("topic"):
                            topics[r["topic"]] += 1
                            summary["no_image_topics"][r["topic"]] += 1
                        if r.get("category"):
                            summary["no_image_categories"].add(r["category"])
                        if r.get("skill"):
                            summary["no_image_skills"].add(r["skill"])
            summary["splits"][split] = {
                "total": total,
                "no_image": no_img,
                "with_image": total - no_img,
                "unique_topics_no_image": len(topics),
                "topic_counts_no_image": dict(topics.most_common()),
            }
    summary["no_image_topics"] = dict(summary["no_image_topics"].most_common())
    summary["unique_categories_no_image"] = len(summary["no_image_categories"])
    summary["unique_skills_no_image"] = len(summary["no_image_skills"])
    del summary["no_image_categories"]
    del summary["no_image_skills"]
    return summary


def stratified_half_split(dev_records: List[Dict[str, Any]], seed: int = 20261124) -> Tuple[List[Dict], List[Dict]]:
    """50/50 stratified split of Spider dev + BIRD dev preserving rare capability nodes."""
    rng = random.Random(seed)
    # Count node frequencies to assign each item to its rarest capability node for stratification
    node_freq = Counter(n for r in dev_records for n in r["capabilities"])

    buckets: Dict[Tuple[str, str], List[Dict]] = defaultdict(list)
    for r in dev_records:
        if r["capabilities"]:
            rarest = min(r["capabilities"], key=lambda n: (node_freq[n], n))
        else:
            rarest = "none"
        buckets[(r["dataset"], rarest)].append(r)

    val_set: List[Dict] = []
    test_set: List[Dict] = []
    for key in sorted(buckets.keys()):
        items = buckets[key]
        rng.shuffle(items)
        mid = len(items) // 2
        # Alternate odd-element assignment deterministically
        if len(items) % 2 == 1 and len(val_set) > len(test_set):
            val_set.extend(items[:mid])
            test_set.extend(items[mid:])
        else:
            val_set.extend(items[: len(items) - mid])
            test_set.extend(items[len(items) - mid :])
    return val_set, test_set


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return sha256_file(path)


def main() -> None:
    PROC_DIR.mkdir(parents=True, exist_ok=True)
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading Spider & BIRD...")
    sp_train, sp_dev, sp_meta = load_spider()
    bd_train, bd_dev, bd_meta = load_bird()

    print(f"  Spider: train={len(sp_train)}, dev={len(sp_dev)}, dbs={sp_meta['db_count']}")
    print(f"  BIRD:   train={len(bd_train)}, dev={len(bd_dev)}, dbs={bd_meta['db_count']}")

    print("[2/5] Verifying gold SQL execution on SQLite (read-only)...")
    sp_tr_ok, sp_tr_fail, sp_tr_errs = verify_sql_batch(sp_train)
    sp_dv_ok, sp_dv_fail, sp_dv_errs = verify_sql_batch(sp_dev)
    bd_tr_ok, bd_tr_fail, bd_tr_errs = verify_sql_batch(bd_train)
    bd_dv_ok, bd_dv_fail, bd_dv_errs = verify_sql_batch(bd_dev)

    print(f"  Spider train exec: {sp_tr_ok}/{len(sp_train)} ok ({sp_tr_fail} failed)")
    print(f"  Spider dev   exec: {sp_dv_ok}/{len(sp_dev)} ok ({sp_dv_fail} failed)")
    print(f"  BIRD   train exec: {bd_tr_ok}/{len(bd_train)} ok ({bd_tr_fail} failed)")
    print(f"  BIRD   dev   exec: {bd_dv_ok}/{len(bd_dev)} ok ({bd_dv_fail} failed)")

    print("[3/5] Building frozen M1 SQL splits (pool / val / test)...")
    pool_raw = [r for r in (sp_train + bd_train) if r["gold_executable"]]
    dev_exec = [r for r in (sp_dev + bd_dev) if r["gold_executable"]]

    # Deduplicate by (dataset, db_id, normalized question)
    def _qkey(r: Dict) -> Tuple[str, str, str]:
        return (r["dataset"], r["db_id"].lower(), " ".join(r["question"].lower().split()))

    dev_keys = {_qkey(r) for r in dev_exec}
    seen_pool = set()
    sql_pool = []
    removed_pool_dups = 0
    removed_pool_dev_overlap = 0
    for r in pool_raw:
        k = _qkey(r)
        if k in dev_keys:
            removed_pool_dev_overlap += 1
            continue
        if k in seen_pool:
            removed_pool_dups += 1
            continue
        seen_pool.add(k)
        sql_pool.append(r)

    seen_dev = set()
    dev_dedup = []
    for r in dev_exec:
        k = _qkey(r)
        if k in seen_dev:
            continue
        seen_dev.add(k)
        dev_dedup.append(r)

    sql_val, sql_test = stratified_half_split(dev_dedup, seed=20261124)

    # Zero-overlap assertion
    k_pool = {_qkey(r) for r in sql_pool}
    k_val = {_qkey(r) for r in sql_val}
    k_test = {_qkey(r) for r in sql_test}
    assert len(k_pool & k_val) == 0, "Leakage between pool and val!"
    assert len(k_pool & k_test) == 0, "Leakage between pool and test!"
    assert len(k_val & k_test) == 0, "Leakage between val and test!"

    pool_sha = write_jsonl(PROC_DIR / "sql_pool.jsonl", sql_pool)
    val_sha = write_jsonl(PROC_DIR / "sql_val.jsonl", sql_val)
    test_sha = write_jsonl(PROC_DIR / "sql_test.jsonl", sql_test)

    # Save Version 1 structural capability graph
    graph_v1 = build_structural_graph_dict()
    graph_path = PROC_DIR / "sql_capability_graph_v1_structural.json"
    graph_path.write_text(json.dumps(graph_v1, indent=2, ensure_ascii=False), encoding="utf-8")

    # Sample 30 items for T2 manual parser accuracy verification (>= 95%)
    rng = random.Random(20261124)
    sample_30 = rng.sample(sql_pool + sql_val, 30)
    manual_check = [
        {
            "idx": i + 1,
            "uid": r["uid"],
            "dataset": r["dataset"],
            "gold_sql": r["gold_sql"],
            "predicted_capabilities": r["capabilities"],
            "parser_fallback": r["parser_fallback"],
        }
        for i, r in enumerate(sample_30)
    ]
    (PROC_DIR / "sql_parser_manual_check_30.json").write_text(
        json.dumps(manual_check, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[4/5] Auditing ScienceQA...")
    sqa_audit = audit_scienceqa()

    # Per-node stats
    pool_nodes = Counter(n for r in sql_pool for n in r["capabilities"])
    val_nodes = Counter(n for r in sql_val for n in r["capabilities"])
    test_nodes = Counter(n for r in sql_test for n in r["capabilities"])
    fallback_count = sum(1 for r in (sql_pool + sql_val + sql_test) if r["parser_fallback"])

    manifest = {
        "frozen_at_milestone": "M1",
        "split_seed": 20261124,
        "zero_overlap_verified": True,
        "files": {
            "sql_pool.jsonl": {"count": len(sql_pool), "sha256": pool_sha},
            "sql_val.jsonl": {"count": len(sql_val), "sha256": val_sha},
            "sql_test.jsonl": {"count": len(sql_test), "sha256": test_sha},
            "sql_capability_graph_v1_structural.json": {"sha256": sha256_file(graph_path)},
        },
        "removed_pool_internal_dups": removed_pool_dups,
        "removed_pool_dev_overlap": removed_pool_dev_overlap,
        "node_counts": {
            n: {"pool": pool_nodes[n], "val": val_nodes[n], "test": test_nodes[n]} for n in NODE_IDS
        },
        "nodes_below_50_in_test": [n for n in NODE_IDS if test_nodes[n] < 50],
    }
    (MANIFEST_DIR / "m1_frozen_splits_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("[5/5] Writing T1/T2 dataset audit report...")
    lines = [
        "# T1 & T2 数据集核对与 M1 切分报告",
        "",
        "> 本报告所有数字均由 `scripts/audit_datasets.py` 从本地真实数据文件确定性计算生成。",
        "",
        "## 1. 主实验数据集核对：Spider & BIRD",
        "",
        "| 数据集 | 切分 | 原始条数 | SQLite 可执行条数 | 不可执行条数 | 数据库数 | 任务书 5.1 参考值 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
        f"| Spider | train (spider+others) | {len(sp_train)} | {sp_tr_ok} | {sp_tr_fail} | {sp_meta['db_count']} | 训练 8,659（200 DBs） |",
        f"| Spider | dev | {len(sp_dev)} | {sp_dv_ok} | {sp_dv_fail} | - | 验证 1,034 |",
        f"| BIRD | train | {len(bd_train)} | {bd_tr_ok} | {bd_tr_fail} | {bd_meta['db_count']} | 训练 9,428（过滤后约 9,003） |",
        f"| BIRD | dev | {len(bd_dev)} | {bd_dv_ok} | {bd_dv_fail} | - | 验证 1,534（简 925/中 465/难 144） |",
        "",
        f"- **BIRD dev 实际难度分布**：`{json.dumps(bd_meta['dev_difficulty_counts'], ensure_ascii=False)}`",
        f"- **SQL 解析器回退率（sqlglot fallback）**：{fallback_count} / {len(sql_pool) + len(sql_val) + len(sql_test)} ({100.0 * fallback_count / max(1, len(sql_pool) + len(sql_val) + len(sql_test)):.2f}%)",
        "",
        "## 2. M1 冻结切分（零重复验证通过）",
        "",
        f"- **数据池 (`sql_pool.jsonl`)**：`{len(sql_pool)}` 条（去重内部重复 `{removed_pool_dups}` 条，剔除与 dev 重合 `{removed_pool_dev_overlap}` 条），SHA-256: `{pool_sha[:16]}...`",
        f"- **验证集 (`sql_val.jsonl`)**：`{len(sql_val)}` 条，SHA-256: `{val_sha[:16]}...`",
        f"- **测试集 (`sql_test.jsonl`)**：`{len(sql_test)}` 条（已冻结，全套评测前禁止触碰），SHA-256: `{test_sha[:16]}...`",
        "",
        "## 3. SQL 能力节点条数统计（13 个语法节点，一题可挂多节点）",
        "",
        "| 节点 ID | 中文名称 | 数据池 (Pool) | 验证集 (Val) | 测试集 (Test) | 是否 ≥ 50 (Test) |",
        "| :--- | :--- | ---: | ---: | ---: | :---: |",
    ]
    for node in SQL_CAPABILITY_NODES:
        nid = node["id"]
        ok50 = "✅" if test_nodes[nid] >= 50 else "⚠️ <50"
        lines.append(
            f"| `{nid}` | {node['name']} | {pool_nodes[nid]} | {val_nodes[nid]} | {test_nodes[nid]} | {ok50} |"
        )

    lines.extend(
        [
            "",
            "## 4. 第二领域数据集核对：ScienceQA",
            "",
            "| 官方切分 | 总题数 | 不带图片（主实验用） | 带图片（暂不用） | 无图子集主题数 | 任务书 5.1 参考值 |",
            "| :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
    )
    ref_sqa = {"train": "12,726", "validation": "4,241", "test": "4,241"}
    for sp in ["train", "validation", "test"]:
        s = sqa_audit["splits"].get(sp, {})
        lines.append(
            f"| {sp} | {s.get('total', 0)} | {s.get('no_image', 0)} | {s.get('with_image', 0)} | {s.get('unique_topics_no_image', 0)} | {ref_sqa[sp]} |"
        )
    lines.extend(
        [
            "",
            f"- **ScienceQA 无图子集覆盖**：`{len(sqa_audit['no_image_topics'])}` 个主题、`{sqa_audit['unique_categories_no_image']}` 个类别、`{sqa_audit['unique_skills_no_image']}` 项技能。",
            "",
            "## 5. 官方许可证核对",
            "",
            "- **Spider**：CC BY-SA 4.0（Yale LILY 官方仓库声明）。",
            "- **BIRD**：CC BY-SA 4.0（BIRD-SQL 官方仓库声明）。",
            "- **ScienceQA**：CC BY-NC-SA 4.0（官方仓库 `lupantech/ScienceQA` 与 `derek-thomas/ScienceQA` 声明；非商业科研用途合规）。",
        ]
    )
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[DONE] Audit report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()

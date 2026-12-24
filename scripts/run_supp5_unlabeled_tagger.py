#!/usr/bin/env python3
"""Supplementary Experiment 5: Pre-Annotation Capability Tagging Robustness (No Gold SQL Required).

Addresses the practical pre-annotation question: before human labeling, gold SQL is unavailable,
so sqlglot cannot parse reference queries. We evaluate two realistic zero-gold-SQL taggers
across all 17,168 SQL pool queries and measure downstream RIPPLE forecasting on the 60 held-out
SQL plans (5 GNN seeds, strictly read-only with respect to locked sql_test.jsonl):

  1. Oracle Gold-SQL sqlglot tags (reference upper bound used in main paper).
  2. Teacher-SQL sqlglot tags (ZERO extra cost: parse the Teacher LLM's predicted SQL already
     generated before human annotation using the exact same sqlglot parser).
  3. Pure NL-Question Multi-Label Classifier (ZERO SQL at all: 5-fold out-of-fold TF-IDF +
     LogisticRegression trained purely on natural-language question + evidence).

For each tagger, we:
  - Report multi-label Micro-F1, Macro-F1, and mean Jaccard vs. gold capability tags.
  - Re-estimate the pre-annotation m=25 sampled Teacher error profile strictly using the
    predicted capability buckets (no full-pool truth leakage!).
  - Recompute per-plan (n_H, n_T) capability counts for all 300 T5 intervention plans using
    the predicted tags.
  - Evaluate BOTH (a) Frozen RIPPLE (trained on gold tags, tested on predicted tags) and
    (b) End-to-End RIPPLE (trained & tested on predicted tags) on the 60 held-out plans.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold
from sklearn.multiclass import OneVsRestClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.capability.sql_parser import NODE_IDS, extract_sql_capabilities
from src.consequence.models import build_node_features
from src.teacher.error_profile import ERROR_CATEGORIES
from scripts.run_t6_consequence_models import (
    eval_predictions,
    load_graph_adj,
    load_sampled_error_profile,
    predict_gnn,
    train_gnn,
)


def estimate_m_profile_from_tags(
    pred_rows: List[Dict],
    uid_to_caps: Dict[str, List[str]],
    m: int = 25,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample m items per predicted capability bucket to form pre-annotation error profile."""
    rng = random.Random(seed)
    by_node: Dict[str, List[Dict]] = {n: [] for n in NODE_IDS}
    for r in pred_rows:
        for c in uid_to_caps.get(r["uid"], []):
            if c in by_node:
                by_node[c].append(r)

    err_rate = np.zeros(len(NODE_IDS), dtype=np.float32)
    err_types = np.zeros((len(NODE_IDS), len(ERROR_CATEGORIES)), dtype=np.float32)
    for i, n in enumerate(NODE_IDS):
        items = by_node[n]
        if not items:
            continue
        k = min(m, len(items))
        samp = rng.sample(items, k)
        n_err = sum(1 for r in samp if not r.get("is_correct", False))
        err_rate[i] = n_err / float(k)
        for j, cat in enumerate(ERROR_CATEGORIES):
            err_types[i, j] = sum(1 for r in samp if r.get("error_category") == cat) / float(k)
    return err_rate, err_types


def build_dataset_from_tags(
    plans: List[Dict],
    evals_dir: Path,
    plans_dir: Path,
    uid_to_caps: Dict[str, List[str]],
    init_m: np.ndarray,
    err_rate: np.ndarray,
    err_types: np.ndarray,
    seeds: List[int] = [42, 43, 44],
) -> Dict[str, Dict[str, np.ndarray]]:
    nid_to_idx = {n: i for i, n in enumerate(NODE_IDS)}
    buckets = {"train": [], "held_out_combo": [], "held_out_budget": []}

    for p in plans:
        pid = p["plan_id"]
        seed_vecs = []
        for s in seeds:
            sp = evals_dir / f"{pid}_s{s}" / "summary.json"
            if sp.exists():
                sd = json.loads(sp.read_text(encoding="utf-8"))
                vec = np.array([sd["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)
                seed_vecs.append(vec)
        if not seed_vecs:
            continue
        y_mean = np.stack(seed_vecs, axis=0).mean(axis=0) - init_m

        # Recompute per-node human/teacher counts using uid_to_caps
        hc = np.zeros(len(NODE_IDS), dtype=np.float32)
        tc = np.zeros(len(NODE_IDS), dtype=np.float32)
        pf = plans_dir / f"{pid}.jsonl"
        for line in pf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            uid = item["uid"]
            src = item.get("label_source", "teacher")
            for c in uid_to_caps.get(uid, []):
                if c in nid_to_idx:
                    if src == "gold":
                        hc[nid_to_idx[c]] += 1.0
                    else:
                        tc[nid_to_idx[c]] += 1.0

        x = build_node_features(init_m, hc, tc, err_rate, err_types, uniform_error_ablation=False)
        buckets[p["split"]].append((x, y_mean))

    out = {}
    for k, items in buckets.items():
        if items:
            out[k] = {
                "X": np.stack([it[0] for it in items], axis=0),
                "Y": np.stack([it[1] for it in items], axis=0),
            }
    return out


def eval_tagger_f1(uids: List[str], gold_map: Dict[str, List[str]], pred_map: Dict[str, List[str]]) -> Dict:
    V = len(NODE_IDS)
    nid_to_idx = {n: i for i, n in enumerate(NODE_IDS)}
    Y_true = np.zeros((len(uids), V), dtype=int)
    Y_pred = np.zeros((len(uids), V), dtype=int)
    jaccards = []
    for r_i, uid in enumerate(uids):
        gs = set(c for c in gold_map.get(uid, []) if c in nid_to_idx)
        ps = set(c for c in pred_map.get(uid, []) if c in nid_to_idx)
        for c in gs:
            Y_true[r_i, nid_to_idx[c]] = 1
        for c in ps:
            Y_pred[r_i, nid_to_idx[c]] = 1
        jaccards.append(len(gs & ps) / max(1, len(gs | ps)))

    per_node_f1 = {}
    for i, n in enumerate(NODE_IDS):
        per_node_f1[n] = round(float(f1_score(Y_true[:, i], Y_pred[:, i], zero_division=0)), 4)

    return {
        "micro_f1": round(float(f1_score(Y_true, Y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(Y_true, Y_pred, average="macro", zero_division=0)), 4),
        "mean_jaccard": round(float(np.mean(jaccards)), 4),
        "per_node_f1": per_node_f1,
    }


def main() -> None:
    print("[SUPP5] Loading sql_pool.jsonl and Teacher predictions...", flush=True)
    pool_rows = [json.loads(l) for l in (ROOT / "data/processed/sql_pool.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    pred_rows = [
        json.loads(l)
        for l in (ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/predictions.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    pred_by_uid = {r["uid"]: r for r in pred_rows}
    uids = [r["uid"] for r in pool_rows if r["uid"] in pred_by_uid]
    gold_map = {r["uid"]: r.get("capabilities", []) for r in pool_rows}

    # 1. Teacher-SQL sqlglot tags (zero gold SQL, zero extra model)
    print(f"[SUPP5] Parsing {len(uids)} Teacher-predicted SQL queries with sqlglot...", flush=True)
    teacher_sql_map: Dict[str, List[str]] = {}
    for uid in uids:
        psql = pred_by_uid[uid].get("pred_sql") or ""
        res = extract_sql_capabilities(psql)
        teacher_sql_map[uid] = list(res.nodes)
    f1_teacher_sql = eval_tagger_f1(uids, gold_map, teacher_sql_map)
    print(f"  Teacher-SQL sqlglot tags: Micro-F1={f1_teacher_sql['micro_f1']}, Macro-F1={f1_teacher_sql['macro_f1']}, Jaccard={f1_teacher_sql['mean_jaccard']}", flush=True)

    # 2. Pure NL-Question Multi-Label Classifier (5-fold out-of-fold TF-IDF + LogisticRegression)
    print("[SUPP5] Training 5-fold out-of-fold NL-only capability tagger (question + evidence)...", flush=True)
    pool_by_uid = {r["uid"]: r for r in pool_rows}
    texts = [
        f"{pool_by_uid[u].get('question', '')} {pool_by_uid[u].get('evidence', '')}".strip()
        for u in uids
    ]
    nid_to_idx = {n: i for i, n in enumerate(NODE_IDS)}
    Y_gold = np.zeros((len(uids), len(NODE_IDS)), dtype=int)
    for r_i, u in enumerate(uids):
        for c in gold_map[u]:
            if c in nid_to_idx:
                Y_gold[r_i, nid_to_idx[c]] = 1

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=30000, sublinear_tf=True, min_df=2)
    X_tfidf = vec.fit_transform(texts)
    oof_probs = np.zeros_like(Y_gold, dtype=np.float32)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr_i, va_i) in enumerate(kf.split(X_tfidf)):
        clf = OneVsRestClassifier(LogisticRegression(C=3.0, max_iter=500, class_weight="balanced"), n_jobs=8)
        clf.fit(X_tfidf[tr_i], Y_gold[tr_i])
        oof_probs[va_i] = clf.predict_proba(X_tfidf[va_i])

    # Tune per-class F1 threshold using OOF (or standard 0.5 threshold; report 0.5 for zero-tuning cleanliness)
    nl_map: Dict[str, List[str]] = {}
    for r_i, u in enumerate(uids):
        caps = [NODE_IDS[j] for j in range(len(NODE_IDS)) if oof_probs[r_i, j] >= 0.5]
        if not caps:
            caps = [NODE_IDS[int(np.argmax(oof_probs[r_i]))]]
        nl_map[u] = caps
    f1_nl = eval_tagger_f1(uids, gold_map, nl_map)
    print(f"  NL-only TF-IDF+LR tags:   Micro-F1={f1_nl['micro_f1']}, Macro-F1={f1_nl['macro_f1']}, Jaccard={f1_nl['mean_jaccard']}", flush=True)

    # 3. Downstream RIPPLE forecasting on the 60 held-out SQL plans (5 GNN seeds)
    init_d = json.loads((ROOT / "experiments/m1_init_mastery_qwen25_3b_val/summary.json").read_text())
    init_m = np.array([init_d["per_node_mastery"][n]["accuracy"] for n in NODE_IDS], dtype=np.float32)
    adj_v2 = load_graph_adj(ROOT / "data/processed/sql_capability_graph_v2_skillit.json")
    plans = json.loads((ROOT / "experiments/interventions/t5_plans_index.json").read_text(encoding="utf-8"))
    evals_dir = ROOT / "experiments/interventions/evals"
    plans_dir = ROOT / "experiments/interventions/plans"

    er_gold, et_gold = load_sampled_error_profile(
        ROOT / "experiments/teacher/t3_full_pool_qwen25_7b/error_profile/estimated_profile_m25.json"
    )
    er_tsql, et_tsql = estimate_m_profile_from_tags(pred_rows, teacher_sql_map, m=25, seed=42)
    er_nl, et_nl = estimate_m_profile_from_tags(pred_rows, nl_map, m=25, seed=42)

    ds_gold = build_dataset_from_tags(plans, evals_dir, plans_dir, gold_map, init_m, er_gold, et_gold)
    ds_tsql = build_dataset_from_tags(plans, evals_dir, plans_dir, teacher_sql_map, init_m, er_tsql, et_tsql)
    ds_nl = build_dataset_from_tags(plans, evals_dir, plans_dir, nl_map, init_m, er_nl, et_nl)

    n_tr = int(0.83 * len(ds_gold["train"]["X"]))
    seeds = [42, 43, 44, 45, 46]

    def _run_e2e(ds: Dict) -> Dict:
        X_all, Y_all = ds["train"]["X"], ds["train"]["Y"]
        X_ho = np.concatenate([ds["held_out_combo"]["X"], ds["held_out_budget"]["X"]], axis=0)
        Y_ho = np.concatenate([ds["held_out_combo"]["Y"], ds["held_out_budget"]["Y"]], axis=0)
        ms = []
        for s in seeds:
            m = train_gnn(X_all[:n_tr], Y_all[:n_tr], X_all[n_tr:], Y_all[n_tr:], adj_v2, seed=s)
            ms.append(eval_predictions(*predict_gnn(m, X_ho, adj_v2), Y_ho))
        out = {k: round(float(np.mean([x[k] for x in ms])), 4) for k in ms[0]}
        for k in ("spearman_flat", "spearman_per_plan", "damaged_auroc", "pi90_coverage", "mae"):
            out[f"{k}_std"] = round(float(np.std([x[k] for x in ms])), 4)
        return out

    def _run_frozen_gold_to_pred(ds_pred: Dict) -> Dict:
        Xg, Yg = ds_gold["train"]["X"], ds_gold["train"]["Y"]
        X_ho = np.concatenate([ds_pred["held_out_combo"]["X"], ds_pred["held_out_budget"]["X"]], axis=0)
        Y_ho = np.concatenate([ds_pred["held_out_combo"]["Y"], ds_pred["held_out_budget"]["Y"]], axis=0)
        ms = []
        for s in seeds:
            m = train_gnn(Xg[:n_tr], Yg[:n_tr], Xg[n_tr:], Yg[n_tr:], adj_v2, seed=s)
            ms.append(eval_predictions(*predict_gnn(m, X_ho, adj_v2), Y_ho))
        out = {k: round(float(np.mean([x[k] for x in ms])), 4) for k in ms[0]}
        for k in ("spearman_flat", "spearman_per_plan", "damaged_auroc", "pi90_coverage", "mae"):
            out[f"{k}_std"] = round(float(np.std([x[k] for x in ms])), 4)
        return out

    res = {
        "n_pool_queries": len(uids),
        "n_held_out_plans": 60,
        "tagger_accuracy": {
            "teacher_sql_sqlglot": f1_teacher_sql,
            "nl_only_tfidf_lr": f1_nl,
        },
        "forecast_e2e": {
            "oracle_gold_sqlglot": _run_e2e(ds_gold),
            "teacher_sql_sqlglot": _run_e2e(ds_tsql),
            "nl_only_tfidf_lr": _run_e2e(ds_nl),
        },
        "forecast_gold_trained_tested_on_pred": {
            "teacher_sql_sqlglot": _run_frozen_gold_to_pred(ds_tsql),
            "nl_only_tfidf_lr": _run_frozen_gold_to_pred(ds_nl),
        },
    }
    out_path = ROOT / "results/tables/supp5_unlabeled_tagger_robustness.json"
    out_path.write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\n=== Unlabeled Tagger Robustness Summary (60 Held-Out SQL Plans, 5 Seeds) ===", flush=True)
    print(json.dumps(res["forecast_e2e"], indent=2), flush=True)
    print("Gold-trained RIPPLE tested on predicted tags:", flush=True)
    print(json.dumps(res["forecast_gold_trained_tested_on_pred"], indent=2), flush=True)
    print(f"Saved: {out_path}", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""T8 ScienceQA Cross-Domain Full Experiments (Phenomenon -> Interventions & Models A/B/C -> Budget Allocation vs 6 Baselines).

Runs completely on --gpus (default [2, 3]) in parallel with SQL T7.
Outputs:
- results/tables/t8_scienceqa_damage_matrix.json
- results/tables/t8_scienceqa_consequence_comparison.json
- results/tables/t8_scienceqa_allocation_test.json
- results/analysis/t8_scienceqa_report.md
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
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Set, Tuple

import numpy as np
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.run_t8_scienceqa import CHOICE_LETTERS
from src.allocation.allocators import (
    allocate_all_human,
    allocate_all_llm,
    allocate_confidence_coannotating,
    allocate_consequence_greedy,
    allocate_consequence_ip,
    allocate_highest_error_rate_first,
    allocate_random,
    allocate_weakest_node_first,
)
from src.consequence.models import (
    CapabilityGraphGNN,
    ModelALinearSurrogate,
    ModelBAdditiveDecomposed,
    build_node_features,
)
from scripts.run_t6_consequence_models import eval_predictions, predict_gnn, train_gnn

TRAIN_PY = os.environ.get("TRAIN_PYTHON", sys.executable)
VLLM_PY = os.environ.get("VLLM_PYTHON", sys.executable)
STUDENT_MODEL = "Qwen/Qwen2.5-3B-Instruct"

SQA_ROOT = ROOT / "experiments" / "scienceqa"
SQA_DATA = ROOT / "data" / "processed" / "scienceqa"

# 12 primary ScienceQA topics (all have >= 55 validation questions)
SQA_TOPICS = [
    "biology",
    "chemistry",
    "earth-science",
    "economics",
    "figurative-language",
    "grammar",
    "physics",
    "punctuation",
    "reference-skills",
    "science-and-engineering-practices",
    "units-and-measurement",
    "writing-strategies",
]


def format_gold_target(r: Dict) -> str:
    sol = (r.get("solution") or "").strip()
    ans = CHOICE_LETTERS[int(r["answer"])]
    if sol:
        return f"{sol}\nAnswer: {ans}"
    return f"Answer: {ans}"


def load_sqa_adj() -> np.ndarray:
    g = json.loads((SQA_DATA / "sqa_capability_graph_v1_structural.json").read_text(encoding="utf-8"))
    V = len(SQA_TOPICS)
    idx = {t: i for i, t in enumerate(SQA_TOPICS)}
    A = np.zeros((V, V), dtype=np.float32)
    for e in g["edges"]:
        u, v = e["source"], e["target"]
        if u in idx and v in idx:
            A[idx[u], idx[v]] = float(e.get("weight", 1.0))
    row_sums = A.sum(axis=1, keepdims=True)
    return np.divide(A, np.maximum(1.0, row_sums))


def load_sqa_topic_vec(summary_path: Path) -> np.ndarray:
    d = json.loads(summary_path.read_text(encoding="utf-8"))
    return np.array([d["per_topic_mastery"][t]["accuracy"] for t in SQA_TOPICS], dtype=np.float32)


def run_train_batch(jobs: List[Dict], gpus: List[int]) -> None:
    def _one(job: Dict, gpu_id: int) -> Tuple[str, bool]:
        if (Path(job["output_dir"]) / "summary.json").exists() or (Path(job["lora_path"]) / "adapter_config.json").exists():
            return job["run_id"], True
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
        td = Path(job["train_dir"])
        td.mkdir(parents=True, exist_ok=True)
        cmd = [
            TRAIN_PY, "-u", str(ROOT / "scripts/run_t8_scienceqa_full.py"),
            "--internal_train",
            "--model_path", STUDENT_MODEL,
            "--train_file", job["train_file"],
            "--output_dir", str(td),
            "--seed", str(job["seed"]),
        ]
        with (td / "train.log").open("w", encoding="utf-8") as lf:
            res = subprocess.run(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT)
        return job["run_id"], res.returncode == 0

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as ex:
        futs = {ex.submit(_one, j, gpus[i % len(gpus)]): j["run_id"] for i, j in enumerate(jobs)}
        done = 0
        for fut in concurrent.futures.as_completed(futs):
            rid, ok = fut.result()
            done += 1
            if done % 10 == 0 or done == len(jobs) or not ok:
                print(f"  [SQA-TRAIN {done}/{len(jobs)}] {rid}: ok={ok}", flush=True)


def run_eval_batch(jobs: List[Dict], split_file: Path, gpus: List[int], tag: str) -> None:
    procs = []
    for idx, g in enumerate(gpus):
        shard = [j for i, j in enumerate(jobs) if i % len(gpus) == idx and Path(j["lora_path"]).exists()]
        if not shard:
            continue
        sp = SQA_ROOT / f"eval_{tag}_gpu{g}.json"
        sp.write_text(json.dumps(shard, indent=2), encoding="utf-8")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(g)
        cmd = [
            VLLM_PY, "-u", str(ROOT / "scripts/run_t8_scienceqa_full.py"),
            "--internal_vllm_eval",
            "--model_path", STUDENT_MODEL,
            "--split_file", str(split_file),
            "--jobs_json", str(sp),
        ]
        lf = (SQA_ROOT / f"eval_{tag}_gpu{g}.log").open("w", encoding="utf-8")
        procs.append((g, subprocess.Popen(cmd, env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
    for g, proc, lf in procs:
        rc = proc.wait()
        lf.close()
        print(f"  [SQA-EVAL {tag} GPU {g}] rc={rc}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpus", type=int, nargs="+", default=[2, 3])
    args = parser.parse_args()

    train_all = [json.loads(l) for l in (SQA_DATA / "sqa_train_noimg.jsonl").read_text().splitlines() if l.strip()]
    t_preds = {
        r["id"]: r
        for r in (json.loads(l) for l in (SQA_ROOT / "teacher_full_train/predictions.jsonl").read_text().splitlines() if l.strip())
    }
    usable = [r for r in train_all if r.get("topic") in SQA_TOPICS and r["id"] in t_preds]
    by_topic: Dict[str, List[Dict]] = defaultdict(list)
    for r in usable:
        by_topic[r["topic"]].append(r)

    init_vec = load_sqa_topic_vec(SQA_ROOT / "student_init_val/summary.json")
    init_dict = {t: float(init_vec[i]) for i, t in enumerate(SQA_TOPICS)}

    # Load strictly sampled error profile (m=25, NEVER full truth!)
    est_prof = json.loads((SQA_ROOT / "error_profile/estimated_profile_m25.json").read_text())
    err_rate = np.array([float(est_prof[t]) for t in SQA_TOPICS], dtype=np.float32)
    err_types = np.zeros((len(SQA_TOPICS), 1), dtype=np.float32)
    adj = load_sqa_adj()

    # =========================================================
    # PART 1: ScienceQA Phenomenon Experiment (13 configs x 3 seeds = 39 runs)
    # =========================================================
    print("[T8-P1] Running ScienceQA Phenomenon Experiment (39 runs)...", flush=True)
    rng = random.Random(20261124)
    base_items = []
    for t in SQA_TOPICS:
        cands = list(by_topic[t])
        rng.shuffle(cands)
        base_items.extend(cands[:60])  # ~720 balanced items across 12 topics

    phen_dir = SQA_ROOT / "phenomenon"
    (phen_dir / "plans").mkdir(parents=True, exist_ok=True)
    phen_jobs = []
    # All-Gold
    p_gold = phen_dir / "plans/all_gold.jsonl"
    with p_gold.open("w", encoding="utf-8") as f:
        for r in base_items:
            f.write(json.dumps(dict(r, target_text=format_gold_target(r)), ensure_ascii=False) + "\n")
    for s in [42, 43, 44]:
        rid = f"sqa_phen_all_gold_s{s}"
        phen_jobs.append({"run_id": rid, "train_file": str(p_gold), "train_dir": str(phen_dir / "adapters" / rid), "lora_path": str(phen_dir / "adapters" / rid / "adapter"), "output_dir": str(phen_dir / "evals" / rid), "seed": s})
    # Replace each topic with Teacher labels
    for t in SQA_TOPICS:
        pt = phen_dir / f"plans/replace_{t}.jsonl"
        with pt.open("w", encoding="utf-8") as f:
            for r in base_items:
                txt = t_preds[r["id"]]["pred_text"] if r["topic"] == t else format_gold_target(r)
                f.write(json.dumps(dict(r, target_text=txt), ensure_ascii=False) + "\n")
        for s in [42, 43, 44]:
            rid = f"sqa_phen_replace_{t}_s{s}"
            phen_jobs.append({"run_id": rid, "train_file": str(pt), "train_dir": str(phen_dir / "adapters" / rid), "lora_path": str(phen_dir / "adapters" / rid / "adapter"), "output_dir": str(phen_dir / "evals" / rid), "seed": s})

    run_train_batch(phen_jobs, args.gpus)
    run_eval_batch(phen_jobs, SQA_DATA / "sqa_validation_noimg.jsonl", args.gpus, "phen")

    # Compute 12x12 ScienceQA damage matrix
    gold_vecs = np.stack([load_sqa_topic_vec(phen_dir / f"evals/sqa_phen_all_gold_s{s}/summary.json") for s in [42, 43, 44]])
    dmg = np.zeros((len(SQA_TOPICS), len(SQA_TOPICS)))
    for i, t in enumerate(SQA_TOPICS):
        rvecs = np.stack([load_sqa_topic_vec(phen_dir / f"evals/sqa_phen_replace_{t}_s{s}/summary.json") for s in [42, 43, 44]])
        dmg[i] = (rvecs - gold_vecs).mean(axis=0)
    (ROOT / "results/tables/t8_scienceqa_damage_matrix.json").write_text(
        json.dumps({"topics": SQA_TOPICS, "damage_mean": np.round(dmg, 4).tolist()}, indent=2), encoding="utf-8"
    )

    # =========================================================
    # PART 2: ScienceQA Compact Intervention Suite (60 plans x 2 seeds = 120 runs) + Consequence Models A/B/C
    # =========================================================
    print("[T8-P2] Running ScienceQA Intervention Suite (60 plans x 2 seeds = 120 runs)...", flush=True)
    int_dir = SQA_ROOT / "interventions"
    (int_dir / "plans").mkdir(parents=True, exist_ok=True)
    held_out_budgets = [0.10, 0.30, 0.50]
    train_budgets = [0.20, 0.40, 0.60, 0.80, 1.0]
    sqa_plans = []
    int_jobs = []
    for i in range(60):
        is_ho = i >= 48
        b = held_out_budgets[(i - 48) % 3] if is_ho else train_budgets[i % len(train_budgets)]
        k_t = max(0, min(len(SQA_TOPICS), int(round((1.0 - b) * len(SQA_TOPICS)))))
        t_nodes = set(rng.sample(SQA_TOPICS, k_t))
        hc = np.zeros(len(SQA_TOPICS), dtype=np.float32)
        tc = np.zeros(len(SQA_TOPICS), dtype=np.float32)
        pf = int_dir / f"plans/sqa_plan_{i:02d}.jsonl"
        with pf.open("w", encoding="utf-8") as f:
            for ti, t in enumerate(SQA_TOPICS):
                cands = list(by_topic[t])
                rng.shuffle(cands)
                sub = cands[:45]  # ~540 items/plan
                for r in sub:
                    if t in t_nodes:
                        tc[ti] += 1.0
                        f.write(json.dumps(dict(r, target_text=t_preds[r["id"]]["pred_text"]), ensure_ascii=False) + "\n")
                    else:
                        hc[ti] += 1.0
                        f.write(json.dumps(dict(r, target_text=format_gold_target(r)), ensure_ascii=False) + "\n")
        sqa_plans.append({"plan_id": f"sqa_plan_{i:02d}", "split": "held_out" if is_ho else "train", "budget": b, "hc": hc.tolist(), "tc": tc.tolist()})
        for s in [42, 43]:
            rid = f"sqa_plan_{i:02d}_s{s}"
            int_jobs.append({"run_id": rid, "train_file": str(pf), "train_dir": str(int_dir / "adapters" / rid), "lora_path": str(int_dir / "adapters" / rid / "adapter"), "output_dir": str(int_dir / "evals" / rid), "seed": s})

    run_train_batch(int_jobs, args.gpus)
    run_eval_batch(int_jobs, SQA_DATA / "sqa_validation_noimg.jsonl", args.gpus, "int")

    # Train & compare ScienceQA Consequence Models A, B, C + Fair Uniform-Error Baseline
    X_tr_l, Y_tr_l, X_ho_l, Y_ho_l = [], [], [], []
    Xu_tr_l, Xu_ho_l = [], []
    for p in sqa_plans:
        vecs = [load_sqa_topic_vec(int_dir / f"evals/{p['plan_id']}_s{s}/summary.json") for s in [42, 43] if (int_dir / f"evals/{p['plan_id']}_s{s}/summary.json").exists()]
        if not vecs:
            continue
        y = np.stack(vecs).mean(axis=0) - init_vec
        x = build_node_features(init_vec, np.array(p["hc"], dtype=np.float32), np.array(p["tc"], dtype=np.float32), err_rate, err_types, False)
        xu = build_node_features(init_vec, np.array(p["hc"], dtype=np.float32), np.array(p["tc"], dtype=np.float32), err_rate, err_types, True)
        if p["split"] == "train":
            X_tr_l.append(x); Y_tr_l.append(y); Xu_tr_l.append(xu)
        else:
            X_ho_l.append(x); Y_ho_l.append(y); Xu_ho_l.append(xu)

    X_tr, Y_tr = np.stack(X_tr_l), np.stack(Y_tr_l)
    X_ho, Y_ho = np.stack(X_ho_l), np.stack(Y_ho_l)
    Xu_tr, Xu_ho = np.stack(Xu_tr_l), np.stack(Xu_ho_l)
    n_t = int(0.8 * len(X_tr))

    sqa_t6 = {}
    reg_u = Ridge(alpha=10.0).fit(Xu_tr[:n_t].reshape(-1, Xu_tr.shape[-1]), Y_tr[:n_t].reshape(-1))
    mu_u = reg_u.predict(Xu_ho.reshape(-1, Xu_ho.shape[-1])).reshape(Y_ho.shape)
    sqa_t6["Fair_UniformError"] = eval_predictions(mu_u, np.full_like(mu_u, 0.02), Y_ho)

    ma = ModelALinearSurrogate(alpha=10.0); ma.fit(X_tr[:n_t], Y_tr[:n_t]); ma.calibrate(X_tr[n_t:], Y_tr[n_t:])
    sqa_t6["Model_A_Linear"] = eval_predictions(*ma.predict(X_ho), Y_ho)

    mb = ModelBAdditiveDecomposed(adj=adj, alpha=5.0); mb.fit(X_tr[:n_t], Y_tr[:n_t]); mb.calibrate(X_tr[n_t:], Y_tr[n_t:])
    sqa_t6["Model_B_Additive"] = eval_predictions(*mb.predict(X_ho), Y_ho)

    gnn_best = None
    best_r = -1.0
    gnn_ms = []
    for s in [42, 43, 44, 45, 46]:
        gnn = train_gnn(X_tr[:n_t], Y_tr[:n_t], X_tr[n_t:], Y_tr[n_t:], adj, seed=s)
        m = eval_predictions(*predict_gnn(gnn, X_ho, adj), Y_ho)
        gnn_ms.append(m)
        if m["spearman_flat"] > best_r:
            best_r = m["spearman_flat"]; gnn_best = gnn
    sqa_t6["Model_C_GNN"] = {k: round(float(np.mean([m[k] for m in gnn_ms])), 4) for k in gnn_ms[0]}
    (ROOT / "results/tables/t8_scienceqa_consequence_comparison.json").write_text(json.dumps(sqa_t6, indent=2), encoding="utf-8")
    print("[T8-P2] ScienceQA T6 Consequence Results:", json.dumps(sqa_t6, indent=2), flush=True)

    # =========================================================
    # PART 3: ScienceQA Budget Allocation vs All 6 Mandatory Baselines (Test Set)
    # =========================================================
    print("[T8-P3] Running ScienceQA Budget Allocation vs 6 Baselines (Test Set)...", flush=True)
    alloc_dir = SQA_ROOT / "allocation_test"
    (alloc_dir / "plans").mkdir(parents=True, exist_ok=True)
    pool_sqa = [dict(r, uid=r["id"], capabilities=[r["topic"]]) for r in base_items]
    lps_sqa = {r["uid"]: float(t_preds[r["uid"]].get("mean_logprob") or -10.0) for r in pool_sqa}
    err_dict = {t: float(est_prof[t]) for t in SQA_TOPICS}

    assert gnn_best is not None
    gnn_best.eval()
    adj_t = torch.from_numpy(adj).to(next(gnn_best.parameters()).device)

    def pred_fn(hc, tc):
        x = build_node_features(init_vec, hc, tc, err_rate, err_types, False)
        with torch.no_grad():
            mu, sig = gnn_best(torch.from_numpy(x).unsqueeze(0).to(adj_t.device), adj_t)
        return mu.squeeze(0).cpu().numpy(), sig.squeeze(0).cpu().numpy()

    alloc_jobs = []
    def _write_sqa_plan(uids: Set[str], path: Path):
        with path.open("w", encoding="utf-8") as f:
            for r in pool_sqa:
                txt = format_gold_target(r) if r["uid"] in uids else t_preds[r["uid"]]["pred_text"]
                f.write(json.dumps(dict(r, target_text=txt), ensure_ascii=False) + "\n")

    for fn_name, fn in [("all_llm", allocate_all_llm), ("all_human", allocate_all_human)]:
        pf = alloc_dir / f"plans/{fn_name}.jsonl"
        _write_sqa_plan(fn(pool_sqa, 0), pf)
        for s in [42, 43, 44]:
            rid = f"sqa_alloc_{fn_name}_s{s}"
            alloc_jobs.append({"run_id": rid, "method": fn_name, "budget": 0.0 if fn_name == "all_llm" else 1.0, "seed": s, "train_file": str(pf), "train_dir": str(alloc_dir / "adapters" / rid), "lora_path": str(alloc_dir / "adapters" / rid / "adapter"), "output_dir": str(alloc_dir / "evals" / rid)})

    for b in [0.10, 0.20, 0.30, 0.50]:
        b_items = int(round(b * len(pool_sqa)))
        audit_cost = min(120, b_items // 3)
        bt = f"b{int(round(b * 100))}"
        det = {
            "coannotating_conf": allocate_confidence_coannotating(pool_sqa, b_items, lps_sqa),
            "weakest_node_first": allocate_weakest_node_first(pool_sqa, b_items, init_dict),
            "highest_error_rate": allocate_highest_error_rate_first(pool_sqa, b_items, err_dict, audit_cost_items=audit_cost),
            "consequence_greedy": allocate_consequence_greedy(pool_sqa, SQA_TOPICS, b_items, pred_fn, audit_cost_items=audit_cost)[0],
            "consequence_ip": allocate_consequence_ip(pool_sqa, SQA_TOPICS, b_items, pred_fn, audit_cost_items=audit_cost)[0],
        }
        for mname, uids in det.items():
            pf = alloc_dir / f"plans/{mname}_{bt}.jsonl"
            _write_sqa_plan(uids, pf)
            for s in [42, 43, 44]:
                rid = f"sqa_alloc_{mname}_{bt}_s{s}"
                alloc_jobs.append({"run_id": rid, "method": mname, "budget": b, "seed": s, "train_file": str(pf), "train_dir": str(alloc_dir / "adapters" / rid), "lora_path": str(alloc_dir / "adapters" / rid / "adapter"), "output_dir": str(alloc_dir / "evals" / rid)})
        for s in [42, 43, 44]:
            pf = alloc_dir / f"plans/random_{bt}_s{s}.jsonl"
            _write_sqa_plan(allocate_random(pool_sqa, b_items, seed=s), pf)
            rid = f"sqa_alloc_random_{bt}_s{s}"
            alloc_jobs.append({"run_id": rid, "method": "random_human", "budget": b, "seed": s, "train_file": str(pf), "train_dir": str(alloc_dir / "adapters" / rid), "lora_path": str(alloc_dir / "adapters" / rid / "adapter"), "output_dir": str(alloc_dir / "evals" / rid)})

    run_train_batch(alloc_jobs, args.gpus)
    run_eval_batch(alloc_jobs, SQA_DATA / "sqa_test_noimg.jsonl", args.gpus, "alloc_test")

    # Summarize ScienceQA allocation results on test set
    grouped = defaultdict(list)
    for j in alloc_jobs:
        sp = Path(j["output_dir"]) / "summary.json"
        if not sp.exists():
            continue
        sd = json.loads(sp.read_text())
        vec = np.array([sd["per_topic_mastery"][t]["accuracy"] for t in SQA_TOPICS], dtype=float)
        damaged = int((vec < init_vec - 0.01).sum())
        grouped[(j["method"], j["budget"])].append({"overall_acc": sd["overall_acc"], "damaged_nodes": damaged, "worst_node": float(vec.min())})

    summary_out = {}
    for (m, b), vals in sorted(grouped.items()):
        summary_out[f"{m}@b{int(round(b*100))}"] = {
            "overall_acc_mean": round(float(np.mean([v["overall_acc"] for v in vals])), 4),
            "overall_acc_std": round(float(np.std([v["overall_acc"] for v in vals])), 4),
            "damaged_nodes_mean": round(float(np.mean([v["damaged_nodes"] for v in vals])), 2),
            "worst_node_mean": round(float(np.mean([v["worst_node"] for v in vals])), 4),
        }
    (ROOT / "results/tables/t8_scienceqa_allocation_test.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print("[T8] ALL SCIENCEQA CROSS-DOMAIN EXPERIMENTS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()

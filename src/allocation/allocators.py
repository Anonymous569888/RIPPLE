"""Budget allocation algorithms (Greedy + Integer Programming) and all 6 mandatory baselines (Taskbook 6.1).

Accounting rule (Taskbook 5.6):
- Human audit samples spent to estimate the pre-annotation error profile (m per node, unique items)
  are deducted from the available human annotation budget B_human for methods that use error profiles
  (Consequence Model Greedy/IP and Highest-Error-Rate-First).
"""

from __future__ import annotations

import random
from typing import Callable, Dict, List, Set, Tuple

import numpy as np
import pulp


def allocate_all_llm(pool_items: List[Dict], budget_items: int, **kwargs) -> Set[str]:
    """Baseline 1: Zero human budget (all items labeled by Teacher LLM)."""
    return set()


def allocate_all_human(pool_items: List[Dict], budget_items: int, **kwargs) -> Set[str]:
    """Baseline 2: Upper bound (all items labeled by Human / Gold)."""
    return {r["uid"] for r in pool_items}


def allocate_random(pool_items: List[Dict], budget_items: int, seed: int = 42, **kwargs) -> Set[str]:
    """Baseline 3: Randomly select `budget_items` for Human annotation."""
    rng = random.Random(seed)
    k = max(0, min(len(pool_items), budget_items))
    return {r["uid"] for r in rng.sample(pool_items, k)}


def allocate_confidence_coannotating(
    pool_items: List[Dict],
    budget_items: int,
    teacher_logprobs: Dict[str, float],
    **kwargs,
) -> Set[str]:
    """Baseline 4 (CoAnnotating-style): Route lowest Teacher confidence (mean_logprob) items to Human."""
    k = max(0, min(len(pool_items), budget_items))
    ranked = sorted(
        pool_items,
        key=lambda r: (teacher_logprobs.get(r["uid"], -1e9), r["uid"]),
    )
    return {r["uid"] for r in ranked[:k]}


def allocate_weakest_node_first(
    pool_items: List[Dict],
    budget_items: int,
    init_mastery: Dict[str, float],
    **kwargs,
) -> Set[str]:
    """Baseline 5 (DataEnvGym-style): Prioritize items belonging to Student's weakest capability nodes."""
    k = max(0, min(len(pool_items), budget_items))

    def _weakness_score(r: Dict) -> float:
        caps = r.get("capabilities", [])
        if not caps:
            return 0.0
        # Higher score = weaker minimum mastery among the item's capabilities
        return 1.0 - min(init_mastery.get(c, 0.5) for c in caps)

    ranked = sorted(pool_items, key=lambda r: (-_weakness_score(r), r["uid"]))
    return {r["uid"] for r in ranked[:k]}


def allocate_highest_error_rate_first(
    pool_items: List[Dict],
    budget_items: int,
    sampled_error_rates: Dict[str, float],
    audit_cost_items: int = 0,
    **kwargs,
) -> Set[str]:
    """Baseline 6 (CRITICAL COMPARISON): Prioritize items in nodes with highest estimated Teacher error rate,
    ignoring cross-capability spillover. Deducts audit_cost_items from budget_items."""
    effective_k = max(0, min(len(pool_items), budget_items - audit_cost_items))

    def _err_score(r: Dict) -> float:
        caps = r.get("capabilities", [])
        if not caps:
            return 0.0
        return max(sampled_error_rates.get(c, 0.0) for c in caps)

    ranked = sorted(pool_items, key=lambda r: (-_err_score(r), r["uid"]))
    return {r["uid"] for r in ranked[:effective_k]}


def _plan_utility(mu: np.ndarray, sigma: np.ndarray, damage_penalty: float = 2.0, risk_aversion: float = 0.5) -> float:
    """Risk-aware utility: maximize predicted mean gain while penalizing predicted damaged nodes (mu - risk*sigma < 0)."""
    mean_gain = float(np.mean(mu))
    # Smooth expected damage penalty (nodes whose lower confidence bound drops below 0)
    downside = np.maximum(0.0, -(mu - risk_aversion * sigma))
    expected_damaged = float(np.sum(downside))
    return mean_gain - damage_penalty * expected_damaged


def allocate_consequence_greedy(
    pool_items: List[Dict],
    node_ids: List[str],
    budget_items: int,
    predict_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    audit_cost_items: int = 0,
    damage_penalty: float = 2.0,
    risk_aversion: float = 0.5,
) -> Tuple[Set[str], List[str]]:
    """Proposed Method (Greedy): Iteratively switch the capability node from Teacher -> Human
    that maximizes predicted consequence utility per human item spent, until budget is exhausted."""
    effective_budget = max(0, budget_items - audit_cost_items)
    human_nodes: Set[str] = set()
    selected_order: List[str] = []

    def _counts_for_human_nodes(h_nodes: Set[str]) -> Tuple[np.ndarray, np.ndarray, Set[str]]:
        h_uids: Set[str] = set()
        h_cnt = np.zeros(len(node_ids), dtype=np.float32)
        t_cnt = np.zeros(len(node_ids), dtype=np.float32)
        nid_to_idx = {n: i for i, n in enumerate(node_ids)}
        for r in pool_items:
            caps = r.get("capabilities", [])
            is_h = any(c in h_nodes for c in caps)
            if is_h:
                h_uids.add(r["uid"])
                for c in caps:
                    if c in nid_to_idx:
                        h_cnt[nid_to_idx[c]] += 1.0
            else:
                for c in caps:
                    if c in nid_to_idx:
                        t_cnt[nid_to_idx[c]] += 1.0
        return h_cnt, t_cnt, h_uids

    h_cnt, t_cnt, cur_uids = _counts_for_human_nodes(human_nodes)
    mu0, sig0 = predict_fn(h_cnt, t_cnt)
    cur_util = _plan_utility(mu0, sig0, damage_penalty, risk_aversion)

    remaining = [n for n in node_ids if n not in human_nodes]
    while remaining and len(cur_uids) < effective_budget:
        best_node = None
        best_gain_per_item = -1e18
        for cand in remaining:
            hc, tc, cand_uids = _counts_for_human_nodes(human_nodes | {cand})
            added_cost = len(cand_uids) - len(cur_uids)
            if added_cost <= 0:
                continue
            mu, sig = predict_fn(hc, tc)
            util = _plan_utility(mu, sig, damage_penalty, risk_aversion)
            score = (util - cur_util) / max(1.0, float(added_cost))
            if score > best_gain_per_item:
                best_gain_per_item = score
                best_node = cand
        if best_node is None:
            break
        human_nodes.add(best_node)
        selected_order.append(best_node)
        remaining.remove(best_node)
        h_cnt, t_cnt, cur_uids = _counts_for_human_nodes(human_nodes)
        mu_c, sig_c = predict_fn(h_cnt, t_cnt)
        cur_util = _plan_utility(mu_c, sig_c, damage_penalty, risk_aversion)

    # Enforce exact effective_budget cap (if last node pushed slightly over, keep items covering earliest chosen nodes)
    if len(cur_uids) > effective_budget:
        node_rank = {n: idx for idx, n in enumerate(selected_order)}
        in_set = [r for r in pool_items if r["uid"] in cur_uids]
        in_set.sort(
            key=lambda r: (
                min((node_rank.get(c, 999) for c in r.get("capabilities", [])), default=999),
                r["uid"],
            )
        )
        cur_uids = {r["uid"] for r in in_set[:effective_budget]}

    return cur_uids, selected_order


def allocate_consequence_ip(
    pool_items: List[Dict],
    node_ids: List[str],
    budget_items: int,
    predict_fn: Callable[[np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray]],
    audit_cost_items: int = 0,
    damage_penalty: float = 2.0,
    risk_aversion: float = 0.5,
) -> Tuple[Set[str], List[str]]:
    """Proposed Method (Integer Programming via PuLP):
    Estimates marginal consequence utility gain for switching each capability node from Teacher -> Human
    via the consequence model, then solves a 0-1 Knapsack/Set-Cover ILP under exact human budget constraint.
    """
    effective_budget = max(0, budget_items - audit_cost_items)
    nid_to_idx = {n: i for i, n in enumerate(node_ids)}
    node_items: Dict[str, Set[str]] = {n: set() for n in node_ids}
    all_t_cnt = np.zeros(len(node_ids), dtype=np.float32)
    for r in pool_items:
        for c in r.get("capabilities", []):
            if c in node_items:
                node_items[c].add(r["uid"])
                all_t_cnt[nid_to_idx[c]] += 1.0

    # Baseline all-LLM predicted utility
    mu_base, sig_base = predict_fn(np.zeros(len(node_ids), dtype=np.float32), all_t_cnt)
    base_util = _plan_utility(mu_base, sig_base, damage_penalty, risk_aversion)

    # Marginal utility gain per node v when switched to Human
    node_gains: Dict[str, float] = {}
    for i, nid in enumerate(node_ids):
        hc = np.zeros(len(node_ids), dtype=np.float32)
        tc = all_t_cnt.copy()
        hc[i] = all_t_cnt[i]
        tc[i] = 0.0
        mu_i, sig_i = predict_fn(hc, tc)
        node_gains[nid] = _plan_utility(mu_i, sig_i, damage_penalty, risk_aversion) - base_util

    # Solve 0-1 ILP: maximize sum_v node_gains[v] * x_v  s.t. sum_i y_i <= effective_budget, y_i >= x_v for i in node_items[v]
    prob = pulp.LpProblem("CapabilityBudgetAllocation", pulp.LpMaximize)
    x = {n: pulp.LpVariable(f"x_{n}", cat="Binary") for n in node_ids}
    y = {r["uid"]: pulp.LpVariable(f"y_{idx}", cat="Binary") for idx, r in enumerate(pool_items)}

    prob += pulp.lpSum(node_gains[n] * x[n] for n in node_ids)
    prob += pulp.lpSum(y.values()) <= effective_budget
    for r in pool_items:
        uid = r["uid"]
        for c in r.get("capabilities", []):
            if c in x:
                prob += y[uid] >= x[c]

    prob.solve(pulp.PULP_CBC_CMD(msg=False, timeLimit=10))
    chosen_nodes = [n for n in node_ids if pulp.value(x[n]) is not None and pulp.value(x[n]) > 0.5]
    chosen_uids = {uid for uid, var in y.items() if pulp.value(var) is not None and pulp.value(var) > 0.5}

    # If budget still has slack after full nodes, fill remaining budget with items from highest-gain remaining node
    if len(chosen_uids) < effective_budget:
        rem_nodes = sorted([n for n in node_ids if n not in chosen_nodes], key=lambda n: -node_gains[n])
        for n in rem_nodes:
            for uid in sorted(node_items[n]):
                if uid not in chosen_uids:
                    chosen_uids.add(uid)
                    if len(chosen_uids) >= effective_budget:
                        break
            if len(chosen_uids) >= effective_budget:
                break

    return chosen_uids, chosen_nodes

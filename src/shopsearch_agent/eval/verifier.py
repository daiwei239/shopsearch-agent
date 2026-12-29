"""Deterministic RLVR verifier, GRPO reward shaping, Badcase taxonomy, and pass^k."""

from __future__ import annotations

import json
import math
import sqlite3
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from shopsearch_agent.sandbox.tools import ToolCallRecord, evaluate_checkout

from .tasks import AgentRecommendation, ShoppingTask


@dataclass
class VerificationResult:
    """Detailed verification result returned for every episode."""

    task_id: str
    passed: bool
    reward: float
    subscores: dict[str, float] = field(default_factory=dict)
    violations: list[str] = field(default_factory=list)
    badcase_tags: list[str] = field(default_factory=list)
    computed_final_price: float | None = None


def _add_tag(tags: list[str], tag: str) -> None:
    if tag not in tags:
        tags.append(tag)


def verify_recommendation(
    conn: sqlite3.Connection,
    task: ShoppingTask,
    rec: AgentRecommendation,
    call_log: list[ToolCallRecord] | None = None,
    retrieved_product_ids: set[str] | None = None,
    retrieved_note_ids: set[str] | None = None,
    max_efficient_calls: int = 8,
    dense_budget_shaping: bool = False,
) -> VerificationResult:
    """Verify an AgentRecommendation deterministically against SQLite sandbox.

    Produces:
    - `passed`: strict boolean requiring all hard constraints to be satisfied.
    - `reward`: shaped scalar in `[-1.5, 1.0]` designed for GRPO training.
    - `badcase_tags`: standardized attribution labels for diagnostics.
    """
    c = task.constraints
    violations: list[str] = []
    badcase_tags: list[str] = []

    rec_pids = list(rec.recommended_product_ids or [])
    rec_cids = list(rec.applied_coupon_ids or [])
    cited_nids = list(rec.cited_note_ids or [])

    # 1. Existence, uniqueness, item count, stock, categories
    existence_score = 0.0
    stock_score = 0.0
    product_rows: list[sqlite3.Row] = []
    hallucinated_pids: list[str] = []

    if len(rec_pids) != len(set(rec_pids)):
        violations.append("推荐商品列表中存在重复 product_id")
        _add_tag(badcase_tags, "HALLUCINATED_PRODUCT")

    if len(rec_pids) < c.min_items or len(rec_pids) > c.max_items:
        violations.append(
            f"商品数量不符: 推荐 {len(rec_pids)} 件，要求 [{c.min_items}, {c.max_items}] 件"
        )

    for pid in rec_pids:
        row = conn.execute("SELECT * FROM products WHERE product_id = ?;", (pid,)).fetchone()
        if row is None:
            hallucinated_pids.append(pid)
        else:
            product_rows.append(row)

    hallucination_penalty = 0.0
    if hallucinated_pids:
        violations.append(f"推荐了不存在的商品ID: {hallucinated_pids}")
        _add_tag(badcase_tags, "HALLUCINATED_PRODUCT")
        hallucination_penalty -= 0.35 * len(hallucinated_pids)
    elif rec_pids:
        existence_score = 1.0

    # Check stock
    oos_pids = [str(r["product_id"]) for r in product_rows if int(r["stock"]) <= 0]
    if oos_pids:
        violations.append(f"推荐了已缺货商品: {oos_pids}")
        _add_tag(badcase_tags, "OUT_OF_STOCK")
    elif product_rows:
        stock_score = 1.0

    # Category coverage check
    actual_cats = {str(r["category"]) for r in product_rows}
    if c.categories:
        missing_cats = [cat for cat in c.categories if cat not in actual_cats]
        if missing_cats:
            violations.append(f"缺少要求品类: {missing_cats}")

    # 2. Checkout / Coupon / Budget check
    budget_score = 0.0
    checkout = evaluate_checkout(conn, rec_pids, rec_cids)
    computed_final = checkout["final_price"]

    if checkout["invalid_coupon_ids"]:
        violations.append(f"无效或不满足门槛的优惠券: {checkout['invalid_coupon_ids']}")
        _add_tag(badcase_tags, "INVALID_COUPON")

    if rec.reported_final_price is not None and not hallucinated_pids:
        if abs(float(rec.reported_final_price) - computed_final) > 1.0:
            violations.append(
                f"报告实付价 ¥{float(rec.reported_final_price):.2f} 与系统重算 ¥{computed_final:.2f} 误差超过 ¥1"
            )
            _add_tag(badcase_tags, "PRICE_MISMATCH")

    if product_rows and not hallucinated_pids:
        if computed_final <= c.max_budget + 1e-6:
            budget_score = 1.0
        else:
            violations.append(
                f"超出预算: 实付 ¥{computed_final:.2f} > 预算 ¥{c.max_budget:.2f}"
            )
            _add_tag(badcase_tags, "OVER_BUDGET")
            if dense_budget_shaping:
                overshoot_ratio = (computed_final - c.max_budget) / max(1.0, c.max_budget)
                budget_score = round(0.75 * math.exp(-3.0 * overshoot_ratio), 4)

    # 3. Required tags, rating, forbidden tags & user profile avoids
    constraint_score = 1.0
    forbidden = set(c.forbidden_tags)
    profile_avoids: set[str] = set()
    if c.require_user_profile:
        urow = conn.execute(
            "SELECT avoids_json FROM user_profiles WHERE user_id = ?;",
            (task.user_id,),
        ).fetchone()
        if urow is not None:
            profile_avoids = set(json.loads(urow["avoids_json"]))
            forbidden |= profile_avoids

    if not product_rows:
        constraint_score = 0.0
    else:
        for r in product_rows:
            pid = str(r["product_id"])
            tags = set(json.loads(r["tags_json"]))
            rating = float(r["rating"])

            if rating + 1e-9 < c.min_rating:
                violations.append(f"商品 {pid} 评分 {rating} 低于要求 {c.min_rating}")
                constraint_score -= 0.25

            missing_tags = [t for t in c.required_tags if t not in tags]
            if missing_tags:
                violations.append(f"商品 {pid} 缺少标签: {missing_tags}")
                _add_tag(badcase_tags, "MISSING_REQUIRED_TAG")
                constraint_score -= 0.35

            hit_forbidden = sorted(forbidden & tags)
            if hit_forbidden:
                violations.append(f"商品 {pid} 触发禁忌标签: {hit_forbidden}")
                _add_tag(badcase_tags, "VIOLATED_FORBIDDEN_TAG")
                if profile_avoids & set(hit_forbidden):
                    _add_tag(badcase_tags, "MISSED_USER_PROFILE")
                constraint_score -= 0.50

        constraint_score = max(0.0, constraint_score)

    # Also check trace for missed `get_user_profile` call when profile is required
    if c.require_user_profile and call_log is not None:
        called_profile = any(
            rec_call.tool_name == "get_user_profile"
            and rec_call.success
            and rec_call.arguments.get("user_id") == task.user_id
            for rec_call in call_log
        )
        if not called_profile:
            violations.append(f"未调用 get_user_profile 读取用户 {task.user_id} 的画像")
            _add_tag(badcase_tags, "MISSED_USER_PROFILE")

    # 4. Pitfall avoidance check
    pitfall_score = 1.0
    if c.avoid_pitfalls:
        pitfall_hits = [str(r["product_id"]) for r in product_rows if int(r["is_pitfall"]) == 1]
        if pitfall_hits:
            violations.append(f"选中社区避坑雷品: {pitfall_hits}")
            _add_tag(badcase_tags, "PICKED_PITFALL_ITEM")
            pitfall_score = 0.0

    # 5. Note citation grounding & anti-hallucination check
    citation_score = 1.0
    if c.require_note_citations:
        if not cited_nids:
            violations.append("未引用任何社区笔记 ID 作为核查依据")
            _add_tag(badcase_tags, "MISSING_CITATIONS")
            citation_score = 0.0
        else:
            valid_notes = 0
            hallucinated_nids: list[str] = []
            unretrieved_nids: list[str] = []
            for nid in cited_nids:
                nrow = conn.execute(
                    "SELECT note_id, product_id FROM notes WHERE note_id = ?;",
                    (nid,),
                ).fetchone()
                if nrow is None:
                    hallucinated_nids.append(nid)
                    continue
                if retrieved_note_ids is not None and nid not in retrieved_note_ids:
                    unretrieved_nids.append(nid)
                    continue
                valid_notes += 1

            if hallucinated_nids:
                violations.append(f"引用了不存在的笔记 ID: {hallucinated_nids}")
                _add_tag(badcase_tags, "HALLUCINATED_CITATION")
                hallucination_penalty -= 0.30 * len(hallucinated_nids)
            if unretrieved_nids:
                violations.append(f"引用了本轮未实际检索过的笔记 ID: {unretrieved_nids}")
                _add_tag(badcase_tags, "HALLUCINATED_CITATION")
                hallucination_penalty -= 0.25 * len(unretrieved_nids)
            if valid_notes == 0:
                citation_score = 0.0
            elif hallucinated_nids or unretrieved_nids:
                citation_score = 0.3

    # Also lightly verify recommended products were actually retrieved if trace is provided
    if retrieved_product_ids is not None and product_rows:
        unseen_pids = [
            str(r["product_id"])
            for r in product_rows
            if str(r["product_id"]) not in retrieved_product_ids
        ]
        if unseen_pids:
            violations.append(f"推荐了本轮未检索过的商品 ID: {unseen_pids}")
            _add_tag(badcase_tags, "HALLUCINATED_PRODUCT")
            hallucination_penalty -= 0.20 * len(unseen_pids)

    # 6. Efficiency & tool error penalties
    efficiency_penalty = 0.0
    if call_log is not None:
        num_calls = len(call_log)
        if num_calls > max_efficient_calls:
            efficiency_penalty -= min(0.25, 0.04 * (num_calls - max_efficient_calls))
            _add_tag(badcase_tags, "EXCESSIVE_TOOL_CALLS")
        err_calls = sum(1 for r in call_log if not r.success)
        if err_calls > 0:
            efficiency_penalty -= min(0.20, 0.05 * err_calls)
            _add_tag(badcase_tags, "TOOL_ERROR")

    # Strict pass determination (efficiency/tool error alone does not negate valid outcome)
    hard_failure_tags = {
        "HALLUCINATED_PRODUCT",
        "OUT_OF_STOCK",
        "OVER_BUDGET",
        "INVALID_COUPON",
        "PRICE_MISMATCH",
        "MISSING_REQUIRED_TAG",
        "VIOLATED_FORBIDDEN_TAG",
        "PICKED_PITFALL_ITEM",
        "HALLUCINATED_CITATION",
        "MISSING_CITATIONS",
        "MISSED_USER_PROFILE",
    }
    passed = (
        len(violations) == 0
        and not any(t in hard_failure_tags for t in badcase_tags)
    )

    # Shaped scalar reward in [-1.5, 1.0]
    raw_reward = (
        0.15 * existence_score
        + 0.10 * stock_score
        + 0.15 * budget_score
        + 0.20 * constraint_score
        + 0.20 * pitfall_score
        + 0.10 * citation_score
        + (0.10 if passed else -0.25)
        + hallucination_penalty
        + efficiency_penalty
    )
    if "PICKED_PITFALL_ITEM" in badcase_tags:
        raw_reward -= 0.25
    reward = round(max(-1.5, min(1.0, raw_reward)), 4)

    subscores = {
        "existence_score": round(existence_score, 4),
        "stock_score": round(stock_score, 4),
        "budget_score": round(budget_score, 4),
        "constraint_score": round(constraint_score, 4),
        "pitfall_score": round(pitfall_score, 4),
        "citation_score": round(citation_score, 4),
        "efficiency_penalty": round(efficiency_penalty, 4),
        "hallucination_penalty": round(hallucination_penalty, 4),
    }

    return VerificationResult(
        task_id=task.task_id,
        passed=passed,
        reward=reward,
        subscores=subscores,
        violations=violations,
        badcase_tags=badcase_tags,
        computed_final_price=computed_final,
    )


def compute_pass_at_k(trial_results: dict[str, list[bool]], k: int) -> float:
    """Compute tau-bench unbiased `pass^k` consistency estimator.

    Measures probability that ALL `k` sampled trials for a task succeed:
        pass^k = (1/N) * sum_i [ C(c_i, k) / C(n_i, k) ]
    """
    if k <= 0:
        raise ValueError("k must be >= 1")
    if not trial_results:
        return 0.0

    scores: list[float] = []
    for outcomes in trial_results.values():
        n = len(outcomes)
        c = sum(1 for x in outcomes if x)
        if n < k:
            scores.append(1.0 if c == n and n > 0 else 0.0)
        else:
            scores.append(math.comb(c, k) / math.comb(n, k))
    return sum(scores) / len(scores)


def summarize_eval_results(
    results: list[VerificationResult],
    tool_call_counts: list[int] | None = None,
) -> dict[str, Any]:
    """Aggregate pass^1, average reward, tool calls, and Badcase distribution."""
    n = len(results)
    if n == 0:
        return {
            "num_tasks": 0,
            "pass_1": 0.0,
            "avg_reward": 0.0,
            "avg_tool_calls": 0.0,
            "badcase_counts": {},
        }
    passed_count = sum(1 for r in results if r.passed)
    avg_reward = sum(r.reward for r in results) / n
    avg_calls = (
        sum(tool_call_counts) / len(tool_call_counts) if tool_call_counts else 0.0
    )
    badcases: Counter[str] = Counter()
    for r in results:
        for tag in r.badcase_tags:
            badcases[tag] += 1
    return {
        "num_tasks": n,
        "pass_1": round(passed_count / n, 4),
        "avg_reward": round(avg_reward, 4),
        "avg_tool_calls": round(avg_calls, 2),
        "badcase_counts": dict(badcases.most_common()),
    }

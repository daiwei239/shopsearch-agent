"""Observable-only pre-submit guardrails for ShopSearch-Agent harness.

Design rule: Guardrails MUST ONLY inspect user-visible / runtime-observable state
(`query`, parsed `AgentRecommendation`, `parse_ok`/`parse_error`, `call_log`, and
the latest `calc_checkout` tool output). They MUST NEVER read hidden
`task.constraints`, `reference_solution`, or database `is_pitfall` columns.
"""

from __future__ import annotations

import re
from typing import Any

from shopsearch_agent.eval.tasks import AgentRecommendation
from shopsearch_agent.sandbox.tools import ToolCallRecord

_USER_ID_RE = re.compile(r"\bU\d{3}\b")
_NOTE_KEYWORDS = ("笔记", "避坑", "雷品", "口碑", "差评", "翻车")
_BUDGET_RE = re.compile(r"(?:预算|实付|控制在|不超过|≤|<=)[^\d]{0,8}[¥￥]?\s*(\d+(?:\.\d+)?)")


def _extract_budget_from_query(query: str) -> float | None:
    match = _BUDGET_RE.search(query or "")
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def _extract_product_ids_checked_in_notes(call_log: list[ToolCallRecord]) -> tuple[bool, set[str]]:
    any_notes_call = False
    checked_pids: set[str] = set()
    for rec in call_log:
        if rec.tool_name != "search_notes" or not rec.success:
            continue
        any_notes_call = True
        pid = rec.arguments.get("product_id")
        if isinstance(pid, str) and pid.strip():
            checked_pids.add(pid.strip())
    return any_notes_call, checked_pids


def _find_matching_checkout_call(
    call_log: list[ToolCallRecord],
    rec_pids: set[str],
    rec_cids: set[str],
) -> ToolCallRecord | None:
    for call in reversed(call_log):
        if call.tool_name != "calc_checkout":
            continue
        raw_pids = call.arguments.get("product_ids") or []
        raw_cids = call.arguments.get("coupon_ids") or []
        call_pids = {str(p).strip() for p in raw_pids if str(p).strip()}
        call_cids = {str(c).strip() for c in raw_cids if str(c).strip()}
        if call_pids == rec_pids and call_cids == rec_cids:
            return call
    return None


def check_pre_submit_guardrails(
    query: str,
    rec: AgentRecommendation,
    parse_ok: bool,
    parse_error: str,
    call_log: list[ToolCallRecord],
    last_checkout_result: dict[str, Any] | None = None,
    retrieved_note_ids: set[str] | None = None,
    pitfall_warned_product_ids: set[str] | None = None,
) -> str | None:
    """Return a concise Chinese self-repair nudge if an observable check fails.

    Returns `None` when the agent's submission satisfies all observable checks.
    """
    # 1. JSON format repair
    if not parse_ok:
        detail = f"（解析错误：{parse_error}）" if parse_error else ""
        return (
            f"你的最终回复无法解析为合法 JSON{detail}。"
            "请只输出一个合法 JSON 对象，必须包含字段："
            "`recommended_product_ids`、`applied_coupon_ids`、`cited_note_ids`、"
            "`reported_final_price`、`rationale`。"
        )

    # 2. Empty recommendation check
    rec_pids = [p.strip() for p in (rec.recommended_product_ids or []) if p and p.strip()]
    if not rec_pids:
        return (
            "`recommended_product_ids` 不能为空。"
            "请先调用 `search_products` 检索符合条件且有库存的商品，"
            "再在最终 JSON 中填入真实的 `product_id` 列表。"
        )

    # 3. User profile check (triggered only by observable user query cues)
    if _USER_ID_RE.search(query) or "画像" in query:
        has_profile = any(
            call.tool_name == "get_user_profile" and call.success for call in call_log
        )
        if not has_profile:
            match = _USER_ID_RE.search(query)
            uid_hint = f"（`user_id=\"{match.group(0)}\"`）" if match else ""
            return (
                f"用户需求提到了个人画像/偏好，但你尚未调用 `get_user_profile`{uid_hint}。"
                "请先调用该工具核查用户的 `preferences` 和硬性禁忌 `avoids`，确认所选商品不触发禁忌后再提交。"
            )

    # 4. Community note & pitfall check
    if any(kw in query for kw in _NOTE_KEYWORDS):
        _, checked_pids = _extract_product_ids_checked_in_notes(call_log)
        unchecked = [pid for pid in rec_pids if pid not in checked_pids]
        if unchecked:
            return (
                f"用户要求结合社区笔记避坑核查，但以下候选商品尚未定向调用 `search_notes(product_id=...)` 核验："
                f"{unchecked}。请逐一核查其口碑与避坑记录；如发现踩雷/差评请立即更换商品，并保留真实检索到的 `note_id`。"
            )
        if not rec.cited_note_ids:
            return (
                "用户要求附上核查过的真实笔记引用，但 `cited_note_ids` 为空。"
                "请在 `cited_note_ids` 中填入你实际通过 `search_notes` 检索到的、支持所选商品的 `note_id` 后重新提交。"
            )
        # 4b. Observable pitfall warning based strictly on returned search_notes sentiments
        if pitfall_warned_product_ids:
            hit_pids = [pid for pid in rec_pids if pid in pitfall_warned_product_ids]
            if hit_pids:
                return (
                    f"社区笔记检索结果已显示商品 {hit_pids} 存在避坑/翻车预警。"
                    "请立即淘汰这些商品，从其他在库候选中重新筛选并调用 search_notes 与 calc_checkout 确认后再提交。"
                )
        # 4c. Observable citation grounding check
        if retrieved_note_ids is not None:
            cleaned_cites = [n.strip() for n in (rec.cited_note_ids or []) if n and n.strip()]
            unretrieved = [nid for nid in cleaned_cites if nid not in retrieved_note_ids]
            if unretrieved:
                return (
                    f"以下引用笔记 ID 并未在本轮 `search_notes` 返回结果中出现：{unretrieved}。"
                    "请仅引用本轮工具实际返回过的真实 `note_id` 后重新提交。"
                )

    # 5. Deterministic checkout verification check
    rec_pid_set = set(rec_pids)
    rec_cid_set = {c.strip() for c in (rec.applied_coupon_ids or []) if c and c.strip()}
    matched_checkout = _find_matching_checkout_call(call_log, rec_pid_set, rec_cid_set)
    if matched_checkout is None:
        return (
            f"提交前请务必调用 `calc_checkout(product_ids={rec_pids}, coupon_ids={sorted(rec_cid_set)})` "
            "核验库存、优惠券门槛与叠加规则，并将返回的 `final_price` 填入 `reported_final_price`。"
        )

    if last_checkout_result is not None:
        warnings = last_checkout_result.get("warnings") or []
        if warnings:
            warn_str = "；".join(str(w) for w in warnings[:3])
            return (
                f"最近一次 `calc_checkout` 存在告警：{warn_str}。"
                "请更换缺货商品或修正不满足门槛/不可叠加的优惠券，重新调用 `calc_checkout` 确认无告警后再提交。"
            )
        if "final_price" in last_checkout_result and rec.reported_final_price is not None:
            actual_price = float(last_checkout_result["final_price"])
            if abs(float(rec.reported_final_price) - actual_price) > 1.0:
                return (
                    f"你报告的实付价 ¥{float(rec.reported_final_price):.2f} 与 "
                    f"`calc_checkout` 返回的 `final_price` ¥{actual_price:.2f} 不一致。"
                    "请重新核对优惠券与预算，并将 `reported_final_price` 修正为 `calc_checkout` 的精确返回值。"
                )
        # 5b. Observable budget check parsed from user query
        budget = _extract_budget_from_query(query)
        if budget is not None and "final_price" in last_checkout_result:
            actual_price = float(last_checkout_result["final_price"])
            if actual_price > budget + 1e-6:
                return (
                    f"`calc_checkout` 返回实付价 ¥{actual_price:.2f}，超出用户提到的预算 ¥{budget:.2f}。"
                    "请检查是否遗漏更优优惠券（`list_coupons`），或更换价格更低的在库商品并重新调用 `calc_checkout` 确认不超预算后再提交。"
                )

    return None

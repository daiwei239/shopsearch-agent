"""Expert multi-hop SFT trajectory generator strictly over training tasks."""

from __future__ import annotations

import json
import random
import sqlite3
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from shopsearch_agent.agent.prompts import build_user_message, get_system_prompt
from shopsearch_agent.agent.runner import _truncate_tool_payload
from shopsearch_agent.eval.tasks import AgentRecommendation, ShoppingTask
from shopsearch_agent.eval.verifier import verify_recommendation
from shopsearch_agent.sandbox.tools import SandboxToolkit, evaluate_checkout


def _make_tool_call(call_id: str, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(arguments, ensure_ascii=False),
        },
    }


def _find_decoy_pitfall_pid(
    conn: sqlite3.Connection,
    candidate_pids: list[str],
    ref_pids: set[str],
) -> str | None:
    """Offline teacher-only lookup: find a pitfall decoy among retrieved candidates."""
    for pid in candidate_pids:
        if pid in ref_pids:
            continue
        row = conn.execute(
            "SELECT is_pitfall FROM products WHERE product_id = ?;",
            (pid,),
        ).fetchone()
        if row is not None and int(row["is_pitfall"]) == 1:
            return pid
    return None


def _execute_turn(
    toolkit: SandboxToolkit,
    messages: list[dict[str, Any]],
    planned_calls: list[tuple[str, dict[str, Any]]],
    turn_idx: int,
    max_tool_output_chars: int,
    assistant_content: str = "",
) -> list[dict[str, Any]]:
    """Append an assistant tool_calls turn and matching truncated tool observations."""
    tc_objs: list[dict[str, Any]] = []
    for j, (name, args) in enumerate(planned_calls):
        tc_objs.append(_make_tool_call(f"call_{turn_idx}_{j}", name, args))

    messages.append(
        {
            "role": "assistant",
            "content": assistant_content,
            "tool_calls": tc_objs,
        }
    )

    results: list[dict[str, Any]] = []
    for tc_obj, (name, args) in zip(tc_objs, planned_calls):
        res = toolkit.dispatch(name, args)
        results.append(res)
        messages.append(
            {
                "role": "tool",
                "tool_call_id": tc_obj["id"],
                "name": name,
                "content": _truncate_tool_payload(res, max_tool_output_chars),
            }
        )
    return results


def _find_over_budget_trial_pids(
    conn: sqlite3.Connection,
    seen_candidates: list[str],
    ref_pids: list[str],
    ref_cids: list[str],
    max_budget: float,
) -> list[str] | None:
    """Find a realistic pricier same-category swap among seen candidates that exceeds max_budget."""
    ref_set = set(ref_pids)
    ref_cats: dict[str, str] = {}
    for pid in ref_pids:
        row = conn.execute(
            "SELECT category FROM products WHERE product_id = ?;", (pid,)
        ).fetchone()
        if row is not None:
            ref_cats[pid] = str(row["category"])

    for cand_pid in seen_candidates:
        if cand_pid in ref_set:
            continue
        crow = conn.execute(
            "SELECT category, stock, is_pitfall FROM products WHERE product_id = ?;",
            (cand_pid,),
        ).fetchone()
        if crow is None or int(crow["stock"]) <= 0 or int(crow["is_pitfall"]) == 1:
            continue
        cand_cat = str(crow["category"])
        for idx, rpid in enumerate(ref_pids):
            if ref_cats.get(rpid) != cand_cat:
                continue
            trial_pids = list(ref_pids)
            trial_pids[idx] = cand_pid
            chk = evaluate_checkout(conn, trial_pids, ref_cids)
            if float(chk["final_price"]) > max_budget + 1e-6:
                return trial_pids
    return None


def _all_ref_within_unit_price(
    conn: sqlite3.Connection,
    ref_pids: list[str],
    max_budget: float,
) -> bool:
    for pid in ref_pids:
        row = conn.execute(
            "SELECT price FROM products WHERE product_id = ?;", (pid,)
        ).fetchone()
        if row is None or float(row["price"]) > max_budget + 1e-6:
            return False
    return True


def _build_clean_cot_budget_note(
    conn: sqlite3.Connection,
    ref_pids: list[str],
    ref_cids: list[str],
    max_budget: float,
    rejected_decoy_pid: str | None,
    need_notes: bool,
) -> str:
    """Build a compact 2-line Chinese arithmetic scratchpad before calc_checkout.

    Uses only observable product prices (already retrieved by prior tool calls)
    and deterministic checkout math — never reads or leaks hidden `is_pitfall` flags.
    """
    price_parts: list[str] = []
    for pid in ref_pids:
        row = conn.execute(
            "SELECT price FROM products WHERE product_id = ?;", (pid,)
        ).fetchone()
        if row is not None:
            price_parts.append(f"{pid}(¥{float(row['price']):.2f})")
        else:
            price_parts.append(pid)

    chk = evaluate_checkout(conn, ref_pids, ref_cids)
    subtotal = float(chk["original_total"])
    discount = float(chk["discount_total"])
    final_price = float(chk["final_price"])
    items_str = " + ".join(price_parts)

    if rejected_decoy_pid is not None:
        line1 = f"筛查确认：已淘汰避坑项 {rejected_decoy_pid}，选中 {items_str}，原价合计 ¥{subtotal:.2f}。"
    elif need_notes:
        line1 = f"筛查确认：已核查无避坑/缺货项，选中 {items_str}，原价合计 ¥{subtotal:.2f}。"
    else:
        line1 = f"筛查确认：选中 {items_str}，原价合计 ¥{subtotal:.2f}。"

    if ref_cids:
        line2 = (
            f"预算心算：叠加券 {ref_cids} 预计减 ¥{discount:.2f}，"
            f"预计实付 ¥{final_price:.2f} <= 预算 ¥{max_budget:.2f}，调用 calc_checkout 精算确认。"
        )
    else:
        line2 = (
            f"预算心算：无需用券，预计实付 ¥{final_price:.2f} <= 预算 ¥{max_budget:.2f}，"
            "调用 calc_checkout 精算确认。"
        )
    return f"{line1}\n{line2}"


def generate_expert_trajectory(
    conn: sqlite3.Connection,
    task: ShoppingTask,
    rng: random.Random,
    prompt_version: str = "v1",
    max_tool_output_chars: int = 2000,
    max_efficient_calls: int = 8,
    backtrack_budget_prob: float = 0.0,
    use_max_price_filter: bool = False,
    clean_cot: bool = False,
) -> dict[str, Any] | None:
    """Generate a verified multi-hop expert SFT trajectory record for one task.

    Strictly uses real `SandboxToolkit` calls so observations and retrieved IDs
    match runtime evaluation identically. Never leaks hidden `is_pitfall` flags
    into tool outputs.
    """
    toolkit = SandboxToolkit(conn)
    ref = task.reference_solution
    ref_pids = list(ref["recommended_product_ids"])
    ref_pid_set = set(ref_pids)
    ref_cids = list(ref["applied_coupon_ids"])
    c = task.constraints

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": get_system_prompt(prompt_version)},
        {"role": "user", "content": build_user_message(task)},
    ]

    turn_idx = 0
    # Step 1: User profile (only when required)
    if c.require_user_profile:
        turn_idx += 1
        _execute_turn(
            toolkit,
            messages,
            [("get_user_profile", {"user_id": task.user_id})],
            turn_idx,
            max_tool_output_chars,
        )

    # Step 2: Structured product search per category
    search_calls: list[tuple[str, dict[str, Any]]] = []
    if c.categories:
        for cat in c.categories:
            args: dict[str, Any] = {
                "category": cat,
                "in_stock_only": True,
                "limit": 8,
            }
            if c.required_tags:
                args["required_tags"] = list(c.required_tags)
            if c.min_rating > 0:
                args["min_rating"] = c.min_rating
            if (
                use_max_price_filter
                and c.max_items == 1
                and not ref_cids
                and _all_ref_within_unit_price(conn, ref_pids, c.max_budget)
            ):
                args["max_price"] = c.max_budget
            search_calls.append(("search_products", args))
    else:
        search_calls.append(
            ("search_products", {"query": task.query[:12], "in_stock_only": True, "limit": 8})
        )

    turn_idx += 1
    search_results = _execute_turn(toolkit, messages, search_calls, turn_idx, max_tool_output_chars)
    seen_candidates: list[str] = []
    for res in search_results:
        for p in res.get("products") or []:
            pid = str(p.get("product_id", ""))
            if pid and pid not in seen_candidates:
                seen_candidates.append(pid)

    # Ensure every reference product is actually retrieved in this episode
    missing_ref_pids = [pid for pid in ref_pids if pid not in toolkit.retrieved_product_ids]
    if missing_ref_pids:
        turn_idx += 1
        _execute_turn(
            toolkit,
            messages,
            [("get_product_detail", {"product_id": pid}) for pid in missing_ref_pids],
            turn_idx,
            max_tool_output_chars,
        )

    # Step 3: Community note checks (with realistic pitfall-decoy rejection!)
    cited_nids: list[str] = []
    rejected_decoy_pid: str | None = None
    need_notes = c.require_note_citations or (task.difficulty != "easy" and c.avoid_pitfalls)
    if need_notes:
        remaining_budget_for_decoy = (
            len(toolkit.call_log) + len(ref_pids) + (1 if ref_cids else 0) + 1 + 1
            <= max_efficient_calls
        )
        if remaining_budget_for_decoy and rng.random() < 0.65:
            decoy_pid = _find_decoy_pitfall_pid(conn, seen_candidates, ref_pid_set)
            if decoy_pid is not None:
                turn_idx += 1
                decoy_res = _execute_turn(
                    toolkit,
                    messages,
                    [("search_notes", {"query": "避坑 实测 口碑", "product_id": decoy_pid, "limit": 3})],
                    turn_idx,
                    max_tool_output_chars,
                )
                if any(
                    isinstance(n, dict) and n.get("sentiment") == "避坑"
                    for n in (decoy_res[0].get("notes") or [])
                ):
                    rejected_decoy_pid = decoy_pid

        turn_idx += 1
        note_calls = [
            ("search_notes", {"query": "实测 口碑 种草", "product_id": pid, "limit": 3})
            for pid in ref_pids
        ]
        note_results = _execute_turn(toolkit, messages, note_calls, turn_idx, max_tool_output_chars)
        for res in note_results:
            notes = res.get("notes") or []
            picked = ""
            for n in notes:
                if isinstance(n, dict) and n.get("sentiment") != "避坑" and n.get("note_id"):
                    picked = str(n["note_id"])
                    break
            if not picked and notes and isinstance(notes[0], dict) and notes[0].get("note_id"):
                picked = str(notes[0]["note_id"])
            if picked and picked not in cited_nids:
                cited_nids.append(picked)

    # Step 4: Coupons & deterministic checkout verification (with optional budget backtracking!)
    backtrack_kind = ""
    backtrack_note = ""
    listed_coupons = False
    want_backtrack = (
        backtrack_budget_prob > 0.0
        and rng.random() < backtrack_budget_prob
        and len(toolkit.call_log) + 2 <= max_efficient_calls + 1
    )

    # Path B: try checkout WITHOUT coupon first -> exceeds budget -> fetch coupons -> re-checkout
    if want_backtrack and ref_cids:
        no_coupon_chk = evaluate_checkout(conn, ref_pids, [])
        if float(no_coupon_chk["final_price"]) > c.max_budget + 1e-6:
            turn_idx += 1
            trial_res = _execute_turn(
                toolkit,
                messages,
                [("calc_checkout", {"product_ids": ref_pids, "coupon_ids": []})],
                turn_idx,
                max_tool_output_chars,
            )[0]
            trial_price = float(trial_res["final_price"])
            turn_idx += 1
            cat_arg = c.categories[0] if len(c.categories) == 1 else ""
            _execute_turn(
                toolkit,
                messages,
                [("list_coupons", {"category": cat_arg})],
                turn_idx,
                max_tool_output_chars,
            )
            listed_coupons = True
            backtrack_kind = "coupon_backtrack"
            backtrack_note = (
                f"首次未用券结算 ¥{trial_price:.2f} 超出预算 ¥{c.max_budget:.2f}，已查找并叠加优惠券回溯重算"
            )

    if ref_cids and not listed_coupons:
        turn_idx += 1
        cat_arg = c.categories[0] if len(c.categories) == 1 else ""
        _execute_turn(
            toolkit,
            messages,
            [("list_coupons", {"category": cat_arg})],
            turn_idx,
            max_tool_output_chars,
        )
        listed_coupons = True

    # Path A: try a pricier same-category candidate first -> exceeds budget -> swap to ref_pids
    if want_backtrack and not backtrack_kind and len(toolkit.call_log) + 2 <= max_efficient_calls + 1:
        trial_pids = _find_over_budget_trial_pids(
            conn, seen_candidates, ref_pids, ref_cids, c.max_budget
        )
        if trial_pids is not None:
            turn_idx += 1
            trial_res = _execute_turn(
                toolkit,
                messages,
                [("calc_checkout", {"product_ids": trial_pids, "coupon_ids": ref_cids})],
                turn_idx,
                max_tool_output_chars,
            )[0]
            trial_price = float(trial_res["final_price"])
            backtrack_kind = "swap_backtrack"
            backtrack_note = (
                f"初选 {trial_pids} 结算 ¥{trial_price:.2f} 超出预算 ¥{c.max_budget:.2f}，已回溯替换为更划算的 {ref_pids}"
            )

    turn_idx += 1
    checkout_cot = (
        _build_clean_cot_budget_note(
            conn,
            ref_pids=ref_pids,
            ref_cids=ref_cids,
            max_budget=c.max_budget,
            rejected_decoy_pid=rejected_decoy_pid,
            need_notes=need_notes,
        )
        if clean_cot
        else ""
    )
    checkout_res = _execute_turn(
        toolkit,
        messages,
        [("calc_checkout", {"product_ids": ref_pids, "coupon_ids": ref_cids})],
        turn_idx,
        max_tool_output_chars,
        assistant_content=checkout_cot,
    )[0]
    final_price = float(checkout_res["final_price"])

    # Step 5: Clean final JSON answer matching v1 schema
    rationale_parts: list[str] = []
    if c.require_user_profile:
        rationale_parts.append(f"已核查用户 {task.user_id} 画像并避开忌口标签")
    if rejected_decoy_pid is not None:
        rationale_parts.append(f"社区笔记显示 {rejected_decoy_pid} 存在避坑差评，已淘汰")
    elif need_notes:
        rationale_parts.append("已核查社区口碑无避坑记录")
    if backtrack_note:
        rationale_parts.append(backtrack_note)
    if ref_cids:
        rationale_parts.append(f"已叠加优惠券 {ref_cids}")
    rationale_parts.append(f"calc_checkout 实付 ¥{final_price:.2f} 符合预算")

    rec = AgentRecommendation(
        recommended_product_ids=ref_pids,
        applied_coupon_ids=ref_cids,
        cited_note_ids=cited_nids,
        reported_final_price=final_price,
        rationale="；".join(rationale_parts) + "。",
    )
    final_json = json.dumps(
        {
            "recommended_product_ids": rec.recommended_product_ids,
            "applied_coupon_ids": rec.applied_coupon_ids,
            "cited_note_ids": rec.cited_note_ids,
            "reported_final_price": rec.reported_final_price,
            "rationale": rec.rationale,
        },
        ensure_ascii=False,
    )
    messages.append({"role": "assistant", "content": final_json})

    vres = verify_recommendation(
        conn,
        task,
        rec,
        call_log=toolkit.call_log,
        retrieved_product_ids=toolkit.retrieved_product_ids,
        retrieved_note_ids=toolkit.retrieved_note_ids,
        max_efficient_calls=max_efficient_calls,
    )
    if not vres.passed or vres.reward < 0.90:
        return None

    return {
        "task_id": task.task_id,
        "difficulty": task.difficulty,
        "source": "expert_teacher",
        "reward": float(vres.reward),
        "num_tool_calls": len(toolkit.call_log),
        "rejected_pitfall_decoy": rejected_decoy_pid is not None,
        "budget_backtrack_kind": backtrack_kind,
        "has_clean_cot": bool(clean_cot),
        "messages": messages,
    }


def _load_rft_mix(mix_rft_path: str | Path) -> list[dict[str, Any]]:
    target = Path(mix_rft_path)
    if not target.exists():
        return []
    out: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            if not isinstance(obj, dict) or not obj.get("messages"):
                continue
            out.append(
                {
                    "task_id": str(obj.get("task_id", "")),
                    "difficulty": str(obj.get("difficulty", "unknown")),
                    "source": "rft_model",
                    "reward": float(obj.get("reward", 1.0)),
                    "num_tool_calls": sum(
                        len(m.get("tool_calls") or [])
                        for m in obj["messages"]
                        if isinstance(m, dict) and m.get("role") == "assistant"
                    ),
                    "rejected_pitfall_decoy": False,
                    "messages": list(obj["messages"]),
                }
            )
    return out


def build_sft_dataset(
    conn: sqlite3.Connection,
    tasks: list[ShoppingTask],
    seed: int = 42,
    val_ratio: float = 0.10,
    prompt_version: str = "v1",
    max_tool_output_chars: int = 2000,
    allow_non_train: bool = False,
    mix_rft_path: str | Path | None = None,
    backtrack_budget_prob: float = 0.0,
    use_max_price_filter: bool = False,
    clean_cot: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Build stratified train/val SFT records strictly from training tasks."""
    if not allow_non_train:
        non_train = [t.task_id for t in tasks if t.split != "train"]
        if non_train:
            raise ValueError(
                f"Anti-leakage check failed: refused {len(non_train)} non-train task(s), "
                f"e.g. {non_train[:5]}. Pass allow_non_train=True only for tests."
            )

    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    skipped_ids: list[str] = []
    seen_keys: set[tuple[str, str]] = set()

    for task in tasks:
        rec = generate_expert_trajectory(
            conn,
            task,
            rng=rng,
            prompt_version=prompt_version,
            max_tool_output_chars=max_tool_output_chars,
            backtrack_budget_prob=backtrack_budget_prob,
            use_max_price_filter=use_max_price_filter,
            clean_cot=clean_cot,
        )
        if rec is None:
            skipped_ids.append(task.task_id)
            continue
        key = (rec["task_id"], rec["source"])
        if key not in seen_keys:
            seen_keys.add(key)
            records.append(rec)

    rft_added = 0
    if mix_rft_path:
        for rft_rec in _load_rft_mix(mix_rft_path):
            key = (rft_rec["task_id"], rft_rec["source"])
            if key not in seen_keys:
                seen_keys.add(key)
                records.append(rft_rec)
                rft_added += 1

    # Stratified split by difficulty
    by_diff: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_diff[rec["difficulty"]].append(rec)

    train_records: list[dict[str, Any]] = []
    val_records: list[dict[str, Any]] = []
    for diff in sorted(by_diff):
        group = list(by_diff[diff])
        rng.shuffle(group)
        if val_ratio > 0 and len(group) >= 2:
            n_val = max(1, int(round(len(group) * val_ratio)))
            n_val = min(n_val, len(group) - 1)
        else:
            n_val = 0
        val_records.extend(group[:n_val])
        train_records.extend(group[n_val:])

    rng.shuffle(train_records)
    rng.shuffle(val_records)

    total = len(records)
    stats = {
        "input_tasks": len(tasks),
        "total_records": total,
        "train_records": len(train_records),
        "val_records": len(val_records),
        "skipped_task_ids": skipped_ids,
        "rft_added": rft_added,
        "pass_rate": round((len(tasks) - len(skipped_ids)) / max(1, len(tasks)), 4),
        "avg_reward": round(sum(r["reward"] for r in records) / max(1, total), 4),
        "avg_tool_calls": round(sum(r["num_tool_calls"] for r in records) / max(1, total), 2),
        "pitfall_rejection_count": sum(1 for r in records if r.get("rejected_pitfall_decoy")),
        "pitfall_rejection_rate": round(
            sum(1 for r in records if r.get("rejected_pitfall_decoy")) / max(1, total), 4
        ),
        "budget_backtrack_count": sum(1 for r in records if r.get("budget_backtrack_kind")),
        "budget_backtrack_rate": round(
            sum(1 for r in records if r.get("budget_backtrack_kind")) / max(1, total), 4
        ),
        "budget_backtrack_breakdown": dict(
            Counter(r["budget_backtrack_kind"] for r in records if r.get("budget_backtrack_kind"))
        ),
        "backtrack_budget_prob": backtrack_budget_prob,
        "use_max_price_filter": use_max_price_filter,
        "clean_cot": bool(clean_cot),
        "clean_cot_count": sum(1 for r in records if r.get("has_clean_cot")),
        "by_difficulty_total": dict(Counter(r["difficulty"] for r in records)),
        "by_difficulty_train": dict(Counter(r["difficulty"] for r in train_records)),
        "by_difficulty_val": dict(Counter(r["difficulty"] for r in val_records)),
        "prompt_version": prompt_version,
        "seed": seed,
    }
    return train_records, val_records, stats

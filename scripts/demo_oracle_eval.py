"""Demo comparison: Oracle multi-hop solver vs Naive single-hop baseline."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.eval.tasks import AgentRecommendation, ShoppingTask, load_tasks_jsonl
from shopsearch_agent.eval.verifier import (
    VerificationResult,
    summarize_eval_results,
    verify_recommendation,
)
from shopsearch_agent.sandbox.schema import init_db
from shopsearch_agent.sandbox.tools import SandboxToolkit


def run_oracle_episode(conn, task: ShoppingTask) -> tuple[VerificationResult, int]:
    """Reference multi-hop solver executing real tool calls with zero cheating."""
    toolkit = SandboxToolkit(conn)
    ref = task.reference_solution
    pids = list(ref["recommended_product_ids"])
    cids = list(ref["applied_coupon_ids"])

    if task.constraints.require_user_profile:
        toolkit.dispatch("get_user_profile", {"user_id": task.user_id})

    for pid in pids:
        toolkit.dispatch("get_product_detail", {"product_id": pid})

    cited_nids: list[str] = []
    if task.constraints.require_note_citations:
        for pid in pids:
            notes_res = toolkit.dispatch(
                "search_notes",
                {"query": "实测 口碑 种草 避坑", "product_id": pid, "sentiment": "种草", "limit": 2},
            )
            if notes_res.get("notes"):
                cited_nids.append(notes_res["notes"][0]["note_id"])

    if cids:
        toolkit.dispatch("list_coupons", {})
    checkout = toolkit.dispatch("calc_checkout", {"product_ids": pids, "coupon_ids": cids})

    rec = AgentRecommendation(
        recommended_product_ids=pids,
        applied_coupon_ids=cids,
        cited_note_ids=cited_nids,
        reported_final_price=checkout["final_price"],
        rationale="oracle multi-hop verification",
    )
    res = verify_recommendation(
        conn,
        task,
        rec,
        call_log=toolkit.call_log,
        retrieved_product_ids=toolkit.retrieved_product_ids,
        retrieved_note_ids=toolkit.retrieved_note_ids,
    )
    return res, len(toolkit.call_log)


def run_naive_episode(conn, task: ShoppingTask) -> tuple[VerificationResult, int]:
    """Deliberately naive single-hop baseline: ignores notes, profile, and coupons."""
    toolkit = SandboxToolkit(conn)
    c = task.constraints
    chosen_pids: list[str] = []
    reported_total = 0.0

    if len(c.categories) >= 2:
        for cat in c.categories:
            out = toolkit.dispatch(
                "search_products",
                {
                    "category": cat,
                    "required_tags": c.required_tags,
                    "min_rating": c.min_rating,
                    "in_stock_only": True,
                    "limit": 10,
                },
            )
            candidates = [p for p in out["products"] if p["product_id"] not in chosen_pids]
            if candidates:
                # Naive pick: highest rating then lowest price (falls into pitfall traps!)
                candidates.sort(key=lambda p: (-p["rating"], p["price"]))
                pick = candidates[0]
                chosen_pids.append(pick["product_id"])
                reported_total += pick["price"]
    else:
        cat = c.categories[0] if c.categories else ""
        out = toolkit.dispatch(
            "search_products",
            {
                "category": cat,
                "required_tags": c.required_tags,
                "min_rating": c.min_rating,
                "in_stock_only": True,
                "limit": 12,
            },
        )
        candidates = sorted(out["products"], key=lambda p: (-p["rating"], p["price"]))
        for pick in candidates[: c.min_items]:
            chosen_pids.append(pick["product_id"])
            reported_total += pick["price"]

    rec = AgentRecommendation(
        recommended_product_ids=chosen_pids,
        applied_coupon_ids=[],
        cited_note_ids=[],
        reported_final_price=round(reported_total, 2),
        rationale="naive single-hop highest-rating pick",
    )
    res = verify_recommendation(
        conn,
        task,
        rec,
        call_log=toolkit.call_log,
        retrieved_product_ids=toolkit.retrieved_product_ids,
        retrieved_note_ids=toolkit.retrieved_note_ids,
    )
    return res, len(toolkit.call_log)


def _print_difficulty_breakdown(name: str, tasks: list[ShoppingTask], results: list[VerificationResult]) -> None:
    by_diff: dict[str, list[bool]] = {}
    for t, r in zip(tasks, results):
        by_diff.setdefault(t.difficulty, []).append(r.passed)
    parts = []
    for diff in ("easy", "medium", "hard"):
        vals = by_diff.get(diff, [])
        rate = sum(vals) / len(vals) * 100 if vals else 0.0
        parts.append(f"{diff}: {rate:.1f}% ({sum(vals)}/{len(vals)})")
    print(f"  {name} 分难度 pass^1 -> " + " | ".join(parts))


def main() -> None:
    db_path = ROOT / "data" / "sandbox.db"
    eval_path = ROOT / "data" / "tasks" / "eval.jsonl"
    if not db_path.exists() or not eval_path.exists():
        print("请先运行 `python scripts/init_sandbox.py` 生成沙盒与评测集。")
        raise SystemExit(1)

    conn = init_db(db_path)
    tasks = load_tasks_jsonl(eval_path)

    oracle_results, oracle_calls = [], []
    naive_results, naive_calls = [], []
    for task in tasks:
        ores, oc = run_oracle_episode(conn, task)
        nres, nc = run_naive_episode(conn, task)
        oracle_results.append(ores)
        oracle_calls.append(oc)
        naive_results.append(nres)
        naive_calls.append(nc)

    oracle_sum = summarize_eval_results(oracle_results, oracle_calls)
    naive_sum = summarize_eval_results(naive_results, naive_calls)
    conn.close()

    print("=== ShopSearch-Agent 评测区分度演示 (eval.jsonl) ===")
    print(f"评测题量: {len(tasks)} | 分布: {dict(Counter(t.difficulty for t in tasks))}\n")
    print(f"{'策略':<20} {'pass^1':>10} {'Avg Reward':>12} {'Avg Calls':>11}")
    print("-" * 57)
    print(f"{'Oracle (多跳完整核查)':<18} {oracle_sum['pass_1']*100:>9.1f}% {oracle_sum['avg_reward']:>12.4f} {oracle_sum['avg_tool_calls']:>11.2f}")
    print(f"{'Naive (单跳盲选评分)':<18} {naive_sum['pass_1']*100:>9.1f}% {naive_sum['avg_reward']:>12.4f} {naive_sum['avg_tool_calls']:>11.2f}")
    print()
    _print_difficulty_breakdown("Oracle", tasks, oracle_results)
    _print_difficulty_breakdown("Naive", tasks, naive_results)
    print("\nNaive Top Badcases:")
    for tag, count in naive_sum["badcase_counts"].items():
        print(f"  - {tag:<26}: {count}")
    if oracle_sum["badcase_counts"]:
        print("\nOracle Badcases:", oracle_sum["badcase_counts"])


if __name__ == "__main__":
    main()

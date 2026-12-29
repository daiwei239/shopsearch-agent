"""Build a larger, strictly anti-leakage GRPO training task set (train_grpo_large.jsonl)."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.eval.tasks import (
    generate_grpo_train_tasks,
    load_tasks_jsonl,
    save_tasks_jsonl,
    task_leakage_signature,
)
from shopsearch_agent.sandbox.schema import init_db


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a larger train-only GRPO task set with zero overlap against eval.jsonl."
    )
    parser.add_argument("--db", default="data/sandbox.db", help="Path to SQLite sandbox DB.")
    parser.add_argument(
        "--eval-tasks",
        default="data/tasks/eval.jsonl",
        help="Path to held-out eval tasks JSONL for strict anti-leakage exclusion.",
    )
    parser.add_argument(
        "--output",
        default="data/tasks/train_grpo_large.jsonl",
        help="Output path for generated GRPO training tasks JSONL.",
    )
    parser.add_argument("--num-easy", type=int, default=60, help="Number of easy tasks.")
    parser.add_argument("--num-medium", type=int, default=240, help="Number of medium tasks.")
    parser.add_argument("--num-hard", type=int, default=300, help="Number of hard tasks.")
    parser.add_argument("--seed", type=int, default=2026, help="Random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    db_path = Path(args.db)
    eval_path = Path(args.eval_tasks)
    out_path = Path(args.output)

    if not db_path.exists():
        raise SystemExit(f"错误: 找不到沙盒数据库 {db_path}，请先运行 scripts/init_sandbox.py")
    if not eval_path.exists():
        raise SystemExit(f"错误: 找不到评测集文件 {eval_path}，请先运行 scripts/init_sandbox.py")

    eval_tasks = load_tasks_jsonl(eval_path)
    conn = init_db(db_path)
    try:
        grpo_tasks = generate_grpo_train_tasks(
            conn,
            eval_tasks=eval_tasks,
            num_easy=args.num_easy,
            num_medium=args.num_medium,
            num_hard=args.num_hard,
            seed=args.seed,
        )
    finally:
        conn.close()

    # Final strict anti-leakage assertions before saving
    eval_sigs = {task_leakage_signature(t) for t in eval_tasks}
    eval_queries = {t.query for t in eval_tasks}
    sig_overlap = sum(1 for t in grpo_tasks if task_leakage_signature(t) in eval_sigs)
    query_overlap = sum(1 for t in grpo_tasks if t.query in eval_queries)
    non_train = sum(1 for t in grpo_tasks if t.split != "train")
    assert sig_overlap == 0, f"Leakage detected: {sig_overlap} overlapping signatures"
    assert query_overlap == 0, f"Leakage detected: {query_overlap} overlapping queries"
    assert non_train == 0, f"Split error: {non_train} non-train tasks"

    save_tasks_jsonl(grpo_tasks, out_path)
    dist = dict(Counter(t.difficulty for t in grpo_tasks))

    print("=== GRPO 2.0 防泄露专训集构建完成 ===")
    print(f"输出路径: {out_path}")
    print(f"总题量: {len(grpo_tasks)} 条 | 难度分布: {dist}")
    print(
        f"防泄露核验 (vs {eval_path}, {len(eval_tasks)} 题): "
        f"signature 重合={sig_overlap}, query 重合={query_overlap}, 非 train={non_train} -> PASS"
    )


if __name__ == "__main__":
    main()

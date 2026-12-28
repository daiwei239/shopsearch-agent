"""Build verified multi-hop SFT train/val JSONL strictly from train.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.eval.tasks import load_tasks_jsonl
from shopsearch_agent.sandbox.schema import init_db
from shopsearch_agent.train.sft_data import build_sft_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate verified multi-hop expert SFT dataset strictly from training tasks."
    )
    parser.add_argument("--db", default="data/sandbox.db", help="Path to SQLite sandbox DB.")
    parser.add_argument(
        "--tasks",
        default="data/tasks/train.jsonl",
        help="Path to training tasks JSONL (must contain split='train' only).",
    )
    parser.add_argument(
        "--out-dir",
        default="outputs/sft_data",
        help="Output directory for sft_train.jsonl, sft_val.jsonl, sft_stats.json.",
    )
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Stratified val split ratio.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--prompt-version",
        choices=["v0", "v1"],
        default="v1",
        help="System prompt version for SFT trajectories.",
    )
    parser.add_argument(
        "--max-tool-output-chars",
        type=int,
        default=2000,
        help="Maximum serialized JSON chars per tool observation.",
    )
    parser.add_argument(
        "--mix-rft",
        default="",
        help="Optional path to filtered RFT trajectories JSONL to mix in.",
    )
    parser.add_argument(
        "--backtrack-budget-prob",
        type=float,
        default=0.0,
        help="Probability of injecting an over-budget checkout -> backtrack/swap or coupon fix demo.",
    )
    parser.add_argument(
        "--use-max-price-filter",
        action="store_true",
        help="Include max_price in single-item no-coupon search_products calls when safe.",
    )
    parser.add_argument(
        "--clean-cot",
        action="store_true",
        help="Emit a compact 2-line Chinese arithmetic scratchpad before the final calc_checkout call.",
    )
    parser.add_argument(
        "--allow-non-train",
        action="store_true",
        help="Override anti-leakage check (for testing only).",
    )
    return parser.parse_args()


def _write_jsonl(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    db_path = Path(args.db)
    tasks_path = Path(args.tasks)
    if not db_path.exists():
        raise SystemExit(f"错误: 找不到沙盒数据库 {db_path}，请先运行 `python scripts/init_sandbox.py`。")
    if not tasks_path.exists():
        raise SystemExit(f"错误: 找不到任务文件 {tasks_path}，请先运行 `python scripts/init_sandbox.py`。")

    conn = init_db(db_path)
    try:
        tasks = load_tasks_jsonl(tasks_path)
        train_records, val_records, stats = build_sft_dataset(
            conn,
            tasks,
            seed=args.seed,
            val_ratio=args.val_ratio,
            prompt_version=args.prompt_version,
            max_tool_output_chars=args.max_tool_output_chars,
            allow_non_train=args.allow_non_train,
            mix_rft_path=args.mix_rft or None,
            backtrack_budget_prob=args.backtrack_budget_prob,
            use_max_price_filter=args.use_max_price_filter,
            clean_cot=args.clean_cot,
        )
    finally:
        conn.close()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    train_out = out_dir / "sft_train.jsonl"
    val_out = out_dir / "sft_val.jsonl"
    stats_out = out_dir / "sft_stats.json"

    _write_jsonl(train_records, train_out)
    _write_jsonl(val_records, val_out)
    stats_out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=== Step 3-A SFT 冷启动数据集构建完成 ===")
    print(f"输入任务: {stats['input_tasks']} | 校验通过率: {stats['pass_rate'] * 100:.1f}%")
    print(f"训练集: {stats['train_records']} 条 -> {train_out} | 分布: {stats['by_difficulty_train']}")
    print(f"验证集: {stats['val_records']} 条 -> {val_out} | 分布: {stats['by_difficulty_val']}")
    print(
        f"平均 Reward: {stats['avg_reward']:.4f} | 平均工具调用: {stats['avg_tool_calls']:.2f} | "
        f"含避坑淘汰示范: {stats['pitfall_rejection_count']} 条 ({stats['pitfall_rejection_rate'] * 100:.1f}%)"
    )
    if stats.get("budget_backtrack_count"):
        print(
            f"含超预算回溯纠偏示范: {stats['budget_backtrack_count']} 条 "
            f"({stats['budget_backtrack_rate'] * 100:.1f}%) | 构成: {stats['budget_backtrack_breakdown']}"
        )
    if stats.get("clean_cot"):
        print(
            f"含 Clean CoT 心算草稿: {stats['clean_cot_count']} / {stats['total_records']} 条"
        )
    if stats["rft_added"]:
        print(f"混入 RFT 模型轨迹: {stats['rft_added']} 条")
    if stats["skipped_task_ids"]:
        print(f"跳过未通过校验的任务: {stats['skipped_task_ids'][:10]}")


if __name__ == "__main__":
    main()

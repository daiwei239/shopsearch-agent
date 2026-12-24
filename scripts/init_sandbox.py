"""Initialize the offline ShopSearch-Agent SQLite sandbox and train/eval tasks."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.eval.tasks import generate_tasks, save_tasks_jsonl
from shopsearch_agent.sandbox.schema import has_fts5, init_db
from shopsearch_agent.sandbox.seed_data import populate_seed_data


def main() -> None:
    db_path = ROOT / "data" / "sandbox.db"
    train_path = ROOT / "data" / "tasks" / "train.jsonl"
    eval_path = ROOT / "data" / "tasks" / "eval.jsonl"

    conn = init_db(db_path)
    stats = populate_seed_data(conn, seed=42)
    fts_status = "enabled" if has_fts5(conn) else "fallback (pure-Python BM25)"

    all_tasks = generate_tasks(conn, num_train=240, num_eval=80, seed=42)
    train_tasks = [t for t in all_tasks if t.split == "train"]
    eval_tasks = [t for t in all_tasks if t.split == "eval"]

    save_tasks_jsonl(train_tasks, train_path)
    save_tasks_jsonl(eval_tasks, eval_path)
    conn.close()

    train_dist = dict(Counter(t.difficulty for t in train_tasks))
    eval_dist = dict(Counter(t.difficulty for t in eval_tasks))

    print("=== ShopSearch-Agent 沙盒初始化完成 ===")
    print(f"数据库路径: {db_path}")
    print(f"SQLite FTS5: {fts_status}")
    print(f"商品总数: {stats['products']} (避坑雷品: {stats['pitfall_products']}, 缺货陷阱: {stats['out_of_stock_products']})")
    print(f"优惠券数: {stats['coupons']}")
    print(f"社区笔记: {stats['notes']}")
    print(f"用户画像: {stats['user_profiles']}")
    print(f"训练任务: {len(train_tasks)} 条 -> {train_path} | 分布: {train_dist}")
    print(f"评测任务: {len(eval_tasks)} 条 -> {eval_path} | 分布: {eval_dist}")


if __name__ == "__main__":
    main()

"""Batch evaluation runner, Badcase reporter, and trajectory collector CLI."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.agent.client import OpenAICompatibleClient
from shopsearch_agent.agent.runner import AgentRunner, EpisodeTrajectory
from shopsearch_agent.eval.report import (
    compute_report_summary,
    export_rft_trajectories,
    load_trajectories_jsonl,
    render_markdown_report,
    save_trajectory_jsonl,
)
from shopsearch_agent.eval.tasks import ShoppingTask, load_tasks_jsonl
from shopsearch_agent.sandbox.schema import init_db


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ShopSearch-Agent multi-turn evaluation against an OpenAI-compatible endpoint."
    )
    parser.add_argument("--db", default="data/sandbox.db", help="Path to SQLite sandbox DB.")
    parser.add_argument("--tasks", default="data/tasks/eval.jsonl", help="Path to tasks JSONL.")
    parser.add_argument("--out-dir", default="", help="Output directory for trajectories and reports.")
    parser.add_argument("--run-name", default="", help="Run identifier.")
    parser.add_argument("--policy-name", default="", help="Policy label for report metadata.")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL", "http://127.0.0.1:8000/v1"),
        help="OpenAI-compatible API base URL.",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY", "EMPTY"),
        help="API key (use EMPTY for local vLLM).",
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("OPENAI_MODEL", ""),
        help="Model name. If omitted, auto-detects the first model from GET /models.",
    )
    parser.add_argument(
        "--prompt-version",
        choices=["v0", "v1"],
        default="v0",
        help="System prompt version.",
    )
    parser.add_argument("--num-trials", type=int, default=1, help="Trials per task (for pass^k).")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N tasks.")
    parser.add_argument("--max-turns", type=int, default=10, help="Max LLM turns per episode.")
    parser.add_argument(
        "--temperature",
        type=float,
        default=None,
        help="Sampling temperature (defaults to 0.0 for 1 trial, 0.6 for >1 trials).",
    )
    parser.add_argument("--max-tokens", type=int, default=1024, help="Max completion tokens per turn.")
    parser.add_argument("--workers", type=int, default=1, help="Concurrent episode workers.")
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Pass chat_template_kwargs.enable_thinking=False (useful for Qwen3 non-thinking mode).",
    )
    parser.add_argument(
        "--guardrails",
        action="store_true",
        help="Enable observable-only pre-submit harness guardrails (format, profile, notes, checkout).",
    )
    parser.add_argument(
        "--max-guardrail-retries",
        type=int,
        default=2,
        help="Maximum self-repair guardrail interventions per episode.",
    )
    parser.add_argument(
        "--max-tool-output-chars",
        type=int,
        default=2000,
        help="Maximum serialized JSON length for each tool observation message.",
    )
    parser.add_argument(
        "--max-tool-calls-per-turn",
        type=int,
        default=4,
        help="Max parallel tool calls executed per assistant turn to prevent runaway fan-out.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from existing trajectories.jsonl inside --out-dir.",
    )
    parser.add_argument(
        "--export-rft",
        default="",
        help="Optional output path to export filtered passing trajectories for SFT/RFT.",
    )
    return parser.parse_args()


def _format_progress(idx: int, total: int, traj: EpisodeTrajectory) -> str:
    passed = bool(traj.verification.get("passed", False))
    reward = float(traj.verification.get("reward", 0.0))
    calls = int(traj.metrics.get("num_tool_calls", len(traj.tool_calls)))
    badcases = traj.verification.get("badcase_tags") or []
    return (
        f"[{idx}/{total}] {traj.task_id} ({traj.difficulty}) trial={traj.trial_idx} | "
        f"passed={passed} reward={reward:.4f} calls={calls} badcases={badcases}"
    )


def main() -> None:
    args = parse_args()
    db_path = Path(args.db)
    tasks_path = Path(args.tasks)

    if not db_path.exists():
        raise SystemExit(f"错误: 找不到沙盒数据库 {db_path}，请先运行 `python scripts/init_sandbox.py`。")
    if not tasks_path.exists():
        raise SystemExit(f"错误: 找不到任务文件 {tasks_path}，请先运行 `python scripts/init_sandbox.py`。")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{args.prompt_version}_{ts}"
    policy_name = args.policy_name or f"{args.prompt_version}_baseline"
    out_dir = Path(args.out_dir) if args.out_dir else (ROOT / "outputs" / "eval_runs" / run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    traj_path = out_dir / "trajectories.jsonl"

    temperature = (
        args.temperature
        if args.temperature is not None
        else (0.0 if args.num_trials <= 1 else 0.6)
    )
    extra_body = (
        {"chat_template_kwargs": {"enable_thinking": False}}
        if args.disable_thinking
        else None
    )

    client = OpenAICompatibleClient(
        base_url=args.base_url,
        model=args.model,
        api_key=args.api_key,
        temperature=temperature,
        max_tokens=args.max_tokens,
        extra_body=extra_body,
    )

    model_name = args.model.strip()
    if not model_name:
        try:
            models = client.list_models()
        except Exception as exc:
            raise SystemExit(
                f"错误: 无法连接到 {args.base_url}/models ({exc})。\n"
                "请确认 vLLM 服务或 OpenAI 兼容 API 已启动并可访问。"
            ) from exc
        if not models:
            raise SystemExit(f"错误: {args.base_url}/models 返回的模型列表为空，请显式指定 --model。")
        model_name = models[0]
        client.model = model_name
        print(f"Auto-detected model: {model_name}")

    tasks = load_tasks_jsonl(tasks_path)
    if args.limit is not None:
        tasks = tasks[: max(0, args.limit)]

    completed_keys: set[tuple[str, int]] = set()
    if args.resume and traj_path.exists():
        existing = load_trajectories_jsonl(traj_path)
        completed_keys = {(t.task_id, t.trial_idx) for t in existing}
        print(f"Resume enabled: found {len(completed_keys)} completed episodes in {traj_path}")
    elif not args.resume and traj_path.exists():
        traj_path.unlink()

    pending: list[tuple[ShoppingTask, int]] = []
    for trial_idx in range(max(1, args.num_trials)):
        for task in tasks:
            if (task.task_id, trial_idx) not in completed_keys:
                pending.append((task, trial_idx))

    total_expected = len(tasks) * max(1, args.num_trials)
    print(
        f"=== 开始评测: run={run_name} | model={model_name} | prompt={args.prompt_version} "
        f"| guardrails={args.guardrails} | tasks={len(tasks)} | trials={args.num_trials} "
        f"| pending={len(pending)} | temp={temperature} | workers={args.workers} ==="
    )

    runner = AgentRunner(
        client=client,
        model_name=model_name,
        prompt_version=args.prompt_version,
        policy_name=policy_name,
        run_id=run_name,
        max_turns=args.max_turns,
        temperature=temperature,
        max_tokens=args.max_tokens,
        enable_guardrails=args.guardrails,
        max_guardrail_retries=args.max_guardrail_retries,
        max_tool_output_chars=args.max_tool_output_chars,
        max_tool_calls_per_turn=args.max_tool_calls_per_turn,
    )

    write_lock = threading.Lock()
    done_count = len(completed_keys)

    def _run_one(item: tuple[ShoppingTask, int]) -> EpisodeTrajectory:
        task, trial_idx = item
        conn = init_db(db_path)
        try:
            traj = runner.run_episode(conn, task, trial_idx=trial_idx)
        finally:
            conn.close()
        with write_lock:
            save_trajectory_jsonl(traj, traj_path)
        return traj

    if args.workers <= 1:
        for item in pending:
            traj = _run_one(item)
            done_count += 1
            print(_format_progress(done_count, total_expected, traj), flush=True)
    else:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = [pool.submit(_run_one, item) for item in pending]
            for fut in as_completed(futures):
                traj = fut.result()
                done_count += 1
                print(_format_progress(done_count, total_expected, traj), flush=True)

    all_trajectories = load_trajectories_jsonl(traj_path)
    summary = compute_report_summary(all_trajectories)
    summary_path = out_dir / "summary.json"
    report_path = out_dir / "report.md"

    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    report_md = render_markdown_report(summary)
    with report_path.open("w", encoding="utf-8") as f:
        f.write(report_md)

    print("\n=== 评测完成 ===")
    print(f"轨迹文件: {traj_path}")
    print(f"汇总指标: {summary_path}")
    print(f"归因报告: {report_path}")
    pass_k_str = ", ".join(f"{k}={v * 100:.1f}%" for k, v in (summary.get("pass_k") or {}).items())
    print(
        f"关键指标: {pass_k_str} | Avg Reward={summary['avg_reward']:.4f} | "
        f"Parse Rate={summary['format_parse_rate'] * 100:.1f}% | "
        f"Avg Calls={summary['avg_tool_calls']:.2f} | Avg Tokens={summary['avg_total_tokens']:.1f}"
    )

    if args.export_rft:
        exported = export_rft_trajectories(all_trajectories, args.export_rft)
        print(f"已导出 RFT/SFT 合格轨迹: {exported} 条 -> {args.export_rft}")


if __name__ == "__main__":
    main()

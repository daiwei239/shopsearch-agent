"""Trajectory I/O, evaluation aggregation, Badcase attribution, and RFT export."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from shopsearch_agent.agent.runner import EpisodeTrajectory

from .verifier import compute_pass_at_k

ALL_TOOLS = (
    "search_products",
    "get_product_detail",
    "search_notes",
    "get_user_profile",
    "list_coupons",
    "calc_checkout",
)


def save_trajectory_jsonl(traj: EpisodeTrajectory, path: str | Path) -> None:
    """Append a single trajectory JSON line in UTF-8."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(traj.to_dict(), ensure_ascii=False) + "\n")


def load_trajectories_jsonl(path: str | Path) -> list[EpisodeTrajectory]:
    """Load trajectories from a UTF-8 JSONL file."""
    target = Path(path)
    if not target.exists():
        return []
    trajectories: list[EpisodeTrajectory] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            trajectories.append(EpisodeTrajectory.from_dict(json.loads(line)))
    return trajectories


def _compute_pass_k_map(
    trajectories: list[EpisodeTrajectory],
) -> tuple[int, dict[str, float]]:
    trials: dict[str, list[bool]] = defaultdict(list)
    for t in trajectories:
        trials[t.task_id].append(bool(t.verification.get("passed", False)))
    if not trials:
        return 0, {}
    max_trials = max(len(v) for v in trials.values())
    pass_k = {
        f"pass^{k}": round(compute_pass_at_k(trials, k), 4)
        for k in range(1, max_trials + 1)
    }
    return max_trials, pass_k


def compute_report_summary(trajectories: list[EpisodeTrajectory]) -> dict[str, Any]:
    """Aggregate overall metrics, pass^k, difficulty breakdown, tool usage, and Badcases."""
    n = len(trajectories)
    if n == 0:
        return {
            "num_episodes": 0,
            "num_unique_tasks": 0,
            "max_trials": 0,
            "pass_1": 0.0,
            "pass_k": {},
            "avg_reward": 0.0,
            "avg_tool_calls": 0.0,
            "avg_guardrail_interventions": 0.0,
            "avg_turns": 0.0,
            "avg_total_tokens": 0.0,
            "avg_latency_ms": 0.0,
            "format_parse_rate": 0.0,
            "by_difficulty": {},
            "tool_usage": {},
            "badcase_attribution": [],
            "terminated_reasons": {},
        }

    unique_tasks = {t.task_id for t in trajectories}
    max_trials, pass_k = _compute_pass_k_map(trajectories)
    avg_reward = sum(float(t.verification.get("reward", 0.0)) for t in trajectories) / n
    avg_calls = sum(int(t.metrics.get("num_tool_calls", len(t.tool_calls))) for t in trajectories) / n
    avg_guardrails = sum(int(t.metrics.get("guardrail_interventions", 0)) for t in trajectories) / n
    avg_turns = sum(int(t.metrics.get("num_turns", 0)) for t in trajectories) / n
    avg_tokens = sum(int(t.metrics.get("total_tokens", 0)) for t in trajectories) / n
    avg_latency = sum(float(t.metrics.get("latency_ms", 0.0)) for t in trajectories) / n
    parse_rate = sum(1 for t in trajectories if t.parse_ok) / n

    # Difficulty breakdown
    by_diff_groups: dict[str, list[EpisodeTrajectory]] = defaultdict(list)
    for t in trajectories:
        by_diff_groups[t.difficulty].append(t)

    by_difficulty: dict[str, dict[str, Any]] = {}
    for diff in ("easy", "medium", "hard"):
        group = by_diff_groups.get(diff)
        if not group:
            continue
        gn = len(group)
        _, g_pass_k = _compute_pass_k_map(group)
        by_difficulty[diff] = {
            "num_episodes": gn,
            "pass_1": g_pass_k.get("pass^1", 0.0),
            "pass_k": g_pass_k,
            "avg_reward": round(
                sum(float(t.verification.get("reward", 0.0)) for t in group) / gn, 4
            ),
            "avg_tool_calls": round(
                sum(int(t.metrics.get("num_tool_calls", len(t.tool_calls))) for t in group) / gn,
                2,
            ),
        }

    # Tool usage stats
    tool_total_calls: Counter[str] = Counter()
    tool_episode_hits: Counter[str] = Counter()
    for t in trajectories:
        seen_in_ep: set[str] = set()
        for rec in t.tool_calls:
            name = str(rec.get("tool_name", ""))
            if name:
                tool_total_calls[name] += 1
                seen_in_ep.add(name)
        for name in seen_in_ep:
            tool_episode_hits[name] += 1

    tool_names = list(ALL_TOOLS) + sorted(
        set(tool_total_calls.keys()) - set(ALL_TOOLS)
    )
    tool_usage: dict[str, dict[str, Any]] = {}
    for name in tool_names:
        tool_usage[name] = {
            "total_calls": int(tool_total_calls.get(name, 0)),
            "episode_usage_rate": round(tool_episode_hits.get(name, 0) / n, 4),
        }

    # Badcase attribution
    badcase_counts: Counter[str] = Counter()
    badcase_samples: dict[str, list[str]] = defaultdict(list)
    for t in trajectories:
        tags = t.verification.get("badcase_tags") or []
        for tag in tags:
            badcase_counts[tag] += 1
            if t.task_id not in badcase_samples[tag] and len(badcase_samples[tag]) < 5:
                badcase_samples[tag].append(t.task_id)

    badcase_attribution = [
        {
            "tag": tag,
            "count": int(cnt),
            "episode_rate": round(cnt / n, 4),
            "sample_task_ids": badcase_samples[tag],
        }
        for tag, cnt in badcase_counts.most_common()
    ]

    term_reasons = dict(
        Counter(str(t.metrics.get("terminated_reason", "unknown")) for t in trajectories).most_common()
    )

    first = trajectories[0]
    return {
        "run_id": first.run_id,
        "policy_name": first.policy_name,
        "model": first.model,
        "prompt_version": first.prompt_version,
        "num_episodes": n,
        "num_unique_tasks": len(unique_tasks),
        "max_trials": max_trials,
        "pass_1": pass_k.get("pass^1", 0.0),
        "pass_k": pass_k,
        "avg_reward": round(avg_reward, 4),
        "avg_tool_calls": round(avg_calls, 2),
        "avg_guardrail_interventions": round(avg_guardrails, 2),
        "avg_turns": round(avg_turns, 2),
        "avg_total_tokens": round(avg_tokens, 1),
        "avg_latency_ms": round(avg_latency, 1),
        "format_parse_rate": round(parse_rate, 4),
        "by_difficulty": by_difficulty,
        "tool_usage": tool_usage,
        "badcase_attribution": badcase_attribution,
        "terminated_reasons": term_reasons,
    }


def render_markdown_report(
    summary: dict[str, Any],
    title: str = "ShopSearch-Agent 评测与 Badcase 归因报告",
) -> str:
    """Render evaluation summary dict into a concise Chinese Markdown report."""
    lines: list[str] = [f"# {title}", ""]
    if summary.get("num_episodes", 0) == 0:
        lines.append("暂无评测轨迹数据。")
        return "\n".join(lines) + "\n"

    meta_parts = []
    if summary.get("policy_name"):
        meta_parts.append(f"策略: `{summary['policy_name']}`")
    if summary.get("model"):
        meta_parts.append(f"模型: `{summary['model']}`")
    if summary.get("prompt_version"):
        meta_parts.append(f"Prompt: `{summary['prompt_version']}`")
    if summary.get("run_id"):
        meta_parts.append(f"Run ID: `{summary['run_id']}`")
    if meta_parts:
        lines.append(" | ".join(meta_parts))
        lines.append("")

    # 1. Overview table
    lines.append("## 1. 总览指标")
    lines.append("")
    lines.append("| 指标 | 数值 |")
    lines.append("| :--- | ---: |")
    lines.append(f"| 评测轨迹数 / 独立题量 | {summary['num_episodes']} / {summary['num_unique_tasks']} |")
    for k_name, val in (summary.get("pass_k") or {}).items():
        lines.append(f"| {k_name} | {val * 100:.1f}% |")
    lines.append(f"| 平均 Reward | {summary['avg_reward']:.4f} |")
    lines.append(f"| JSON 格式解析率 | {summary['format_parse_rate'] * 100:.1f}% |")
    lines.append(f"| 平均工具调用次数 | {summary['avg_tool_calls']:.2f} |")
    if float(summary.get("avg_guardrail_interventions", 0.0)) > 0.0:
        lines.append(f"| 平均护栏干预次数 | {summary['avg_guardrail_interventions']:.2f} |")
    lines.append(f"| 平均对话轮数 | {summary['avg_turns']:.2f} |")
    lines.append(f"| 平均 Total Tokens | {summary['avg_total_tokens']:.1f} |")
    lines.append(f"| 平均端到端延迟 (ms) | {summary['avg_latency_ms']:.1f} |")
    lines.append("")

    # 2. Difficulty breakdown
    by_diff = summary.get("by_difficulty") or {}
    if by_diff:
        lines.append("## 2. 分难度拆解")
        lines.append("")
        k_keys = list((summary.get("pass_k") or {}).keys())
        header = "| 难度 | 轨迹数 | " + " | ".join(k_keys) + " | 平均 Reward | 平均工具调用 |"
        sep = "| :--- | ---: | " + " | ".join("---:" for _ in k_keys) + " | ---: | ---: |"
        lines.append(header)
        lines.append(sep)
        for diff in ("easy", "medium", "hard"):
            d = by_diff.get(diff)
            if not d:
                continue
            k_vals = [f"{d.get('pass_k', {}).get(k, 0.0) * 100:.1f}%" for k in k_keys]
            lines.append(
                f"| {diff} | {d['num_episodes']} | "
                + " | ".join(k_vals)
                + f" | {d['avg_reward']:.4f} | {d['avg_tool_calls']:.2f} |"
            )
        lines.append("")

    # 3. Tool usage coverage
    tool_usage = summary.get("tool_usage") or {}
    if tool_usage:
        lines.append("## 3. 工具调用覆盖率")
        lines.append("")
        lines.append("| 工具名称 | 总调用次数 | 轨迹覆盖率 |")
        lines.append("| :--- | ---: | ---: |")
        for name, info in tool_usage.items():
            lines.append(
                f"| `{name}` | {info['total_calls']} | {info['episode_usage_rate'] * 100:.1f}% |"
            )
        lines.append("")

    # 4. Badcase attribution
    badcases = summary.get("badcase_attribution") or []
    lines.append("## 4. Badcase 归因排行榜")
    lines.append("")
    if not badcases:
        lines.append("无 Badcase 记录，全部通过。")
    else:
        lines.append("| Badcase 标签 | 触发次数 | 占比 | 典型样本 Task ID |")
        lines.append("| :--- | ---: | ---: | :--- |")
        for item in badcases:
            samples = ", ".join(f"`{tid}`" for tid in item.get("sample_task_ids", []))
            lines.append(
                f"| `{item['tag']}` | {item['count']} | {item['episode_rate'] * 100:.1f}% | {samples} |"
            )
    lines.append("")

    term_reasons = summary.get("terminated_reasons") or {}
    if term_reasons:
        parts = [f"`{k}`: {v}" for k, v in term_reasons.items()]
        lines.append(f"**终止原因分布**：" + " / ".join(parts))
        lines.append("")

    return "\n".join(lines)


def export_rft_trajectories(
    trajectories: list[EpisodeTrajectory],
    out_path: str | Path,
    min_reward: float = 0.9,
    passed_only: bool = True,
) -> int:
    """Filter high-quality trajectories and export clean JSONL for SFT/RFT."""
    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    exported = 0
    with target.open("w", encoding="utf-8") as f:
        for traj in trajectories:
            passed = bool(traj.verification.get("passed", False))
            reward = float(traj.verification.get("reward", 0.0))
            if passed_only and not passed:
                continue
            if not traj.parse_ok:
                continue
            if reward < min_reward:
                continue
            record = {
                "task_id": traj.task_id,
                "difficulty": traj.difficulty,
                "reward": reward,
                "messages": traj.messages,
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            exported += 1
    return exported

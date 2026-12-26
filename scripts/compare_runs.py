"""Compare multiple ShopSearch-Agent evaluation runs side-by-side in Markdown."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def discover_summary_files(inputs: list[str]) -> list[Path]:
    """Expand files or directories into a deduplicated ordered list of summary.json paths."""
    found: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        p = Path(raw)
        if not p.exists():
            continue
        if p.is_file():
            resolved = p.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
            continue
        # Directory: check direct summary.json and child */summary.json
        direct = p / "summary.json"
        if direct.is_file():
            resolved = direct.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
        for child in sorted(p.glob("*/summary.json")):
            resolved = child.resolve()
            if resolved not in seen:
                seen.add(resolved)
                found.append(resolved)
    return found


def render_comparison_table(summaries: list[dict[str, Any]]) -> str:
    """Render loaded summary dicts into a Chinese Markdown ablation table."""
    if not summaries:
        return "未找到任何有效的 `summary.json` 评测汇总文件。\n"

    lines = [
        "| 策略 | 模型 | Prompt | `pass^1` | `pass^3` | Avg Reward | 解析率 | 平均工具调用 | 护栏干预 | 平均 Tokens | Top Badcase |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for s in summaries:
        policy = str(s.get("policy_name") or s.get("run_id") or "—")
        model = str(s.get("model") or "—")
        prompt = str(s.get("prompt_version") or "—")
        pass_k = s.get("pass_k") or {}
        p1 = pass_k.get("pass^1", s.get("pass_1"))
        p3 = pass_k.get("pass^3")
        p1_str = f"{float(p1) * 100:.1f}%" if p1 is not None else "—"
        p3_str = f"{float(p3) * 100:.1f}%" if p3 is not None else "—"
        reward_str = f"{float(s.get('avg_reward', 0.0)):.4f}"
        parse_str = f"{float(s.get('format_parse_rate', 0.0)) * 100:.1f}%"
        calls_str = f"{float(s.get('avg_tool_calls', 0.0)):.2f}"
        guard_str = f"{float(s.get('avg_guardrail_interventions', 0.0)):.2f}"
        tok_str = f"{float(s.get('avg_total_tokens', 0.0)):.1f}"
        badcases = s.get("badcase_attribution") or []
        if badcases:
            top = badcases[0]
            top_str = f"`{top['tag']}` ({top['count']})"
        else:
            top_str = "—"
        lines.append(
            f"| `{policy}` | `{model}` | `{prompt}` | {p1_str} | {p3_str} | {reward_str} | "
            f"{parse_str} | {calls_str} | {guard_str} | {tok_str} | {top_str} |"
        )
    return "\n".join(lines) + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare one or more ShopSearch-Agent summary.json evaluation outputs."
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="Paths to summary.json files or directories containing */summary.json.",
    )
    parser.add_argument(
        "--out",
        default="",
        help="Optional output path to save the rendered Markdown table.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    files = discover_summary_files(args.paths)
    summaries: list[dict[str, Any]] = []
    for path in files:
        with path.open("r", encoding="utf-8") as f:
            summaries.append(json.load(f))

    table = render_comparison_table(summaries)
    print(table, end="")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(table, encoding="utf-8")
        print(f"\n已保存对比表 -> {out_path}")


if __name__ == "__main__":
    main()

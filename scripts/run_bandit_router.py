"""Run Step 4 Contextual Bandit dynamic routing & Pareto frontier evaluation."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.eval.report import load_trajectories_jsonl
from shopsearch_agent.routing.bandit import (
    evaluate_routing_suite,
    render_pareto_html,
    render_pareto_markdown,
)


def _resolve_arm_path(raw: str) -> tuple[str, Path]:
    p = Path(raw)
    if p.is_dir():
        traj_path = p / "trajectories.jsonl"
        arm_name = p.name
    else:
        traj_path = p
        arm_name = p.parent.name if p.name == "trajectories.jsonl" else p.stem
    if not traj_path.is_file():
        raise FileNotFoundError(f"找不到轨迹文件: {traj_path}")
    return arm_name, traj_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate LinUCB Contextual Bandit routing & Pareto frontier across agent runs."
    )
    parser.add_argument(
        "--runs",
        nargs="+",
        required=True,
        help="Directories containing trajectories.jsonl or direct trajectories.jsonl file paths (>=2 arms).",
    )
    parser.add_argument(
        "--out-dir",
        required=True,
        help="Output directory for pareto_summary.json, pareto_report.md, pareto_chart.html, bandit_router.json.",
    )
    parser.add_argument(
        "--lambdas",
        default="0.0,0.05,0.10,0.20,0.35,0.50",
        help="Comma-separated token cost weights (per 10k tokens).",
    )
    parser.add_argument("--alpha", type=float, default=0.25, help="LinUCB exploration bonus weight.")
    parser.add_argument("--ridge", type=float, default=1.0, help="Ridge regularization strength.")
    parser.add_argument(
        "--latency-weight",
        type=float,
        default=0.0,
        help="Optional latency cost weight (per 10s end-to-end latency).",
    )
    parser.add_argument("--folds", type=int, default=5, help="Stratified K-fold count for CV routing.")
    parser.add_argument("--seeds", type=int, default=5, help="Random ordering seeds for online LinUCB.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    arm_trajs = {}
    for raw in args.runs:
        arm_name, traj_path = _resolve_arm_path(raw)
        if arm_name in arm_trajs:
            arm_name = f"{arm_name}_{len(arm_trajs)}"
        arm_trajs[arm_name] = load_trajectories_jsonl(traj_path)

    lambdas = [float(x.strip()) for x in args.lambdas.split(",") if x.strip()]
    suite = evaluate_routing_suite(
        arm_trajectories=arm_trajs,
        lambdas=lambdas,
        alpha=args.alpha,
        ridge=args.ridge,
        latency_weight=args.latency_weight,
        num_folds=args.folds,
        num_seeds=args.seeds,
        seed=args.seed,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    fitted_router = suite.pop("fitted_router")
    (out_dir / "bandit_router.json").write_text(
        json.dumps(fitted_router, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "pareto_summary.json").write_text(
        json.dumps(suite, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    md_report = render_pareto_markdown(suite)
    (out_dir / "pareto_report.md").write_text(md_report, encoding="utf-8")

    html_chart = render_pareto_html(suite)
    (out_dir / "pareto_chart.html").write_text(html_chart, encoding="utf-8")

    print(md_report)
    print(f"已保存 Step 4 帕累托分析产物 -> {out_dir}")


if __name__ == "__main__":
    main()

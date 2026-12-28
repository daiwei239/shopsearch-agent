"""Offline unit tests for Step 4 Contextual Bandit dynamic router & Pareto frontier."""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.agent.runner import EpisodeTrajectory
from shopsearch_agent.routing import (
    FEATURE_NAMES,
    LinUCBRouter,
    compute_pareto_frontier,
    evaluate_routing_suite,
    extract_query_features,
    heuristic_complexity_score,
    render_pareto_html,
    render_pareto_markdown,
)


def _make_traj(
    policy_name: str,
    task_id: str,
    difficulty: str,
    query: str,
    passed: bool,
    reward: float,
    tokens: int,
    latency_ms: float,
    calls: int,
    trial_idx: int = 0,
) -> EpisodeTrajectory:
    return EpisodeTrajectory(
        run_id="test_run",
        policy_name=policy_name,
        model="mock",
        prompt_version="v1",
        trial_idx=trial_idx,
        task_id=task_id,
        split="eval",
        difficulty=difficulty,
        user_id="U001",
        query=query,
        messages=[],
        tool_calls=[{"tool_name": "search_products"}] * calls,
        retrieved_product_ids=[],
        retrieved_note_ids=[],
        recommendation={},
        parse_ok=True,
        parse_error="",
        verification={"passed": passed, "reward": reward, "badcase_tags": []},
        metrics={
            "num_turns": calls,
            "num_tool_calls": calls,
            "total_tokens": tokens,
            "latency_ms": latency_ms,
        },
    )


class TestBanditRouter(unittest.TestCase):
    def test_query_features_observable_and_bounded(self) -> None:
        q_easy = "帮我在「护肤」里挑1件带「温和」标签且有货的商品，评分≥4.5，到手价控制在¥200以内。"
        q_med = "帮我在「咖啡茶饮」搭配购买2件商品，一定要结合社区笔记帮我避开踩雷差评款，并附上你核查过的笔记ID（请尽量用上最合适的优惠券凑单）。"
        q_hard = "我是用户 U005。帮我跨品类组合挑选各1件「护肤」和「户外露营」商品，按我平时的偏好习惯并务必避开我之前踩雷/忌口的标签（请先查我的画像）。同时查阅社区笔记避开翻车雷品并引用笔记ID，叠加最合适的优惠券后总实付必须≤¥500。"

        f_easy = extract_query_features(q_easy)
        f_med = extract_query_features(q_med)
        f_hard = extract_query_features(q_hard)

        self.assertEqual(len(f_easy), len(FEATURE_NAMES))
        self.assertEqual(f_easy[0], 1.0)
        for vec in (f_easy, f_med, f_hard):
            self.assertTrue(all(0.0 <= v <= 1.0 for v in vec))

        s_easy = heuristic_complexity_score(q_easy)
        s_med = heuristic_complexity_score(q_med)
        s_hard = heuristic_complexity_score(q_hard)
        self.assertLess(s_easy, s_med)
        self.assertLess(s_med, s_hard)

    def test_linucb_learns_contextual_policy_and_roundtrips_json(self) -> None:
        rng = random.Random(42)
        router = LinUCBRouter(arm_names=["cheap", "strong"], dim=3, alpha=0.2, ridge=1.0)
        # x = [1, 0, is_hard]; cheap wins on easy (1.0 vs 0.2), strong wins on hard (1.0 vs 0.1)
        for _ in range(80):
            is_hard = 1.0 if rng.random() < 0.5 else 0.0
            x = [1.0, 0.0, is_hard]
            arm = router.select_arm(x, use_ucb=True)
            if arm == "cheap":
                u = 0.1 if is_hard > 0.5 else 1.0
            else:
                u = 1.0 if is_hard > 0.5 else 0.2
            router.update(arm, x, u)

        self.assertEqual(router.select_arm([1.0, 0.0, 0.0], use_ucb=False), "cheap")
        self.assertEqual(router.select_arm([1.0, 0.0, 1.0], use_ucb=False), "strong")

        with tempfile.TemporaryDirectory() as tmp:
            save_path = Path(tmp) / "router.json"
            router.save_json(save_path)
            loaded = LinUCBRouter.load_json(save_path)
            self.assertEqual(loaded.select_arm([1.0, 0.0, 0.0], use_ucb=False), "cheap")
            self.assertEqual(loaded.select_arm([1.0, 0.0, 1.0], use_ucb=False), "strong")
            self.assertEqual(loaded.counts, router.counts)

    def test_pareto_frontier_filters_dominated_points(self) -> None:
        pts = [
            {"name": "A", "pass_1": 0.4, "avg_total_tokens": 5000},
            {"name": "B_dom", "pass_1": 0.4, "avg_total_tokens": 8000},
            {"name": "C", "pass_1": 0.7, "avg_total_tokens": 12000},
            {"name": "D_dom", "pass_1": 0.5, "avg_total_tokens": 13000},
            {"name": "E", "pass_1": 0.8, "avg_total_tokens": 20000},
        ]
        frontier = compute_pareto_frontier(pts, quality_key="pass_1", cost_key="avg_total_tokens")
        names = [p["name"] for p in frontier]
        self.assertEqual(names, ["A", "C", "E"])
        self.assertFalse(pts[1]["is_pareto"])
        self.assertFalse(pts[3]["is_pareto"])

    def test_evaluate_routing_suite_and_cli_end_to_end(self) -> None:
        easy_q = "帮我在「护肤」挑1件有货商品，预算¥200以内。"
        hard_q = "我是用户 U003。跨品类组合挑选「护肤」和「数码配件」，先查画像避开忌口并查社区笔记避坑，用优惠券凑单≤¥400。"

        cheap_trajs = []
        strong_trajs = []
        # 20 easy tasks: both succeed, cheap uses 4k tokens vs strong 20k tokens
        for i in range(20):
            tid = f"E{i:02d}"
            cheap_trajs.append(_make_traj("cheap", tid, "easy", easy_q, True, 1.0, 4000, 1500, 3))
            strong_trajs.append(_make_traj("strong", tid, "easy", easy_q, True, 1.0, 20000, 9000, 6))
        # 20 hard tasks: cheap fails (reward 0.2), strong succeeds (reward 1.0)
        for i in range(20):
            tid = f"H{i:02d}"
            cheap_trajs.append(_make_traj("cheap", tid, "hard", hard_q, False, 0.2, 8000, 3000, 4))
            strong_trajs.append(_make_traj("strong", tid, "hard", hard_q, True, 1.0, 22000, 11000, 8))

        suite = evaluate_routing_suite(
            {"cheap": cheap_trajs, "strong": strong_trajs},
            lambdas=[0.0, 0.15, 0.30],
            num_folds=4,
            num_seeds=3,
            seed=7,
        )
        self.assertEqual(suite["num_shared_tasks"], 40)
        cv_mid = next(p for p in suite["points"] if p["name"] == "contextual_cv(λ=0.15)")
        # Contextual router should keep 100% pass^1 while saving ~38% tokens vs always-strong!
        self.assertAlmostEqual(cv_mid["pass_1"], 1.0, places=3)
        self.assertLess(cv_mid["avg_total_tokens"], 15000.0)
        self.assertGreater(cv_mid["avg_utility"], 1.0 - 0.15 * 2.1)

        md = render_pareto_markdown(suite)
        html_doc = render_pareto_html(suite)
        self.assertIn("帕累托前沿报告", md)
        self.assertIn("contextual_cv(λ=0.15)", md)
        self.assertIn("<svg", html_doc)
        self.assertIn("polyline", html_doc)

        # CLI smoke test
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            d_cheap = troot / "cheap"
            d_strong = troot / "strong"
            out_dir = troot / "out"
            d_cheap.mkdir()
            d_strong.mkdir()
            (d_cheap / "trajectories.jsonl").write_text(
                "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in cheap_trajs),
                encoding="utf-8",
            )
            (d_strong / "trajectories.jsonl").write_text(
                "\n".join(json.dumps(t.to_dict(), ensure_ascii=False) for t in strong_trajs),
                encoding="utf-8",
            )
            res = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "run_bandit_router.py"),
                    "--runs",
                    str(d_cheap),
                    str(d_strong),
                    "--out-dir",
                    str(out_dir),
                    "--lambdas",
                    "0.0,0.15",
                    "--folds",
                    "4",
                    "--seeds",
                    "2",
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=True,
            )
            self.assertEqual(res.returncode, 0)
            for fname in ("pareto_summary.json", "pareto_report.md", "pareto_chart.html", "bandit_router.json"):
                self.assertTrue((out_dir / fname).is_file(), f"Missing {fname}")


if __name__ == "__main__":
    unittest.main()

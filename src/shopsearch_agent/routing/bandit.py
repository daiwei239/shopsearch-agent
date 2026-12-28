"""Zero-dependency pure-Python LinUCB Contextual Bandit router & Pareto evaluator."""

from __future__ import annotations

import html
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from shopsearch_agent.agent.runner import EpisodeTrajectory

from .features import FEATURE_NAMES, extract_query_features, heuristic_complexity_score


def _identity(dim: int, scale: float = 1.0) -> list[list[float]]:
    return [[scale if i == j else 0.0 for j in range(dim)] for i in range(dim)]


def _dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def _mat_vec(mat: list[list[float]], vec: list[float]) -> list[float]:
    return [_dot(row, vec) for row in mat]


def _outer_add(mat: list[list[float]], vec: list[float]) -> None:
    dim = len(vec)
    for i in range(dim):
        vi = vec[i]
        row = mat[i]
        for j in range(dim):
            row[j] += vi * vec[j]


def _invert_matrix(mat: list[list[float]]) -> list[list[float]]:
    """Invert a small square matrix via Gauss-Jordan elimination with partial pivoting."""
    n = len(mat)
    aug = [list(mat[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]

    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Matrix is singular or nearly singular and cannot be inverted.")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]

        pivot = aug[col][col]
        inv_pivot = 1.0 / pivot
        row_col = aug[col]
        for j in range(2 * n):
            row_col[j] *= inv_pivot

        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor == 0.0:
                continue
            row_r = aug[r]
            for j in range(2 * n):
                row_r[j] -= factor * row_col[j]

    return [row[n:] for row in aug]


def compute_utility(
    reward: float,
    total_tokens: float,
    latency_ms: float,
    token_weight: float = 0.10,
    latency_weight: float = 0.0,
) -> float:
    """Scalarized ROI utility trading off verifier reward vs token/latency cost."""
    return (
        float(reward)
        - float(token_weight) * (float(total_tokens) / 10000.0)
        - float(latency_weight) * (float(latency_ms) / 10000.0)
    )


class LinUCBRouter:
    """Disjoint LinUCB contextual bandit over named agent policy arms."""

    def __init__(
        self,
        arm_names: list[str],
        dim: int = len(FEATURE_NAMES),
        alpha: float = 0.25,
        ridge: float = 1.0,
    ) -> None:
        if not arm_names:
            raise ValueError("arm_names must be non-empty")
        if dim <= 0:
            raise ValueError("dim must be positive")
        if ridge <= 0:
            raise ValueError("ridge must be > 0")
        self.arm_names = list(arm_names)
        self.dim = int(dim)
        self.alpha = float(alpha)
        self.ridge = float(ridge)
        self.A: dict[str, list[list[float]]] = {
            arm: _identity(self.dim, self.ridge) for arm in self.arm_names
        }
        self.b: dict[str, list[float]] = {arm: [0.0] * self.dim for arm in self.arm_names}
        self.counts: dict[str, int] = {arm: 0 for arm in self.arm_names}
        self._a_inv_cache: dict[str, list[list[float]]] = {
            arm: _identity(self.dim, 1.0 / self.ridge) for arm in self.arm_names
        }

    def _get_inv(self, arm: str) -> list[list[float]]:
        if arm not in self._a_inv_cache:
            self._a_inv_cache[arm] = _invert_matrix(self.A[arm])
        return self._a_inv_cache[arm]

    def score_arms(self, x: list[float], use_ucb: bool = True) -> dict[str, float]:
        if len(x) != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {len(x)}")
        scores: dict[str, float] = {}
        for arm in self.arm_names:
            a_inv = self._get_inv(arm)
            theta = _mat_vec(a_inv, self.b[arm])
            mean = _dot(theta, x)
            if use_ucb and self.alpha > 0.0:
                ax = _mat_vec(a_inv, x)
                quad = max(0.0, _dot(x, ax))
                bonus = self.alpha * math.sqrt(quad)
            else:
                bonus = 0.0
            scores[arm] = mean + bonus
        return scores

    def select_arm(self, x: list[float], use_ucb: bool = True) -> str:
        scores = self.score_arms(x, use_ucb=use_ucb)
        return max(self.arm_names, key=lambda arm: scores[arm])

    def update(self, arm: str, x: list[float], utility: float) -> None:
        if arm not in self.A:
            raise KeyError(f"Unknown arm: {arm}")
        if len(x) != self.dim:
            raise ValueError(f"Expected feature dim {self.dim}, got {len(x)}")
        _outer_add(self.A[arm], x)
        b_vec = self.b[arm]
        u = float(utility)
        for i in range(self.dim):
            b_vec[i] += u * x[i]
        self.counts[arm] += 1
        self._a_inv_cache.pop(arm, None)

    def to_dict(self) -> dict[str, Any]:
        return {
            "arm_names": list(self.arm_names),
            "feature_names": list(FEATURE_NAMES),
            "dim": self.dim,
            "alpha": self.alpha,
            "ridge": self.ridge,
            "counts": dict(self.counts),
            "A": self.A,
            "b": self.b,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "LinUCBRouter":
        router = cls(
            arm_names=list(data["arm_names"]),
            dim=int(data["dim"]),
            alpha=float(data.get("alpha", 0.25)),
            ridge=float(data.get("ridge", 1.0)),
        )
        router.counts = {k: int(v) for k, v in data["counts"].items()}
        router.A = {k: [[float(v) for v in row] for row in mat] for k, mat in data["A"].items()}
        router.b = {k: [float(v) for v in vec] for k, vec in data["b"].items()}
        router._a_inv_cache = {}
        return router

    def save_json(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load_json(cls, path: str | Path) -> "LinUCBRouter":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.from_dict(data)


def align_arm_trajectories(
    arm_trajectories: dict[str, list[EpisodeTrajectory]],
) -> tuple[list[str], dict[str, dict[str, EpisodeTrajectory]]]:
    """Deduplicate per-task trajectories and intersect task IDs across all arms."""
    if len(arm_trajectories) < 2:
        raise ValueError("Dynamic routing requires at least 2 distinct policy arms.")

    by_arm: dict[str, dict[str, EpisodeTrajectory]] = {}
    for arm, trajs in arm_trajectories.items():
        dedup: dict[str, EpisodeTrajectory] = {}
        for t in sorted(trajs, key=lambda item: (item.task_id, item.trial_idx)):
            if t.task_id not in dedup:
                dedup[t.task_id] = t
        by_arm[arm] = dedup

    shared_sets = [set(d.keys()) for d in by_arm.values()]
    shared_ids = sorted(set.intersection(*shared_sets)) if shared_sets else []
    if not shared_ids:
        raise ValueError("No overlapping task_ids found across the supplied policy arms.")
    return shared_ids, by_arm


def _summarize_routed_outcomes(
    selected: list[tuple[str, EpisodeTrajectory]],
    arm_names: list[str],
    token_weight: float,
    latency_weight: float,
) -> dict[str, Any]:
    n = len(selected)
    if n == 0:
        return {
            "num_episodes": 0,
            "pass_1": 0.0,
            "avg_reward": 0.0,
            "avg_total_tokens": 0.0,
            "avg_latency_ms": 0.0,
            "avg_tool_calls": 0.0,
            "avg_utility": 0.0,
            "arm_share": {a: 0.0 for a in arm_names},
            "arm_share_by_difficulty": {},
            "by_difficulty": {},
        }

    passes = 0
    reward_sum = 0.0
    tok_sum = 0.0
    lat_sum = 0.0
    call_sum = 0.0
    util_sum = 0.0
    arm_counts: Counter[str] = Counter()
    diff_groups: dict[str, list[tuple[str, EpisodeTrajectory]]] = defaultdict(list)

    for arm, t in selected:
        passed = bool(t.verification.get("passed", False))
        reward = float(t.verification.get("reward", 0.0))
        tokens = float(t.metrics.get("total_tokens", 0.0))
        latency = float(t.metrics.get("latency_ms", 0.0))
        calls = float(t.metrics.get("num_tool_calls", len(t.tool_calls)))
        passes += 1 if passed else 0
        reward_sum += reward
        tok_sum += tokens
        lat_sum += latency
        call_sum += calls
        util_sum += compute_utility(reward, tokens, latency, token_weight, latency_weight)
        arm_counts[arm] += 1
        diff_groups[t.difficulty].append((arm, t))

    arm_share = {a: round(arm_counts.get(a, 0) / n, 4) for a in arm_names}
    arm_share_by_diff: dict[str, dict[str, float]] = {}
    by_diff: dict[str, dict[str, float]] = {}
    for diff in ("easy", "medium", "hard"):
        grp = diff_groups.get(diff)
        if not grp:
            continue
        gn = len(grp)
        dc = Counter(a for a, _ in grp)
        arm_share_by_diff[diff] = {a: round(dc.get(a, 0) / gn, 4) for a in arm_names}
        by_diff[diff] = {
            "num_episodes": gn,
            "pass_1": round(sum(1 for _, t in grp if t.verification.get("passed", False)) / gn, 4),
            "avg_reward": round(sum(float(t.verification.get("reward", 0.0)) for _, t in grp) / gn, 4),
            "avg_total_tokens": round(sum(float(t.metrics.get("total_tokens", 0.0)) for _, t in grp) / gn, 1),
        }

    return {
        "num_episodes": n,
        "pass_1": round(passes / n, 4),
        "avg_reward": round(reward_sum / n, 4),
        "avg_total_tokens": round(tok_sum / n, 1),
        "avg_latency_ms": round(lat_sum / n, 1),
        "avg_tool_calls": round(call_sum / n, 2),
        "avg_utility": round(util_sum / n, 4),
        "arm_share": arm_share,
        "arm_share_by_difficulty": arm_share_by_diff,
        "by_difficulty": by_diff,
    }


def _average_summaries(items: list[dict[str, Any]], arm_names: list[str]) -> dict[str, Any]:
    m = len(items)
    if m == 1:
        return items[0]
    avg = {
        "num_episodes": items[0]["num_episodes"],
        "pass_1": round(sum(x["pass_1"] for x in items) / m, 4),
        "avg_reward": round(sum(x["avg_reward"] for x in items) / m, 4),
        "avg_total_tokens": round(sum(x["avg_total_tokens"] for x in items) / m, 1),
        "avg_latency_ms": round(sum(x["avg_latency_ms"] for x in items) / m, 1),
        "avg_tool_calls": round(sum(x["avg_tool_calls"] for x in items) / m, 2),
        "avg_utility": round(sum(x["avg_utility"] for x in items) / m, 4),
        "arm_share": {a: round(sum(x["arm_share"].get(a, 0.0) for x in items) / m, 4) for a in arm_names},
        "arm_share_by_difficulty": {},
        "by_difficulty": {},
    }
    diffs = sorted({d for x in items for d in x.get("by_difficulty", {})})
    for d in diffs:
        d_items = [x for x in items if d in x.get("by_difficulty", {})]
        dm = len(d_items)
        avg["by_difficulty"][d] = {
            "num_episodes": d_items[0]["by_difficulty"][d]["num_episodes"],
            "pass_1": round(sum(x["by_difficulty"][d]["pass_1"] for x in d_items) / dm, 4),
            "avg_reward": round(sum(x["by_difficulty"][d]["avg_reward"] for x in d_items) / dm, 4),
            "avg_total_tokens": round(sum(x["by_difficulty"][d]["avg_total_tokens"] for x in d_items) / dm, 1),
        }
        avg["arm_share_by_difficulty"][d] = {
            a: round(sum(x["arm_share_by_difficulty"][d].get(a, 0.0) for x in d_items) / dm, 4)
            for a in arm_names
        }
    return avg


def _stratified_folds(
    task_ids: list[str],
    ref_trajs: dict[str, EpisodeTrajectory],
    num_folds: int,
    seed: int,
) -> list[list[str]]:
    rng = random.Random(seed)
    by_diff: dict[str, list[str]] = defaultdict(list)
    for tid in task_ids:
        by_diff[ref_trajs[tid].difficulty].append(tid)
    k = max(2, min(num_folds, len(task_ids)))
    folds: list[list[str]] = [[] for _ in range(k)]
    cursor = 0
    for diff in sorted(by_diff):
        grp = list(by_diff[diff])
        rng.shuffle(grp)
        for tid in grp:
            folds[cursor % k].append(tid)
            cursor += 1
    return folds


def compute_pareto_frontier(
    points: list[dict[str, Any]],
    quality_key: str = "pass_1",
    cost_key: str = "avg_total_tokens",
    flag_key: str = "is_pareto",
) -> list[dict[str, Any]]:
    """Mark non-dominated points (higher quality, lower cost) and return them sorted by cost."""
    n = len(points)
    frontier: list[dict[str, Any]] = []
    for i in range(n):
        qi = float(points[i].get(quality_key, 0.0))
        ci = float(points[i].get(cost_key, 0.0))
        dominated = False
        for j in range(n):
            if i == j:
                continue
            qj = float(points[j].get(quality_key, 0.0))
            cj = float(points[j].get(cost_key, 0.0))
            if qj >= qi - 1e-12 and cj <= ci + 1e-9 and (qj > qi + 1e-12 or cj < ci - 1e-9):
                dominated = True
                break
        is_nd = not dominated
        points[i][flag_key] = is_nd
        if is_nd:
            frontier.append(points[i])
    frontier.sort(key=lambda p: (float(p.get(cost_key, 0.0)), -float(p.get(quality_key, 0.0))))
    return frontier


def evaluate_routing_suite(
    arm_trajectories: dict[str, list[EpisodeTrajectory]],
    lambdas: list[float] | None = None,
    alpha: float = 0.25,
    ridge: float = 1.0,
    latency_weight: float = 0.0,
    num_folds: int = 5,
    num_seeds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run full static vs rule vs LinUCB vs K-fold contextual vs oracle routing evaluation."""
    shared_ids, by_arm = align_arm_trajectories(arm_trajectories)
    arm_names = list(arm_trajectories.keys())
    lambda_list = list(lambdas) if lambdas else [0.0, 0.05, 0.10, 0.20, 0.35, 0.50]

    # Precompute strictly query-only features per task
    ref_arm = arm_names[0]
    features: dict[str, list[float]] = {
        tid: extract_query_features(by_arm[ref_arm][tid].query) for tid in shared_ids
    }
    complexity: dict[str, float] = {
        tid: heuristic_complexity_score(by_arm[ref_arm][tid].query) for tid in shared_ids
    }

    points: list[dict[str, Any]] = []

    # 1. Static single-arm baselines
    static_stats: dict[str, dict[str, Any]] = {}
    for arm in arm_names:
        selected = [(arm, by_arm[arm][tid]) for tid in shared_ids]
        summary = _summarize_routed_outcomes(selected, arm_names, 0.0, latency_weight)
        static_stats[arm] = summary
        points.append(
            {
                "name": f"static:{arm}",
                "kind": "static",
                "lambda_tok": None,
                **summary,
            }
        )

    cheapest_arm = min(arm_names, key=lambda a: static_stats[a]["avg_total_tokens"])
    strongest_arm = max(
        arm_names,
        key=lambda a: (static_stats[a]["avg_reward"], static_stats[a]["pass_1"]),
    )
    mid_arm = strongest_arm
    if len(arm_names) >= 3:
        by_tok = sorted(arm_names, key=lambda a: static_stats[a]["avg_total_tokens"])
        mid_arm = by_tok[len(by_tok) // 2]

    # 2. Interpretable rule router (observable query cues only)
    rule_selected: list[tuple[str, EpisodeTrajectory]] = []
    for tid in shared_ids:
        score = complexity[tid]
        if score <= 1.2:
            chosen = cheapest_arm
        elif score >= 3.0 or len(arm_names) == 2:
            chosen = strongest_arm
        else:
            chosen = mid_arm
        rule_selected.append((chosen, by_arm[chosen][tid]))
    rule_summary = _summarize_routed_outcomes(rule_selected, arm_names, 0.10, latency_weight)
    points.append(
        {
            "name": "rule_router",
            "kind": "rule",
            "lambda_tok": None,
            **rule_summary,
        }
    )

    # 3. Online LinUCB (prequential evaluation averaged across `num_seeds` task orderings)
    for lam in lambda_list:
        seed_summaries: list[dict[str, Any]] = []
        for s_idx in range(max(1, num_seeds)):
            rng = random.Random(seed + s_idx * 17)
            order = list(shared_ids)
            rng.shuffle(order)
            router = LinUCBRouter(arm_names=arm_names, dim=len(FEATURE_NAMES), alpha=alpha, ridge=ridge)
            selected: list[tuple[str, EpisodeTrajectory]] = []
            for tid in order:
                x = features[tid]
                arm = router.select_arm(x, use_ucb=True)
                traj = by_arm[arm][tid]
                util = compute_utility(
                    float(traj.verification.get("reward", 0.0)),
                    float(traj.metrics.get("total_tokens", 0.0)),
                    float(traj.metrics.get("latency_ms", 0.0)),
                    token_weight=lam,
                    latency_weight=latency_weight,
                )
                router.update(arm, x, util)
                selected.append((arm, traj))
            seed_summaries.append(_summarize_routed_outcomes(selected, arm_names, lam, latency_weight))
        avg_online = _average_summaries(seed_summaries, arm_names)
        points.append(
            {
                "name": f"linucb_online(λ={lam:.2f})",
                "kind": "linucb_online",
                "lambda_tok": lam,
                **avg_online,
            }
        )

    # 4. Stratified K-Fold Contextual Router (offline full-information ridge regression per arm)
    folds = _stratified_folds(shared_ids, by_arm[ref_arm], num_folds, seed)
    for lam in lambda_list:
        oof_selected: list[tuple[str, EpisodeTrajectory]] = []
        for fold_idx in range(len(folds)):
            val_set = set(folds[fold_idx])
            router = LinUCBRouter(arm_names=arm_names, dim=len(FEATURE_NAMES), alpha=0.0, ridge=ridge)
            for tid in shared_ids:
                if tid in val_set:
                    continue
                x = features[tid]
                for arm in arm_names:
                    traj = by_arm[arm][tid]
                    util = compute_utility(
                        float(traj.verification.get("reward", 0.0)),
                        float(traj.metrics.get("total_tokens", 0.0)),
                        float(traj.metrics.get("latency_ms", 0.0)),
                        token_weight=lam,
                        latency_weight=latency_weight,
                    )
                    router.update(arm, x, util)
            for tid in folds[fold_idx]:
                arm = router.select_arm(features[tid], use_ucb=False)
                oof_selected.append((arm, by_arm[arm][tid]))
        cv_summary = _summarize_routed_outcomes(oof_selected, arm_names, lam, latency_weight)
        points.append(
            {
                "name": f"contextual_cv(λ={lam:.2f})",
                "kind": "contextual_cv",
                "lambda_tok": lam,
                **cv_summary,
            }
        )

    # 5. Oracle per-task upper bound (evaluated at balanced lambda=0.10 and quality-only lambda=0.0)
    oracle_points: list[dict[str, Any]] = []
    for lam in (0.0, 0.10):
        oracle_sel: list[tuple[str, EpisodeTrajectory]] = []
        for tid in shared_ids:
            best_arm = max(
                arm_names,
                key=lambda a: compute_utility(
                    float(by_arm[a][tid].verification.get("reward", 0.0)),
                    float(by_arm[a][tid].metrics.get("total_tokens", 0.0)),
                    float(by_arm[a][tid].metrics.get("latency_ms", 0.0)),
                    token_weight=lam,
                    latency_weight=latency_weight,
                ),
            )
            oracle_sel.append((best_arm, by_arm[best_arm][tid]))
        o_summary = _summarize_routed_outcomes(oracle_sel, arm_names, lam, latency_weight)
        oracle_points.append(
            {
                "name": f"oracle(λ={lam:.2f})",
                "kind": "oracle",
                "lambda_tok": lam,
                **o_summary,
            }
        )

    # Compute Pareto frontier on deployable (non-oracle) policies
    compute_pareto_frontier(points, quality_key="pass_1", cost_key="avg_total_tokens", flag_key="is_pareto_pass1")
    compute_pareto_frontier(points, quality_key="avg_reward", cost_key="avg_total_tokens", flag_key="is_pareto_reward")

    # Fit final deployable LinUCB router across all aligned tasks at balanced lambda (0.10 if present)
    balanced_lam = 0.10 if 0.10 in lambda_list else lambda_list[len(lambda_list) // 2]
    final_router = LinUCBRouter(arm_names=arm_names, dim=len(FEATURE_NAMES), alpha=alpha, ridge=ridge)
    for tid in shared_ids:
        x = features[tid]
        for arm in arm_names:
            traj = by_arm[arm][tid]
            util = compute_utility(
                float(traj.verification.get("reward", 0.0)),
                float(traj.metrics.get("total_tokens", 0.0)),
                float(traj.metrics.get("latency_ms", 0.0)),
                token_weight=balanced_lam,
                latency_weight=latency_weight,
            )
            final_router.update(arm, x, util)

    # Pick a recommended balanced contextual point for the difficulty share table & ROI summary
    cv_points = [p for p in points if p["kind"] == "contextual_cv"]
    best_balanced = min(
        cv_points,
        key=lambda p: abs(float(p["lambda_tok"]) - balanced_lam),
    ) if cv_points else points[0]

    strongest_stats = static_stats[strongest_arm]
    tok_base = max(1.0, float(strongest_stats["avg_total_tokens"]))
    lat_base = max(1.0, float(strongest_stats["avg_latency_ms"]))
    roi_summary = {
        "reference_arm": strongest_arm,
        "cheapest_arm": cheapest_arm,
        "balanced_router": best_balanced["name"],
        "token_saved_pct": round((1.0 - float(best_balanced["avg_total_tokens"]) / tok_base) * 100.0, 1),
        "latency_saved_pct": round((1.0 - float(best_balanced["avg_latency_ms"]) / lat_base) * 100.0, 1),
        "pass1_delta_pp": round((float(best_balanced["pass_1"]) - float(strongest_stats["pass_1"])) * 100.0, 1),
        "reward_delta": round(float(best_balanced["avg_reward"]) - float(strongest_stats["avg_reward"]), 4),
    }

    return {
        "num_shared_tasks": len(shared_ids),
        "arm_names": arm_names,
        "feature_names": list(FEATURE_NAMES),
        "lambdas": lambda_list,
        "balanced_lambda": balanced_lam,
        "alpha": alpha,
        "ridge": ridge,
        "latency_weight": latency_weight,
        "num_folds": len(folds),
        "num_seeds": num_seeds,
        "points": points,
        "oracle_points": oracle_points,
        "roi_summary": roi_summary,
        "best_balanced_point": best_balanced,
        "fitted_router": final_router.to_dict(),
    }


def _fmt_arm_share(share: dict[str, float]) -> str:
    parts = [f"{arm}:{pct * 100:.0f}%" for arm, pct in share.items() if pct > 0]
    return " / ".join(parts) if parts else "—"


def render_pareto_markdown(suite: dict[str, Any]) -> str:
    """Render routing evaluation & Pareto frontier results as Chinese Markdown."""
    lines: list[str] = [
        "# ShopSearch-Agent Step 4：Contextual Bandit 动态路由与帕累托前沿报告",
        "",
        f"- 对齐评测题量：**{suite['num_shared_tasks']}** 题 | 候选策略 Arm：{', '.join(f'`{a}`' for a in suite['arm_names'])}",
        f"- 可观测特征维度：**{len(suite['feature_names'])}** 维（纯 query 文本特征，严禁读取隐藏 `difficulty`/`constraints`）",
        f"- 超参：`alpha={suite['alpha']}`, `ridge={suite['ridge']}`, `folds={suite['num_folds']}`, `online_seeds={suite['num_seeds']}`, `latency_weight={suite['latency_weight']}`",
        "",
        "## 1. 静态策略 vs 规则路由 vs Contextual Bandit vs Oracle 对比表",
        "",
        "| 策略 | `pass^1` | Avg Reward | Avg Tokens | Avg Latency (ms) | Avg Calls | Pareto (`pass^1`) | Pareto (Reward) | Arm 分配比例 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :--- |",
    ]
    for p in suite["points"]:
        p_flag = "✅" if p.get("is_pareto_pass1") else "—"
        r_flag = "✅" if p.get("is_pareto_reward") else "—"
        lines.append(
            f"| `{p['name']}` | {p['pass_1'] * 100:.1f}% | {p['avg_reward']:.4f} | "
            f"{p['avg_total_tokens']:.1f} | {p['avg_latency_ms']:.1f} | {p['avg_tool_calls']:.2f} | "
            f"{p_flag} | {r_flag} | {_fmt_arm_share(p.get('arm_share', {}))} |"
        )
    for op in suite.get("oracle_points", []):
        lines.append(
            f"| `{op['name']}` *(上限参考)* | {op['pass_1'] * 100:.1f}% | {op['avg_reward']:.4f} | "
            f"{op['avg_total_tokens']:.1f} | {op['avg_latency_ms']:.1f} | {op['avg_tool_calls']:.2f} | "
            f"— | — | {_fmt_arm_share(op.get('arm_share', {}))} |"
        )

    best = suite.get("best_balanced_point") or {}
    diff_share = best.get("arm_share_by_difficulty") or {}
    diff_stats = best.get("by_difficulty") or {}
    if diff_share:
        lines.extend(
            [
                "",
                f"## 2. 均衡路由器 `{best['name']}` 分难度分配拆解",
                "",
                "| 难度 | 题量 | `pass^1` | Avg Reward | Avg Tokens | Arm 路由比例 |",
                "| :--- | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for d in ("easy", "medium", "hard"):
            if d not in diff_stats:
                continue
            ds = diff_stats[d]
            lines.append(
                f"| `{d}` | {ds['num_episodes']} | {ds['pass_1'] * 100:.1f}% | "
                f"{ds['avg_reward']:.4f} | {ds['avg_total_tokens']:.1f} | {_fmt_arm_share(diff_share.get(d, {}))} |"
            )

    roi = suite.get("roi_summary") or {}
    if roi:
        lines.extend(
            [
                "",
                "## 3. ROI 成本收益摘要",
                "",
                f"- 对比最强单策略 `{roi['reference_arm']}`，均衡路由器 `{roi['balanced_router']}`：",
                f"  - Token 变化：**{-roi['token_saved_pct']:+.1f}%**（节省 **{roi['token_saved_pct']:.1f}%**）",
                f"  - 端到端延迟变化：**{-roi['latency_saved_pct']:+.1f}%**（节省 **{roi['latency_saved_pct']:.1f}%**）",
                f"  - `pass^1` 变化：**{roi['pass1_delta_pp']:+.1f}pp** | Avg Reward 变化：**{roi['reward_delta']:+.4f}**",
                "",
            ]
        )
    return "\n".join(lines)


def render_pareto_html(suite: dict[str, Any]) -> str:
    """Render a self-contained offline HTML Pareto frontier chart (inline SVG, zero CDN)."""
    all_pts = list(suite["points"]) + list(suite.get("oracle_points", []))
    tokens_vals = [float(p["avg_total_tokens"]) for p in all_pts]
    pass_vals = [float(p["pass_1"]) * 100.0 for p in all_pts]
    min_x = max(0.0, min(tokens_vals) * 0.88)
    max_x = max(min_x + 100.0, max(tokens_vals) * 1.10)
    min_y = max(0.0, min(pass_vals) - 8.0)
    max_y = min(100.0, max(pass_vals) + 8.0)
    if max_y - min_y < 10.0:
        min_y = max(0.0, min_y - 5.0)
        max_y = min(100.0, max_y + 5.0)

    w, h = 860, 420
    pad_l, pad_r, pad_t, pad_b = 64, 32, 34, 52
    pw, ph = w - pad_l - pad_r, h - pad_t - pad_b

    def sx(val: float) -> float:
        return pad_l + ((val - min_x) / (max_x - min_x)) * pw

    def sy(val: float) -> float:
        return pad_t + ph - ((val - min_y) / (max_y - min_y)) * ph

    color_map = {
        "static": "#2563eb",
        "rule": "#d97706",
        "linucb_online": "#059669",
        "contextual_cv": "#7c3aed",
        "oracle": "#dc2626",
    }

    svg_parts: list[str] = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" style="max-width:{w}px;background:#fff;border:1px solid #e5e7eb;border-radius:12px;">'
    ]
    # Grid lines
    for i in range(5):
        yv = min_y + (max_y - min_y) * i / 4
        y = sy(yv)
        svg_parts.append(
            f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w - pad_r}" y2="{y:.1f}" stroke="#e5e7eb" stroke-dasharray="4 4"/>'
            f'<text x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end" font-size="12" fill="#6b7280">{yv:.0f}%</text>'
        )
        xv = min_x + (max_x - min_x) * i / 4
        x = sx(xv)
        svg_parts.append(
            f'<line x1="{x:.1f}" y1="{pad_t}" x2="{x:.1f}" y2="{h - pad_b}" stroke="#f3f4f6"/>'
            f'<text x="{x:.1f}" y="{h - pad_b + 18}" text-anchor="middle" font-size="12" fill="#6b7280">{xv:.0f}</text>'
        )

    svg_parts.append(
        f'<line x1="{pad_l}" y1="{h - pad_b}" x2="{w - pad_r}" y2="{h - pad_b}" stroke="#9ca3af"/>'
        f'<line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{h - pad_b}" stroke="#9ca3af"/>'
        f'<text x="{pad_l + pw / 2}" y="{h - 14}" text-anchor="middle" font-size="12" fill="#374151">平均 Tokens / 题（越左越省钱）</text>'
        f'<text x="18" y="{pad_t + ph / 2}" text-anchor="middle" font-size="12" fill="#374151" transform="rotate(-90 18 {pad_t + ph / 2})">pass^1 成功率（越高越好）</text>'
    )

    frontier = sorted(
        [p for p in suite["points"] if p.get("is_pareto_pass1")],
        key=lambda p: float(p["avg_total_tokens"]),
    )
    if len(frontier) >= 2:
        pts_attr = " ".join(f"{sx(float(p['avg_total_tokens'])):.1f},{sy(float(p['pass_1']) * 100.0):.1f}" for p in frontier)
        svg_parts.append(
            f'<polyline points="{pts_attr}" fill="none" stroke="#111827" stroke-width="2" stroke-dasharray="6 4"/>'
        )

    for p in all_pts:
        x = sx(float(p["avg_total_tokens"]))
        y = sy(float(p["pass_1"]) * 100.0)
        col = color_map.get(p["kind"], "#374151")
        r = 7 if p.get("is_pareto_pass1") or p["kind"] == "static" else 5
        anchor = "end" if x > w - 150 else "start"
        dx = -9 if anchor == "end" else 9
        label = html.escape(p["name"])
        svg_parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{col}" fill-opacity="0.88" stroke="#fff" stroke-width="1.5">'
            f'<title>{label}: pass^1={p["pass_1"] * 100:.1f}%, reward={p["avg_reward"]:.4f}, tokens={p["avg_total_tokens"]:.1f}</title></circle>'
        )
        if p.get("is_pareto_pass1") or p["kind"] in ("static", "rule", "oracle"):
            svg_parts.append(
                f'<text x="{x + dx:.1f}" y="{y + 4:.1f}" text-anchor="{anchor}" font-size="11" fill="#1f2937">{label}</text>'
            )

    svg_parts.append("</svg>")

    rows_html = []
    for p in all_pts:
        rows_html.append(
            "<tr>"
            f"<td><code>{html.escape(p['name'])}</code></td>"
            f"<td>{p['pass_1'] * 100:.1f}%</td>"
            f"<td>{p['avg_reward']:.4f}</td>"
            f"<td>{p['avg_total_tokens']:.1f}</td>"
            f"<td>{p['avg_latency_ms']:.1f}</td>"
            f"<td>{'✅' if p.get('is_pareto_pass1') else '—'}</td>"
            f"<td>{html.escape(_fmt_arm_share(p.get('arm_share', {})))}</td>"
            "</tr>"
        )

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ShopSearch-Agent 帕累托前沿图</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; color: #111827; background: #f9fafb; }}
  .wrap {{ max-width: 960px; margin: 0 auto; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 14px; font-size: 13px; margin: 12px 0; color: #374151; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 999px; margin-right: 5px; }}
  table {{ width: 100%; border-collapse: collapse; margin-top: 18px; background: #fff; font-size: 13px; }}
  th, td {{ border: 1px solid #e5e7eb; padding: 8px 10px; text-align: left; }}
  th {{ background: #f3f4f6; }}
</style>
</head>
<body>
<div class="wrap">
  <h2>ShopSearch-Agent Step 4：效果 - 成本帕累托前沿（{suite['num_shared_tasks']} 题对齐评测）</h2>
  <div class="legend">
    <span><i class="dot" style="background:#2563eb"></i>静态单策略</span>
    <span><i class="dot" style="background:#d97706"></i>规则路由</span>
    <span><i class="dot" style="background:#059669"></i>LinUCB 在线路由</span>
    <span><i class="dot" style="background:#7c3aed"></i>K-Fold 上下文路由</span>
    <span><i class="dot" style="background:#dc2626"></i>Oracle 上限</span>
  </div>
  {"".join(svg_parts)}
  <table>
    <thead><tr><th>策略</th><th>pass^1</th><th>Avg Reward</th><th>Avg Tokens</th><th>Avg Latency (ms)</th><th>Pareto</th><th>Arm 分配比例</th></tr></thead>
    <tbody>{"".join(rows_html)}</tbody>
  </table>
</div>
</body>
</html>
"""

"""Pure-Python GRPO core math, curriculum sampling, and metrics logging."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Any

from shopsearch_agent.eval.tasks import ShoppingTask

DEFAULT_CURRICULUM_WEIGHTS: dict[str, float] = {
    "easy": 0.15,
    "medium": 0.40,
    "hard": 0.45,
}


def compute_group_advantages(
    rewards: list[float],
    eps: float = 1e-6,
    norm_by_std: bool = True,
) -> tuple[list[float], bool]:
    """Compute GRPO group-relative normalized advantages.

    Returns `(advantages, is_zero_variance)`. When `len(rewards) <= 1` or the
    population std is below `eps`, all advantages are `0.0` and
    `is_zero_variance` is `True` so the trainer can skip uninformative groups.
    When `norm_by_std=False` (Dr.GRPO mode), only mean-centering is applied.
    """
    n = len(rewards)
    if n <= 1:
        return [0.0] * n, True
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * n, True
    if not norm_by_std:
        return [r - mean for r in rewards], False
    return [(r - mean) / (std + eps) for r in rewards], False


def compute_grpo_objective_scalar(
    new_logps: list[float],
    old_logps: list[float],
    ref_logps: list[float],
    mask: list[int],
    advantage: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
    clip_eps_high: float | None = None,
) -> tuple[float, float]:
    """Reference pure-Python masked GRPO/DAPO loss & Schulman k3 non-negative KL.

    Only positions where `mask[t] == 1` (assistant tokens) contribute to the
    policy gradient and KL penalty. Setting `clip_eps_high > clip_eps` enables
    DAPO Clip-Higher asymmetric upper clipping. Returns `(loss, mean_kl)`.
    """
    if not (len(new_logps) == len(old_logps) == len(ref_logps) == len(mask)):
        raise ValueError("new_logps, old_logps, ref_logps, and mask must have equal length")

    upper = 1.0 + (clip_eps if clip_eps_high is None else clip_eps_high)
    token_losses: list[float] = []
    token_kls: list[float] = []
    for lp_new, lp_old, lp_ref, m in zip(new_logps, old_logps, ref_logps, mask):
        if m == 0:
            continue
        log_ratio = max(-20.0, min(20.0, lp_new - lp_old))
        ratio = math.exp(log_ratio)
        clipped = max(1.0 - clip_eps, min(upper, ratio))
        surr1 = ratio * advantage
        surr2 = clipped * advantage
        # Schulman k3 unbiased non-negative KL estimator: exp(ref - new) - (ref - new) - 1
        delta = max(-20.0, min(20.0, lp_ref - lp_new))
        kl = math.exp(delta) - delta - 1.0
        token_losses.append(-min(surr1, surr2) + kl_beta * kl)
        token_kls.append(kl)

    if not token_losses:
        return 0.0, 0.0
    return sum(token_losses) / len(token_losses), sum(token_kls) / len(token_kls)


def select_curriculum_tasks(
    tasks: list[ShoppingTask],
    batch_size: int,
    rng: random.Random,
    weights: dict[str, float] | None = None,
) -> list[ShoppingTask]:
    """Sample tasks weighted toward higher-variance medium/hard difficulties."""
    if not tasks or batch_size <= 0:
        return []
    w_map = weights or DEFAULT_CURRICULUM_WEIGHTS
    task_weights = [max(0.01, float(w_map.get(t.difficulty, 1.0))) for t in tasks]
    return rng.choices(tasks, weights=task_weights, k=batch_size)


class AdaptiveHardTaskSampler:
    """Online hard-task mining sampler focusing rollouts on informative groups.

    Tracks per-task visit count, EMA pass rate, and consecutive zero-variance
    streak so that:
    - mixed-outcome tasks (`0 < ema < 1`) receive highest sampling weight (2.0x);
    - unseen tasks get mild exploration priority (1.2x);
    - newly failing tasks get boosted (1.3x), while persistently stuck zero-var
      tasks cool down (0.5x) after 3 consecutive zero-variance groups;
    - mastered tasks (`ema >= 1.0`) are downweighted (0.25x) to avoid wasting
      expensive multi-turn rollouts.
    """

    def __init__(
        self,
        tasks: list[ShoppingTask],
        curriculum_weights: dict[str, float] | None = None,
    ) -> None:
        self.tasks = list(tasks)
        self.curriculum_weights = dict(curriculum_weights or DEFAULT_CURRICULUM_WEIGHTS)
        self._stats: dict[str, dict[str, Any]] = {
            t.task_id: {"visits": 0, "pass_rate_ema": 0.5, "zero_var_streak": 0}
            for t in self.tasks
        }

    def task_weight(self, task: ShoppingTask) -> float:
        base = max(0.01, float(self.curriculum_weights.get(task.difficulty, 1.0)))
        st = self._stats.get(task.task_id)
        if st is None or st["visits"] == 0:
            mult = 1.2
        elif 0.0 < st["pass_rate_ema"] < 1.0:
            mult = 2.0
        elif st["pass_rate_ema"] <= 0.0:
            mult = 0.5 if st["zero_var_streak"] >= 3 else 1.3
        else:
            mult = 0.25
        return base * mult

    def sample(
        self,
        batch_size: int,
        rng: random.Random,
        exclude_ids: set[str] | None = None,
    ) -> list[ShoppingTask]:
        if not self.tasks or batch_size <= 0:
            return []
        excluded = exclude_ids or set()
        candidates = [t for t in self.tasks if t.task_id not in excluded]
        if len(candidates) < batch_size:
            candidates = list(self.tasks)

        pool = list(candidates)
        chosen: list[ShoppingTask] = []
        target = min(batch_size, len(pool))
        for _ in range(target):
            weights = [self.task_weight(t) for t in pool]
            total_w = sum(weights)
            r = rng.random() * total_w
            acc = 0.0
            pick_idx = len(pool) - 1
            for i, w in enumerate(weights):
                acc += w
                if r <= acc:
                    pick_idx = i
                    break
            chosen.append(pool.pop(pick_idx))
        return chosen

    def update(self, task_id: str, group_passed: list[bool], is_zero_var: bool) -> None:
        if task_id not in self._stats:
            self._stats[task_id] = {"visits": 0, "pass_rate_ema": 0.5, "zero_var_streak": 0}
        st = self._stats[task_id]
        new_rate = (
            sum(1 for x in group_passed if x) / len(group_passed)
            if group_passed
            else 0.0
        )
        if st["visits"] == 0:
            st["pass_rate_ema"] = new_rate
        else:
            st["pass_rate_ema"] = 0.6 * new_rate + 0.4 * st["pass_rate_ema"]
        st["visits"] += 1
        st["zero_var_streak"] = (st["zero_var_streak"] + 1) if is_zero_var else 0


def append_metrics_jsonl(record: dict[str, Any], path: str | Path) -> None:
    """Append one UTF-8 JSON metric line to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

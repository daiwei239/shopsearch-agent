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
) -> tuple[list[float], bool]:
    """Compute GRPO group-relative normalized advantages.

    Returns `(advantages, is_zero_variance)`. When `len(rewards) <= 1` or the
    population std is below `eps`, all advantages are `0.0` and
    `is_zero_variance` is `True` so the trainer can skip uninformative groups.
    """
    n = len(rewards)
    if n <= 1:
        return [0.0] * n, True
    mean = sum(rewards) / n
    var = sum((r - mean) ** 2 for r in rewards) / n
    std = math.sqrt(var)
    if std < eps:
        return [0.0] * n, True
    return [(r - mean) / (std + eps) for r in rewards], False


def compute_grpo_objective_scalar(
    new_logps: list[float],
    old_logps: list[float],
    ref_logps: list[float],
    mask: list[int],
    advantage: float,
    clip_eps: float = 0.2,
    kl_beta: float = 0.04,
) -> tuple[float, float]:
    """Reference pure-Python masked GRPO loss & Schulman k3 non-negative KL.

    Only positions where `mask[t] == 1` (assistant tokens) contribute to the
    policy gradient and KL penalty. Returns `(loss, mean_kl)`.
    """
    if not (len(new_logps) == len(old_logps) == len(ref_logps) == len(mask)):
        raise ValueError("new_logps, old_logps, ref_logps, and mask must have equal length")

    token_losses: list[float] = []
    token_kls: list[float] = []
    for lp_new, lp_old, lp_ref, m in zip(new_logps, old_logps, ref_logps, mask):
        if m == 0:
            continue
        log_ratio = max(-20.0, min(20.0, lp_new - lp_old))
        ratio = math.exp(log_ratio)
        clipped = max(1.0 - clip_eps, min(1.0 + clip_eps, ratio))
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


def append_metrics_jsonl(record: dict[str, Any], path: str | Path) -> None:
    """Append one UTF-8 JSON metric line to disk."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

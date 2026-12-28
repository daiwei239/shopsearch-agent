"""Contextual Bandit dynamic routing and Pareto frontier evaluation (Step 4)."""

from .bandit import (
    LinUCBRouter,
    align_arm_trajectories,
    compute_pareto_frontier,
    compute_utility,
    evaluate_routing_suite,
    render_pareto_html,
    render_pareto_markdown,
)
from .features import FEATURE_NAMES, extract_query_features, heuristic_complexity_score

__all__ = [
    "FEATURE_NAMES",
    "LinUCBRouter",
    "align_arm_trajectories",
    "compute_pareto_frontier",
    "compute_utility",
    "evaluate_routing_suite",
    "extract_query_features",
    "heuristic_complexity_score",
    "render_pareto_html",
    "render_pareto_markdown",
]

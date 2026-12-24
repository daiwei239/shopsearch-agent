"""Task generation and deterministic RLVR verification suite."""

from .tasks import (
    AgentRecommendation,
    ShoppingTask,
    TaskConstraints,
    generate_tasks,
    load_tasks_jsonl,
    save_tasks_jsonl,
)
from .verifier import (
    VerificationResult,
    compute_pass_at_k,
    summarize_eval_results,
    verify_recommendation,
)

__all__ = [
    "AgentRecommendation",
    "ShoppingTask",
    "TaskConstraints",
    "generate_tasks",
    "load_tasks_jsonl",
    "save_tasks_jsonl",
    "VerificationResult",
    "compute_pass_at_k",
    "summarize_eval_results",
    "verify_recommendation",
]

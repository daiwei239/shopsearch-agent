"""Step 3 training core: SFT data generation, observation masking, and GRPO math."""

from .grpo_core import (
    DEFAULT_CURRICULUM_WEIGHTS,
    append_metrics_jsonl,
    compute_group_advantages,
    compute_grpo_objective_scalar,
    select_curriculum_tasks,
)
from .masking import tokenize_chat_with_assistant_mask
from .sft_data import build_sft_dataset, generate_expert_trajectory

__all__ = [
    "DEFAULT_CURRICULUM_WEIGHTS",
    "append_metrics_jsonl",
    "build_sft_dataset",
    "compute_group_advantages",
    "compute_grpo_objective_scalar",
    "generate_expert_trajectory",
    "select_curriculum_tasks",
    "tokenize_chat_with_assistant_mask",
]

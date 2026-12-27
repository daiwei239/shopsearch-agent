"""Observation token masking utilities for multi-turn agent SFT & GRPO."""

from __future__ import annotations

from typing import Any


def _to_id_list(encoded: Any) -> list[int]:
    """Normalize apply_chat_template return value into a plain list of token IDs."""
    if isinstance(encoded, dict) or hasattr(encoded, "keys"):
        ids = encoded["input_ids"]
    else:
        ids = encoded
    # Handle PyTorch tensor / numpy array / nested batch list
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        ids = ids[0]
    return [int(x) for x in ids]


def _apply_template(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    add_generation_prompt: bool,
) -> list[int]:
    kwargs: dict[str, Any] = {
        "tokenize": True,
        "add_generation_prompt": add_generation_prompt,
    }
    if tools:
        kwargs["tools"] = tools
    encoded = tokenizer.apply_chat_template(messages, **kwargs)
    return _to_id_list(encoded)


def tokenize_chat_with_assistant_mask(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    max_length: int = 6144,
) -> dict[str, list[int]]:
    """Tokenize a multi-turn conversation and unmask ONLY assistant tokens.

    System, user, and tool observation tokens receive `label = -100` and
    `assistant_mask = 0` so neither SFT nor GRPO wastes gradients trying to
    predict environment tool outputs.
    """
    full_ids = _apply_template(tokenizer, messages, tools=tools, add_generation_prompt=False)
    labels = [-100] * len(full_ids)
    assistant_mask = [0] * len(full_ids)

    for idx, msg in enumerate(messages):
        if msg.get("role") != "assistant":
            continue
        prefix_ids = _apply_template(
            tokenizer, messages[:idx], tools=tools, add_generation_prompt=True
        )
        upto_ids = _apply_template(
            tokenizer, messages[: idx + 1], tools=tools, add_generation_prompt=False
        )
        start = len(prefix_ids)
        end = min(len(upto_ids), len(full_ids))
        for pos in range(start, end):
            labels[pos] = full_ids[pos]
            assistant_mask[pos] = 1

    if max_length > 0 and len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        labels = labels[:max_length]
        assistant_mask = assistant_mask[:max_length]

    attention_mask = [1] * len(full_ids)
    return {
        "input_ids": full_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "assistant_mask": assistant_mask,
    }

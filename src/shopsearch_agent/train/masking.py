"""Observation token masking utilities for multi-turn agent SFT & GRPO."""

from __future__ import annotations

import json
import re
from typing import Any

DOUBLE_ENCODED_ARGS_RE = re.compile(r'"arguments"\s*:\s*"\s*\{')


def _parse_args_if_json_object(args: Any) -> Any:
    if not isinstance(args, str):
        return args
    stripped = args.strip()
    if not stripped:
        return args
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return args
    return parsed if isinstance(parsed, dict) else args


def normalize_messages_for_hf_template(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert OpenAI-style JSON-string `tool_calls[].arguments` into dicts.

    HuggingFace Qwen2.5 Jinja chat templates apply `| tojson` to
    `tool_call.arguments`. Passing pre-serialized JSON strings causes
    double-encoding (e.g. `"arguments": "{\\"user_id\\": \\"U005\\"}"`).
    Returns a cloned list without mutating the caller's messages.
    """
    normalized: list[dict[str, Any]] = []
    for msg in messages:
        tool_calls = msg.get("tool_calls")
        if not isinstance(tool_calls, list) or not tool_calls:
            normalized.append(msg)
            continue

        new_msg = dict(msg)
        new_tcs: list[dict[str, Any]] = []
        for tc in tool_calls:
            if not isinstance(tc, dict):
                new_tcs.append(tc)
                continue
            new_tc = dict(tc)
            fn = new_tc.get("function")
            if isinstance(fn, dict) and "arguments" in fn:
                new_fn = dict(fn)
                new_fn["arguments"] = _parse_args_if_json_object(new_fn["arguments"])
                new_tc["function"] = new_fn
            if "arguments" in new_tc:
                new_tc["arguments"] = _parse_args_if_json_object(new_tc["arguments"])
            new_tcs.append(new_tc)
        new_msg["tool_calls"] = new_tcs
        normalized.append(new_msg)
    return normalized


def assert_no_double_encoded_tool_args(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> str:
    """Render chat template as text and fail fast if tool arguments are double-encoded."""
    kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": False,
    }
    if tools:
        kwargs["tools"] = tools
    rendered = tokenizer.apply_chat_template(
        normalize_messages_for_hf_template(messages), **kwargs
    )
    match = DOUBLE_ENCODED_ARGS_RE.search(rendered)
    if match:
        snippet = rendered[max(0, match.start() - 40) : match.end() + 80]
        raise ValueError(
            "Detected double-encoded JSON inside tool_call arguments after "
            f"apply_chat_template! Snippet: {snippet!r}"
        )
    return rendered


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
    encoded = tokenizer.apply_chat_template(
        normalize_messages_for_hf_template(messages), **kwargs
    )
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

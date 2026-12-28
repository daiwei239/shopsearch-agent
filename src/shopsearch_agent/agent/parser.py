"""Defensive output parsers for Qwen2.5/Qwen3 tool calls and final JSON."""

from __future__ import annotations

import json
import re
from typing import Any

from shopsearch_agent.eval.tasks import AgentRecommendation

_THINK_PAIR_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_THINK_OPEN_RE = re.compile(r"<think>.*$", flags=re.DOTALL | re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", flags=re.DOTALL | re.IGNORECASE)
_FENCED_BLOCK_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
_FINAL_ANSWER_RE = re.compile(r"<final_answer>\s*(.*?)\s*</final_answer>", flags=re.DOTALL | re.IGNORECASE)
_PRICE_CLEAN_RE = re.compile(r"[¥￥元,\s]")


def strip_think_blocks(text: str) -> str:
    """Remove `<think>...</think>` blocks from model output.

    If a truncated unclosed `<think>` tag remains at the end, strip it only
    when content outside the unclosed block still contains non-whitespace text
    (or `{`).
    """
    if not text:
        return ""
    cleaned = _THINK_PAIR_RE.sub("", text)
    if "<think>" in cleaned.lower():
        before = _THINK_OPEN_RE.sub("", cleaned)
        if before.strip():
            cleaned = before
    return cleaned.strip()


def strip_xml_tool_calls(text: str) -> str:
    """Remove `<tool_call>...</tool_call>` blocks while preserving preceding CoT prose."""
    if not text:
        return ""
    return _TOOL_CALL_RE.sub("", text).strip()


def extract_xml_tool_calls(text: str) -> list[dict[str, Any]]:
    """Fallback parser for Hermes/Qwen `<tool_call>{...}</tool_call>` blocks.

    Normalizes valid entries to OpenAI function-calling schema:
        {"id": "xml_call_i", "type": "function", "function": {"name": ..., "arguments": "..."}}
    Malformed blocks are silently skipped.
    """
    if not text:
        return []
    cleaned = strip_think_blocks(text)
    calls: list[dict[str, Any]] = []
    for idx, raw_body in enumerate(_TOOL_CALL_RE.findall(cleaned)):
        body = raw_body.strip()
        if not body:
            continue
        try:
            payload = json.loads(body)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict):
            continue
        name = payload.get("name")
        if not isinstance(name, str) or not name.strip():
            continue
        args = payload.get("arguments", {})
        if isinstance(args, str):
            args_str = args
        elif isinstance(args, dict):
            args_str = json.dumps(args, ensure_ascii=False)
        else:
            args_str = json.dumps({}, ensure_ascii=False)
        calls.append(
            {
                "id": f"xml_call_{idx}",
                "type": "function",
                "function": {
                    "name": name.strip(),
                    "arguments": args_str,
                },
            }
        )
    return calls


def _extract_balanced_json_objects(text: str) -> list[dict[str, Any]]:
    """Scan text for balanced `{...}` substrings that parse as JSON dicts."""
    found: list[dict[str, Any]] = []
    n = len(text)
    i = 0
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth = 0
        in_str = False
        escape = False
        start = i
        j = i
        while j < n:
            ch = text[j]
            if escape:
                escape = False
            elif ch == "\\" and in_str:
                escape = True
            elif ch == '"':
                in_str = not in_str
            elif not in_str:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = text[start : j + 1]
                        try:
                            parsed = json.loads(candidate)
                            if isinstance(parsed, dict):
                                found.append(parsed)
                        except json.JSONDecodeError:
                            pass
                        break
            j += 1
        i += 1
    return found


def _try_parse_dict(text: str) -> dict[str, Any] | None:
    snippet = text.strip()
    if not snippet:
        return None
    try:
        obj = json.loads(snippet)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    objs = _extract_balanced_json_objects(snippet)
    if not objs:
        return None
    for obj in reversed(objs):
        if "recommended_product_ids" in obj:
            return obj
    return objs[-1]


def _coerce_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        s = value.strip()
        return [s] if s else []
    if isinstance(value, list):
        out: list[str] = []
        for item in value:
            if item is None:
                continue
            s = str(item).strip()
            if s:
                out.append(s)
        return out
    return []


def _coerce_price(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        cleaned = _PRICE_CLEAN_RE.sub("", value)
        if not cleaned:
            return None
        try:
            return float(cleaned)
        except ValueError:
            return None
    return None


def parse_recommendation(text: str) -> tuple[AgentRecommendation, bool, str]:
    """Parse final assistant text into an `AgentRecommendation`.

    Returns `(recommendation, parse_ok, error_message)`.
    """
    if not text or not text.strip():
        return AgentRecommendation(), False, "empty assistant output"

    cleaned = strip_think_blocks(text)
    if not cleaned:
        return AgentRecommendation(), False, "empty output after stripping <think> blocks"

    candidates: list[dict[str, Any]] = []

    # Priority 1: fenced ```json ... ``` or ``` ... ``` blocks (last to first)
    fenced_matches = _FENCED_BLOCK_RE.findall(cleaned)
    for block in reversed(fenced_matches):
        parsed = _try_parse_dict(block)
        if parsed is not None:
            candidates.append(parsed)

    # Priority 2: <final_answer>...</final_answer> blocks
    for block in reversed(_FINAL_ANSWER_RE.findall(cleaned)):
        parsed = _try_parse_dict(block)
        if parsed is not None:
            candidates.append(parsed)

    # Priority 3: balanced JSON objects directly in text (last to first)
    direct_objs = _extract_balanced_json_objects(cleaned)
    for obj in reversed(direct_objs):
        candidates.append(obj)

    chosen: dict[str, Any] | None = None
    for cand in candidates:
        if "recommended_product_ids" in cand:
            chosen = cand
            break

    if chosen is None:
        if not candidates:
            return AgentRecommendation(), False, "no valid JSON object found in output"
        return (
            AgentRecommendation(),
            False,
            "JSON object missing required key 'recommended_product_ids'",
        )

    rec = AgentRecommendation(
        recommended_product_ids=_coerce_str_list(chosen.get("recommended_product_ids")),
        applied_coupon_ids=_coerce_str_list(chosen.get("applied_coupon_ids")),
        cited_note_ids=_coerce_str_list(chosen.get("cited_note_ids")),
        reported_final_price=_coerce_price(chosen.get("reported_final_price")),
        rationale=str(chosen.get("rationale", "") or ""),
    )
    return rec, True, ""

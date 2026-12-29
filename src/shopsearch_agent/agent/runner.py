"""Multi-turn ReAct/Function Calling agent runner and trajectory schema."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from shopsearch_agent.eval.tasks import AgentRecommendation, ShoppingTask
from shopsearch_agent.eval.verifier import verify_recommendation
from shopsearch_agent.sandbox.tools import SandboxToolkit, ToolCallRecord

from .client import ChatClient
from .guardrails import check_pre_submit_guardrails
from .parser import extract_xml_tool_calls, parse_recommendation
from .prompts import build_user_message, get_system_prompt

MAX_TURNS_NUDGE = (
    "已达到最大工具调用轮数，请立即基于已查到的信息直接输出最终 JSON 推荐方案，不要再调用工具。"
)


@dataclass
class EpisodeTrajectory:
    """Standardized episode trajectory for evaluation reports and SFT/GRPO."""

    run_id: str
    policy_name: str
    model: str
    prompt_version: str
    trial_idx: int
    task_id: str
    split: str
    difficulty: str
    user_id: str
    query: str
    messages: list[dict[str, Any]]
    tool_calls: list[dict[str, Any]]
    retrieved_product_ids: list[str]
    retrieved_note_ids: list[str]
    recommendation: dict[str, Any]
    parse_ok: bool
    parse_error: str
    verification: dict[str, Any]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EpisodeTrajectory":
        return cls(
            run_id=str(data.get("run_id", "")),
            policy_name=str(data.get("policy_name", "")),
            model=str(data.get("model", "")),
            prompt_version=str(data.get("prompt_version", "")),
            trial_idx=int(data.get("trial_idx", 0)),
            task_id=str(data["task_id"]),
            split=str(data.get("split", "")),
            difficulty=str(data.get("difficulty", "")),
            user_id=str(data.get("user_id", "")),
            query=str(data.get("query", "")),
            messages=list(data.get("messages", [])),
            tool_calls=list(data.get("tool_calls", [])),
            retrieved_product_ids=list(data.get("retrieved_product_ids", [])),
            retrieved_note_ids=list(data.get("retrieved_note_ids", [])),
            recommendation=dict(data.get("recommendation", {})),
            parse_ok=bool(data.get("parse_ok", False)),
            parse_error=str(data.get("parse_error", "")),
            verification=dict(data.get("verification", {})),
            metrics=dict(data.get("metrics", {})),
        )


def _truncate_tool_payload(result: dict[str, Any], max_chars: int) -> str:
    """Serialize a tool output dict to valid JSON within `max_chars`."""
    raw = json.dumps(result, ensure_ascii=False)
    if max_chars <= 0 or len(raw) <= max_chars:
        return raw

    trimmed: dict[str, Any] = dict(result)
    trimmed["truncated"] = True

    # Progressively shrink list fields (keeping highest-ranked items first)
    list_keys = ("products", "notes", "coupons", "items")
    present_lists = [k for k in list_keys if isinstance(trimmed.get(k), list)]
    # Also include any other list values
    for k, v in trimmed.items():
        if isinstance(v, list) and k not in present_lists:
            present_lists.append(k)

    # First trim overly long string fields inside items/notes or top-level
    def _dump(obj: dict[str, Any]) -> str:
        return json.dumps(obj, ensure_ascii=False)

    while len(_dump(trimmed)) > max_chars:
        longest_list_key = max(
            (k for k in present_lists if isinstance(trimmed.get(k), list) and len(trimmed[k]) > 0),
            key=lambda k: len(json.dumps(trimmed[k], ensure_ascii=False)),
            default=None,
        )
        if longest_list_key is not None:
            lst = list(trimmed[longest_list_key])
            lst.pop()
            trimmed[longest_list_key] = lst
            continue

        # Shrink top-level string fields if no non-empty list remains
        longest_str_key = max(
            (k for k, v in trimmed.items() if isinstance(v, str) and len(v) > 24),
            key=lambda k: len(trimmed[k]),
            default=None,
        )
        if longest_str_key is not None:
            s = trimmed[longest_str_key]
            trimmed[longest_str_key] = s[: max(16, len(s) // 2)] + "..."
            continue

        break

    out = _dump(trimmed)
    if len(out) <= max_chars:
        return out

    # Safe compact fallback if max_chars is tiny
    fallback = json.dumps({"truncated": True}, ensure_ascii=False)
    if len(fallback) <= max_chars:
        return fallback
    return "{}"


def _append_failed_tool_record(
    toolkit: SandboxToolkit,
    tool_name: str,
    arguments: dict[str, Any],
    error: str,
) -> None:
    toolkit._turn_counter += 1
    toolkit.call_log.append(
        ToolCallRecord(
            turn=toolkit._turn_counter,
            tool_name=tool_name,
            arguments=arguments,
            result_summary=error,
            success=False,
            error=error,
            latency_ms=0.0,
        )
    )


class AgentRunner:
    """Executes multi-turn tool-using episodes against SandboxToolkit."""

    def __init__(
        self,
        client: ChatClient,
        model_name: str,
        prompt_version: str = "v0",
        policy_name: str = "v0_baseline",
        run_id: str = "",
        max_turns: int = 10,
        temperature: float | None = None,
        max_tokens: int | None = None,
        max_efficient_calls: int = 8,
        enable_guardrails: bool = False,
        max_guardrail_retries: int = 2,
        max_tool_output_chars: int = 2000,
        max_tool_calls_per_turn: int = 4,
        dense_budget_shaping: bool = False,
    ) -> None:
        self.client = client
        self.model_name = model_name
        self.prompt_version = prompt_version
        self.policy_name = policy_name
        self.run_id = run_id
        self.max_turns = max(1, int(max_turns))
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_efficient_calls = max_efficient_calls
        self.enable_guardrails = bool(enable_guardrails)
        self.max_guardrail_retries = max(0, int(max_guardrail_retries))
        self.max_tool_output_chars = int(max_tool_output_chars)
        self.max_tool_calls_per_turn = int(max_tool_calls_per_turn)
        self.dense_budget_shaping = bool(dense_budget_shaping)
        # Validate prompt version eagerly
        self._system_prompt = get_system_prompt(prompt_version)

    def _execute_tool_calls(
        self,
        toolkit: SandboxToolkit,
        messages: list[dict[str, Any]],
        tool_calls: list[dict[str, Any]],
        num_turns: int,
        last_checkout_result: dict[str, Any] | None,
        pitfall_warned_product_ids: set[str],
    ) -> dict[str, Any] | None:
        """Execute a turn's tool calls with dedup, per-turn cap, and JSON-safe truncation."""
        seen_in_turn: set[tuple[str, str]] = set()
        executed_in_turn = 0
        for idx, tc in enumerate(tool_calls):
            tc_id = str(tc.get("id") or f"call_{num_turns}_{idx}")
            fn = tc.get("function") or {}
            name = str(fn.get("name", "")).strip()
            raw_args = fn.get("arguments", "{}")

            if self.max_tool_calls_per_turn > 0 and executed_in_turn >= self.max_tool_calls_per_turn:
                skip_payload = {
                    "skipped": True,
                    "reason": f"单轮最多并行执行 {self.max_tool_calls_per_turn} 个工具调用，请结合已返回结果精简下一步调用。",
                }
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": name,
                        "content": json.dumps(skip_payload, ensure_ascii=False),
                    }
                )
                continue

            parsed_args: dict[str, Any] | None = None
            arg_err = ""
            if isinstance(raw_args, dict):
                parsed_args = raw_args
            elif isinstance(raw_args, str):
                try:
                    loaded = json.loads(raw_args) if raw_args.strip() else {}
                    if isinstance(loaded, dict):
                        parsed_args = loaded
                    else:
                        arg_err = f"工具参数必须是 JSON 对象，实际为 {type(loaded).__name__}"
                except json.JSONDecodeError as exc:
                    arg_err = f"工具参数 JSON 解析失败: {exc}"
            else:
                arg_err = f"工具参数类型不支持: {type(raw_args).__name__}"

            if arg_err or parsed_args is None:
                result: dict[str, Any] = {"error": arg_err or "无效参数"}
                _append_failed_tool_record(toolkit, name or "unknown", {}, result["error"])
            else:
                canon_key = (name, json.dumps(parsed_args, sort_keys=True, ensure_ascii=False))
                if canon_key in seen_in_turn:
                    dup_payload = {
                        "skipped": True,
                        "reason": "本轮重复调用相同工具和参数，已跳过。",
                    }
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc_id,
                            "name": name,
                            "content": json.dumps(dup_payload, ensure_ascii=False),
                        }
                    )
                    continue
                seen_in_turn.add(canon_key)
                executed_in_turn += 1
                log_before = len(toolkit.call_log)
                try:
                    result = toolkit.dispatch(name, parsed_args)
                    if name == "calc_checkout" and isinstance(result, dict) and "final_price" in result:
                        last_checkout_result = result
                    elif name == "search_notes" and isinstance(result, dict):
                        for note in result.get("notes") or []:
                            if (
                                isinstance(note, dict)
                                and note.get("sentiment") == "避坑"
                                and note.get("product_id")
                            ):
                                pitfall_warned_product_ids.add(str(note["product_id"]))
                except Exception as exc:
                    err = f"工具执行异常 ({name}): {exc}"
                    result = {"error": err}
                    if len(toolkit.call_log) == log_before:
                        _append_failed_tool_record(toolkit, name, parsed_args, err)

            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": name,
                    "content": _truncate_tool_payload(result, self.max_tool_output_chars),
                }
            )
        return last_checkout_result

    def _finalize_episode(
        self,
        conn: sqlite3.Connection,
        task: ShoppingTask,
        trial_idx: int,
        toolkit: SandboxToolkit,
        messages: list[dict[str, Any]],
        rec: AgentRecommendation,
        parse_ok: bool,
        parse_error: str,
        prompt_tokens: int,
        completion_tokens: int,
        total_tokens: int,
        latency_ms: float,
        num_turns: int,
        guardrail_interventions: int,
        terminated_reason: str,
    ) -> EpisodeTrajectory:
        vres = verify_recommendation(
            conn,
            task,
            rec,
            call_log=toolkit.call_log,
            retrieved_product_ids=toolkit.retrieved_product_ids,
            retrieved_note_ids=toolkit.retrieved_note_ids,
            max_efficient_calls=self.max_efficient_calls,
            dense_budget_shaping=self.dense_budget_shaping,
        )
        ver_dict = asdict(vres)
        if not parse_ok:
            ver_dict["passed"] = False
            tags = list(ver_dict.get("badcase_tags", []))
            if "FORMAT_PARSE_ERROR" not in tags:
                tags.append("FORMAT_PARSE_ERROR")
            ver_dict["badcase_tags"] = tags

        metrics = {
            "num_turns": num_turns,
            "num_tool_calls": len(toolkit.call_log),
            "guardrail_interventions": guardrail_interventions,
            "enable_guardrails": self.enable_guardrails,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "latency_ms": round(latency_ms, 2),
            "terminated_reason": terminated_reason,
        }

        return EpisodeTrajectory(
            run_id=self.run_id,
            policy_name=self.policy_name,
            model=self.model_name,
            prompt_version=self.prompt_version,
            trial_idx=trial_idx,
            task_id=task.task_id,
            split=task.split,
            difficulty=task.difficulty,
            user_id=task.user_id,
            query=task.query,
            messages=messages,
            tool_calls=[asdict(r) for r in toolkit.call_log],
            retrieved_product_ids=sorted(toolkit.retrieved_product_ids),
            retrieved_note_ids=sorted(toolkit.retrieved_note_ids),
            recommendation=asdict(rec),
            parse_ok=parse_ok,
            parse_error=parse_error,
            verification=ver_dict,
            metrics=metrics,
        )

    def run_episode(
        self,
        conn: sqlite3.Connection,
        task: ShoppingTask,
        trial_idx: int = 0,
    ) -> EpisodeTrajectory:
        """Run one complete shopping episode and score it with the verifier."""
        toolkit = SandboxToolkit(conn)
        schemas = toolkit.get_openai_tool_schemas()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self._system_prompt},
            {"role": "user", "content": build_user_message(task)},
        ]

        prompt_tokens = 0
        completion_tokens = 0
        total_tokens = 0
        latency_ms = 0.0
        num_turns = 0
        guardrail_interventions = 0
        last_checkout_result: dict[str, Any] | None = None
        pitfall_warned_product_ids: set[str] = set()
        terminated_reason = ""
        rec = AgentRecommendation()
        parse_ok = False
        parse_error = ""

        for turn_idx in range(self.max_turns):
            try:
                resp = self.client.chat(
                    messages=messages,
                    tools=schemas,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except Exception as exc:
                terminated_reason = "llm_error"
                parse_ok = False
                parse_error = f"LLM call failed: {exc}"
                break

            num_turns += 1
            prompt_tokens += resp.prompt_tokens
            completion_tokens += resp.completion_tokens
            total_tokens += resp.total_tokens
            latency_ms += resp.latency_ms

            tool_calls = resp.tool_calls or extract_xml_tool_calls(resp.content)
            if tool_calls:
                messages.append(
                    {
                        "role": "assistant",
                        "content": resp.content or "",
                        "tool_calls": tool_calls,
                    }
                )
                last_checkout_result = self._execute_tool_calls(
                    toolkit,
                    messages,
                    tool_calls,
                    num_turns,
                    last_checkout_result,
                    pitfall_warned_product_ids,
                )
                continue

            # Final natural-language / JSON answer (no tool calls)
            messages.append({"role": "assistant", "content": resp.content or ""})
            rec, parse_ok, parse_error = parse_recommendation(resp.content or "")
            if (
                self.enable_guardrails
                and guardrail_interventions < self.max_guardrail_retries
                and turn_idx < self.max_turns - 1
            ):
                nudge = check_pre_submit_guardrails(
                    query=task.query,
                    rec=rec,
                    parse_ok=parse_ok,
                    parse_error=parse_error,
                    call_log=toolkit.call_log,
                    last_checkout_result=last_checkout_result,
                    retrieved_note_ids=toolkit.retrieved_note_ids,
                    pitfall_warned_product_ids=pitfall_warned_product_ids,
                )
                if nudge is not None:
                    messages.append({"role": "user", "content": nudge})
                    guardrail_interventions += 1
                    continue
            terminated_reason = "final_answer" if parse_ok else "parse_error"
            break

        # If max turns exhausted without a final answer, send one final nudge with tools=None
        if not terminated_reason:
            messages.append({"role": "user", "content": MAX_TURNS_NUDGE})
            try:
                resp = self.client.chat(
                    messages=messages,
                    tools=None,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                num_turns += 1
                prompt_tokens += resp.prompt_tokens
                completion_tokens += resp.completion_tokens
                total_tokens += resp.total_tokens
                latency_ms += resp.latency_ms
                messages.append({"role": "assistant", "content": resp.content or ""})
                rec, parse_ok, parse_error = parse_recommendation(resp.content or "")
            except Exception as exc:
                parse_ok = False
                parse_error = f"Final nudge LLM call failed: {exc}"
            terminated_reason = "max_turns"

        return self._finalize_episode(
            conn=conn,
            task=task,
            trial_idx=trial_idx,
            toolkit=toolkit,
            messages=messages,
            rec=rec,
            parse_ok=parse_ok,
            parse_error=parse_error,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            latency_ms=latency_ms,
            num_turns=num_turns,
            guardrail_interventions=guardrail_interventions,
            terminated_reason=terminated_reason,
        )

    def run_episodes_batch(
        self,
        conn: sqlite3.Connection,
        jobs: list[tuple[ShoppingTask, int]],
    ) -> list[EpisodeTrajectory]:
        """Run multiple episodes in lockstep turns using `client.chat_batch` when available."""
        if not jobs:
            return []
        chat_batch_fn = getattr(self.client, "chat_batch", None)
        if len(jobs) <= 1 or not callable(chat_batch_fn):
            return [self.run_episode(conn, task, trial_idx=trial_idx) for task, trial_idx in jobs]

        n = len(jobs)
        toolkits = [SandboxToolkit(conn) for _ in range(n)]
        schemas = toolkits[0].get_openai_tool_schemas()
        messages_list: list[list[dict[str, Any]]] = [
            [
                {"role": "system", "content": self._system_prompt},
                {"role": "user", "content": build_user_message(task)},
            ]
            for task, _ in jobs
        ]

        prompt_tokens = [0] * n
        completion_tokens = [0] * n
        total_tokens = [0] * n
        latency_ms = [0.0] * n
        num_turns = [0] * n
        guardrail_interventions = [0] * n
        last_checkout_result: list[dict[str, Any] | None] = [None] * n
        pitfall_warned_product_ids: list[set[str]] = [set() for _ in range(n)]
        terminated_reason = [""] * n
        recs = [AgentRecommendation() for _ in range(n)]
        parse_ok = [False] * n
        parse_error = [""] * n

        for turn_idx in range(self.max_turns):
            active = [i for i in range(n) if not terminated_reason[i]]
            if not active:
                break
            try:
                responses = chat_batch_fn(
                    [messages_list[i] for i in active],
                    tools=schemas,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
            except Exception as exc:
                for i in active:
                    terminated_reason[i] = "llm_error"
                    parse_ok[i] = False
                    parse_error[i] = f"LLM batch call failed: {exc}"
                break

            for i, resp in zip(active, responses):
                num_turns[i] += 1
                prompt_tokens[i] += resp.prompt_tokens
                completion_tokens[i] += resp.completion_tokens
                total_tokens[i] += resp.total_tokens
                latency_ms[i] += resp.latency_ms

                tool_calls = resp.tool_calls or extract_xml_tool_calls(resp.content)
                if tool_calls:
                    messages_list[i].append(
                        {
                            "role": "assistant",
                            "content": resp.content or "",
                            "tool_calls": tool_calls,
                        }
                    )
                    last_checkout_result[i] = self._execute_tool_calls(
                        toolkits[i],
                        messages_list[i],
                        tool_calls,
                        num_turns[i],
                        last_checkout_result[i],
                        pitfall_warned_product_ids[i],
                    )
                    continue

                messages_list[i].append({"role": "assistant", "content": resp.content or ""})
                rec_i, ok_i, err_i = parse_recommendation(resp.content or "")
                recs[i] = rec_i
                parse_ok[i] = ok_i
                parse_error[i] = err_i
                if (
                    self.enable_guardrails
                    and guardrail_interventions[i] < self.max_guardrail_retries
                    and turn_idx < self.max_turns - 1
                ):
                    nudge = check_pre_submit_guardrails(
                        query=jobs[i][0].query,
                        rec=rec_i,
                        parse_ok=ok_i,
                        parse_error=err_i,
                        call_log=toolkits[i].call_log,
                        last_checkout_result=last_checkout_result[i],
                        retrieved_note_ids=toolkits[i].retrieved_note_ids,
                        pitfall_warned_product_ids=pitfall_warned_product_ids[i],
                    )
                    if nudge is not None:
                        messages_list[i].append({"role": "user", "content": nudge})
                        guardrail_interventions[i] += 1
                        continue
                terminated_reason[i] = "final_answer" if ok_i else "parse_error"

        still_open = [i for i in range(n) if not terminated_reason[i]]
        if still_open:
            for i in still_open:
                messages_list[i].append({"role": "user", "content": MAX_TURNS_NUDGE})
            try:
                responses = chat_batch_fn(
                    [messages_list[i] for i in still_open],
                    tools=None,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                for i, resp in zip(still_open, responses):
                    num_turns[i] += 1
                    prompt_tokens[i] += resp.prompt_tokens
                    completion_tokens[i] += resp.completion_tokens
                    total_tokens[i] += resp.total_tokens
                    latency_ms[i] += resp.latency_ms
                    messages_list[i].append({"role": "assistant", "content": resp.content or ""})
                    rec_i, ok_i, err_i = parse_recommendation(resp.content or "")
                    recs[i] = rec_i
                    parse_ok[i] = ok_i
                    parse_error[i] = err_i
            except Exception as exc:
                for i in still_open:
                    parse_ok[i] = False
                    parse_error[i] = f"Final nudge LLM batch call failed: {exc}"
            for i in still_open:
                terminated_reason[i] = "max_turns"

        return [
            self._finalize_episode(
                conn=conn,
                task=jobs[i][0],
                trial_idx=jobs[i][1],
                toolkit=toolkits[i],
                messages=messages_list[i],
                rec=recs[i],
                parse_ok=parse_ok[i],
                parse_error=parse_error[i],
                prompt_tokens=prompt_tokens[i],
                completion_tokens=completion_tokens[i],
                total_tokens=total_tokens[i],
                latency_ms=latency_ms[i],
                num_turns=num_turns[i],
                guardrail_interventions=guardrail_interventions[i],
                terminated_reason=terminated_reason[i],
            )
            for i in range(n)
        ]

"""Offline unit tests for agent runner, parsers, report aggregator, and RFT export."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.agent.client import LLMResponse
from shopsearch_agent.agent.parser import (
    extract_xml_tool_calls,
    parse_recommendation,
    strip_xml_tool_calls,
)
from shopsearch_agent.agent.runner import AgentRunner, _truncate_tool_payload
from shopsearch_agent.eval.report import (
    compute_report_summary,
    export_rft_trajectories,
    load_trajectories_jsonl,
    render_markdown_report,
    save_trajectory_jsonl,
)
from shopsearch_agent.eval.tasks import generate_tasks
from shopsearch_agent.sandbox.schema import init_db
from shopsearch_agent.sandbox.seed_data import populate_seed_data


class MockChatClient:
    """Deterministic scripted chat client for offline tests."""

    def __init__(self, responses: list[LLMResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
    ) -> LLMResponse:
        self.calls.append(
            {
                "messages": list(messages),
                "tools": tools,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
        )
        if not self._responses:
            raise RuntimeError("MockChatClient ran out of scripted responses")
        return self._responses.pop(0)


def _tc(call_id: str, name: str, args: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


class TestAgentRunnerAndReport(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = init_db(":memory:")
        populate_seed_data(self.conn, seed=42)
        self.tasks = generate_tasks(self.conn, num_train=20, num_eval=10, seed=19)

    def tearDown(self) -> None:
        self.conn.close()

    def test_parser_variants_and_think_stripping(self) -> None:
        # 1. Plain JSON
        rec1, ok1, _ = parse_recommendation(
            '{"recommended_product_ids":["SK002"],"applied_coupon_ids":["CP_ALL_15"],'
            '"cited_note_ids":["NT004"],"reported_final_price":153,"rationale":"ok"}'
        )
        self.assertTrue(ok1)
        self.assertEqual(rec1.recommended_product_ids, ["SK002"])
        self.assertEqual(rec1.reported_final_price, 153.0)

        # 2. Fenced JSON + <think>...</think> + ¥ string price
        raw2 = (
            "<think>\n先核查一下价格，{\"recommended_product_ids\": [\"WRONG\"]}\n</think>\n"
            "这是最终推荐：\n```json\n"
            "{\n"
            '  "recommended_product_ids": ["SK002", "SK003"],\n'
            '  "applied_coupon_ids": "CP_SK_35",\n'
            '  "cited_note_ids": ["NT004"],\n'
            '  "reported_final_price": "¥306.00元",\n'
            '  "rationale": "温和无刺激"\n'
            "}\n```"
        )
        rec2, ok2, _ = parse_recommendation(raw2)
        self.assertTrue(ok2)
        self.assertEqual(rec2.recommended_product_ids, ["SK002", "SK003"])
        self.assertEqual(rec2.applied_coupon_ids, ["CP_SK_35"])
        self.assertEqual(rec2.reported_final_price, 306.0)

        # 3. Malformed / missing required key
        _, ok3, err3 = parse_recommendation("不好意思我没查到合适的商品。")
        self.assertFalse(ok3)
        self.assertTrue(err3)

        _, ok4, _ = parse_recommendation('{"foo": "bar"}')
        self.assertFalse(ok4)

        # 4. Hermes XML <tool_call> extraction (skips malformed block)
        xml_text = (
            "<think>准备查商品</think>\n"
            '<tool_call>{"name": "search_products", "arguments": {"category": "护肤美妆"}}</tool_call>\n'
            "<tool_call>{bad json}</tool_call>\n"
            '<tool_call>{"name": "list_coupons", "arguments": {}}</tool_call>'
        )
        parsed_tcs = extract_xml_tool_calls(xml_text)
        self.assertEqual(len(parsed_tcs), 2)
        self.assertEqual(parsed_tcs[0]["function"]["name"], "search_products")
        self.assertEqual(parsed_tcs[1]["function"]["name"], "list_coupons")

        # 5. strip_xml_tool_calls preserves concise pre-call CoT prose
        pure_xml = '<tool_call>\n{"name": "list_coupons", "arguments": {}}\n</tool_call>'
        self.assertEqual(strip_xml_tool_calls(pure_xml), "")

        cot_xml = (
            "筛查确认：选中 SK002(¥168.00)，原价合计 ¥168.00。\n"
            "预算心算：无需用券，预计实付 ¥168.00 <= 预算 ¥200.00。\n"
            '<tool_call>\n{"name": "calc_checkout", "arguments": {"product_ids": ["SK002"], "coupon_ids": []}}\n</tool_call>'
        )
        self.assertEqual(
            strip_xml_tool_calls(cot_xml),
            "筛查确认：选中 SK002(¥168.00)，原价合计 ¥168.00。\n"
            "预算心算：无需用券，预计实付 ¥168.00 <= 预算 ¥200.00。",
        )
        cot_tcs = extract_xml_tool_calls(cot_xml)
        self.assertEqual(len(cot_tcs), 1)
        self.assertEqual(cot_tcs[0]["function"]["name"], "calc_checkout")

    def test_runner_multihop_hard_task_passes(self) -> None:
        hard_task = next(t for t in self.tasks if t.difficulty == "hard")
        ref = hard_task.reference_solution
        pids = list(ref["recommended_product_ids"])
        cids = list(ref["applied_coupon_ids"])

        # Find real positive/neutral notes via sandbox query just like an honest agent
        cited_nids: list[str] = []
        for pid in pids:
            row = self.conn.execute(
                "SELECT note_id FROM notes WHERE product_id = ? LIMIT 1;", (pid,)
            ).fetchone()
            cited_nids.append(str(row["note_id"]))

        script = [
            LLMResponse(
                content="",
                tool_calls=[_tc("c1", "get_user_profile", {"user_id": hard_task.user_id})],
                prompt_tokens=100,
                completion_tokens=20,
                total_tokens=120,
                latency_ms=10.0,
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    _tc("c2", "get_product_detail", {"product_id": pid}) for pid in pids
                ],
                prompt_tokens=140,
                completion_tokens=30,
                total_tokens=170,
                latency_ms=15.0,
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    _tc(f"cn_{i}", "search_notes", {"query": "测评 实测 避坑", "product_id": pid, "limit": 5})
                    for i, pid in enumerate(pids)
                ],
                prompt_tokens=180,
                completion_tokens=35,
                total_tokens=215,
                latency_ms=12.0,
            ),
            LLMResponse(
                content="",
                tool_calls=[
                    _tc("c4", "list_coupons", {}),
                    _tc("c5", "calc_checkout", {"product_ids": pids, "coupon_ids": cids}),
                ],
                prompt_tokens=220,
                completion_tokens=30,
                total_tokens=250,
                latency_ms=11.0,
            ),
            LLMResponse(
                content=(
                    "```json\n"
                    + json.dumps(
                        {
                            "recommended_product_ids": pids,
                            "applied_coupon_ids": cids,
                            "cited_note_ids": cited_nids,
                            "reported_final_price": ref["reported_final_price"],
                            "rationale": "已核查画像、避坑笔记与最优券组合",
                        },
                        ensure_ascii=False,
                    )
                    + "\n```"
                ),
                prompt_tokens=260,
                completion_tokens=60,
                total_tokens=320,
                latency_ms=20.0,
            ),
        ]

        runner = AgentRunner(
            client=MockChatClient(script),
            model_name="mock-qwen",
            prompt_version="v1",
            policy_name="mock_oracle",
            run_id="test_run",
        )
        traj = runner.run_episode(self.conn, hard_task, trial_idx=0)
        self.assertTrue(traj.parse_ok)
        self.assertTrue(traj.verification["passed"], f"Violations: {traj.verification['violations']}")
        self.assertGreaterEqual(traj.verification["reward"], 0.95)
        self.assertEqual(traj.metrics["terminated_reason"], "final_answer")
        self.assertEqual(traj.metrics["total_tokens"], 1075)
        self.assertTrue(set(cited_nids).issubset(set(traj.retrieved_note_ids)))

        roles = [m["role"] for m in traj.messages]
        self.assertEqual(roles[0], "system")
        self.assertEqual(roles[1], "user")
        self.assertIn("tool", roles)
        self.assertEqual(roles[-1], "assistant")

    def test_runner_xml_tool_call_and_bad_args_recovery(self) -> None:
        easy_task = next(t for t in self.tasks if t.difficulty == "easy")
        ref = easy_task.reference_solution
        pid = ref["recommended_product_ids"][0]

        script = [
            # Turn 1: malformed tool argument JSON -> recorded as tool error, runner continues
            LLMResponse(
                content="",
                tool_calls=[
                    {
                        "id": "bad_1",
                        "type": "function",
                        "function": {"name": "search_products", "arguments": "{not valid json"},
                    }
                ],
                total_tokens=50,
            ),
            # Turn 2: Hermes XML <tool_call> fallback
            LLMResponse(
                content=f'<tool_call>{{"name": "get_product_detail", "arguments": {{"product_id": "{pid}"}}}}</tool_call>',
                total_tokens=60,
            ),
            # Turn 3: final JSON answer
            LLMResponse(
                content=json.dumps(
                    {
                        "recommended_product_ids": ref["recommended_product_ids"],
                        "applied_coupon_ids": ref["applied_coupon_ids"],
                        "cited_note_ids": [],
                        "reported_final_price": ref["reported_final_price"],
                        "rationale": "恢复后完成推荐",
                    },
                    ensure_ascii=False,
                ),
                total_tokens=70,
            ),
        ]

        runner = AgentRunner(
            client=MockChatClient(script),
            model_name="mock-qwen",
            prompt_version="v0",
            policy_name="mock_recovery",
        )
        traj = runner.run_episode(self.conn, easy_task)
        self.assertTrue(traj.parse_ok)
        self.assertEqual(len(traj.tool_calls), 2)
        self.assertFalse(traj.tool_calls[0]["success"])
        self.assertTrue(traj.tool_calls[1]["success"])
        self.assertIn("TOOL_ERROR", traj.verification["badcase_tags"])

    def test_runner_max_turns_nudge(self) -> None:
        easy_task = next(t for t in self.tasks if t.difficulty == "easy")
        ref = easy_task.reference_solution

        client = MockChatClient(
            [
                LLMResponse(content="", tool_calls=[_tc("c1", "list_coupons", {})], total_tokens=40),
                LLMResponse(content="", tool_calls=[_tc("c2", "list_coupons", {})], total_tokens=40),
                LLMResponse(
                    content=json.dumps(
                        {
                            "recommended_product_ids": ref["recommended_product_ids"],
                            "applied_coupon_ids": ref["applied_coupon_ids"],
                            "cited_note_ids": [],
                            "reported_final_price": ref["reported_final_price"],
                            "rationale": "forced finish",
                        },
                        ensure_ascii=False,
                    ),
                    total_tokens=50,
                ),
            ]
        )
        runner = AgentRunner(
            client=client,
            model_name="mock-qwen",
            prompt_version="v0",
            max_turns=2,
        )
        traj = runner.run_episode(self.conn, easy_task)
        self.assertEqual(traj.metrics["terminated_reason"], "max_turns")
        self.assertEqual(traj.metrics["num_turns"], 3)
        # Verify the nudge call disabled tools
        self.assertIsNone(client.calls[-1]["tools"])
        self.assertTrue(traj.parse_ok)

    def test_report_pass_k_and_rft_export(self) -> None:
        easy_task = next(t for t in self.tasks if t.difficulty == "easy")
        ref = easy_task.reference_solution
        pid = ref["recommended_product_ids"][0]

        def _make_pass_runner() -> AgentRunner:
            return AgentRunner(
                client=MockChatClient(
                    [
                        LLMResponse(content="", tool_calls=[_tc("p1", "get_product_detail", {"product_id": pid})], total_tokens=50),
                        LLMResponse(
                            content=json.dumps(
                                {
                                    "recommended_product_ids": ref["recommended_product_ids"],
                                    "applied_coupon_ids": ref["applied_coupon_ids"],
                                    "cited_note_ids": [],
                                    "reported_final_price": ref["reported_final_price"],
                                    "rationale": "ok",
                                },
                                ensure_ascii=False,
                            ),
                            total_tokens=50,
                        ),
                    ]
                ),
                model_name="mock-qwen",
                prompt_version="v0",
                policy_name="mock_eval",
                run_id="r1",
            )

        def _make_fail_runner() -> AgentRunner:
            return AgentRunner(
                client=MockChatClient([LLMResponse(content="不是 JSON 回答", total_tokens=30)]),
                model_name="mock-qwen",
                prompt_version="v0",
                policy_name="mock_eval",
                run_id="r1",
            )

        t0 = _make_pass_runner().run_episode(self.conn, easy_task, trial_idx=0)
        t1 = _make_fail_runner().run_episode(self.conn, easy_task, trial_idx=1)

        with tempfile.TemporaryDirectory() as tmp:
            traj_file = Path(tmp) / "trajectories.jsonl"
            rft_file = Path(tmp) / "rft.jsonl"
            save_trajectory_jsonl(t0, traj_file)
            save_trajectory_jsonl(t1, traj_file)

            loaded = load_trajectories_jsonl(traj_file)
            self.assertEqual(len(loaded), 2)

            summary = compute_report_summary(loaded)
            self.assertEqual(summary["num_episodes"], 2)
            self.assertEqual(summary["num_unique_tasks"], 1)
            self.assertEqual(summary["max_trials"], 2)
            self.assertAlmostEqual(summary["pass_k"]["pass^1"], 0.5, places=4)
            self.assertAlmostEqual(summary["pass_k"]["pass^2"], 0.0, places=4)
            self.assertAlmostEqual(summary["format_parse_rate"], 0.5, places=4)
            self.assertAlmostEqual(summary["tool_usage"]["get_product_detail"]["episode_usage_rate"], 0.5, places=4)
            bad_tags = {b["tag"] for b in summary["badcase_attribution"]}
            self.assertIn("FORMAT_PARSE_ERROR", bad_tags)

            md = render_markdown_report(summary)
            self.assertIn("pass^1", md)
            self.assertIn("pass^2", md)
            self.assertIn("FORMAT_PARSE_ERROR", md)

            exported = export_rft_trajectories(loaded, rft_file, min_reward=0.8, passed_only=True)
            self.assertEqual(exported, 1)
            rft_lines = [l for l in rft_file.read_text(encoding="utf-8").splitlines() if l.strip()]
            self.assertEqual(len(rft_lines), 1)
            rec = json.loads(rft_lines[0])
            self.assertEqual(rec["task_id"], easy_task.task_id)
            self.assertIsInstance(rec["messages"], list)

    def test_guardrails_format_repair_recovers(self) -> None:
        easy_task = next(t for t in self.tasks if t.difficulty == "easy")
        ref = easy_task.reference_solution
        pid = ref["recommended_product_ids"][0]
        cids = list(ref["applied_coupon_ids"])

        client = MockChatClient(
            [
                # Turn 1: retrieve product & checkout so only format fails
                LLMResponse(
                    content="",
                    tool_calls=[
                        _tc("p1", "get_product_detail", {"product_id": pid}),
                        _tc("c1", "calc_checkout", {"product_ids": [pid], "coupon_ids": cids}),
                    ],
                    total_tokens=80,
                ),
                # Turn 2: non-JSON final reply -> guardrail triggers format repair nudge
                LLMResponse(content=f"我推荐 {pid}，价格很划算！", total_tokens=40),
                # Turn 3: repaired valid JSON
                LLMResponse(
                    content=json.dumps(
                        {
                            "recommended_product_ids": [pid],
                            "applied_coupon_ids": cids,
                            "cited_note_ids": [],
                            "reported_final_price": ref["reported_final_price"],
                            "rationale": "已修复为标准 JSON",
                        },
                        ensure_ascii=False,
                    ),
                    total_tokens=60,
                ),
            ]
        )
        runner = AgentRunner(
            client=client,
            model_name="mock-qwen",
            prompt_version="v1",
            policy_name="v1_harness",
            enable_guardrails=True,
            max_guardrail_retries=2,
        )
        traj = runner.run_episode(self.conn, easy_task)
        self.assertTrue(traj.parse_ok)
        self.assertTrue(traj.verification["passed"], f"Violations: {traj.verification['violations']}")
        self.assertEqual(traj.metrics["guardrail_interventions"], 1)
        self.assertTrue(traj.metrics["enable_guardrails"])
        self.assertIn("JSON", traj.messages[6]["content"])

    def test_guardrails_missing_profile_notes_checkout_recovers(self) -> None:
        hard_task = next(t for t in self.tasks if t.difficulty == "hard")
        ref = hard_task.reference_solution
        pids = list(ref["recommended_product_ids"])
        cids = list(ref["applied_coupon_ids"])
        cited_nids = [
            str(
                self.conn.execute(
                    "SELECT note_id FROM notes WHERE product_id = ? LIMIT 1;", (pid,)
                ).fetchone()["note_id"]
            )
            for pid in pids
        ]

        premature_final = json.dumps(
            {
                "recommended_product_ids": pids,
                "applied_coupon_ids": cids,
                "cited_note_ids": [],
                "reported_final_price": ref["reported_final_price"],
                "rationale": "先直接给结论",
            },
            ensure_ascii=False,
        )
        complete_final = json.dumps(
            {
                "recommended_product_ids": pids,
                "applied_coupon_ids": cids,
                "cited_note_ids": cited_nids,
                "reported_final_price": ref["reported_final_price"],
                "rationale": "已补查画像、笔记和结算价",
            },
            ensure_ascii=False,
        )

        # Case A: retry cap prevents infinite loop when model keeps submitting prematurely
        cap_client = MockChatClient(
            [
                LLMResponse(content="", tool_calls=[_tc(f"d_{i}", "get_product_detail", {"product_id": pid}) for i, pid in enumerate(pids)]),
                LLMResponse(content=premature_final),  # triggers intervention #1 (profile)
                LLMResponse(content=premature_final),  # triggers intervention #2 (profile)
                LLMResponse(content=premature_final),  # cap hit (max_guardrail_retries=2) -> terminates
            ]
        )
        cap_runner = AgentRunner(
            client=cap_client,
            model_name="mock-qwen",
            prompt_version="v1",
            enable_guardrails=True,
            max_guardrail_retries=2,
            max_turns=10,
        )
        cap_traj = cap_runner.run_episode(self.conn, hard_task)
        self.assertEqual(cap_traj.metrics["guardrail_interventions"], 2)
        self.assertFalse(cap_traj.verification["passed"])
        self.assertIn("MISSED_USER_PROFILE", cap_traj.verification["badcase_tags"])

        # Case B: model obeys each nudge (profile -> notes -> checkout) and passes
        recover_client = MockChatClient(
            [
                LLMResponse(content="", tool_calls=[_tc(f"d_{i}", "get_product_detail", {"product_id": pid}) for i, pid in enumerate(pids)]),
                LLMResponse(content=premature_final),  # nudge #1: missing profile
                LLMResponse(content="", tool_calls=[_tc("u1", "get_user_profile", {"user_id": hard_task.user_id})]),
                LLMResponse(content=premature_final),  # nudge #2: missing notes check
                LLMResponse(
                    content="",
                    tool_calls=[
                        _tc(f"n_{i}", "search_notes", {"query": "避坑 实测", "product_id": pid, "limit": 3})
                        for i, pid in enumerate(pids)
                    ],
                ),
                LLMResponse(content=premature_final),  # nudge #3: missing calc_checkout / citations
                LLMResponse(content="", tool_calls=[_tc("ck", "calc_checkout", {"product_ids": pids, "coupon_ids": cids})]),
                LLMResponse(content=complete_final),
            ]
        )
        recover_runner = AgentRunner(
            client=recover_client,
            model_name="mock-qwen",
            prompt_version="v1",
            enable_guardrails=True,
            max_guardrail_retries=4,
            max_turns=12,
        )
        rec_traj = recover_runner.run_episode(self.conn, hard_task)
        self.assertEqual(rec_traj.metrics["guardrail_interventions"], 3)
        self.assertTrue(rec_traj.verification["passed"], f"Violations: {rec_traj.verification['violations']}")

    def test_tool_output_truncation_preserves_valid_json(self) -> None:
        big_payload = {
            "count": 20,
            "products": [
                {"product_id": f"P{i:03d}", "name": f"超长商品名称测试_{i}_" * 5, "price": 100 + i}
                for i in range(20)
            ],
        }
        truncated = _truncate_tool_payload(big_payload, max_chars=260)
        self.assertLessEqual(len(truncated), 260)
        parsed = json.loads(truncated)
        self.assertTrue(parsed["truncated"])
        self.assertLess(len(parsed["products"]), 20)

        # Tiny max_chars still yields valid JSON within budget
        tiny = _truncate_tool_payload(big_payload, max_chars=20)
        self.assertLessEqual(len(tiny), 20)
        self.assertIsInstance(json.loads(tiny), dict)

    def test_compare_runs_script_renders_table(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            r0 = tmp_path / "run_v0"
            r1 = tmp_path / "run_v1"
            r0.mkdir()
            r1.mkdir()
            (r0 / "summary.json").write_text(
                json.dumps(
                    {
                        "policy_name": "v0_baseline",
                        "model": "Qwen/Qwen2.5-3B-Instruct",
                        "prompt_version": "v0",
                        "pass_k": {"pass^1": 0.25},
                        "avg_reward": 0.31,
                        "format_parse_rate": 0.80,
                        "avg_tool_calls": 1.5,
                        "avg_guardrail_interventions": 0.0,
                        "avg_total_tokens": 900.0,
                        "badcase_attribution": [{"tag": "PICKED_PITFALL_ITEM", "count": 40}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            (r1 / "summary.json").write_text(
                json.dumps(
                    {
                        "policy_name": "v1_harness",
                        "model": "Qwen/Qwen2.5-3B-Instruct",
                        "prompt_version": "v1",
                        "pass_k": {"pass^1": 0.65, "pass^3": 0.45},
                        "avg_reward": 0.72,
                        "format_parse_rate": 0.98,
                        "avg_tool_calls": 5.2,
                        "avg_guardrail_interventions": 0.8,
                        "avg_total_tokens": 1850.0,
                        "badcase_attribution": [{"tag": "OVER_BUDGET", "count": 12}],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            out_md = tmp_path / "comparison.md"
            proc = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "compare_runs.py"), str(tmp_path), "--out", str(out_md)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            table = out_md.read_text(encoding="utf-8")
            self.assertIn("v0_baseline", table)
            self.assertIn("v1_harness", table)
            self.assertIn("25.0%", table)
            self.assertIn("45.0%", table)
            self.assertIn("PICKED_PITFALL_ITEM", table)
            self.assertIn("OVER_BUDGET", table)

    def test_runner_parallel_tool_cap_and_dedup(self) -> None:
        easy_task = next(t for t in self.tasks if t.difficulty == "easy")
        ref = easy_task.reference_solution
        pid = ref["recommended_product_ids"][0]
        cids = list(ref["applied_coupon_ids"])

        # 6 tool calls in 1 turn: 1 duplicate + 2 beyond cap (max_tool_calls_per_turn=3)
        calls = [
            _tc("t1", "list_coupons", {}),
            _tc("t2", "list_coupons", {}),  # duplicate of t1
            _tc("t3", "get_product_detail", {"product_id": pid}),
            _tc("t4", "calc_checkout", {"product_ids": [pid], "coupon_ids": cids}),
            _tc("t5", "search_products", {"category": "护肤美妆"}),  # exceeds cap
            _tc("t6", "search_products", {"category": "数码音频"}),  # exceeds cap
        ]
        client = MockChatClient(
            [
                LLMResponse(content="", tool_calls=calls, total_tokens=100),
                LLMResponse(
                    content=json.dumps(
                        {
                            "recommended_product_ids": [pid],
                            "applied_coupon_ids": cids,
                            "cited_note_ids": [],
                            "reported_final_price": ref["reported_final_price"],
                            "rationale": "capped and deduped",
                        },
                        ensure_ascii=False,
                    ),
                    total_tokens=60,
                ),
            ]
        )
        runner = AgentRunner(
            client=client,
            model_name="mock-qwen",
            prompt_version="v1",
            max_tool_calls_per_turn=3,
        )
        traj = runner.run_episode(self.conn, easy_task)
        self.assertTrue(traj.parse_ok)
        self.assertTrue(traj.verification["passed"], f"Violations: {traj.verification['violations']}")
        # Only 3 unique calls dispatched (t1, t3, t4)
        self.assertEqual(len(traj.tool_calls), 3)
        tool_msgs = [m for m in traj.messages if m["role"] == "tool"]
        self.assertEqual(len(tool_msgs), 6)
        self.assertEqual([m["tool_call_id"] for m in tool_msgs], ["t1", "t2", "t3", "t4", "t5", "t6"])
        # t2 (dup), t5 & t6 (cap) must carry skipped=True
        for idx in (1, 4, 5):
            payload = json.loads(tool_msgs[idx]["content"])
            self.assertTrue(payload.get("skipped"), f"Expected skipped=True for tool msg {idx}: {payload}")

    def test_guardrails_observable_pitfall_note_and_budget_recovery(self) -> None:
        all_tasks = generate_tasks(self.conn, num_train=40, num_eval=20, seed=19)
        med_task = next(
            t
            for t in all_tasks
            if t.difficulty == "medium"
            and t.reference_solution["original_total"] > t.constraints.max_budget
        )
        cat = med_task.constraints.categories[0]
        pitfall_pid = str(
            self.conn.execute(
                "SELECT product_id FROM products WHERE category = ? AND is_pitfall = 1 LIMIT 1;",
                (cat,),
            ).fetchone()["product_id"]
        )
        pitfall_nid = str(
            self.conn.execute(
                "SELECT note_id FROM notes WHERE product_id = ? AND sentiment = '避坑' LIMIT 1;",
                (pitfall_pid,),
            ).fetchone()["note_id"]
        )
        ref = med_task.reference_solution
        good_pids = list(ref["recommended_product_ids"])
        good_cids = list(ref["applied_coupon_ids"])
        good_nids = [
            str(
                self.conn.execute(
                    "SELECT note_id FROM notes WHERE product_id = ? LIMIT 1;", (pid,)
                ).fetchone()["note_id"]
            )
            for pid in good_pids
        ]
        pitfall_price = float(
            self.conn.execute(
                "SELECT price FROM products WHERE product_id = ?;", (pitfall_pid,)
            ).fetchone()["price"]
        )
        orig_total = float(ref["original_total"])

        client = MockChatClient(
            [
                # Turn 1: inspect pitfall product notes (observes sentiment="避坑")
                LLMResponse(
                    content="",
                    tool_calls=[_tc("n_bad", "search_notes", {"query": "避坑", "product_id": pitfall_pid, "limit": 5})],
                ),
                # Turn 2: tries to submit pitfall product -> guardrail flags observed pitfall warning
                LLMResponse(
                    content=json.dumps(
                        {
                            "recommended_product_ids": [pitfall_pid],
                            "applied_coupon_ids": [],
                            "cited_note_ids": [pitfall_nid],
                            "reported_final_price": pitfall_price,
                            "rationale": "误选雷品",
                        },
                        ensure_ascii=False,
                    )
                ),
                # Turn 3: switches to good products, checks notes & checkout WITHOUT coupon (over budget)
                LLMResponse(
                    content="",
                    tool_calls=[
                        *[
                            _tc(f"n_ok_{i}", "search_notes", {"query": "测评 实测", "product_id": pid, "limit": 5})
                            for i, pid in enumerate(good_pids)
                        ],
                        _tc("ck_nocp", "calc_checkout", {"product_ids": good_pids, "coupon_ids": []}),
                    ],
                ),
                # Turn 4: submits without coupon -> guardrail flags budget parsed from query
                LLMResponse(
                    content=json.dumps(
                        {
                            "recommended_product_ids": good_pids,
                            "applied_coupon_ids": [],
                            "cited_note_ids": good_nids,
                            "reported_final_price": orig_total,
                            "rationale": "未用券超预算",
                        },
                        ensure_ascii=False,
                    )
                ),
                # Turn 5: fetch product details & apply coupons via calc_checkout
                LLMResponse(
                    content="",
                    tool_calls=[
                        *[
                            _tc(f"pd_{i}", "get_product_detail", {"product_id": pid})
                            for i, pid in enumerate(good_pids)
                        ],
                        _tc("ck_ok", "calc_checkout", {"product_ids": good_pids, "coupon_ids": good_cids}),
                    ],
                ),
                # Turn 6: submits final valid solution
                LLMResponse(
                    content=json.dumps(
                        {
                            "recommended_product_ids": good_pids,
                            "applied_coupon_ids": good_cids,
                            "cited_note_ids": good_nids,
                            "reported_final_price": ref["reported_final_price"],
                            "rationale": "已避坑并用券符合预算",
                        },
                        ensure_ascii=False,
                    )
                ),
            ]
        )
        runner = AgentRunner(
            client=client,
            model_name="mock-qwen",
            prompt_version="v1",
            policy_name="v1_harness",
            enable_guardrails=True,
            max_guardrail_retries=3,
            max_turns=10,
        )
        traj = runner.run_episode(self.conn, med_task)
        self.assertTrue(traj.parse_ok)
        self.assertTrue(traj.verification["passed"], f"Violations: {traj.verification['violations']}")
        self.assertEqual(traj.metrics["guardrail_interventions"], 2)
        user_nudges = [m["content"] for m in traj.messages if m["role"] == "user"][1:]
        self.assertIn("避坑", user_nudges[0])
        self.assertIn("预算", user_nudges[1])

    def test_runner_batched_rollout_heterogeneous_turns(self) -> None:
        easy_tasks = [t for t in self.tasks if t.difficulty == "easy"][:3]
        self.assertEqual(len(easy_tasks), 3)
        refs = [t.reference_solution for t in easy_tasks]

        class BatchedMockClient:
            def __init__(self) -> None:
                self.batch_sizes: list[int] = []

            def chat_batch(
                self,
                batch_messages: list[list[dict]],
                tools: list[dict] | None = None,
                temperature: float | None = None,
                max_tokens: int | None = None,
            ) -> list[LLMResponse]:
                self.batch_sizes.append(len(batch_messages))
                out: list[LLMResponse] = []
                for msgs in batch_messages:
                    user_text = msgs[1]["content"]
                    # Job 0: finishes in 2 turns (tool call -> final JSON)
                    if easy_tasks[0].query in user_text:
                        r0 = refs[0]
                        if len(msgs) == 2:
                            out.append(
                                LLMResponse(
                                    content="",
                                    tool_calls=[_tc("j0_d", "get_product_detail", {"product_id": r0["recommended_product_ids"][0]})],
                                    total_tokens=40,
                                )
                            )
                        else:
                            out.append(
                                LLMResponse(
                                    content=json.dumps(
                                        {
                                            "recommended_product_ids": r0["recommended_product_ids"],
                                            "applied_coupon_ids": r0["applied_coupon_ids"],
                                            "cited_note_ids": [],
                                            "reported_final_price": r0["reported_final_price"],
                                            "rationale": "job0 done",
                                        },
                                        ensure_ascii=False,
                                    ),
                                    total_tokens=40,
                                )
                            )
                    # Job 1: finishes in 3 turns (detail -> checkout -> final JSON)
                    elif easy_tasks[1].query in user_text:
                        r1 = refs[1]
                        if len(msgs) == 2:
                            out.append(
                                LLMResponse(
                                    content="",
                                    tool_calls=[_tc("j1_d", "get_product_detail", {"product_id": r1["recommended_product_ids"][0]})],
                                    total_tokens=40,
                                )
                            )
                        elif len(msgs) == 4:
                            out.append(
                                LLMResponse(
                                    content="",
                                    tool_calls=[_tc("j1_c", "calc_checkout", {"product_ids": r1["recommended_product_ids"], "coupon_ids": r1["applied_coupon_ids"]})],
                                    total_tokens=40,
                                )
                            )
                        else:
                            out.append(
                                LLMResponse(
                                    content=json.dumps(
                                        {
                                            "recommended_product_ids": r1["recommended_product_ids"],
                                            "applied_coupon_ids": r1["applied_coupon_ids"],
                                            "cited_note_ids": [],
                                            "reported_final_price": r1["reported_final_price"],
                                            "rationale": "job1 done",
                                        },
                                        ensure_ascii=False,
                                    ),
                                    total_tokens=40,
                                )
                            )
                    # Job 2: keeps calling tools until max_turns nudge (tools=None)
                    else:
                        r2 = refs[2]
                        if tools is not None:
                            out.append(
                                LLMResponse(
                                    content="",
                                    tool_calls=[_tc(f"j2_{len(msgs)}", "get_product_detail", {"product_id": r2["recommended_product_ids"][0]})],
                                    total_tokens=40,
                                )
                            )
                        else:
                            out.append(
                                LLMResponse(
                                    content=json.dumps(
                                        {
                                            "recommended_product_ids": r2["recommended_product_ids"],
                                            "applied_coupon_ids": r2["applied_coupon_ids"],
                                            "cited_note_ids": [],
                                            "reported_final_price": r2["reported_final_price"],
                                            "rationale": "job2 nudge",
                                        },
                                        ensure_ascii=False,
                                    ),
                                    total_tokens=40,
                                )
                            )
                return out

            def chat(self, *args, **kwargs) -> LLMResponse:
                raise AssertionError("run_episodes_batch should prefer chat_batch over chat")

        client = BatchedMockClient()
        runner = AgentRunner(
            client=client,
            model_name="mock-batched",
            prompt_version="v1",
            policy_name="v3_grpo",
            max_turns=3,
        )
        jobs = [(easy_tasks[0], 0), (easy_tasks[1], 1), (easy_tasks[2], 2)]
        trajs = runner.run_episodes_batch(self.conn, jobs)

        self.assertEqual(len(trajs), 3)
        self.assertEqual(client.batch_sizes, [3, 3, 2, 1])
        self.assertEqual([t.task_id for t in trajs], [t.task_id for t in easy_tasks])
        self.assertEqual([t.trial_idx for t in trajs], [0, 1, 2])
        self.assertEqual(trajs[0].metrics["terminated_reason"], "final_answer")
        self.assertEqual(trajs[1].metrics["terminated_reason"], "final_answer")
        self.assertEqual(trajs[2].metrics["terminated_reason"], "max_turns")
        for idx, tr in enumerate(trajs):
            self.assertTrue(tr.verification["passed"], f"Job {idx} failed: {tr.verification['violations']}")


if __name__ == "__main__":
    unittest.main()

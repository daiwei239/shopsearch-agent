"""Offline unit tests for Step 3 training core (SFT generator, masking, GRPO math, sync)."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import publish_results
from shopsearch_agent.eval.tasks import generate_tasks
from shopsearch_agent.sandbox.schema import init_db
from shopsearch_agent.sandbox.seed_data import populate_seed_data
from shopsearch_agent.train.grpo_core import (
    AdaptiveHardTaskSampler,
    compute_group_advantages,
    compute_grpo_objective_scalar,
    select_curriculum_tasks,
)
from shopsearch_agent.train.masking import (
    assert_no_double_encoded_tool_args,
    normalize_messages_for_hf_template,
    tokenize_chat_with_assistant_mask,
)
from shopsearch_agent.train.sft_data import build_sft_dataset


class FakeTokenizer:
    """Deterministic fake tokenizer to verify assistant-only observation masking."""

    _ROLE_TOKEN = {"system": 1, "user": 2, "assistant": 3, "tool": 4}

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tokenize: bool = True,
        add_generation_prompt: bool = False,
    ) -> list[int]:
        ids: list[int] = [99] if tools else []
        for m in messages:
            role_tok = self._ROLE_TOKEN[m["role"]]
            ids.append(role_tok)
            content_len = max(1, len(str(m.get("content", ""))) // 4)
            if m.get("tool_calls"):
                content_len += 2 * len(m["tool_calls"])
            ids.extend([role_tok * 10 + k for k in range(content_len)])
            ids.append(0)  # turn end token
        if add_generation_prompt:
            ids.append(3)  # assistant header token
        return ids


class TestTrainStep3(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = init_db(":memory:")
        populate_seed_data(self.conn, seed=42)
        self.all_tasks = generate_tasks(self.conn, num_train=30, num_eval=10, seed=42)
        self.train_tasks = [t for t in self.all_tasks if t.split == "train"]
        self.eval_tasks = [t for t in self.all_tasks if t.split == "eval"]

    def tearDown(self) -> None:
        self.conn.close()

    def test_expert_sft_generator_passes_verifier_and_blocks_eval_leakage(self) -> None:
        # Anti-leakage: eval tasks MUST be rejected unless allow_non_train=True
        with self.assertRaises(ValueError):
            build_sft_dataset(self.conn, self.eval_tasks)

        train_recs, val_recs, stats = build_sft_dataset(
            self.conn,
            self.train_tasks,
            seed=42,
            val_ratio=0.15,
            prompt_version="v1",
        )
        self.assertEqual(stats["pass_rate"], 1.0, f"Skipped: {stats['skipped_task_ids']}")
        self.assertEqual(len(train_recs) + len(val_recs), len(self.train_tasks))
        self.assertGreater(len(val_recs), 0)
        self.assertGreaterEqual(stats["avg_reward"], 0.95)
        self.assertGreater(stats["pitfall_rejection_count"], 0)

        for rec in train_recs[:5]:
            roles = [m["role"] for m in rec["messages"]]
            self.assertEqual(roles[0], "system")
            self.assertEqual(roles[1], "user")
            self.assertIn("tool", roles)
            self.assertEqual(roles[-1], "assistant")
            final_obj = json.loads(rec["messages"][-1]["content"])
            self.assertIn("recommended_product_ids", final_obj)
            self.assertIn("reported_final_price", final_obj)

    def test_expert_sft_budget_backtracking_and_max_price_filter(self) -> None:
        train_recs, val_recs, stats = build_sft_dataset(
            self.conn,
            self.train_tasks,
            seed=42,
            val_ratio=0.10,
            prompt_version="v1",
            backtrack_budget_prob=1.0,
            use_max_price_filter=True,
        )
        self.assertEqual(stats["pass_rate"], 1.0, f"Skipped: {stats['skipped_task_ids']}")
        self.assertGreater(stats["budget_backtrack_count"], 0)
        task_map = {t.task_id: t for t in self.train_tasks}

        found_backtrack_pair = False
        for rec in train_recs + val_recs:
            if not rec.get("budget_backtrack_kind"):
                continue
            budget = task_map[rec["task_id"]].constraints.max_budget
            checkouts = [
                json.loads(m["content"])
                for m in rec["messages"]
                if m.get("role") == "tool" and m.get("name") == "calc_checkout"
            ]
            if (
                len(checkouts) >= 2
                and float(checkouts[0]["final_price"]) > budget + 1e-6
                and float(checkouts[-1]["final_price"]) <= budget + 1e-6
            ):
                found_backtrack_pair = True
                break
        self.assertTrue(
            found_backtrack_pair,
            "Expected at least one trajectory with over-budget first calc_checkout and compliant final calc_checkout",
        )

    def test_expert_sft_clean_cot_passes_verifier_and_masks_correctly(self) -> None:
        class QwenLikeTokenizer:
            def apply_chat_template(
                self,
                messages: list[dict[str, Any]],
                tools: list[dict[str, Any]] | None = None,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
            ) -> str:
                parts: list[str] = []
                for m in messages:
                    content = str(m.get("content") or "")
                    if content:
                        parts.append(content)
                    for tc in m.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        args_json = json.dumps(fn.get("arguments"), ensure_ascii=False)
                        parts.append(
                            f'<tool_call>\n{{"name": "{fn.get("name")}", "arguments": {args_json}}}\n</tool_call>'
                        )
                return "\n".join(parts)

        train_recs, val_recs, stats = build_sft_dataset(
            self.conn,
            self.train_tasks,
            seed=42,
            val_ratio=0.10,
            prompt_version="v1",
            backtrack_budget_prob=0.0,
            use_max_price_filter=True,
            clean_cot=True,
        )
        self.assertEqual(stats["pass_rate"], 1.0, f"Skipped: {stats['skipped_task_ids']}")
        self.assertEqual(stats["budget_backtrack_count"], 0)
        self.assertTrue(stats["clean_cot"])
        self.assertEqual(stats["clean_cot_count"], len(self.train_tasks))

        for rec in train_recs + val_recs:
            msgs = rec["messages"]
            found_cot_checkout = False
            for m in msgs:
                if m.get("role") == "tool":
                    self.assertNotIn("is_pitfall", str(m.get("content", "")))
                    self.assertNotIn("pitfall_reason", str(m.get("content", "")))
                if m.get("role") == "assistant" and m.get("tool_calls"):
                    if any(
                        (tc.get("function") or {}).get("name") == "calc_checkout"
                        for tc in m["tool_calls"]
                    ):
                        content = str(m.get("content") or "")
                        self.assertIn("筛查确认", content)
                        self.assertIn("预算心算", content)
                        self.assertNotIn("is_pitfall", content)
                        found_cot_checkout = True
            self.assertTrue(found_cot_checkout, f"Missing Clean CoT calc_checkout turn in {rec['task_id']}")

        rendered = assert_no_double_encoded_tool_args(
            QwenLikeTokenizer(), train_recs[0]["messages"], tools=[{"type": "function"}]
        )
        self.assertIn("预算心算", rendered)
        self.assertNotIn('\\"product_ids\\"', rendered)

    def test_assistant_token_masking_masks_observations_only(self) -> None:
        tok = FakeTokenizer()
        messages = [
            {"role": "system", "content": "system prompt text"},
            {"role": "user", "content": "user query text"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_products", "arguments": "{}"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "search_products", "content": "long tool output json payload"},
            {"role": "assistant", "content": '{"recommended_product_ids": ["SK001"]}'},
        ]
        out = tokenize_chat_with_assistant_mask(
            tok, messages, tools=[{"type": "function"}], max_length=256
        )
        self.assertEqual(len(out["input_ids"]), len(out["labels"]))
        self.assertEqual(len(out["input_ids"]), len(out["assistant_mask"]))
        self.assertGreater(sum(out["assistant_mask"]), 0)

        # Tool observation & system/user tokens must all have label == -100
        for tid, lbl, m in zip(out["input_ids"], out["labels"], out["assistant_mask"]):
            if m == 0:
                self.assertEqual(lbl, -100)
            else:
                self.assertEqual(lbl, tid)
                # Ensure no system(10..), user(20..), or tool(40..) tokens were unmasked
                self.assertFalse(40 <= tid < 50, f"Tool observation token leaked into loss: {tid}")
                self.assertFalse(10 <= tid < 20, f"System token leaked into loss: {tid}")
                self.assertFalse(20 <= tid < 30, f"User token leaked into loss: {tid}")

    def test_grpo_group_advantages_and_masked_objective(self) -> None:
        # Zero-variance group must be skipped cleanly
        adv0, is_zero = compute_group_advantages([0.5, 0.5, 0.5, 0.5])
        self.assertTrue(is_zero)
        self.assertEqual(adv0, [0.0, 0.0, 0.0, 0.0])

        # Non-zero-variance group normalizes to mean=0, std=1
        advs, is_zero2 = compute_group_advantages([0.0, 0.5, 1.0, 0.5])
        self.assertFalse(is_zero2)
        self.assertAlmostEqual(sum(advs), 0.0, places=5)
        self.assertGreater(advs[2], advs[0])

        # Masked positions (mask=0) must have zero influence on loss or KL
        loss_a, kl_a = compute_grpo_objective_scalar(
            new_logps=[-1.0, -2.0, -999.0],
            old_logps=[-1.0, -2.0, 0.0],
            ref_logps=[-1.0, -2.0, 50.0],
            mask=[1, 1, 0],
            advantage=1.5,
            clip_eps=0.2,
            kl_beta=0.04,
        )
        self.assertAlmostEqual(kl_a, 0.0, places=6)
        self.assertAlmostEqual(loss_a, -1.5, places=6)

        # KL must be strictly positive when new_logps != ref_logps
        _, kl_b = compute_grpo_objective_scalar(
            new_logps=[-1.2, -1.8],
            old_logps=[-1.0, -2.0],
            ref_logps=[-1.0, -2.0],
            mask=[1, 1],
            advantage=1.0,
        )
        self.assertGreater(kl_b, 0.0)

        # Curriculum sampling returns requested batch size
        sampled = select_curriculum_tasks(self.train_tasks, batch_size=6, rng=random.Random(7))
        self.assertEqual(len(sampled), 6)

    def test_dapo_clip_higher_and_dr_grpo_advantages(self) -> None:
        # Dr.GRPO mean-centered advantages (norm_by_std=False)
        adv_raw, is_zero = compute_group_advantages([0.2, 0.6, 1.0, 0.6], norm_by_std=False)
        self.assertFalse(is_zero)
        self.assertAlmostEqual(sum(adv_raw), 0.0, places=6)
        self.assertAlmostEqual(adv_raw[2], 0.4, places=6)
        self.assertAlmostEqual(adv_raw[0], -0.4, places=6)

        # Clip-Higher allows positive advantage ratio up to 1 + clip_eps_high (1.28)
        # while symmetric clip caps at 1.20
        lp_new = -0.75  # diff = +0.25 -> ratio = exp(0.25) ~= 1.284
        lp_old = -1.0
        loss_sym, _ = compute_grpo_objective_scalar(
            new_logps=[lp_new],
            old_logps=[lp_old],
            ref_logps=[lp_old],
            mask=[1],
            advantage=1.0,
            clip_eps=0.2,
            kl_beta=0.0,
            clip_eps_high=0.2,
        )
        loss_dapo, _ = compute_grpo_objective_scalar(
            new_logps=[lp_new],
            old_logps=[lp_old],
            ref_logps=[lp_old],
            mask=[1],
            advantage=1.0,
            clip_eps=0.2,
            kl_beta=0.0,
            clip_eps_high=0.28,
        )
        self.assertAlmostEqual(loss_sym, -1.20, places=5)
        self.assertAlmostEqual(loss_dapo, -1.28, places=5)
        self.assertLess(loss_dapo, loss_sym)

    def test_adaptive_hard_task_sampler_prioritizes_mixed_and_downweights_mastered(self) -> None:
        t_mixed, t_mastered, t_unseen, t_stuck = self.train_tasks[:4]
        uniform_w = {"easy": 1.0, "medium": 1.0, "hard": 1.0}
        sampler = AdaptiveHardTaskSampler(
            [t_mixed, t_mastered, t_unseen, t_stuck],
            curriculum_weights=uniform_w,
        )
        # Mixed outcome -> highest weight (2.0)
        sampler.update(t_mixed.task_id, [True, False, True, False], is_zero_var=False)
        # Mastered -> lowest weight (0.25)
        sampler.update(t_mastered.task_id, [True, True, True, True], is_zero_var=True)
        # Stuck zero-variance x3 -> cooled down (0.5)
        for _ in range(3):
            sampler.update(t_stuck.task_id, [False, False, False, False], is_zero_var=True)

        w_mixed = sampler.task_weight(t_mixed)
        w_unseen = sampler.task_weight(t_unseen)
        w_stuck = sampler.task_weight(t_stuck)
        w_mastered = sampler.task_weight(t_mastered)
        self.assertGreater(w_mixed, w_unseen)
        self.assertGreater(w_unseen, w_stuck)
        self.assertGreater(w_stuck, w_mastered)

        picked = sampler.sample(2, rng=random.Random(123), exclude_ids={t_mastered.task_id})
        self.assertEqual(len(picked), 2)
        self.assertEqual(len({t.task_id for t in picked}), 2)
        self.assertNotIn(t_mastered.task_id, {t.task_id for t in picked})

    def test_hf_template_normalization_prevents_double_encoded_tool_args(self) -> None:
        class QwenLikeTokenizer:
            """Replicates Qwen2.5 Jinja `tool_call.arguments | tojson` behavior."""

            def apply_chat_template(
                self,
                messages: list[dict[str, Any]],
                tools: list[dict[str, Any]] | None = None,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
            ) -> str:
                parts: list[str] = []
                for m in messages:
                    for tc in m.get("tool_calls") or []:
                        fn = tc.get("function") or {}
                        args_json = json.dumps(fn.get("arguments"), ensure_ascii=False)
                        parts.append(
                            f'<tool_call>\n{{"name": "{fn.get("name")}", "arguments": {args_json}}}\n</tool_call>'
                        )
                return "\n".join(parts)

        class BrokenDoubleEncodingTokenizer:
            def apply_chat_template(
                self,
                messages: list[dict[str, Any]],
                tools: list[dict[str, Any]] | None = None,
                tokenize: bool = False,
                add_generation_prompt: bool = False,
            ) -> str:
                return '<tool_call>\n{"name": "get_user_profile", "arguments": "{\\"user_id\\": \\"U005\\"}"}\n</tool_call>'

        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "usr"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "get_user_profile",
                            "arguments": '{"user_id": "U005"}',
                        },
                    },
                    {
                        "id": "c2",
                        "type": "function",
                        "function": {
                            "name": "search_products",
                            "arguments": {"category": "露营装备"},
                        },
                    },
                    {
                        "id": "c3",
                        "type": "function",
                        "function": {
                            "name": "bad_call",
                            "arguments": "{not valid json",
                        },
                    },
                ],
            },
        ]

        norm = normalize_messages_for_hf_template(messages)
        # Original messages must NOT be mutated
        self.assertIsInstance(messages[2]["tool_calls"][0]["function"]["arguments"], str)
        # Valid JSON string -> dict
        self.assertEqual(
            norm[2]["tool_calls"][0]["function"]["arguments"], {"user_id": "U005"}
        )
        # Dict stays untouched
        self.assertEqual(
            norm[2]["tool_calls"][1]["function"]["arguments"], {"category": "露营装备"}
        )
        # Malformed JSON string is safely left as-is
        self.assertEqual(
            norm[2]["tool_calls"][2]["function"]["arguments"], "{not valid json"
        )

        # Clean Qwen-like rendering passes sanity check without double-encoding
        qwen_msgs = [messages[0], messages[1], {
            "role": "assistant",
            "content": "",
            "tool_calls": [messages[2]["tool_calls"][0]],
        }]
        rendered = assert_no_double_encoded_tool_args(
            QwenLikeTokenizer(), qwen_msgs, tools=[{"type": "function"}]
        )
        self.assertIn('"arguments": {"user_id": "U005"}', rendered)
        self.assertNotIn('\\"user_id\\"', rendered)

        # Double-encoded output MUST fail fast with ValueError
        with self.assertRaises(ValueError):
            assert_no_double_encoded_tool_args(
                BrokenDoubleEncodingTokenizer(), qwen_msgs, tools=[{"type": "function"}]
            )

    def test_publish_results_copies_only_lightweight_files(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "drive_eval"
            dst = Path(tmp) / "repo_results"
            (src / "v2_sft").mkdir(parents=True)
            (src / "v2_sft" / "summary.json").write_text("{}", encoding="utf-8")
            (src / "v2_sft" / "report.md").write_text("# report", encoding="utf-8")
            (src / "v2_sft" / "trajectories.jsonl").write_text("heavy", encoding="utf-8")
            (src / "v2_sft" / "adapter_model.safetensors").write_bytes(b"weights")
            (src / "grpo_metrics.jsonl").write_text("{}\n", encoding="utf-8")

            copied = publish_results.copy_lightweight_results(src, dst)
            rel_names = sorted(str(p.relative_to(dst)).replace("\\", "/") for p in copied)
            self.assertEqual(
                rel_names,
                ["grpo_metrics.jsonl", "v2_sft/report.md", "v2_sft/summary.json"],
            )
            self.assertFalse((dst / "v2_sft" / "trajectories.jsonl").exists())
            self.assertFalse((dst / "v2_sft" / "adapter_model.safetensors").exists())


if __name__ == "__main__":
    unittest.main()

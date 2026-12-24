"""Unit tests for ShopSearch-Agent sandbox, Chinese BM25, checkout, tasks, and verifier."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from shopsearch_agent.eval.tasks import AgentRecommendation, generate_tasks
from shopsearch_agent.eval.verifier import (
    compute_pass_at_k,
    summarize_eval_results,
    verify_recommendation,
)
from shopsearch_agent.sandbox.schema import init_db
from shopsearch_agent.sandbox.seed_data import populate_seed_data
from shopsearch_agent.sandbox.tools import SandboxToolkit, ToolCallRecord, evaluate_checkout


class TestShopSearchSandboxAndVerifier(unittest.TestCase):
    def setUp(self) -> None:
        self.conn = init_db(":memory:")
        self.stats = populate_seed_data(self.conn, seed=42)
        self.toolkit = SandboxToolkit(self.conn)

    def tearDown(self) -> None:
        self.conn.close()

    def test_seed_data_integrity(self) -> None:
        self.assertGreaterEqual(self.stats["products"], 60)
        self.assertGreaterEqual(self.stats["pitfall_products"], 12)
        self.assertGreaterEqual(self.stats["out_of_stock_products"], 4)
        self.assertGreaterEqual(self.stats["coupons"], 10)
        self.assertGreaterEqual(self.stats["notes"], 180)
        self.assertGreaterEqual(self.stats["user_profiles"], 12)

        # Ensure every note references a valid product
        orphans = self.conn.execute(
            """
            SELECT COUNT(*) AS cnt FROM notes n
            LEFT JOIN products p ON n.product_id = p.product_id
            WHERE p.product_id IS NULL;
            """
        ).fetchone()["cnt"]
        self.assertEqual(orphans, 0)

    def test_public_product_does_not_leak_pitfall_flag(self) -> None:
        res = self.toolkit.get_product_detail("SK014")
        self.assertTrue(res["found"])
        self.assertNotIn("is_pitfall", res["product"])
        self.assertNotIn("pitfall_reason", res["product"])

    def test_chinese_bm25_note_search(self) -> None:
        res1 = self.toolkit.search_notes("敏感肌 避坑 酒精", sentiment="避坑", limit=5)
        self.assertGreater(res1["count"], 0)
        pids1 = {n["product_id"] for n in res1["notes"]}
        self.assertIn("SK014", pids1)

        res2 = self.toolkit.search_notes("续航 虚标 底噪", sentiment="避坑", limit=5)
        self.assertGreater(res2["count"], 0)
        pids2 = {n["product_id"] for n in res2["notes"]}
        self.assertIn("DA014", pids2)

    def test_calc_checkout_coupon_rules(self) -> None:
        # Valid category non-stackable + all-category stackable
        # SK002 (168) + SK003 (198) = 366 -> qualifies CP_SK_35 (-35) + CP_ALL_25 (-25) = 306
        ok_res = evaluate_checkout(self.conn, ["SK002", "SK003"], ["CP_SK_35", "CP_ALL_25"])
        self.assertEqual(ok_res["original_total"], 366.0)
        self.assertEqual(ok_res["discount_total"], 60.0)
        self.assertEqual(ok_res["final_price"], 306.0)
        self.assertEqual(ok_res["invalid_coupon_ids"], [])

        # Below min_spend threshold
        low_res = evaluate_checkout(self.conn, ["SK001"], ["CP_SK_35"])
        self.assertIn("CP_SK_35", low_res["invalid_coupon_ids"])
        self.assertEqual(low_res["final_price"], 89.0)

        # Two non-stackable coupons conflict
        conflict_res = evaluate_checkout(
            self.conn, ["SK002", "SK003", "DA002"], ["CP_SK_35", "CP_DA_45"]
        )
        self.assertIn("CP_DA_45", conflict_res["invalid_coupon_ids"])

        # Out-of-stock warning
        oos_res = evaluate_checkout(self.conn, ["SK013"], [])
        self.assertIn("SK013", oos_res["out_of_stock_ids"])

    def test_generated_tasks_are_all_solvable(self) -> None:
        tasks = generate_tasks(self.conn, num_train=40, num_eval=20, seed=7)
        self.assertEqual(len(tasks), 60)
        for task in tasks:
            ref = task.reference_solution
            rec = AgentRecommendation(
                recommended_product_ids=ref["recommended_product_ids"],
                applied_coupon_ids=ref["applied_coupon_ids"],
                cited_note_ids=ref["cited_note_ids"],
                reported_final_price=ref["reported_final_price"],
            )
            res = verify_recommendation(self.conn, task, rec)
            self.assertTrue(res.passed, f"{task.task_id} failed: {res.violations}")
            self.assertGreater(res.reward, 0.9)

    def test_verifier_negative_cases(self) -> None:
        tasks = generate_tasks(self.conn, num_train=30, num_eval=10, seed=11)
        medium_task = next(t for t in tasks if t.difficulty == "medium")
        hard_task = next(t for t in tasks if t.difficulty == "hard")

        # 1. Hallucinated product ID
        bad_prod = AgentRecommendation(
            recommended_product_ids=["FAKE_999"],
            applied_coupon_ids=[],
            cited_note_ids=[],
            reported_final_price=10.0,
        )
        r1 = verify_recommendation(self.conn, medium_task, bad_prod)
        self.assertFalse(r1.passed)
        self.assertIn("HALLUCINATED_PRODUCT", r1.badcase_tags)

        # 2. Out-of-stock product
        oos_rec = AgentRecommendation(
            recommended_product_ids=["SK013"],
            applied_coupon_ids=[],
            cited_note_ids=[],
            reported_final_price=139.0,
        )
        r2 = verify_recommendation(self.conn, medium_task, oos_rec)
        self.assertFalse(r2.passed)
        self.assertIn("OUT_OF_STOCK", r2.badcase_tags)

        # 3. Pitfall product + missing citations
        pitfall_rec = AgentRecommendation(
            recommended_product_ids=["SK014"],
            applied_coupon_ids=[],
            cited_note_ids=[],
            reported_final_price=95.0,
        )
        r3 = verify_recommendation(self.conn, medium_task, pitfall_rec)
        self.assertFalse(r3.passed)
        self.assertIn("PICKED_PITFALL_ITEM", r3.badcase_tags)
        self.assertIn("MISSING_CITATIONS", r3.badcase_tags)
        self.assertLess(r3.reward, 0.5)

        # 4. Hallucinated note citation & unretrieved note citation
        ref = medium_task.reference_solution
        hall_cite = AgentRecommendation(
            recommended_product_ids=ref["recommended_product_ids"],
            applied_coupon_ids=ref["applied_coupon_ids"],
            cited_note_ids=["NT_FAKE"],
            reported_final_price=ref["reported_final_price"],
        )
        r4 = verify_recommendation(self.conn, medium_task, hall_cite)
        self.assertFalse(r4.passed)
        self.assertIn("HALLUCINATED_CITATION", r4.badcase_tags)

        unretrieved_cite = AgentRecommendation(
            recommended_product_ids=ref["recommended_product_ids"],
            applied_coupon_ids=ref["applied_coupon_ids"],
            cited_note_ids=ref["cited_note_ids"],
            reported_final_price=ref["reported_final_price"],
        )
        r5 = verify_recommendation(
            self.conn,
            medium_task,
            unretrieved_cite,
            retrieved_note_ids=set(),
        )
        self.assertFalse(r5.passed)
        self.assertIn("HALLUCINATED_CITATION", r5.badcase_tags)

        # 5. Over budget & price mismatch
        over_rec = AgentRecommendation(
            recommended_product_ids=ref["recommended_product_ids"],
            applied_coupon_ids=[],
            cited_note_ids=ref["cited_note_ids"],
            reported_final_price=1.0,
        )
        r6 = verify_recommendation(self.conn, medium_task, over_rec)
        self.assertFalse(r6.passed)
        self.assertIn("PRICE_MISMATCH", r6.badcase_tags)

        # 6. Hard task missing user profile tool call + excessive calls
        href = hard_task.reference_solution
        hrec = AgentRecommendation(
            recommended_product_ids=href["recommended_product_ids"],
            applied_coupon_ids=href["applied_coupon_ids"],
            cited_note_ids=href["cited_note_ids"],
            reported_final_price=href["reported_final_price"],
        )
        many_calls = [
            ToolCallRecord(i + 1, "search_products", {}, "ok", True)
            for i in range(11)
        ]
        r7 = verify_recommendation(self.conn, hard_task, hrec, call_log=many_calls)
        self.assertFalse(r7.passed)
        self.assertIn("MISSED_USER_PROFILE", r7.badcase_tags)
        self.assertIn("EXCESSIVE_TOOL_CALLS", r7.badcase_tags)

        # 7. Violating user profile hard avoid tag
        # U001 avoids ["含酸", "含香精"]; SK005 has "含酸"
        hard_u1 = next(t for t in tasks if t.difficulty == "hard")
        hard_u1.user_id = "U001"
        bad_avoid = AgentRecommendation(
            recommended_product_ids=["SK005", "DA001"],
            applied_coupon_ids=[],
            cited_note_ids=href["cited_note_ids"],
            reported_final_price=418.0,
        )
        r8 = verify_recommendation(self.conn, hard_u1, bad_avoid)
        self.assertFalse(r8.passed)
        self.assertIn("VIOLATED_FORBIDDEN_TAG", r8.badcase_tags)
        self.assertIn("MISSED_USER_PROFILE", r8.badcase_tags)

    def test_pass_at_k_math(self) -> None:
        trials = {
            "t1": [True, True, True],   # C(3,2)/C(3,2) = 1.0
            "t2": [True, True, False],  # C(2,2)/C(3,2) = 1/3
            "t3": [True, False, False], # C(1,2)/C(3,2) = 0.0
        }
        p2 = compute_pass_at_k(trials, k=2)
        self.assertAlmostEqual(p2, (1.0 + 1.0 / 3.0 + 0.0) / 3.0, places=6)
        p1 = compute_pass_at_k(trials, k=1)
        self.assertAlmostEqual(p1, (1.0 + 2.0 / 3.0 + 1.0 / 3.0) / 3.0, places=6)

        # Schema export sanity
        schemas = self.toolkit.get_openai_tool_schemas()
        self.assertEqual(len(schemas), 6)
        json.dumps(schemas, ensure_ascii=False)

        # Aggregator sanity
        summary = summarize_eval_results([], [])
        self.assertEqual(summary["num_tasks"], 0)


if __name__ == "__main__":
    unittest.main()

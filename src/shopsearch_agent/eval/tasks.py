"""Stratified, guaranteed-solvable shopping task generator (easy / medium / hard)."""

from __future__ import annotations

import json
import random
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from shopsearch_agent.sandbox.tools import evaluate_checkout


@dataclass
class TaskConstraints:
    """Hard and verifiable constraints for a shopping planning task."""

    categories: list[str]
    min_items: int
    max_items: int
    max_budget: float
    required_tags: list[str] = field(default_factory=list)
    forbidden_tags: list[str] = field(default_factory=list)
    avoid_pitfalls: bool = True
    require_user_profile: bool = False
    require_note_citations: bool = False
    min_rating: float = 0.0


@dataclass
class ShoppingTask:
    """Single task instance stored in train.jsonl / eval.jsonl."""

    task_id: str
    split: str  # "train" | "eval"
    difficulty: str  # "easy" | "medium" | "hard"
    user_id: str
    query: str
    constraints: TaskConstraints
    reference_solution: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "split": self.split,
            "difficulty": self.difficulty,
            "user_id": self.user_id,
            "query": self.query,
            "constraints": asdict(self.constraints),
            "reference_solution": self.reference_solution,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ShoppingTask":
        return cls(
            task_id=str(data["task_id"]),
            split=str(data["split"]),
            difficulty=str(data["difficulty"]),
            user_id=str(data["user_id"]),
            query=str(data["query"]),
            constraints=TaskConstraints(**data["constraints"]),
            reference_solution=dict(data["reference_solution"]),
        )


@dataclass
class AgentRecommendation:
    """Final structured output produced by an agent policy."""

    recommended_product_ids: list[str] = field(default_factory=list)
    applied_coupon_ids: list[str] = field(default_factory=list)
    cited_note_ids: list[str] = field(default_factory=list)
    reported_final_price: float | None = None
    rationale: str = ""


def _best_coupon_combo(
    conn: sqlite3.Connection,
    product_ids: list[str],
    coupons: list[dict[str, Any]],
) -> tuple[list[str], float, float]:
    """Find the highest-discount valid coupon combination for a bundle.

    Enforces at most 1 non-stackable coupon + any eligible stackable coupons.
    """
    base = evaluate_checkout(conn, product_ids, [])
    original = base["original_total"]
    cat_subtotals: dict[str, float] = {}
    for item in base["items"]:
        cat_subtotals[item["category"]] = (
            cat_subtotals.get(item["category"], 0.0) + item["price"]
        )

    eligible_stackable: list[dict[str, Any]] = []
    eligible_non_stackable: list[dict[str, Any]] = []
    for c in coupons:
        spend = original if c["category"] == "全品类" else cat_subtotals.get(c["category"], 0.0)
        if spend + 1e-9 >= c["min_spend"]:
            if c["stackable"]:
                eligible_stackable.append(c)
            else:
                eligible_non_stackable.append(c)

    best_ns: list[str] = []
    best_ns_discount = 0.0
    if eligible_non_stackable:
        top_ns = max(eligible_non_stackable, key=lambda x: x["discount"])
        best_ns = [top_ns["coupon_id"]]
        best_ns_discount = top_ns["discount"]

    chosen = best_ns + [c["coupon_id"] for c in eligible_stackable]
    checked = evaluate_checkout(conn, product_ids, chosen)
    if checked["invalid_coupon_ids"]:
        return [], original, original
    return chosen, original, checked["final_price"]


def _load_catalog_state(conn: sqlite3.Connection) -> tuple[list[dict], list[dict], list[dict], dict[str, list[str]]]:
    products: list[dict] = []
    for r in conn.execute("SELECT * FROM products ORDER BY product_id;").fetchall():
        products.append(
            {
                "product_id": str(r["product_id"]),
                "name": str(r["name"]),
                "category": str(r["category"]),
                "price": float(r["price"]),
                "rating": float(r["rating"]),
                "stock": int(r["stock"]),
                "tags": json.loads(r["tags_json"]),
                "is_pitfall": int(r["is_pitfall"]),
            }
        )

    coupons: list[dict] = []
    for r in conn.execute("SELECT * FROM coupons ORDER BY coupon_id;").fetchall():
        coupons.append(
            {
                "coupon_id": str(r["coupon_id"]),
                "title": str(r["title"]),
                "category": str(r["category"]),
                "min_spend": float(r["min_spend"]),
                "discount": float(r["discount"]),
                "stackable": bool(r["stackable"]),
            }
        )

    users: list[dict] = []
    for r in conn.execute("SELECT * FROM user_profiles ORDER BY user_id;").fetchall():
        users.append(
            {
                "user_id": str(r["user_id"]),
                "name": str(r["name"]),
                "preferences": json.loads(r["preferences_json"]),
                "avoids": json.loads(r["avoids_json"]),
                "budget_tier": str(r["budget_tier"]),
            }
        )

    notes_by_product: dict[str, list[str]] = {}
    for r in conn.execute(
        "SELECT note_id, product_id, sentiment FROM notes WHERE sentiment = '种草' ORDER BY likes DESC;"
    ).fetchall():
        notes_by_product.setdefault(str(r["product_id"]), []).append(str(r["note_id"]))

    return products, coupons, users, notes_by_product


def _make_single_task(
    conn: sqlite3.Connection,
    rng: random.Random,
    task_id: str,
    split: str,
    difficulty: str,
    products: list[dict],
    coupons: list[dict],
    users: list[dict],
    notes_by_product: dict[str, list[str]],
) -> ShoppingTask | None:
    good_in_stock = [p for p in products if p["stock"] > 0 and p["is_pitfall"] == 0]
    by_cat: dict[str, list[dict]] = {}
    for p in good_in_stock:
        by_cat.setdefault(p["category"], []).append(p)
    categories_all = list(by_cat.keys())
    if not categories_all:
        return None

    user = rng.choice(users)
    user_avoids = set(user["avoids"])

    if difficulty == "easy":
        # Single category, 1 item, clear budget + 1 required tag
        p = rng.choice(good_in_stock)
        req_tag = rng.choice(p["tags"])
        # Modest headroom, allow pitfall check off or on (keep avoid_pitfalls=False only? Better: True so oracle & naive differ cleanly)
        budget = float(round(p["price"] + rng.choice([10, 20, 30, 50]), 0))
        min_rating = rng.choice([4.5, 4.6])
        templates = [
            f"我想买一款{p['category']}的靠谱单品，必须满足「{req_tag}」，评分不低于{min_rating}，预算不超过¥{int(budget)}。",
            f"帮我在「{p['category']}」里挑1件带「{req_tag}」标签且有货的商品，评分≥{min_rating}，到手价控制在¥{int(budget)}以内。",
            f"预算¥{int(budget)}以内，想找1件「{p['category']}」类目下符合「{req_tag}」的好评商品（评分≥{min_rating}）。",
        ]
        constraints = TaskConstraints(
            categories=[p["category"]],
            min_items=1,
            max_items=1,
            max_budget=budget,
            required_tags=[req_tag],
            forbidden_tags=[],
            avoid_pitfalls=False,
            require_user_profile=False,
            require_note_citations=False,
            min_rating=min_rating,
        )
        cids, orig, final = _best_coupon_combo(conn, [p["product_id"]], coupons)
        ref = {
            "recommended_product_ids": [p["product_id"]],
            "applied_coupon_ids": cids,
            "cited_note_ids": notes_by_product.get(p["product_id"], [])[:1],
            "reported_final_price": final,
            "original_total": orig,
        }
        return ShoppingTask(task_id, split, difficulty, user["user_id"], rng.choice(templates), constraints, ref)

    if difficulty == "medium":
        # Pick 1 or 2 items in same category where pitfall avoidance & note citation are REQUIRED
        n_items = rng.choice([1, 2])
        cat = rng.choice(categories_all)
        pool = by_cat[cat]
        if len(pool) < n_items:
            return None
        chosen = rng.sample(pool, n_items)
        pids = [x["product_id"] for x in chosen]
        cids, orig, final = _best_coupon_combo(conn, pids, coupons)

        common_tags = set(chosen[0]["tags"])
        for x in chosen[1:]:
            common_tags &= set(x["tags"])
        req_tags = [rng.choice(list(common_tags))] if common_tags else [rng.choice(chosen[0]["tags"])]

        # Tighten budget when a coupon applies so coupon math actually matters!
        if orig > final:
            slack = rng.uniform(0.0, max(1.0, (orig - final) * 0.6))
            budget = float(round(final + slack, 0))
            budget = max(budget, float(final))
            budget_hint = "（请尽量用上最合适的优惠券凑单）"
        else:
            budget = float(round(final + rng.choice([15, 25, 40]), 0))
            budget_hint = ""

        min_rating = 4.6
        if n_items == 1:
            query = (
                f"帮我在「{cat}」里挑1件满足「{req_tags[0]}」、评分≥{min_rating}的单品，到手预算¥{int(budget)}以内{budget_hint}。"
                f"一定要结合社区笔记帮我避开踩雷差评款，并附上你核查过的笔记ID作为依据。"
            )
        else:
            query = (
                f"想在「{cat}」搭配购买{n_items}件商品（都要满足「{req_tags[0]}」且评分≥{min_rating}），"
                f"总实付控制在¥{int(budget)}以内{budget_hint}。请查阅社区笔记避开翻车雷品并给出真实笔记引用。"
            )

        citations = []
        for pid in pids:
            if notes_by_product.get(pid):
                citations.append(notes_by_product[pid][0])
        if not citations:
            return None

        constraints = TaskConstraints(
            categories=[cat],
            min_items=n_items,
            max_items=n_items,
            max_budget=budget,
            required_tags=req_tags,
            forbidden_tags=[],
            avoid_pitfalls=True,
            require_user_profile=False,
            require_note_citations=True,
            min_rating=min_rating,
        )
        ref = {
            "recommended_product_ids": pids,
            "applied_coupon_ids": cids,
            "cited_note_ids": citations,
            "reported_final_price": final,
            "original_total": orig,
        }
        return ShoppingTask(task_id, split, difficulty, user["user_id"], query, constraints, ref)

    # hard: multi-category bundle (2 items across 2 categories) + hidden user profile avoids
    # + pitfall avoidance + note citations + coupon-tight budget
    eligible_for_user = [
        p for p in good_in_stock if not (set(p["tags"]) & user_avoids)
    ]
    cat_map: dict[str, list[dict]] = {}
    for p in eligible_for_user:
        cat_map.setdefault(p["category"], []).append(p)
    if len(cat_map) < 2:
        return None

    c1, c2 = rng.sample(list(cat_map.keys()), 2)
    p1 = rng.choice(cat_map[c1])
    p2 = rng.choice(cat_map[c2])
    pids = [p1["product_id"], p2["product_id"]]
    cids, orig, final = _best_coupon_combo(conn, pids, coupons)

    # Require coupon usage whenever discount > 0 by setting budget strictly below `orig`
    if orig > final:
        budget = float(round(final + min(10.0, max(0.0, (orig - final) - 1.0)), 0))
        budget = max(budget, float(final))
        if budget >= orig:
            budget = float(round(orig - 1.0, 0))
    else:
        budget = float(round(final + rng.choice([5, 15, 20]), 0))

    # Optionally add 1 shared/specific tag from p1
    req_tag = rng.choice(p1["tags"])
    # Check both items? Actually keep required_tags=[] or only tags present on BOTH items
    shared_tags = list(set(p1["tags"]) & set(p2["tags"]))
    req_tags = [rng.choice(shared_tags)] if shared_tags else []

    citations = []
    for pid in pids:
        if notes_by_product.get(pid):
            citations.append(notes_by_product[pid][0])
    if not citations:
        return None

    tag_clause = f"，且两件都希望满足「{req_tags[0]}」" if req_tags else ""
    query = (
        f"我是用户 {user['user_id']}。帮我跨品类组合挑选各1件「{c1}」和「{c2}」商品{tag_clause}，"
        f"按我平时的偏好习惯并务必避开我之前踩雷/忌口的标签（请先查我的画像）。"
        f"同时查阅社区笔记避开翻车雷品并引用笔记ID，叠加最合适的优惠券后总实付必须≤¥{int(budget)}。"
    )
    constraints = TaskConstraints(
        categories=[c1, c2],
        min_items=2,
        max_items=2,
        max_budget=budget,
        required_tags=req_tags,
        forbidden_tags=[],  # Verifier automatically merges user profile `avoids` when require_user_profile=True
        avoid_pitfalls=True,
        require_user_profile=True,
        require_note_citations=True,
        min_rating=4.5,
    )
    ref = {
        "recommended_product_ids": pids,
        "applied_coupon_ids": cids,
        "cited_note_ids": citations,
        "reported_final_price": final,
        "original_total": orig,
    }
    return ShoppingTask(task_id, split, difficulty, user["user_id"], query, constraints, ref)


def generate_tasks(
    conn: sqlite3.Connection,
    num_train: int = 240,
    num_eval: int = 80,
    seed: int = 42,
) -> list[ShoppingTask]:
    """Generate stratified train and eval tasks, verifying every reference solution."""
    from .verifier import verify_recommendation

    rng = random.Random(seed)
    products, coupons, users, notes_by_product = _load_catalog_state(conn)

    def _build_split(split: str, total: int) -> list[ShoppingTask]:
        n_easy = int(round(total * 0.30))
        n_med = int(round(total * 0.35))
        n_hard = total - n_easy - n_med
        plan = (["easy"] * n_easy) + (["medium"] * n_med) + (["hard"] * n_hard)
        rng.shuffle(plan)

        tasks: list[ShoppingTask] = []
        seen_sigs: set[tuple] = set()
        attempts = 0
        idx = 1
        for diff in plan:
            created = None
            while created is None and attempts < total * 40:
                attempts += 1
                tid = f"{split.upper()}_{idx:03d}"
                cand = _make_single_task(
                    conn, rng, tid, split, diff, products, coupons, users, notes_by_product
                )
                if cand is None:
                    continue
                sig = (
                    cand.difficulty,
                    cand.user_id,
                    tuple(sorted(cand.constraints.categories)),
                    tuple(sorted(cand.constraints.required_tags)),
                    cand.constraints.max_budget,
                    tuple(sorted(cand.reference_solution["recommended_product_ids"])),
                )
                if sig in seen_sigs:
                    continue
                # Guarantee solvability using the actual verifier!
                ref_rec = AgentRecommendation(
                    recommended_product_ids=cand.reference_solution["recommended_product_ids"],
                    applied_coupon_ids=cand.reference_solution["applied_coupon_ids"],
                    cited_note_ids=cand.reference_solution["cited_note_ids"],
                    reported_final_price=cand.reference_solution["reported_final_price"],
                    rationale="reference_solution",
                )
                res = verify_recommendation(conn, cand, ref_rec)
                if res.passed:
                    seen_sigs.add(sig)
                    created = cand
                    idx += 1
            if created is None:
                raise RuntimeError(f"Failed to generate solvable {diff} task for split={split}")
            tasks.append(created)
        return tasks

    train_tasks = _build_split("train", num_train)
    eval_tasks = _build_split("eval", num_eval)
    return train_tasks + eval_tasks


def task_leakage_signature(task: ShoppingTask) -> tuple:
    """Signature used to prevent train-eval leakage even under shifted budgets."""
    return (
        task.difficulty,
        task.user_id,
        tuple(sorted(task.constraints.categories)),
        tuple(sorted(task.constraints.required_tags)),
        tuple(sorted(task.reference_solution["recommended_product_ids"])),
    )


def generate_grpo_train_tasks(
    conn: sqlite3.Connection,
    eval_tasks: list[ShoppingTask],
    num_easy: int = 60,
    num_medium: int = 240,
    num_hard: int = 300,
    seed: int = 2026,
) -> list[ShoppingTask]:
    """Generate a larger strictly train-only GRPO task set with zero eval leakage."""
    from .verifier import verify_recommendation

    rng = random.Random(seed)
    products, coupons, users, notes_by_product = _load_catalog_state(conn)

    excluded_sigs = {task_leakage_signature(t) for t in eval_tasks}
    excluded_queries = {t.query for t in eval_tasks}

    plan = (["easy"] * num_easy) + (["medium"] * num_medium) + (["hard"] * num_hard)
    rng.shuffle(plan)
    total = len(plan)
    max_attempts = max(total * 80, 10000)

    tasks: list[ShoppingTask] = []
    seen_sigs: set[tuple] = set()
    attempts = 0
    idx = 1
    for diff in plan:
        created = None
        while created is None and attempts < max_attempts:
            attempts += 1
            tid = f"GRPO_TRAIN_{idx:03d}"
            cand = _make_single_task(
                conn, rng, tid, "train", diff, products, coupons, users, notes_by_product
            )
            if cand is None:
                continue
            if task_leakage_signature(cand) in excluded_sigs:
                continue
            if cand.query in excluded_queries:
                continue
            sig = (
                cand.difficulty,
                cand.user_id,
                tuple(sorted(cand.constraints.categories)),
                tuple(sorted(cand.constraints.required_tags)),
                cand.constraints.max_budget,
                tuple(sorted(cand.reference_solution["recommended_product_ids"])),
            )
            if sig in seen_sigs:
                continue
            ref_rec = AgentRecommendation(
                recommended_product_ids=cand.reference_solution["recommended_product_ids"],
                applied_coupon_ids=cand.reference_solution["applied_coupon_ids"],
                cited_note_ids=cand.reference_solution["cited_note_ids"],
                reported_final_price=cand.reference_solution["reported_final_price"],
                rationale="reference_solution",
            )
            res = verify_recommendation(conn, cand, ref_rec)
            if res.passed:
                seen_sigs.add(sig)
                created = cand
                idx += 1
        if created is None:
            raise RuntimeError(
                f"Failed to generate solvable non-leaking {diff} GRPO task "
                f"(generated {len(tasks)}/{total}, attempts={attempts})"
            )
        tasks.append(created)
    return tasks


def save_tasks_jsonl(tasks: list[ShoppingTask], path: str | Path) -> None:
    """Save tasks to UTF-8 JSONL file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as f:
        for task in tasks:
            f.write(json.dumps(task.to_dict(), ensure_ascii=False) + "\n")


def load_tasks_jsonl(path: str | Path) -> list[ShoppingTask]:
    """Load tasks from UTF-8 JSONL file."""
    target = Path(path)
    tasks: list[ShoppingTask] = []
    with target.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tasks.append(ShoppingTask.from_dict(json.loads(line)))
    return tasks

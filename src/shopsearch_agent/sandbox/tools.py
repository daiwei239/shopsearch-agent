"""Business tool implementations, Chinese BM25 note search, and checkout engine."""

from __future__ import annotations

import json
import math
import sqlite3
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from .schema import tokenize_chinese


@dataclass
class ToolCallRecord:
    """Structured record of a single tool invocation for tracing & RL eval."""

    turn: int
    tool_name: str
    arguments: dict[str, Any]
    result_summary: str
    success: bool
    error: str = ""
    latency_ms: float = 0.0


def evaluate_checkout(
    conn: sqlite3.Connection,
    product_ids: list[str],
    coupon_ids: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministic checkout calculator shared by `calc_checkout` and Verifier.

    Rules:
    - Each product ID must exist and have `stock > 0`.
    - At most 1 non-stackable (`stackable == 0`) coupon may be applied; multiple
      distinct stackable (`stackable == 1`) coupons can stack on top.
    - Coupon `min_spend` is checked against the original subtotal of eligible
      items (all items for `全品类`, or matching category subtotal otherwise).
    - Final price is floored at 0.0 and rounded to 2 decimals.
    """
    coupon_ids = list(coupon_ids or [])
    items: list[dict[str, Any]] = []
    warnings: list[str] = []
    invalid_product_ids: list[str] = []
    out_of_stock_ids: list[str] = []
    invalid_coupon_ids: list[str] = []
    category_subtotals: dict[str, float] = {}
    original_total = 0.0

    for pid in product_ids:
        row = conn.execute(
            "SELECT product_id, name, category, price, stock FROM products WHERE product_id = ?;",
            (pid,),
        ).fetchone()
        if row is None:
            invalid_product_ids.append(pid)
            warnings.append(f"商品不存在: {pid}")
            continue
        price = float(row["price"])
        stock = int(row["stock"])
        cat = str(row["category"])
        if stock <= 0:
            out_of_stock_ids.append(pid)
            warnings.append(f"商品已缺货: {pid} ({row['name']})")
        items.append(
            {
                "product_id": pid,
                "name": str(row["name"]),
                "category": cat,
                "price": price,
                "stock": stock,
            }
        )
        original_total += price
        category_subtotals[cat] = category_subtotals.get(cat, 0.0) + price

    applied_coupons: list[dict[str, Any]] = []
    discount_total = 0.0
    non_stackable_used = 0
    seen_coupons: set[str] = set()

    for cid in coupon_ids:
        if cid in seen_coupons:
            invalid_coupon_ids.append(cid)
            warnings.append(f"重复使用优惠券: {cid}")
            continue
        seen_coupons.add(cid)

        crow = conn.execute(
            """
            SELECT coupon_id, title, category, min_spend, discount, stackable
            FROM coupons WHERE coupon_id = ?;
            """,
            (cid,),
        ).fetchone()
        if crow is None:
            invalid_coupon_ids.append(cid)
            warnings.append(f"优惠券不存在: {cid}")
            continue

        c_cat = str(crow["category"])
        min_spend = float(crow["min_spend"])
        discount = float(crow["discount"])
        stackable = int(crow["stackable"])

        eligible_spend = (
            original_total if c_cat == "全品类" else category_subtotals.get(c_cat, 0.0)
        )
        if eligible_spend + 1e-9 < min_spend:
            invalid_coupon_ids.append(cid)
            warnings.append(
                f"未达到使用门槛: {cid} ({crow['title']}, 适用小计 ¥{eligible_spend:.2f} < ¥{min_spend:.2f})"
            )
            continue

        if stackable == 0 and non_stackable_used >= 1:
            invalid_coupon_ids.append(cid)
            warnings.append(f"不可叠加冲突: {cid} ({crow['title']}) 与已选非叠加券冲突")
            continue

        if stackable == 0:
            non_stackable_used += 1
        discount_total += discount
        applied_coupons.append(
            {
                "coupon_id": cid,
                "title": str(crow["title"]),
                "category": c_cat,
                "discount": discount,
                "stackable": bool(stackable),
            }
        )

    final_price = round(max(0.0, original_total - discount_total), 2)
    return {
        "items": items,
        "original_total": round(original_total, 2),
        "discount_total": round(discount_total, 2),
        "final_price": final_price,
        "applied_coupons": applied_coupons,
        "invalid_product_ids": invalid_product_ids,
        "out_of_stock_ids": out_of_stock_ids,
        "invalid_coupon_ids": invalid_coupon_ids,
        "warnings": warnings,
    }


def _row_to_public_product(row: sqlite3.Row, include_description: bool = False) -> dict[str, Any]:
    """Convert product row to public dict WITHOUT leaking `is_pitfall` or `pitfall_reason`."""
    out: dict[str, Any] = {
        "product_id": str(row["product_id"]),
        "name": str(row["name"]),
        "brand": str(row["brand"]),
        "category": str(row["category"]),
        "price": float(row["price"]),
        "rating": float(row["rating"]),
        "stock": int(row["stock"]),
        "tags": json.loads(row["tags_json"]),
    }
    if include_description:
        out["specs"] = json.loads(row["specs_json"])
        out["description"] = str(row["description"])
    return out


@dataclass
class SandboxToolkit:
    """Stateful per-episode toolkit wrapping SQLite sandbox tools and call traces."""

    conn: sqlite3.Connection
    call_log: list[ToolCallRecord] = field(default_factory=list)
    retrieved_product_ids: set[str] = field(default_factory=set)
    retrieved_note_ids: set[str] = field(default_factory=set)
    _turn_counter: int = 0

    def reset_trace(self) -> None:
        """Clear call logs and retrieved ID sets for a new episode."""
        self.call_log.clear()
        self.retrieved_product_ids.clear()
        self.retrieved_note_ids.clear()
        self._turn_counter = 0

    def _record(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        summary: str,
        success: bool,
        start_time: float,
        error: str = "",
    ) -> None:
        self._turn_counter += 1
        elapsed_ms = round((time.perf_counter() - start_time) * 1000.0, 3)
        self.call_log.append(
            ToolCallRecord(
                turn=self._turn_counter,
                tool_name=tool_name,
                arguments=arguments,
                result_summary=summary,
                success=success,
                error=error,
                latency_ms=elapsed_ms,
            )
        )

    def search_products(
        self,
        query: str = "",
        category: str = "",
        max_price: float | None = None,
        min_rating: float | None = None,
        required_tags: list[str] | None = None,
        in_stock_only: bool = True,
        limit: int = 8,
    ) -> dict[str, Any]:
        """Search structured product catalog with optional filters."""
        t0 = time.perf_counter()
        args = {
            "query": query,
            "category": category,
            "max_price": max_price,
            "min_rating": min_rating,
            "required_tags": required_tags,
            "in_stock_only": in_stock_only,
            "limit": limit,
        }
        sql = "SELECT * FROM products WHERE 1=1"
        params: list[Any] = []
        if category:
            sql += " AND category = ?"
            params.append(category)
        if max_price is not None:
            sql += " AND price <= ?"
            params.append(float(max_price))
        if min_rating is not None:
            sql += " AND rating >= ?"
            params.append(float(min_rating))
        if in_stock_only:
            sql += " AND stock > 0"
        rows = self.conn.execute(sql, params).fetchall()

        q_tokens = set(tokenize_chinese(query).split()) if query else set()
        req_tags = [t for t in (required_tags or []) if t]

        scored: list[tuple[float, sqlite3.Row]] = []
        for row in rows:
            tags = json.loads(row["tags_json"])
            if req_tags and not all(rt in tags for rt in req_tags):
                continue
            score = float(row["rating"]) * 0.2
            if q_tokens:
                doc_text = f"{row['name']} {row['brand']} {row['category']} {' '.join(tags)} {row['description']}"
                doc_tokens = set(tokenize_chinese(doc_text).split())
                overlap = len(q_tokens & doc_tokens)
                score += overlap / max(1, len(q_tokens)) * 3.0
                # Extra boost for substring match on Chinese phrases
                for kw in query.split():
                    if kw and kw.lower() in doc_text.lower():
                        score += 1.5
            scored.append((score, row))

        scored.sort(key=lambda item: (-item[0], float(item[1]["price"])))
        top_rows = [r for _, r in scored[: max(1, int(limit))]]
        products = [_row_to_public_product(r) for r in top_rows]
        for p in products:
            self.retrieved_product_ids.add(p["product_id"])

        result = {"count": len(products), "products": products}
        self._record(
            "search_products",
            args,
            f"返回 {len(products)} 款商品",
            True,
            t0,
        )
        return result

    def get_product_detail(self, product_id: str) -> dict[str, Any]:
        """Get full public details for a single product (no pitfall leak)."""
        t0 = time.perf_counter()
        args = {"product_id": product_id}
        row = self.conn.execute(
            "SELECT * FROM products WHERE product_id = ?;",
            (product_id,),
        ).fetchone()
        if row is None:
            err = f"未找到商品: {product_id}"
            self._record("get_product_detail", args, err, False, t0, error=err)
            return {"found": False, "error": err}

        self.retrieved_product_ids.add(product_id)
        detail = _row_to_public_product(row, include_description=True)
        self._record(
            "get_product_detail",
            args,
            f"获取商品详情: {product_id} ({detail['name']})",
            True,
            t0,
        )
        return {"found": True, "product": detail}

    def search_notes(
        self,
        query: str,
        product_id: str = "",
        sentiment: str = "",
        limit: int = 6,
    ) -> dict[str, Any]:
        """Search Chinese community review notes using pure-Python BM25."""
        t0 = time.perf_counter()
        args = {
            "query": query,
            "product_id": product_id,
            "sentiment": sentiment,
            "limit": limit,
        }
        sql = "SELECT note_id, product_id, title, content, sentiment, tags_json, likes, fts_text FROM notes WHERE 1=1"
        params: list[Any] = []
        if product_id:
            sql += " AND product_id = ?"
            params.append(product_id)
        if sentiment:
            sql += " AND sentiment = ?"
            params.append(sentiment)
        rows = self.conn.execute(sql, params).fetchall()

        if not rows:
            self._record("search_notes", args, "返回 0 条笔记", True, t0)
            return {"count": 0, "notes": []}

        q_terms = tokenize_chinese(query).split()
        # Build BM25 statistics over candidate corpus
        docs_tokens = [str(r["fts_text"]).split() for r in rows]
        n_docs = len(docs_tokens)
        avgdl = sum(len(toks) for toks in docs_tokens) / max(1, n_docs)
        df: Counter[str] = Counter()
        term_freqs: list[Counter[str]] = []
        for toks in docs_tokens:
            tf = Counter(toks)
            term_freqs.append(tf)
            for term in tf:
                df[term] += 1

        k1 = 1.5
        b = 0.75
        raw_kws = [kw.strip().lower() for kw in query.split() if kw.strip()]
        scored: list[tuple[float, sqlite3.Row]] = []
        for row, toks, tf in zip(rows, docs_tokens, term_freqs):
            score = 0.0
            dl = len(toks)
            if q_terms:
                for term in q_terms:
                    f = tf.get(term, 0)
                    if f == 0:
                        continue
                    idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1.0)
                    denom = f + k1 * (1.0 - b + b * dl / max(1e-6, avgdl))
                    score += idf * (f * (k1 + 1.0)) / denom
                # Exact Chinese phrase boost
                full_text = f"{row['title']} {row['content']}".lower()
                for kw in raw_kws:
                    if kw in full_text:
                        score += 2.0
            # Light popularity tie-breaker (log likes)
            score += 0.05 * math.log1p(int(row["likes"]))
            scored.append((score, row))

        scored.sort(key=lambda item: (-item[0], -int(item[1]["likes"])))
        top_rows = [r for _, r in scored[: max(1, int(limit))]]
        notes_out: list[dict[str, Any]] = []
        for r in top_rows:
            nid = str(r["note_id"])
            self.retrieved_note_ids.add(nid)
            notes_out.append(
                {
                    "note_id": nid,
                    "product_id": str(r["product_id"]),
                    "title": str(r["title"]),
                    "content": str(r["content"]),
                    "sentiment": str(r["sentiment"]),
                    "tags": json.loads(r["tags_json"]),
                    "likes": int(r["likes"]),
                }
            )

        self._record("search_notes", args, f"返回 {len(notes_out)} 条笔记", True, t0)
        return {"count": len(notes_out), "notes": notes_out}

    def get_user_profile(self, user_id: str) -> dict[str, Any]:
        """Fetch structured user preferences, hard avoids, and history summary."""
        t0 = time.perf_counter()
        args = {"user_id": user_id}
        row = self.conn.execute(
            "SELECT * FROM user_profiles WHERE user_id = ?;",
            (user_id,),
        ).fetchone()
        if row is None:
            err = f"未找到用户画像: {user_id}"
            self._record("get_user_profile", args, err, False, t0, error=err)
            return {"found": False, "error": err}

        profile = {
            "user_id": str(row["user_id"]),
            "name": str(row["name"]),
            "preferences": json.loads(row["preferences_json"]),
            "avoids": json.loads(row["avoids_json"]),
            "budget_tier": str(row["budget_tier"]),
            "history_summary": str(row["history_summary"]),
        }
        self._record("get_user_profile", args, f"获取用户画像: {user_id}", True, t0)
        return {"found": True, "profile": profile}

    def list_coupons(self, category: str = "") -> dict[str, Any]:
        """List available platform & category coupons."""
        t0 = time.perf_counter()
        args = {"category": category}
        if category:
            rows = self.conn.execute(
                "SELECT * FROM coupons WHERE category = ? OR category = '全品类' ORDER BY discount DESC;",
                (category,),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM coupons ORDER BY category, discount DESC;"
            ).fetchall()
        coupons = [
            {
                "coupon_id": str(r["coupon_id"]),
                "title": str(r["title"]),
                "category": str(r["category"]),
                "min_spend": float(r["min_spend"]),
                "discount": float(r["discount"]),
                "stackable": bool(r["stackable"]),
                "description": str(r["description"]),
            }
            for r in rows
        ]
        self._record("list_coupons", args, f"返回 {len(coupons)} 张优惠券", True, t0)
        return {"count": len(coupons), "coupons": coupons}

    def calc_checkout(
        self,
        product_ids: list[str],
        coupon_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        """Calculate exact checkout total with stock & coupon rule checks."""
        t0 = time.perf_counter()
        args = {"product_ids": product_ids, "coupon_ids": coupon_ids or []}
        result = evaluate_checkout(self.conn, product_ids, coupon_ids)
        ok = (
            not result["invalid_product_ids"]
            and not result["out_of_stock_ids"]
            and not result["invalid_coupon_ids"]
        )
        summary = (
            f"原价 ¥{result['original_total']:.2f}, 减 ¥{result['discount_total']:.2f}, "
            f"实付 ¥{result['final_price']:.2f}"
        )
        if result["warnings"]:
            summary += f" (告警 {len(result['warnings'])} 条)"
        self._record(
            "calc_checkout",
            args,
            summary,
            ok,
            t0,
            error="; ".join(result["warnings"]) if not ok else "",
        )
        return result

    def dispatch(self, tool_name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Safely execute a tool call by name with argument validation."""
        handlers = {
            "search_products": self.search_products,
            "get_product_detail": self.get_product_detail,
            "search_notes": self.search_notes,
            "get_user_profile": self.get_user_profile,
            "list_coupons": self.list_coupons,
            "calc_checkout": self.calc_checkout,
        }
        handler = handlers.get(tool_name)
        if handler is None:
            t0 = time.perf_counter()
            err = f"未知工具: {tool_name}"
            self._record(tool_name, arguments or {}, err, False, t0, error=err)
            return {"error": err}
        try:
            return handler(**(arguments or {}))
        except TypeError as exc:
            t0 = time.perf_counter()
            err = f"参数错误 ({tool_name}): {exc}"
            self._record(tool_name, arguments or {}, err, False, t0, error=err)
            return {"error": err}

    @staticmethod
    def get_openai_tool_schemas() -> list[dict[str, Any]]:
        """Export OpenAI Function Calling JSON schemas for all 6 business tools."""
        return [
            {
                "type": "function",
                "function": {
                    "name": "search_products",
                    "description": "按关键词、品类、价格上限、最低评分、必需标签检索商品列表（注意：不包含社区避坑信息，需配合 search_notes 使用）。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "搜索关键词，如 '敏感肌 精华' 或 '降噪耳机'"},
                            "category": {"type": "string", "enum": ["", "护肤美妆", "数码音频", "户外露营/出行", "母婴/长辈居家"]},
                            "max_price": {"type": "number", "description": "单品最高价格上限"},
                            "min_rating": {"type": "number", "description": "最低评分，如 4.6"},
                            "required_tags": {"type": "array", "items": {"type": "string"}, "description": "必须包含的标签"},
                            "in_stock_only": {"type": "boolean", "default": True},
                            "limit": {"type": "integer", "default": 8},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_product_detail",
                    "description": "根据 product_id 查询单个商品的完整公开规格、标签、库存与描述。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "product_id": {"type": "string", "description": "商品ID，如 SK002"},
                        },
                        "required": ["product_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "search_notes",
                    "description": "用中文 BM25 检索社区种草/避坑笔记，用于核实商品真实口碑与隐藏缺陷。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "query": {"type": "string", "description": "检索关键词，如 '敏感肌 避坑' 或 '续航 底噪'"},
                            "product_id": {"type": "string", "description": "可选，限定某商品ID的笔记"},
                            "sentiment": {"type": "string", "enum": ["", "种草", "中立", "避坑"]},
                            "limit": {"type": "integer", "default": 6},
                        },
                        "required": ["query"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "get_user_profile",
                    "description": "读取指定用户的历史偏好、硬性忌口/雷点（avoids）和预算层级。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "user_id": {"type": "string", "description": "用户ID，如 U001"},
                        },
                        "required": ["user_id"],
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "list_coupons",
                    "description": "查询当前可用的全品类及指定品类优惠券、满减门槛和叠加规则。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "category": {"type": "string", "description": "可选，品类名称"},
                        },
                    },
                },
            },
            {
                "type": "function",
                "function": {
                    "name": "calc_checkout",
                    "description": "精确计算选定商品组合叠加优惠券后的原价、优惠额、实付价与库存/券规则告警。",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "product_ids": {"type": "array", "items": {"type": "string"}, "description": "商品ID列表"},
                            "coupon_ids": {"type": "array", "items": {"type": "string"}, "description": "优惠券ID列表"},
                        },
                        "required": ["product_ids"],
                    },
                },
            },
        ]

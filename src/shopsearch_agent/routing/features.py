"""Strictly observable query-only feature extraction for dynamic routing."""

from __future__ import annotations

import re

FEATURE_NAMES: tuple[str, ...] = (
    "bias",
    "norm_query_len",
    "mentions_profile",
    "mentions_notes_pitfall",
    "mentions_coupon",
    "mentions_multi_item",
    "norm_categories_mentioned",
    "norm_quoted_clauses",
)

_KNOWN_CATEGORIES: tuple[str, ...] = (
    "护肤",
    "数码配件",
    "咖啡茶饮",
    "户外露营",
    "露营装备",
    "数码",
    "咖啡",
    "茶饮",
    "户外",
    "露营",
)

_PROFILE_RE = re.compile(r"(画像|偏好|习惯|忌口|踩雷/忌口|用户\s*U\d+|平时|过敏|U\d{3})", re.IGNORECASE)
_NOTES_PITFALL_RE = re.compile(r"(社区|笔记|避坑|雷品|差评|口碑|翻车|引用|依据|实测|种草)")
_COUPON_RE = re.compile(r"(优惠券|满减|凑单|叠加|券后|到手价|最合适.*券|用上.*券)")
_MULTI_ITEM_RE = re.compile(r"(跨品类|搭配|组合|各\s*1\s*件|2\s*件|两件|3\s*件|三件|套餐)")
_QUOTED_RE = re.compile(r"[「『\"“]([^」』\"”]+)[」』\"”]")


def _count_category_mentions(query: str) -> int:
    """Count distinct shopping category mentions in the raw query text."""
    # Group canonical categories so e.g. "户外露营" doesn't double-count "户外" and "露营"
    groups = (
        ("护肤", "美妆", "面霜", "精华"),
        ("数码配件", "数码", "充电", "耳机", "键盘", "鼠标"),
        ("咖啡茶饮", "咖啡", "茶饮", "挂耳", "茶叶"),
        ("户外露营", "露营装备", "户外", "露营", "帐篷", "睡袋"),
    )
    hits = 0
    for kw_group in groups:
        if any(kw in query for kw in kw_group):
            hits += 1
    return hits


def extract_query_features(query: str) -> list[float]:
    """Extract 8 bounded, strictly observable features from a user query.

    NEVER inspects hidden `difficulty`, `constraints`, or `reference_solution`.
    """
    text = (query or "").strip()
    norm_len = min(1.0, len(text) / 140.0)
    mentions_profile = 1.0 if _PROFILE_RE.search(text) else 0.0
    mentions_notes = 1.0 if _NOTES_PITFALL_RE.search(text) else 0.0
    mentions_coupon = 1.0 if _COUPON_RE.search(text) else 0.0
    mentions_multi = 1.0 if _MULTI_ITEM_RE.search(text) else 0.0
    cat_hits = _count_category_mentions(text)
    norm_cats = min(1.0, cat_hits / 3.0)
    quoted_hits = len(_QUOTED_RE.findall(text))
    norm_quoted = min(1.0, quoted_hits / 5.0)

    return [
        1.0,
        round(norm_len, 4),
        mentions_profile,
        mentions_notes,
        mentions_coupon,
        mentions_multi,
        round(norm_cats, 4),
        round(norm_quoted, 4),
    ]


def heuristic_complexity_score(query: str) -> float:
    """Simple interpretable complexity score from observable query cues only."""
    feats = extract_query_features(query)
    # indices: 2=profile, 3=notes_pitfall, 4=coupon, 5=multi_item, 6=norm_cats
    return (
        2.0 * feats[2]
        + 1.5 * feats[3]
        + 1.0 * feats[4]
        + 1.5 * feats[5]
        + 1.0 * feats[6]
    )

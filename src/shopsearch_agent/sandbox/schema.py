"""SQLite schema initialization and dependency-free Chinese tokenizer."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")
_ASCII_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")


def tokenize_chinese(text: str) -> str:
    """Tokenize mixed Chinese/English text into space-separated terms.

    Generates lowercased ASCII/number tokens plus CJK character unigrams and
    bigrams so both pure-Python BM25 and SQLite FTS5 `unicode61` retrieve
    Chinese queries accurately without requiring external packages like jieba.
    """
    if not text:
        return ""
    tokens: list[str] = []
    for m in _ASCII_TOKEN_RE.findall(text):
        tokens.append(m.lower())
    for run in _CJK_RUN_RE.findall(text):
        length = len(run)
        for i in range(length):
            tokens.append(run[i])
            if i + 1 < length:
                tokens.append(run[i : i + 2])
    return " ".join(tokens)


def init_db(db_path: str | Path = ":memory:") -> sqlite3.Connection:
    """Initialize SQLite sandbox database schema and return a connection."""
    target = str(db_path)
    if target != ":memory:":
        path = Path(target)
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(target)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")

    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS products (
            product_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            brand TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL,
            rating REAL NOT NULL,
            stock INTEGER NOT NULL,
            tags_json TEXT NOT NULL,
            specs_json TEXT NOT NULL,
            description TEXT NOT NULL,
            is_pitfall INTEGER NOT NULL DEFAULT 0,
            pitfall_reason TEXT NOT NULL DEFAULT ''
        );

        CREATE TABLE IF NOT EXISTS coupons (
            coupon_id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            category TEXT NOT NULL,
            min_spend REAL NOT NULL,
            discount REAL NOT NULL,
            stackable INTEGER NOT NULL DEFAULT 0,
            description TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS notes (
            note_id TEXT PRIMARY KEY,
            product_id TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            sentiment TEXT NOT NULL,
            tags_json TEXT NOT NULL,
            likes INTEGER NOT NULL DEFAULT 0,
            fts_text TEXT NOT NULL,
            FOREIGN KEY (product_id) REFERENCES products(product_id)
        );

        CREATE TABLE IF NOT EXISTS user_profiles (
            user_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            preferences_json TEXT NOT NULL,
            avoids_json TEXT NOT NULL,
            budget_tier TEXT NOT NULL,
            history_summary TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
        CREATE INDEX IF NOT EXISTS idx_products_price ON products(price);
        CREATE INDEX IF NOT EXISTS idx_notes_product ON notes(product_id);
        CREATE INDEX IF NOT EXISTS idx_notes_sentiment ON notes(sentiment);
        """
    )

    # Optional FTS5 table for accelerated pre-filtering (graceful fallback if unavailable)
    try:
        conn.execute(
            """
            CREATE VIRTUAL TABLE IF NOT EXISTS notes_fts
            USING fts5(note_id UNINDEXED, title, fts_text, tokenize='unicode61');
            """
        )
    except sqlite3.OperationalError:
        pass

    conn.commit()
    return conn


def has_fts5(conn: sqlite3.Connection) -> bool:
    """Return True if the `notes_fts` virtual table exists."""
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='notes_fts';"
    ).fetchone()
    return row is not None

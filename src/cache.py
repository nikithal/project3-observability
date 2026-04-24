"""
cache.py - Project 3
Caches question-answer pairs so repeated questions skip the LLM entirely.

Analogy: Like a waiter who remembers your regular order.
First visit: takes your order, sends it to kitchen (slow, costs money).
Every visit after: "The usual?" — brings it immediately (fast, free).
"""

import hashlib
import json
import sqlite3
import time
import logging
from pathlib import Path

logger = logging.getLogger("rag.cache")

# ── Config ─────────────────────────────────────────────────────────────────
CACHE_DB_PATH = "monitoring/cache.db"
CACHE_TTL     = 3600   # answers expire after 1 hour
# ───────────────────────────────────────────────────────────────────────────


def init_cache():
    """Create the cache database if it doesn't exist."""
    Path("monitoring").mkdir(exist_ok=True)
    conn = sqlite3.connect(CACHE_DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            id          INTEGER PRIMARY KEY AUTOINCREMENT,
            cache_key   TEXT UNIQUE,
            question    TEXT,
            answer      TEXT,
            chunks_json TEXT,
            created_at  REAL,
            hit_count   INTEGER DEFAULT 0,
            last_hit_at REAL
        )
    """)
    conn.commit()
    conn.close()


def make_cache_key(question: str) -> str:
    """
    Creates a unique fingerprint for each question.
    Normalises first so 'What is AI?' and 'what is ai?' 
    produce the same key and hit the same cache entry.
    """
    normalised = question.lower().strip()
    return hashlib.sha256(normalised.encode()).hexdigest()


def get_cached(question: str) -> dict | None:
    """
    Look up a question in the cache.
    Returns the cached result if found and not expired.
    Returns None if not found or expired (cache miss).
    """
    key  = make_cache_key(question)
    conn = sqlite3.connect(CACHE_DB_PATH)

    row = conn.execute("""
        SELECT answer, chunks_json, created_at, hit_count
        FROM cache WHERE cache_key = ?
    """, (key,)).fetchone()

    if row is None:
        conn.close()
        return None

    answer, chunks_json, created_at, hit_count = row

    # Check if expired
    if CACHE_TTL and (time.time() - created_at) > CACHE_TTL:
        logger.info(f"Cache expired for: '{question[:50]}'")
        conn.execute("DELETE FROM cache WHERE cache_key = ?", (key,))
        conn.commit()
        conn.close()
        return None

    # Update hit count
    conn.execute("""
        UPDATE cache SET hit_count = ?, last_hit_at = ?
        WHERE cache_key = ?
    """, (hit_count + 1, time.time(), key))
    conn.commit()
    conn.close()

    logger.info(f"Cache HIT (hit #{hit_count + 1}): '{question[:50]}'")

    return {
        "answer":     answer,
        "chunks":     json.loads(chunks_json),
        "from_cache": True,
    }


def set_cached(question: str, answer: str, chunks: list[dict]):
    """Store a question-answer pair in the cache."""
    key         = make_cache_key(question)
    chunks_json = json.dumps([
        {
            "text":   c["text"][:500],
            "source": c.get("source", ""),
            "score":  c.get("score", 0),
        }
        for c in chunks
    ])

    conn = sqlite3.connect(CACHE_DB_PATH)
    conn.execute("""
        INSERT OR REPLACE INTO cache
        (cache_key, question, answer, chunks_json, created_at, hit_count)
        VALUES (?, ?, ?, ?, ?, 0)
    """, (key, question, answer, chunks_json, time.time()))
    conn.commit()
    conn.close()

    logger.info(f"Cache SET: '{question[:50]}'")


def get_cache_stats() -> dict:
    """Return cache statistics for the dashboard."""
    conn   = sqlite3.connect(CACHE_DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM cache")
    total_entries = cursor.fetchone()[0]

    cursor.execute("SELECT SUM(hit_count) FROM cache")
    total_hits = cursor.fetchone()[0] or 0

    cursor.execute("""
        SELECT question, hit_count FROM cache
        ORDER BY hit_count DESC LIMIT 5
    """)
    top_questions = [
        {"question": row[0][:60], "hits": row[1]}
        for row in cursor.fetchall()
    ]

    conn.close()

    return {
        "total_cached_questions": total_entries,
        "total_cache_hits":       total_hits,
        "top_questions":          top_questions,
    }


def clear_cache():
    """Clear all cache entries."""
    conn = sqlite3.connect(CACHE_DB_PATH)
    conn.execute("DELETE FROM cache")
    conn.commit()
    conn.close()
    logger.info("Cache cleared")
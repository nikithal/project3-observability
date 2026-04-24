"""
metrics.py - Project 3
Tracks latency and cost for every request.
Stores metrics locally in SQLite for the dashboard.

Think of this file as your system's black box flight recorder.
Every request gets logged — timing, cost, success/failure.
"""

import time
import sqlite3
from pathlib import Path
from datetime import datetime
from contextlib import contextmanager

# ── Config ─────────────────────────────────────────────────────────────────
DB_PATH = "monitoring/metrics.db"

# Groq Llama 3.3 70B pricing (approximate)
COST_PER_INPUT_TOKEN  = 0.00000059   # $0.59 per 1M tokens
COST_PER_OUTPUT_TOKEN = 0.00000079   # $0.79 per 1M tokens
# ───────────────────────────────────────────────────────────────────────────


def init_db():
    """Create the metrics database and table if they don't exist."""
    Path("monitoring").mkdir(exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp       TEXT,
            question        TEXT,
            session_id      TEXT,
            total_ms        REAL,
            retrieval_ms    REAL,
            llm_ms          REAL,
            input_tokens    INTEGER,
            output_tokens   INTEGER,
            total_tokens    INTEGER,
            cost_usd        REAL,
            success         INTEGER,
            error_message   TEXT
        )
    """)
    conn.commit()
    conn.close()


def log_request(
    question: str,
    session_id: str,
    total_ms: float,
    retrieval_ms: float,
    llm_ms: float,
    input_tokens: int,
    output_tokens: int,
    success: bool,
    error_message: str = None,
):
    """Log a single request to the metrics database."""
    total_tokens = input_tokens + output_tokens
    cost_usd = (
        input_tokens  * COST_PER_INPUT_TOKEN +
        output_tokens * COST_PER_OUTPUT_TOKEN
    )

    conn = sqlite3.connect(DB_PATH)
    conn.execute("""
        INSERT INTO requests
        (timestamp, question, session_id, total_ms, retrieval_ms, llm_ms,
         input_tokens, output_tokens, total_tokens, cost_usd, success, error_message)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        datetime.now().isoformat(),
        question,
        session_id,
        total_ms,
        retrieval_ms,
        llm_ms,
        input_tokens,
        output_tokens,
        total_tokens,
        cost_usd,
        int(success),
        error_message,
    ))
    conn.commit()
    conn.close()


def get_metrics_summary() -> dict:
    """
    Compute summary metrics for the dashboard.

    P95 latency = 95% of requests complete faster than this number.
    Example: P95 of 3000ms means 95% of users wait under 3 seconds.
    This is the industry standard for measuring system performance.
    """
    conn   = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*) FROM requests")
    total_requests = cursor.fetchone()[0]

    if total_requests == 0:
        conn.close()
        return {"total_requests": 0}

    # Success rate
    cursor.execute("SELECT COUNT(*) FROM requests WHERE success = 1")
    successful   = cursor.fetchone()[0]
    success_rate = successful / total_requests * 100

    # All latencies sorted for percentile calculation
    cursor.execute(
        "SELECT total_ms FROM requests WHERE success = 1 ORDER BY total_ms"
    )
    latencies = [row[0] for row in cursor.fetchall()]

    def percentile(data, p):
        if not data:
            return 0
        idx = int(len(data) * p / 100)
        return data[min(idx, len(data) - 1)]

    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)

    # Cost tracking
    cursor.execute(
        "SELECT SUM(cost_usd), SUM(total_tokens) FROM requests WHERE success = 1"
    )
    row          = cursor.fetchone()
    total_cost   = row[0] or 0
    total_tokens = row[1] or 0

    # Average retrieval vs LLM split
    cursor.execute(
        "SELECT AVG(retrieval_ms), AVG(llm_ms) FROM requests WHERE success = 1"
    )
    row           = cursor.fetchone()
    avg_retrieval = row[0] or 0
    avg_llm       = row[1] or 0

    # Most recent 10 requests
    cursor.execute("""
        SELECT timestamp, question, total_ms, cost_usd, success
        FROM requests ORDER BY id DESC LIMIT 10
    """)
    recent = [
        {
            "timestamp": row[0],
            "question":  row[1][:60] + "..." if len(row[1]) > 60 else row[1],
            "total_ms":  row[2],
            "cost_usd":  row[3],
            "success":   bool(row[4]),
        }
        for row in cursor.fetchall()
    ]

    conn.close()

    return {
        "total_requests":   total_requests,
        "success_rate":     success_rate,
        "p50_latency_ms":   p50,
        "p95_latency_ms":   p95,
        "p99_latency_ms":   p99,
        "avg_retrieval_ms": avg_retrieval,
        "avg_llm_ms":       avg_llm,
        "total_cost_usd":   total_cost,
        "total_tokens":     total_tokens,
        "cost_per_request": total_cost / total_requests if total_requests else 0,
        "recent_requests":  recent,
    }


@contextmanager
def timer():
    """
    Measures elapsed time in milliseconds.

    Usage:
        with timer() as get_elapsed:
            do_something()
        ms = get_elapsed()
    """
    start = time.perf_counter()
    yield lambda: (time.perf_counter() - start) * 1000

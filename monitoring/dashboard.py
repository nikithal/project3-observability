"""
monitoring/dashboard.py
Streamlit dashboard showing live metrics for the RAG system.
Run with: streamlit run monitoring/dashboard.py --server.port 8502
"""

import sys
sys.path.append(".")

import streamlit as st
import pandas as pd
from src.metrics import get_metrics_summary
from src.cache import get_cache_stats

st.set_page_config(
    page_title = "RAG Monitoring",
    page_icon  = "📊",
    layout     = "wide"
)

st.title("📊 RAG System Monitoring")
st.caption("Live metrics: latency, cost, cache performance, request history")

# Auto-refresh every 10 seconds
st.markdown(
    '<meta http-equiv="refresh" content="10">',
    unsafe_allow_html=True
)

# ── Load data ───────────────────────────────────────────────────────────────
metrics = get_metrics_summary()
cache   = get_cache_stats()

if metrics.get("total_requests", 0) == 0:
    st.info(
        "No requests yet. "
        "Ask some questions in the RAG app first, then refresh this page."
    )
    st.stop()

# ── Row 1: Key numbers ──────────────────────────────────────────────────────
col1, col2, col3, col4, col5 = st.columns(5)

with col1:
    st.metric("Total Requests", metrics["total_requests"])
with col2:
    st.metric("Success Rate", f"{metrics['success_rate']:.1f}%")
with col3:
    st.metric(
        "P95 Latency",
        f"{metrics['p95_latency_ms']:.0f}ms",
        help="95% of requests complete faster than this"
    )
with col4:
    st.metric("Total Cost", f"${metrics['total_cost_usd']:.4f}")
with col5:
    st.metric("Cost / Request", f"${metrics['cost_per_request']:.6f}")

st.markdown("---")

# ── Row 2: Latency breakdown + Cache ────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    st.subheader("Latency Percentiles")
    st.table({
        "Percentile": ["P50 (median)", "P95", "P99"],
        "Latency":    [
            f"{metrics['p50_latency_ms']:.0f}ms",
            f"{metrics['p95_latency_ms']:.0f}ms",
            f"{metrics['p99_latency_ms']:.0f}ms",
        ]
    })

    st.markdown("**Time spent per step (average):**")
    avg_r = metrics["avg_retrieval_ms"]
    avg_l = metrics["avg_llm_ms"]
    total = avg_r + avg_l

    if total > 0:
        st.progress(
            avg_r / total,
            text=f"Retrieval: {avg_r:.0f}ms ({avg_r/total*100:.0f}%)"
        )
        st.progress(
            avg_l / total,
            text=f"LLM: {avg_l:.0f}ms ({avg_l/total*100:.0f}%)"
        )

with col2:
    st.subheader("Cache Performance")
    st.metric("Cached Questions", cache["total_cached_questions"])
    st.metric("Total Cache Hits", cache["total_cache_hits"])

    if cache["top_questions"]:
        st.markdown("**Most asked questions:**")
        for q in cache["top_questions"]:
            st.markdown(f"- {q['question']} *(asked {q['hits']}x)*")

st.markdown("---")

# ── Row 3: Recent requests table ────────────────────────────────────────────
st.subheader("Recent Requests")

if metrics.get("recent_requests"):
    df = pd.DataFrame(metrics["recent_requests"])
    df["latency"] = df["total_ms"].apply(lambda x: f"{x:.0f}ms")
    df["cost"]    = df["cost_usd"].apply(lambda x: f"${x:.6f}")
    df["status"]  = df["success"].apply(lambda x: "✅" if x else "❌")

    st.dataframe(
        df[["timestamp", "question", "latency", "cost", "status"]],
        use_container_width = True,
        hide_index          = True,
    )

st.markdown("---")
st.caption(
    "Auto-refreshes every 10 seconds. "
    "View full traces at https://cloud.langfuse.com"
)
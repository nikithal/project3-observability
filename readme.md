# project3-observability

Production observability layer built on top of a RAG system.
Adds monitoring, caching, error handling, and a live metrics dashboard.

## What this adds

- Latency tracking per step (retrieval vs LLM separately)
- P50, P95, P99 latency percentiles
- Cost tracking per request and total
- Semantic caching — repeated questions skip the LLM entirely
- Retry logic with exponential backoff on API failures
- Circuit breaker pattern to stop calling failing services
- LLM output validation to catch garbage responses
- Live Streamlit monitoring dashboard

## Stack

| Component | Tool |
|---|---|
| RAG pipeline | LangChain + ChromaDB + Groq |
| Metrics store | SQLite (local) |
| Cache store | SQLite (local) |
| Dashboard | Streamlit |
| Error handling | Custom retry + circuit breaker |

---

## Setup

```bash
git clone https://github.com/nikithal/project3-observability.git
cd project3-observability

python3.11 -m venv venv
source venv/bin/activate

python -m pip install -r requirements.txt
```

Create a `.env` file:

```
GROQ_API_KEY=your_key_here
```

```bash
python -m src.ingest
streamlit run app.py
```

Open the monitoring dashboard in a second terminal:

```bash
streamlit run monitoring/dashboard.py --server.port 8502
```

---

## Metrics tracked

- Total requests
- Success rate
- P50 / P95 / P99 latency
- Average retrieval time vs LLM time
- Cost per request and total cost
- Cache hit rate and most asked questions

---

## Limitations

- Metrics stored locally in SQLite — not suitable for multi-instance deployment
- Cache uses exact match only — semantic similarity caching not yet implemented
- Circuit breaker state resets on app restart
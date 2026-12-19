"""Prometheus metrics. Every process exposes them: the API at /metrics, the worker on
WORKER_METRICS_PORT. Labels are kept low-cardinality (no user ids, no question text).
"""

from prometheus_client import Counter, Histogram

# Buckets from 5 ms to 60 s: retrieval stages sit at the low end, CPU LLM calls at the high end.
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 20, 30, 60)

STAGE_LATENCY = Histogram(
    "documind_stage_latency_seconds",
    "Latency of one pipeline stage",
    ["stage"],
    buckets=LATENCY_BUCKETS,
)
TOKENS = Counter("documind_tokens_total", "LLM tokens used", ["model", "kind"])  # kind: prompt / completion
COST = Counter("documind_cost_usd_total", "Estimated LLM spend in US dollars", ["model"])
REFUSALS = Counter("documind_refusals_total", "Questions answered with a refusal", ["reason"])
ASK_REQUESTS = Counter("documind_ask_requests_total", "Questions asked", ["endpoint", "outcome"])
INVALID_CITATIONS = Counter("documind_invalid_citations_total", "Citation labels that pointed nowhere")

DOCUMENTS_INDEXED = Counter("documind_documents_indexed_total", "Indexing jobs finished", ["outcome"])
CHUNKS_EMBEDDED = Counter("documind_chunks_embedded_total", "Chunks embedded", ["reused"])

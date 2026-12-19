import asyncio
import json
from io import BytesIO

import asyncpg
import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from prometheus_client import REGISTRY

from documind.api.deps import get_settings
from documind.observability import tracing
from documind.observability.querylog import question_hash

pytestmark = pytest.mark.db

DOC = b"# Billing\n\nInvoices are sent on the first business day of every month.\n"
ANSWER = json.dumps({
    "answer": "On the first business day [C1].",
    "citations": [{"chunk_id": "C1", "quote": "first business day"}],
    "confidence": "high",
    "refused": False,
})


def metric(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


@pytest.fixture
def indexed(api, collection_id):
    api.post(f"/collections/{collection_id}/documents", files={"file": ("guide.md", BytesIO(DOC))})


def query_logs(database: str) -> list[dict]:
    async def fetch() -> list[dict]:
        conn = await asyncpg.connect(database.replace("+asyncpg", ""))
        try:
            return [dict(r) for r in await conn.fetch("SELECT * FROM query_logs ORDER BY created_at")]
        finally:
            await conn.close()

    return asyncio.run(fetch())


def test_ask_writes_a_query_log_and_metrics(api, collection_id, indexed, fake_llm, test_settings, database):
    from main import app

    priced = test_settings.model_copy(update={"llm_price_input_per_mtok": 1.0, "llm_price_output_per_mtok": 2.0})
    app.dependency_overrides[get_settings] = lambda: priced
    fake_llm.replies = [ANSWER]
    tokens_before = metric("documind_tokens_total", model="fake-llm", kind="prompt")
    cost_before = metric("documind_cost_usd_total", model="fake-llm")
    llm_count_before = metric("documind_stage_latency_seconds_count", stage="llm")

    body = api.post("/ask", json={"question": "When are  INVOICES sent?", "collection_id": collection_id}).json()

    [row] = query_logs(database)
    assert row["endpoint"] == "/ask"
    assert row["question_hash"] == question_hash("when are invoices sent?")
    assert row["question"] is None  # only the hash by default
    assert [str(i) for i in row["retrieved_ids"]] == [s["chunk_id"] for s in body["sources"]]
    assert [str(i) for i in row["cited_ids"]] == [body["citations"][0]["chunk_id"]]
    assert (row["prompt_tokens"], row["completion_tokens"]) == (100, 20)
    assert row["cost_usd"] == pytest.approx((100 * 1.0 + 20 * 2.0) / 1e6)
    assert set(json.loads(row["latency_ms"])) >= {"retrieve", "embed", "search", "llm"}

    assert metric("documind_tokens_total", model="fake-llm", kind="prompt") == tokens_before + 100
    assert metric("documind_cost_usd_total", model="fake-llm") == pytest.approx(cost_before + 140 / 1e6)
    assert metric("documind_stage_latency_seconds_count", stage="llm") == llm_count_before + 1


def test_refusal_is_counted_and_logged(api, collection_id, indexed, fake_llm, database):
    before = metric("documind_refusals_total", reason="low_score")

    api.post("/ask", json={"question": "Zxqv blorfle quuxian?", "collection_id": collection_id})
    events = api.post("/ask/stream", json={"question": "Zxqv blorfle quuxian?", "collection_id": collection_id})
    assert events.status_code == 200

    assert metric("documind_refusals_total", reason="low_score") == before + 2
    rows = query_logs(database)
    assert [(r["endpoint"], r["refused"], r["refusal_reason"], r["model"]) for r in rows] == [
        ("/ask", True, "low_score", None),
        ("/ask/stream", True, "low_score", None),
    ]


def test_stream_answer_is_logged(api, collection_id, indexed, fake_llm, database):
    fake_llm.replies = ["Monthly [C1]."]
    api.post("/ask/stream", json={"question": "When are invoices sent?", "collection_id": collection_id})
    [row] = query_logs(database)
    assert row["endpoint"] == "/ask/stream" and row["refused"] is False
    assert len(row["cited_ids"]) == 1 and row["completion_tokens"] == 20
    assert "llm_first_token" in json.loads(row["latency_ms"])


def test_metrics_endpoint_exposes_prometheus_text(api):
    text = api.get("/metrics/").text
    assert "# TYPE documind_stage_latency_seconds histogram" in text
    assert "documind_refusals_total" in text


def test_each_stage_is_a_span(api, collection_id, indexed, fake_llm, monkeypatch):
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr(tracing, "tracer", provider.get_tracer("test"))
    fake_llm.replies = [ANSWER]

    api.post("/ask", json={"question": "When are invoices sent?", "collection_id": collection_id})

    spans = {s.name: s for s in exporter.get_finished_spans()}
    assert {"retrieve", "embed", "search", "llm"} <= set(spans)
    # embed and search happen inside retrieve
    assert spans["embed"].parent.span_id == spans["retrieve"].context.span_id

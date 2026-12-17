from io import BytesIO

import pytest

pytestmark = pytest.mark.db

DOC = b"""# Setup

## Docker

Mount a named volume so Postgres data survives container restarts.

## Python

Install dependencies with uv sync and run the tests with pytest.

# Billing

Invoices are sent on the first business day of every month.
"""


@pytest.fixture
def indexed(api, collection_id):
    response = api.post(
        f"/collections/{collection_id}/documents", files={"file": ("guide.md", BytesIO(DOC))}
    )
    assert response.status_code == 202
    return response.json()["document_id"]


def search(api, collection_id, query, **extra):
    response = api.post("/search", json={"query": query, "collection_id": collection_id, **extra})
    assert response.status_code == 200, response.text
    return response.json()["results"]


def test_phrase_from_the_document_ranks_its_chunk_first(api, collection_id, indexed):
    results = search(api, collection_id, "when are invoices sent every month")

    assert results[0]["heading_path"] == ["Billing"]
    assert "first business day" in results[0]["content"]
    assert results[0]["document_title"] == "guide.md"
    scores = [r["score"] for r in results]
    assert scores == sorted(scores, reverse=True)


def test_heading_path_is_part_of_what_gets_embedded(api, collection_id, indexed):
    # "docker" only appears in the heading, not in the chunk text
    results = search(api, collection_id, "docker", top_k=1)
    assert results[0]["heading_path"] == ["Setup", "Docker"]


def test_top_k_limits_results(api, collection_id, indexed):
    assert len(search(api, collection_id, "setup", top_k=2)) == 2


def test_other_collections_are_not_searched(api, collection_id, indexed):
    other = api.post("/collections", json={"name": "other"}).json()["id"]
    assert search(api, other, "invoices") == []


def test_document_filter(api, collection_id, indexed):
    other = api.post(
        f"/collections/{collection_id}/documents",
        files={"file": ("b.txt", BytesIO(b"Invoices are also emailed."))},
    ).json()["document_id"]

    results = search(api, collection_id, "invoices", document_id=other)
    assert {r["document_id"] for r in results} == {other}


def test_model_mismatch_is_refused(api, collection_id, indexed, fake_embedder):
    fake_embedder.model = "some-other-model"
    response = api.post("/search", json={"query": "x", "collection_id": collection_id})
    assert response.status_code == 409


CODES = b"""# Errors

## E-4012

The request body is larger than the limit.

## E-5003

An internal dependency timed out.
"""


@pytest.fixture
def codes(api, collection_id, indexed):
    r = api.post(f"/collections/{collection_id}/documents", files={"file": ("codes.md", BytesIO(CODES))})
    assert r.status_code == 202


def test_keyword_mode_finds_exact_identifiers(api, collection_id, codes):
    results = search(api, collection_id, "E-4012", mode="keyword", top_k=3)
    assert results[0]["heading_path"] == ["Errors", "E-4012"]
    assert results[0]["similarity"] is not None


def test_keyword_mode_ranks_by_matching_words(api, collection_id, codes):
    results = search(api, collection_id, "when are invoices sent", mode="keyword", top_k=5)
    assert "Invoices" in results[0]["content"]


def test_keyword_mode_with_no_matching_words(api, collection_id, codes):
    assert search(api, collection_id, "zebra", mode="keyword") == []


def test_hybrid_mode_merges_both_lists(api, collection_id, codes):
    results = search(api, collection_id, "dependency timed out E-5003", mode="hybrid", top_k=3)
    assert results[0]["heading_path"] == ["Errors", "E-5003"]
    # RRF scores are small: at most 2 / (60 + 1)
    assert all(0 < r["score"] <= 2 / 61 for r in results)


def test_rerank_reorders_candidates_and_reports_its_latency(api, collection_id, codes, fake_reranker):
    # the fake re-ranker scores by shared words, so the chunk with the most query words wins
    results = search(api, collection_id, "invoices are sent on the first business day", rerank=True, top_k=3)

    assert fake_reranker.calls == 1
    assert "first business day" in results[0]["content"]
    assert results[0]["score"] >= results[1]["score"]


def test_ask_timings_include_rerank(api, collection_id, codes, fake_llm):
    fake_llm.replies = ['{"answer": "Monthly [C1].", "citations": [], "confidence": "low", "refused": false}']
    r = api.post("/ask", json={"question": "when are invoices sent", "collection_id": collection_id,
                               "mode": "hybrid", "rerank": True})
    assert {"embed", "search", "rerank", "llm"} <= r.json()["timings_ms"].keys()

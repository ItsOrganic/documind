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

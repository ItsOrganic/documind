from io import BytesIO

import pytest

pytestmark = pytest.mark.db

DOC = b"""# Billing

Invoices are sent on the first business day of every month.

# Support

Support is available by email from 9am to 5pm on weekdays.
"""


@pytest.fixture
def indexed(api, collection_id):
    r = api.post(f"/collections/{collection_id}/documents", files={"file": ("guide.md", BytesIO(DOC))})
    assert r.status_code == 202


def test_ask_puts_labelled_chunks_in_the_prompt(api, collection_id, indexed, fake_llm):
    fake_llm.replies = ["Invoices are sent on the first business day [C1]."]

    r = api.post("/ask", json={"question": "When are invoices sent?", "collection_id": collection_id})

    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == "Invoices are sent on the first business day [C1]."
    assert body["model"] == "fake-llm"
    assert body["prompt_tokens"] == 100
    assert body["sources"][0]["label"] == "C1"
    assert body["sources"][0]["heading_path"] == ["Billing"]

    user = fake_llm.calls[0][1]
    assert "[C1] (guide.md, Billing)" in user["content"]
    assert "first business day" in user["content"]
    assert user["content"].rstrip().endswith("citing chunk labels like [C1].")


def test_top_k_limits_chunks_in_the_prompt(api, collection_id, indexed, fake_llm):
    r = api.post("/ask", json={"question": "support", "collection_id": collection_id, "top_k": 1})
    assert len(r.json()["sources"]) == 1
    assert "[C2]" not in fake_llm.calls[0][1]["content"]


def test_chat_uses_the_llm(api, fake_llm):
    fake_llm.replies = ["hello there"]
    assert api.post("/chat", json={"message": "hi"}).json() == {"response": "hello there", "model": "fake-llm"}

    stream = api.post("/chat/stream", json={"message": "hi"}).text
    assert 'event: token\ndata: "hello "' in stream
    assert stream.endswith("event: done\ndata: {}\n\n")

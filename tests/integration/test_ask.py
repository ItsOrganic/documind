import json
from io import BytesIO

import pytest

pytestmark = pytest.mark.db

DOC = b"""# Billing

Invoices are sent on the first business day of every month.

# Support

Support is available by email from 9am to 5pm on weekdays.
"""


def reply(answer: str, citations: list[tuple[str, str]], refused: bool = False, confidence: str = "high") -> str:
    return json.dumps(
        {
            "answer": answer,
            "citations": [{"chunk_id": c, "quote": q} for c, q in citations],
            "confidence": confidence,
            "refused": refused,
        }
    )


@pytest.fixture
def indexed(api, collection_id):
    r = api.post(f"/collections/{collection_id}/documents", files={"file": ("guide.md", BytesIO(DOC))})
    assert r.status_code == 202


def ask(api, collection_id, question, **extra):
    r = api.post("/ask", json={"question": question, "collection_id": collection_id, **extra})
    assert r.status_code == 200, r.text
    return r.json()


def test_structured_answer_with_valid_citation(api, collection_id, indexed, fake_llm):
    fake_llm.replies = [reply("Invoices go out on the first business day [C1].", [("C1", "first business day")])]

    body = ask(api, collection_id, "When are invoices sent?")

    assert body["refused"] is False
    assert body["confidence"] == "high"
    [citation] = body["citations"]
    assert citation["label"] == "C1"
    assert citation["quote_found"] is True
    assert citation["heading_path"] == ["Billing"]
    assert citation["chunk_id"] == body["sources"][0]["chunk_id"]
    assert "first business day" in citation["content"]

    system, user = fake_llm.calls[0]
    assert '"refused"' in system["content"]
    assert "[C1] (guide.md, Billing)" in user["content"]


def test_invalid_citations_are_removed_and_reported(api, collection_id, indexed, fake_llm):
    fake_llm.replies = [
        reply(
            "Invoices go out monthly [C1][C9].",
            [("C1", "first business day"), ("C9", "made up"), ("C1", "not in the chunk at all")],
        )
    ]

    body = ask(api, collection_id, "When are invoices sent?", top_k=1)

    assert body["answer"] == "Invoices go out monthly [C1]."
    assert body["invalid_citations"] == ["C9"]
    assert [(c["label"], c["quote_found"]) for c in body["citations"]] == [("C1", True), ("C1", False)]


def test_no_valid_citations_lowers_confidence(api, collection_id, indexed, fake_llm):
    fake_llm.replies = [reply("Invoices go out monthly.", [("C7", "x")])]
    assert ask(api, collection_id, "When are invoices sent?")["confidence"] == "low"


def test_invalid_json_is_retried_once_with_the_error(api, collection_id, indexed, fake_llm):
    fake_llm.replies = ['{"answer": "missing fields"}', reply("Monthly [C1].", [("C1", "every month")])]

    body = ask(api, collection_id, "When are invoices sent?")

    assert body["answer"] == "Monthly [C1]."
    assert len(fake_llm.calls) == 2
    retry = fake_llm.calls[1]
    assert retry[-2] == {"role": "assistant", "content": '{"answer": "missing fields"}'}
    assert "citations: Field required" in retry[-1]["content"]


def test_two_invalid_replies_return_502(api, collection_id, indexed, fake_llm):
    fake_llm.replies = ["not json", "still not json"]
    r = api.post("/ask", json={"question": "When are invoices sent?", "collection_id": collection_id})
    assert r.status_code == 502


def test_low_score_question_is_refused_without_calling_the_llm(api, collection_id, indexed, fake_llm):
    body = ask(api, collection_id, "Capital city France?")

    assert body["refused"] is True
    assert body["refusal_reason"] == "low_score"
    assert body["answer"] == "I could not find this in your documents."
    assert body["citations"] == []
    assert fake_llm.calls == []


def test_model_refusal_is_passed_through(api, collection_id, indexed, fake_llm):
    fake_llm.replies = [reply("I could not find this in your documents.", [], refused=True)]
    body = ask(api, collection_id, "Are invoices sent by fax?")
    assert body["refused"] is True
    assert body["refusal_reason"] == "model"


def test_empty_collection_is_refused(api, collection_id, fake_llm):
    assert ask(api, collection_id, "anything")["refused"] is True
    assert fake_llm.calls == []


def parse_sse(text: str) -> list[tuple[str, object]]:
    events = []
    for block in text.strip().split("\n\n"):
        event, data = block.split("\n")
        events.append((event.removeprefix("event: "), json.loads(data.removeprefix("data: "))))
    return events


def test_stream_sends_tokens_then_citations_then_done(api, collection_id, indexed, fake_llm):
    fake_llm.replies = ["Invoices go out monthly [C1] [C8]."]

    r = api.post("/ask/stream", json={"question": "When are invoices sent?", "collection_id": collection_id})
    events = parse_sse(r.text)

    names = [e for e, _ in events]
    assert names[-2:] == ["citations", "done"]
    assert set(names[:-2]) == {"token"}
    assert "".join(d for e, d in events if e == "token").strip() == "Invoices go out monthly [C1] [C8]."
    citations = events[-2][1]
    assert [c["label"] for c in citations] == ["C1"]
    assert events[-1][1]["invalid_citations"] == ["C8"]


def test_stream_refusal(api, collection_id, indexed, fake_llm):
    events = parse_sse(
        api.post("/ask/stream", json={"question": "Capital city France?", "collection_id": collection_id}).text
    )
    assert events[0] == ("token", "I could not find this in your documents.")
    assert events[-1][1]["refused"] is True
    assert fake_llm.calls == []


def test_chat_uses_the_llm(api, fake_llm):
    fake_llm.replies = ["hello there"]
    assert api.post("/chat", json={"message": "hi"}).json() == {"response": "hello there", "model": "fake-llm"}

    stream = api.post("/chat/stream", json={"message": "hi"}).text
    assert 'event: token\ndata: "hello "' in stream
    assert stream.endswith("event: done\ndata: {}\n\n")

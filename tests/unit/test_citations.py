from uuid import uuid4

from documind.llm.citations import (
    citations_from_text,
    labels_in_text,
    strip_invalid_labels,
    validate_citations,
)
from documind.llm.prompts import label_chunks
from documind.llm.structured import Citation, parse_answer
from documind.retrieval.types import SearchHit


def context(*contents: str):
    return label_chunks(
        [
            SearchHit(chunk_id=uuid4(), document_id=uuid4(), document_title="d", chunk_index=i,
                      content=c, score=1.0, page=None)
            for i, c in enumerate(contents)
        ]
    )


def test_valid_labels_kept_invalid_removed():
    ctx = context("Invoices are sent monthly.", "Support is by email.")
    check = validate_citations(
        [Citation(chunk_id="C1", quote="sent monthly"), Citation(chunk_id="C5", quote="x"),
         Citation(chunk_id="[c2]", quote="by  EMAIL")],
        ctx,
    )
    assert [(c.label, c.chunk_id, c.quote_found) for c in check.citations] == [
        ("C1", ctx[0].hit.chunk_id, True),
        ("C2", ctx[1].hit.chunk_id, True),
    ]
    assert check.invalid_labels == ["C5"]


def test_quote_not_in_chunk_is_flagged():
    [c] = validate_citations([Citation(chunk_id="C1", quote="sent weekly")], context("Sent monthly.")).citations
    assert c.quote_found is False


def test_empty_quote_is_not_found():
    [c] = validate_citations([Citation(chunk_id="C1", quote="  ")], context("text")).citations
    assert c.quote_found is False


def test_duplicate_citations_collapse():
    check = validate_citations([Citation(chunk_id="C1", quote="a")] * 3, context("a"))
    assert len(check.citations) == 1


def test_inline_labels():
    ctx = context("a", "b")
    assert labels_in_text("x [C2]. y [C1][C2] [C9].") == ["C2", "C1", "C9"]
    assert strip_invalid_labels("x [C2]. y [C9].", ctx) == ("x [C2]. y .", ["C9"])
    assert [c.label for c in citations_from_text("[C2] then [C3]", ctx)] == ["C2"]


def test_parse_answer_accepts_code_fences():
    text = '```json\n{"answer": "a", "citations": [], "confidence": "low", "refused": false}\n```'
    assert parse_answer(text).answer == "a"


def test_near_exact_quote_counts_as_found():
    from documind.llm.citations import quote_in_chunk

    chunk = "kpsewhich looks up each non-option argument on the command line as a filename."
    assert quote_in_chunk("kpsewhich looks up each non-option argument on the command line as a file name", chunk)
    assert not quote_in_chunk("kpsewhich deletes every font file it finds on the disk", chunk)


def test_schema_limits_citations():
    import pytest
    from pydantic import ValidationError

    from documind.llm.structured import LLMAnswer

    too_many = {"answer": "a", "confidence": "low", "refused": False,
                "citations": [{"chunk_id": "C1", "quote": "q"}] * 9}
    with pytest.raises(ValidationError):
        LLMAnswer.model_validate(too_many)

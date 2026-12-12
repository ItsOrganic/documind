from uuid import uuid4

from documind.llm.prompts import (
    SYSTEM_PROMPT,
    build_messages,
    label_chunks,
    order_for_context,
    select_within_budget,
)
from documind.retrieval.types import SearchHit
from documind.tokens import count_tokens


def hit(content: str, score: float = 0.5, **kw) -> SearchHit:
    return SearchHit(
        chunk_id=uuid4(), document_id=uuid4(), document_title="guide.md", chunk_index=0,
        content=content, score=score, page=kw.get("page"), heading_path=kw.get("heading_path", []),
    )


def test_budget_keeps_rank_order_and_skips_what_does_not_fit():
    big = hit("word " * 400)
    small = [hit(f"small {i}") for i in range(3)]
    kept = select_within_budget([small[0], big, small[1], small[2]], budget_tokens=100)
    assert kept == small


def test_budget_never_exceeded():
    hits = [hit("word " * 50) for _ in range(10)]
    kept = select_within_budget(hits, budget_tokens=200)
    assert sum(count_tokens(h.content) + 20 for h in kept) <= 200


def test_best_hits_go_to_the_edges():
    hits = [hit(str(i)) for i in range(1, 6)]
    assert [h.content for h in order_for_context(hits)] == ["1", "3", "5", "4", "2"]


def test_labels_follow_prompt_order():
    chunks = label_chunks([hit("a"), hit("b")])
    assert [(c.label, c.hit.content) for c in chunks] == [("C1", "a"), ("C2", "b")]


def test_messages_put_rules_in_system_and_question_last():
    chunks = label_chunks([hit("Invoices go out monthly.", page=3, heading_path=["Billing"])])
    system, user = build_messages("When are invoices sent?", chunks)

    assert system == {"role": "system", "content": SYSTEM_PROMPT}
    content = user["content"]
    assert "[C1] (guide.md, Billing, page 3)\nInvoices go out monthly." in content
    assert content.index("Question: When are invoices sent?") > content.index("[C1]")

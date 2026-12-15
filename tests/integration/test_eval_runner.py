import json

import pytest
from sqlalchemy import select

from documind.db.models import EvalResult, EvalRun
from documind.db.session import make_engine, make_sessionmaker
from documind.evals.config import EvalConfig
from documind.evals.dataset_io import GoldenItem
from documind.evals.judge import Judge
from documind.evals.runner import EvalRunner
from documind.llm.client import FakeLLM

pytestmark = pytest.mark.db


class FakeJudge(Judge):
    def __init__(self) -> None:
        self.model = "fake-judge"

    async def faithfulness(self, answer, sources):
        return 1.0, [{"claim": answer, "supported": True}]

    async def relevance(self, question, answer):
        return 4

    async def citation_precision(self, answer, chunks_by_label):
        return 0.5, []


ITEMS = [
    GoldenItem(
        id="t1",
        question="How long are Postgres snapshots kept?",
        expected_answer="35 days",
        document="larkspur-handbook.md",
        evidence=["Snapshots are kept for 35 days."],
    ),
    GoldenItem(
        id="t2",
        question="Zxqv blorfle quuxian?",
        expected_answer="refuse",
        document=None,
        answerable=False,
    ),
]


async def test_run_stores_results_and_summary(clean_db, fake_embedder, test_settings, tmp_path):
    settings = test_settings.model_copy(update={"upload_dir": tmp_path})
    engine = make_engine(clean_db)
    sessionmaker = make_sessionmaker(engine)
    reply = json.dumps({
        "answer": "35 days [C1].",
        "citations": [{"chunk_id": "C1", "quote": "35 days"}],
        "confidence": "high",
        "refused": False,
    })
    llm = FakeLLM([reply])
    runner = EvalRunner(sessionmaker, fake_embedder, llm, settings, judge=FakeJudge())

    run_id = await runner.run(EvalConfig(name="test"), ITEMS)

    async with sessionmaker() as session:
        run = await session.get(EvalRun, run_id)
        results = {r.item_id: r for r in (await session.scalars(select(EvalResult))).all()}
    await engine.dispose()

    assert run.finished_at is not None
    assert run.config["prompt_version"] and run.config["chunking"]["size"] == 300
    s = run.summary
    assert s["items"] == 2 and s["answerable"] == 1
    assert s["recall_at_10"] is not None
    assert s["faithfulness"] == 1.0 and s["relevance"] == 4.0 and s["citation_precision"] == 0.5
    assert s["refusal_accuracy"] == 1.0  # the off-topic question was refused
    assert results["t1"].expected_ids  # evidence resolved to chunk IDs
    assert results["t2"].refused is True

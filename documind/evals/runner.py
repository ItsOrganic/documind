import asyncio
import logging
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime
from difflib import SequenceMatcher
from typing import Any
from uuid import UUID

from openai import AsyncOpenAI
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from documind.config import Settings
from documind.db.models import Chunk, Document, EvalResult, EvalRun
from documind.evals.config import EvalConfig
from documind.evals.corpus import ensure_corpus
from documind.evals.dataset_io import GoldenItem
from documind.evals.judge import JUDGE_PROMPT_VERSION, Judge
from documind.evals.metrics import (
    K_VALUES,
    hit_at_k,
    mean_or_none,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from documind.ingestion.embedder import Embedder
from documind.llm.client import LLM
from documind.llm.prompts import PROMPT_VERSION
from documind.llm.rag import AnswerService, AskQuery
from documind.llm.structured import StructuredOutputError
from documind.retrieval.reranker import Reranker
from documind.retrieval.service import Retriever
from documind.retrieval.types import SearchQuery

log = logging.getLogger("documind.evals")

RETRIEVAL_DEPTH = max(K_VALUES)
# A chunk is relevant if it holds this share of an evidence span in one piece. Below 1.0
# so a span cut in two by a chunk boundary still marks both halves' chunks as relevant.
EVIDENCE_MATCH_RATIO = 0.6


def _normalize(text: str) -> str:
    return " ".join(text.lower().split())


def contains_evidence(chunk: str, span: str) -> bool:
    c, s = _normalize(chunk), _normalize(span)
    if s in c:
        return True
    match = SequenceMatcher(None, c, s, autojunk=False).find_longest_match(0, len(c), 0, len(s))
    return match.size >= EVIDENCE_MATCH_RATIO * len(s)


def git_sha() -> str | None:
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True, check=False
        )
        return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")
    except (OSError, subprocess.CalledProcessError):
        return None


@dataclass
class ItemOutcome:
    row: EvalResult
    retrieval_ms: int
    total_ms: int | None
    tokens: int


class EvalRunner:
    def __init__(
        self,
        sessionmaker: async_sessionmaker[AsyncSession],
        embedder: Embedder,
        llm: LLM,
        settings: Settings,
        judge: Judge | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self.reranker = reranker
        self.sessionmaker = sessionmaker
        self.embedder = embedder
        self.llm = llm
        self.settings = settings
        self.judge = judge or Judge(
            AsyncOpenAI(base_url=settings.judge_url, api_key=settings.llm_api_key, timeout=settings.llm_timeout_seconds),
            settings.judge_model_name,
        )

    def full_config(self, config: EvalConfig) -> dict[str, Any]:
        """Everything that can change a score, stored with the run."""
        s = self.settings
        return {
            **config.model_dump(),
            "llm_model": self.llm.model,
            "embedding_model": self.embedder.model,
            "prompt_version": PROMPT_VERSION,
            "judge_model": self.judge.model,
            "judge_prompt_version": JUDGE_PROMPT_VERSION,
            "refusal_min_score": s.refusal_min_score,
            "context_budget_tokens": s.context_budget_tokens,
            "llm_temperature": s.llm_temperature,
            "search_candidates": s.search_candidates,
            "reranker_model": self.reranker.name if self.reranker and config.retrieval.rerank else None,
            "rerank_candidates": s.rerank_candidates if config.retrieval.rerank else None,
            "keyword_operator": s.keyword_operator,
            "hybrid_keyword_operator": s.hybrid_keyword_operator,
        }

    async def run(self, config: EvalConfig, items: list[GoldenItem]) -> UUID:
        collection_id, documents = await ensure_corpus(
            self.sessionmaker, self.embedder, config.chunking, self.settings
        )
        chunks_by_doc = await self._chunks(collection_id)

        async with self.sessionmaker() as session:
            run = EvalRun(name=config.name, config=self.full_config(config), git_sha=git_sha())
            session.add(run)
            await session.commit()
            run_id = run.id

        outcomes: list[ItemOutcome] = []
        for n, item in enumerate(items, start=1):
            outcome = await self._run_item(run_id, config, item, collection_id, documents, chunks_by_doc)
            outcomes.append(outcome)
            async with self.sessionmaker() as session:
                session.add(outcome.row)
                await session.commit()
            r = outcome.row
            log.info(
                "[%d/%d] %s rr=%s faith=%s rel=%s refused=%s",
                n, len(items), item.id, r.rr, r.faithfulness, r.relevance, r.refused,
            )

        summary = summarize(outcomes)
        async with self.sessionmaker() as session:
            saved = await session.get(EvalRun, run_id)
            assert saved is not None
            saved.summary = summary
            saved.finished_at = datetime.now()
            await session.commit()
        return run_id

    async def _chunks(self, collection_id: UUID) -> dict[UUID, list[tuple[UUID, str]]]:
        async with self.sessionmaker() as session:
            rows = await session.execute(
                select(Chunk.id, Chunk.document_id, Chunk.content)
                .join(Document, Document.id == Chunk.document_id)
                .where(Document.collection_id == collection_id)
            )
            by_doc: dict[UUID, list[tuple[UUID, str]]] = {}
            for chunk_id, document_id, content in rows:
                by_doc.setdefault(document_id, []).append((chunk_id, content))
            return by_doc

    async def _run_item(
        self,
        run_id: UUID,
        config: EvalConfig,
        item: GoldenItem,
        collection_id: UUID,
        documents: dict[str, UUID],
        chunks_by_doc: dict[UUID, list[tuple[UUID, str]]],
    ) -> ItemOutcome:
        expected: set[UUID] = set()
        if item.answerable:
            if item.document not in documents:
                raise ValueError(f"item {item.id}: document {item.document!r} is not in the corpus")
            doc_chunks = chunks_by_doc.get(documents[item.document], [])
            expected = {
                cid for cid, text in doc_chunks if any(contains_evidence(text, e) for e in item.evidence)
            }
            if not expected:
                log.warning("item %s: no chunk contains its evidence", item.id)

        retriever = Retriever(self.embedder, self.settings, self.reranker)
        start = time.perf_counter()
        async with self.sessionmaker() as session:
            hits = await retriever.search(
                session,
                SearchQuery(
                    query=item.question,
                    collection_id=collection_id,
                    top_k=RETRIEVAL_DEPTH,
                    mode=config.retrieval.mode,
                    rerank=config.retrieval.rerank,
                ),
            )
        retrieval_ms = round((time.perf_counter() - start) * 1000)
        stage_ms = dict(retriever.timings_ms)
        ranked = [h.chunk_id for h in hits]

        details: dict[str, Any] = {}
        recall5 = rr = None
        if expected:
            for k in K_VALUES:
                details[f"recall_at_{k}"] = recall_at_k(ranked, expected, k)
                details[f"hit_at_{k}"] = hit_at_k(ranked, expected, k)
            recall5 = details["recall_at_5"]
            rr = reciprocal_rank(ranked, expected)

        row = EvalResult(
            run_id=run_id,
            item_id=item.id,
            retrieved_ids=ranked,
            expected_ids=sorted(expected),
            recall_at_5=recall5,
            rr=rr,
            expected_refusal=not item.answerable,
            details=details,
            latency_ms={"retrieval": retrieval_ms, **{f"retrieval_{k}": v for k, v in stage_ms.items()}},
        )
        tokens = 0
        total_ms: int | None = None
        if config.answers:
            tokens, total_ms = await self._answer_and_judge(row, config, item, collection_id, details)
        return ItemOutcome(row=row, retrieval_ms=retrieval_ms, total_ms=total_ms, tokens=tokens)

    async def _answer_and_judge(
        self,
        row: EvalResult,
        config: EvalConfig,
        item: GoldenItem,
        collection_id: UUID,
        details: dict[str, Any],
    ) -> tuple[int, int]:
        service = AnswerService(Retriever(self.embedder, self.settings, self.reranker), self.llm, self.settings)
        start = time.perf_counter()
        try:
            async with self.sessionmaker() as session:
                result = await service.ask(
                    session,
                    AskQuery(
                        question=item.question,
                        collection_id=collection_id,
                        top_k=config.retrieval.top_k,
                        mode=config.retrieval.mode,
                        rerank=config.retrieval.rerank,
                    ),
                )
        except StructuredOutputError as e:
            details["error"] = f"invalid structured output: {e}"
            row.refused = False
            return 0, round((time.perf_counter() - start) * 1000)
        total_ms = round((time.perf_counter() - start) * 1000)
        row.answer = result.text
        row.refused = result.refused
        row.latency_ms = {**(row.latency_ms or {}), **result.timings_ms, "answer_total": total_ms}
        details["confidence"] = result.confidence
        details["invalid_citations"] = result.invalid_citations
        details["refusal_reason"] = result.refusal_reason
        tokens = result.prompt_tokens + result.completion_tokens

        if not result.refused and result.text:
            by_label = {c.label: c.hit.content for c in result.context}
            cited = [by_label[c.label] for c in result.citations] or list(by_label.values())
            sources = [f"[{label}] {text}" for label, text in by_label.items() if text in cited]
            (faith, claims), relevance, (precision, pairs) = await asyncio.gather(
                self.judge.faithfulness(result.text, sources),
                self.judge.relevance(item.question, result.text),
                self.judge.citation_precision(result.text, by_label),
            )
            row.faithfulness, row.relevance, row.citation_precision = faith, relevance, precision
            details["claims"] = claims
            details["citation_pairs"] = pairs
        return tokens, total_ms


def summarize(outcomes: list[ItemOutcome]) -> dict[str, Any]:
    rows = [o.row for o in outcomes]
    answerable = [r for r in rows if not r.expected_refusal]
    unanswerable = [r for r in rows if r.expected_refusal]
    scored = [r for r in answerable if r.details and "recall_at_1" in r.details]

    summary: dict[str, Any] = {
        "items": len(rows),
        "answerable": len(answerable),
        "unanswerable": len(unanswerable),
    }
    for k in K_VALUES:
        summary[f"recall_at_{k}"] = mean_or_none([r.details[f"recall_at_{k}"] for r in scored if r.details])
    summary["hit_rate_at_5"] = mean_or_none([r.details["hit_at_5"] for r in scored if r.details])
    summary["mrr"] = mean_or_none([r.rr for r in scored])
    summary["faithfulness"] = mean_or_none([r.faithfulness for r in answerable])
    relevance = [float(r.relevance) for r in answerable if r.relevance is not None]
    summary["relevance"] = mean_or_none(relevance)
    summary["citation_precision"] = mean_or_none([r.citation_precision for r in answerable])
    if any(r.refused is not None for r in rows):
        summary["refusal_accuracy"] = mean_or_none([1.0 if r.refused else 0.0 for r in unanswerable])
        summary["false_refusal_rate"] = mean_or_none([1.0 if r.refused else 0.0 for r in answerable])
    retrieval = [float(o.retrieval_ms) for o in outcomes]
    summary["retrieval_ms_p50"] = percentile(retrieval, 50)
    summary["retrieval_ms_p95"] = percentile(retrieval, 95)
    rerank = [float(r.latency_ms["retrieval_rerank"]) for r in rows if r.latency_ms and "retrieval_rerank" in r.latency_ms]
    summary["rerank_ms_p50"] = percentile(rerank, 50)
    summary["rerank_ms_p95"] = percentile(rerank, 95)
    totals = [float(o.total_ms) for o in outcomes if o.total_ms is not None]
    summary["answer_ms_p50"] = percentile(totals, 50)
    summary["answer_ms_p95"] = percentile(totals, 95)
    summary["tokens"] = sum(o.tokens for o in outcomes)
    summary["errors"] = sum(1 for r in rows if r.details and "error" in r.details)
    return summary

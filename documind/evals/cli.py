"""python -m documind.evals run --config configs/baseline.yaml
python -m documind.evals compare <run_a> <run_b>
python -m documind.evals list
python -m documind.evals check
python -m documind.evals generate --count 40 --out draft.jsonl"""

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy import select

from documind.config import get_settings
from documind.db.models import EvalRun
from documind.db.session import make_engine, make_sessionmaker
from documind.evals.compare import METRICS, compare_runs
from documind.evals.config import ChunkingConfig, load_config
from documind.evals.corpus import ensure_corpus
from documind.evals.dataset_io import GOLDEN_PATH, load_dataset, write_dataset
from documind.evals.generate import generate_items
from documind.evals.runner import EvalRunner, contains_evidence
from documind.ingestion.embedder import OpenAIEmbedder
from documind.llm.client import OpenAICompatibleLLM
from documind.observability.log import setup_logging
from documind.retrieval.reranker import CrossEncoderReranker

SUMMARY_COLUMNS = ["recall_at_5", "mrr", "faithfulness", "relevance", "citation_precision", "refusal_accuracy"]


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.3f}" if abs(value) < 100 else f"{value:.0f}"
    return str(value)


def _table(headers: list[str], rows: list[list[Any]]) -> str:
    cells = [headers, *[[_fmt(v) for v in row] for row in rows]]
    widths = [max(len(r[i]) for r in cells) for i in range(len(headers))]
    lines = [" | ".join(c.ljust(w) for c, w in zip(row, widths, strict=True)) for row in cells]
    lines.insert(1, "-+-".join("-" * w for w in widths))
    return "\n".join(lines)


async def _run(args: argparse.Namespace) -> int:
    settings = get_settings()
    engine = make_engine(settings.database_url)
    sessionmaker = make_sessionmaker(engine)
    try:
        if args.command == "run":
            config = load_config(Path(args.config))
            items = load_dataset(Path(args.dataset))
            if args.only:
                items = [i for i in items if i.id.startswith(args.only)]
            if args.limit:
                items = items[: args.limit]
            if args.retrieval_only:
                config = config.model_copy(update={"answers": False})
            reranker = (
                CrossEncoderReranker(settings.reranker_model, settings.reranker_cache_dir)
                if config.retrieval.rerank
                else None
            )
            runner = EvalRunner(
                sessionmaker, OpenAIEmbedder(settings), OpenAICompatibleLLM(settings), settings, reranker=reranker
            )
            run_id = await runner.run(config, items)
            async with sessionmaker() as session:
                run = await session.get(EvalRun, run_id)
                assert run is not None and run.summary is not None
            print(f"run {run_id} ({config.name})")
            order = [*METRICS, *sorted(k for k in run.summary if k not in METRICS)]
            print(_table(["metric", "value"], [[k, run.summary[k]] for k in order if k in run.summary]))
            return _check_thresholds(run.summary, args.fail_under or [])

        if args.command == "list":
            async with sessionmaker() as session:
                runs = (await session.scalars(select(EvalRun).order_by(EvalRun.started_at.desc()).limit(args.limit))).all()
            print(_table(
                ["id", "name", "started", "git", "items", *SUMMARY_COLUMNS],
                [[str(r.id)[:8], r.name, r.started_at.strftime("%m-%d %H:%M"), r.git_sha,
                  (r.summary or {}).get("items"), *[(r.summary or {}).get(c) for c in SUMMARY_COLUMNS]]
                 for r in runs],
            ))
            return 0

        if args.command == "compare":
            async with sessionmaker() as session:
                a = await _find_run(session, args.run_a)
                b = await _find_run(session, args.run_b)
                result = await compare_runs(session, a, b)
            if args.json:
                print(json.dumps(result, indent=2, default=str))
                return 0
            print(f"A = {a.name} ({str(a.id)[:8]})   B = {b.name} ({str(b.id)[:8]})")
            print("\nconfig changes:", json.dumps(result["config_diff"]) if result["config_diff"] else "none")
            print()
            print(_table(
                ["metric", "A", "B", "delta", ""],
                [[m["metric"], m["a"], m["b"], m["delta"], {True: "better", False: "worse", None: ""}[m["better"]]]
                 for m in result["metrics"]],
            ))
            print("\nfound in top 5 only by B:", ", ".join(result["items_found_only_by_b"]) or "none")
            print("found in top 5 only by A:", ", ".join(result["items_found_only_by_a"]) or "none")
            return 0

        if args.command == "check":
            # every answerable item's evidence must land in at least one chunk
            embedder = OpenAIEmbedder(settings)
            chunking = ChunkingConfig()
            collection_id, documents = await ensure_corpus(sessionmaker, embedder, chunking, settings)
            runner = EvalRunner(sessionmaker, embedder, OpenAICompatibleLLM(settings), settings)
            chunks = await runner._chunks(collection_id)
            items = load_dataset(Path(args.dataset))
            problems = 0
            for item in items:
                if not item.answerable:
                    continue
                doc_chunks = chunks.get(documents.get(item.document or "", UUID(int=0)), [])
                for span in item.evidence:
                    if not any(contains_evidence(text, span) for _, text in doc_chunks):
                        problems += 1
                        print(f"{item.id}: evidence not found: {span[:80]!r}")
            sources = {s: sum(1 for i in items if i.source == s) for s in {i.source for i in items}}
            print(f"{len(items)} items {sources}, {sum(not i.answerable for i in items)} unanswerable, {problems} problems")
            return 1 if problems else 0

        if args.command == "generate":
            embedder = OpenAIEmbedder(settings)
            collection_id, _ = await ensure_corpus(sessionmaker, embedder, ChunkingConfig(), settings)
            items = await generate_items(sessionmaker, OpenAICompatibleLLM(settings), collection_id, args.count, args.seed)
            write_dataset(items, Path(args.out))
            print(f"wrote {len(items)} draft items to {args.out}; review them before adding to golden.jsonl")
            return 0
    finally:
        await engine.dispose()
    return 2


async def _find_run(session: Any, prefix: str) -> EvalRun:
    runs = (await session.scalars(select(EvalRun))).all()
    matches = [r for r in runs if str(r.id).startswith(prefix) or r.name == prefix]
    if len(matches) != 1:
        raise SystemExit(f"{prefix!r} matches {len(matches)} runs; use more of the id")
    if len({r.name for r in matches}) == 1 and len(matches) > 1:
        raise SystemExit(f"several runs are named {prefix!r}; use the id")
    return matches[0]


def _check_thresholds(summary: dict[str, Any], rules: list[str]) -> int:
    """--fail-under recall_at_5=0.8: exit 1 if the metric is below the value (for CI)."""
    failed = 0
    for rule in rules:
        metric, _, value = rule.partition("=")
        actual = summary.get(metric)
        if actual is None or actual < float(value):
            print(f"FAIL {metric} = {actual} < {value}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m documind.evals")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run the golden set against one config")
    run.add_argument("--config", required=True)
    run.add_argument("--dataset", default=str(GOLDEN_PATH))
    run.add_argument("--limit", type=int)
    run.add_argument("--only", help="only items whose id starts with this, e.g. hand-")
    run.add_argument("--retrieval-only", action="store_true", help="skip answers and the judge")
    run.add_argument("--fail-under", action="append", metavar="METRIC=VALUE")

    compare = sub.add_parser("compare", help="metric diff between two runs (id prefix or unique name)")
    compare.add_argument("run_a")
    compare.add_argument("run_b")
    compare.add_argument("--json", action="store_true")

    lst = sub.add_parser("list", help="recent runs")
    lst.add_argument("--limit", type=int, default=20)

    check = sub.add_parser("check", help="verify every evidence span matches a chunk")
    check.add_argument("--dataset", default=str(GOLDEN_PATH))

    gen = sub.add_parser("generate", help="draft questions from random chunks with the LLM")
    gen.add_argument("--count", type=int, default=40)
    gen.add_argument("--seed", type=int, default=7)
    gen.add_argument("--out", required=True)

    args = parser.parse_args(argv)
    setup_logging()
    return asyncio.run(_run(args))

from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from documind.db.models import EvalResult, EvalRun

# metric -> True if higher is better
METRICS: dict[str, bool] = {
    "recall_at_1": True,
    "recall_at_3": True,
    "recall_at_5": True,
    "recall_at_10": True,
    "hit_rate_at_5": True,
    "mrr": True,
    "faithfulness": True,
    "relevance": True,
    "citation_precision": True,
    "refusal_accuracy": True,
    "false_refusal_rate": False,
    "retrieval_ms_p50": False,
    "retrieval_ms_p95": False,
    "rerank_ms_p50": False,
    "rerank_ms_p95": False,
    "answer_ms_p50": False,
    "answer_ms_p95": False,
}


def _flatten(config: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in config.items():
        if isinstance(value, dict):
            flat.update(_flatten(value, f"{prefix}{key}."))
        else:
            flat[f"{prefix}{key}"] = value
    return flat


def config_diff(a: dict[str, Any], b: dict[str, Any]) -> dict[str, list[Any]]:
    fa, fb = _flatten(a), _flatten(b)
    ignore = {"name", "description"}
    return {k: [fa.get(k), fb.get(k)] for k in sorted(fa.keys() | fb.keys()) if k not in ignore and fa.get(k) != fb.get(k)}


def metric_diff(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for metric, higher_is_better in METRICS.items():
        va, vb = a.get(metric), b.get(metric)
        if va is None and vb is None:
            continue
        delta = None if va is None or vb is None else round(vb - va, 4)
        better = None
        if delta:
            better = (delta > 0) == higher_is_better
        rows.append({"metric": metric, "a": va, "b": vb, "delta": delta, "better": better})
    return rows


async def compare_runs(session: AsyncSession, run_a: EvalRun, run_b: EvalRun) -> dict[str, Any]:
    """Metric deltas, the config fields that differ, and the items whose retrieval changed."""
    results = {
        run.id: {r.item_id: r for r in await session.scalars(select(EvalResult).where(EvalResult.run_id == run.id))}
        for run in (run_a, run_b)
    }
    ra, rb = results[run_a.id], results[run_b.id]
    fixed, broken = [], []
    for item_id in sorted(ra.keys() & rb.keys()):
        a_hit = (ra[item_id].recall_at_5 or 0) > 0
        b_hit = (rb[item_id].recall_at_5 or 0) > 0
        if ra[item_id].expected_refusal:
            continue
        if b_hit and not a_hit:
            fixed.append(item_id)
        elif a_hit and not b_hit:
            broken.append(item_id)
    return {
        "a": {"id": str(run_a.id), "name": run_a.name, "git_sha": run_a.git_sha},
        "b": {"id": str(run_b.id), "name": run_b.name, "git_sha": run_b.git_sha},
        "config_diff": config_diff(run_a.config, run_b.config),
        "metrics": metric_diff(run_a.summary or {}, run_b.summary or {}),
        "items_found_only_by_b": fixed,
        "items_found_only_by_a": broken,
    }

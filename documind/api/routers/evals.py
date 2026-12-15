from typing import Any
from uuid import UUID

from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from documind.api.deps import SessionDep
from documind.db.models import EvalRun
from documind.evals.compare import compare_runs

router = APIRouter(tags=["evals"])


@router.get("/evals/runs")
async def list_runs(session: SessionDep, limit: int = 50) -> list[dict[str, Any]]:
    runs = await session.scalars(select(EvalRun).order_by(EvalRun.started_at.desc()).limit(limit))
    return [
        {
            "id": str(r.id),
            "name": r.name,
            "git_sha": r.git_sha,
            "started_at": r.started_at,
            "finished_at": r.finished_at,
            "config": r.config,
            "summary": r.summary,
        }
        for r in runs
    ]


@router.get("/evals/runs/{run_a}/compare/{run_b}")
async def compare(run_a: UUID, run_b: UUID, session: SessionDep) -> dict[str, Any]:
    a = await session.get(EvalRun, run_a)
    b = await session.get(EvalRun, run_b)
    if a is None or b is None:
        raise HTTPException(status_code=404, detail="eval run not found")
    return await compare_runs(session, a, b)

"""Server-rendered UI: Jinja templates plus htmx for partial page updates. No JS build step.

htmx sends a normal form post and swaps the HTML it gets back into the page, so these
handlers reuse the JSON API's route functions and only add the rendering.
"""

import re
from pathlib import Path
from typing import Any
from uuid import UUID

from fastapi import APIRouter, Form, HTTPException, Request, Response, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from markupsafe import Markup, escape
from sqlalchemy import select

from documind.api.deps import AnswerServiceDep, EmbedderDep, SessionDep, SettingsDep, StreamsDep
from documind.api.routers.ask import ask as ask_endpoint
from documind.api.routers.collections import list_documents
from documind.api.routers.documents import upload_document
from documind.api.schemas import AskRequest
from documind.db.models import Collection, EvalRun

templates = Jinja2Templates(directory=Path(__file__).parent.parent / "templates")
router = APIRouter(prefix="/ui", include_in_schema=False)

LABEL = re.compile(r"\[(C\d+)\]")
PENDING = {"uploaded", "indexing"}
EVAL_COLUMNS = [
    ("recall_at_5", "Recall@5"), ("mrr", "MRR"), ("faithfulness", "Faithful"), ("relevance", "Relevance"),
    ("citation_precision", "Cite prec."), ("refusal_accuracy", "Refusal acc."),
    ("retrieval_ms_p50", "Retr. p50 ms"), ("answer_ms_p50", "Answer p50 ms"),
]


def link_citations(text: str, valid: set[str]) -> Markup:
    """Escape the answer, then turn valid [C1] labels into links to their source chunk."""
    def replace(m: re.Match[str]) -> str:
        label = m.group(1)
        if label not in valid:
            return f'<span class="cite invalid" title="not a retrieved chunk">[{label}]</span>'
        return f'<a class="cite" href="#src-{label}" onclick="openSource(\'{label}\')">[{label}]</a>'

    return Markup(LABEL.sub(replace, str(escape(text))))


@router.get("")
async def home() -> RedirectResponse:
    return RedirectResponse("/ui/collections")


@router.get("/collections", response_class=HTMLResponse)
async def collections_page(request: Request, session: SessionDep) -> Response:
    rows = await session.scalars(select(Collection).order_by(Collection.created_at.desc()))
    return templates.TemplateResponse(request, "collections.html", {"collections": list(rows)})


@router.post("/collections")
async def create_collection(session: SessionDep, name: str = Form(min_length=1, max_length=200)) -> Response:
    collection = Collection(name=name)
    session.add(collection)
    await session.commit()
    return RedirectResponse(f"/ui/collections/{collection.id}", status_code=303)


@router.get("/collections/{collection_id}", response_class=HTMLResponse)
async def collection_page(request: Request, collection_id: UUID, session: SessionDep) -> Response:
    collection = await session.get(Collection, collection_id)
    if collection is None:
        raise HTTPException(status_code=404, detail="collection not found")
    documents = await list_documents(collection_id, session)
    return templates.TemplateResponse(
        request, "collection.html", {"collection": collection, **_documents_context(documents)}
    )


@router.get("/collections/{collection_id}/documents", response_class=HTMLResponse)
async def documents_partial(request: Request, collection_id: UUID, session: SessionDep) -> Response:
    documents = await list_documents(collection_id, session)
    return templates.TemplateResponse(
        request, "_documents.html", {"collection_id": collection_id, **_documents_context(documents)}
    )


@router.post("/collections/{collection_id}/documents", response_class=HTMLResponse)
async def upload(
    request: Request,
    collection_id: UUID,
    file: UploadFile,
    session: SessionDep,
    embedder: EmbedderDep,
    streams: StreamsDep,
    settings: SettingsDep,
) -> Response:
    error = None
    try:
        result = await upload_document(collection_id, file, Response(), session, embedder, streams, settings)
        notice = f"{result.filename}: already uploaded" if result.duplicate else f"{result.filename}: {result.status}"
    except HTTPException as e:
        error, notice = f"{file.filename}: {e.detail}", None
    documents = await list_documents(collection_id, session)
    return templates.TemplateResponse(
        request,
        "_documents.html",
        {"collection_id": collection_id, "notice": notice, "error": error, **_documents_context(documents)},
    )


@router.post("/collections/{collection_id}/ask", response_class=HTMLResponse)
async def ask(
    request: Request,
    collection_id: UUID,
    session: SessionDep,
    service: AnswerServiceDep,
    settings: SettingsDep,
    question: str = Form(min_length=1, max_length=2000),
    mode: str = Form("hybrid"),
    rerank: bool = Form(False),
) -> Response:
    context: dict[str, Any] = {"question": question}
    try:
        body = AskRequest(question=question, collection_id=collection_id, mode=mode, rerank=rerank)  # type: ignore[arg-type]
        answer = await ask_endpoint(body, session, service, settings)
    except HTTPException as e:
        context["error"] = e.detail
    else:
        valid = {c.label for c in answer.citations}
        context |= {"answer": answer, "answer_html": link_citations(answer.answer, valid), "cited": valid}
    return templates.TemplateResponse(request, "_answer.html", context)


@router.get("/evals", response_class=HTMLResponse)
async def evals_page(request: Request, session: SessionDep) -> Response:
    runs = await session.scalars(
        select(EvalRun).where(EvalRun.finished_at.is_not(None)).order_by(EvalRun.started_at.desc()).limit(100)
    )
    return templates.TemplateResponse(request, "evals.html", {"runs": list(runs), "columns": EVAL_COLUMNS})


def _documents_context(documents: list[Any]) -> dict[str, Any]:
    # keep polling only while something is still being indexed
    return {"documents": documents, "polling": any(d.status in PENDING for d in documents)}

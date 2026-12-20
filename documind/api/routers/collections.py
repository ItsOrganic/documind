from uuid import UUID

from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from documind.api.deps import SessionDep
from documind.api.schemas import CollectionCreate, CollectionOut, DocumentOut
from documind.db.models import Collection, Document

router = APIRouter(tags=["collections"])


@router.post("/collections", status_code=201)
async def create_collection(body: CollectionCreate, session: SessionDep) -> CollectionOut:
    collection = Collection(name=body.name, owner_id=body.owner_id)
    session.add(collection)
    await session.commit()
    await session.refresh(collection)
    return _out(collection)


@router.get("/collections")
async def list_collections(session: SessionDep) -> list[CollectionOut]:
    rows = await session.scalars(select(Collection).order_by(Collection.created_at.desc()))
    return [_out(c) for c in rows]


@router.get("/collections/{collection_id}/documents")
async def list_documents(collection_id: UUID, session: SessionDep) -> list[DocumentOut]:
    if await session.get(Collection, collection_id) is None:
        raise HTTPException(status_code=404, detail="collection not found")
    rows = await session.scalars(
        select(Document).where(Document.collection_id == collection_id).order_by(Document.created_at.desc())
    )
    return [DocumentOut.model_validate(d, from_attributes=True) for d in rows]


@router.get("/collections/{collection_id}")
async def get_collection(collection_id: UUID, session: SessionDep) -> CollectionOut:
    collection = await session.get(Collection, collection_id)
    if collection is None:
        raise HTTPException(status_code=404, detail="collection not found")
    return _out(collection)


def _out(c: Collection) -> CollectionOut:
    return CollectionOut(id=c.id, name=c.name, owner_id=c.owner_id, created_at=c.created_at)

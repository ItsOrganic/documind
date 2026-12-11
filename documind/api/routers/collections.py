from uuid import UUID

from fastapi import APIRouter, HTTPException

from documind.api.deps import SessionDep
from documind.api.schemas import CollectionCreate, CollectionOut
from documind.db.models import Collection

router = APIRouter(tags=["collections"])


@router.post("/collections", status_code=201)
async def create_collection(body: CollectionCreate, session: SessionDep) -> CollectionOut:
    collection = Collection(name=body.name, owner_id=body.owner_id)
    session.add(collection)
    await session.commit()
    await session.refresh(collection)
    return _out(collection)


@router.get("/collections/{collection_id}")
async def get_collection(collection_id: UUID, session: SessionDep) -> CollectionOut:
    collection = await session.get(Collection, collection_id)
    if collection is None:
        raise HTTPException(status_code=404, detail="collection not found")
    return _out(collection)


def _out(c: Collection) -> CollectionOut:
    return CollectionOut(id=c.id, name=c.name, owner_id=c.owner_id, created_at=c.created_at)

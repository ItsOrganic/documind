"""one document per file name in a collection; re-uploading a name replaces its content

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-18
"""
from collections.abc import Sequence

from alembic import op

revision: str = "0004"
down_revision: str | None = "0003"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Keep the newest row of any duplicates that exist from before this migration.
    op.execute(
        """
        DELETE FROM documents d USING documents newer
        WHERE d.collection_id = newer.collection_id AND d.title = newer.title
          AND d.created_at < newer.created_at
        """
    )
    op.create_unique_constraint("uq_documents_collection_title", "documents", ["collection_id", "title"])
    op.create_index("ix_documents_collection_sha", "documents", ["collection_id", "file_sha256"])


def downgrade() -> None:
    op.drop_index("ix_documents_collection_sha")
    op.drop_constraint("uq_documents_collection_title", "documents")

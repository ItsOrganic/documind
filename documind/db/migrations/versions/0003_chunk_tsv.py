"""full-text search column on chunks with a GIN index

Revision ID: 0003
Revises: 0002
Create Date: 2026-12-16
"""
from collections.abc import Sequence

from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    # Generated and STORED: Postgres keeps it in sync on every insert/update, so no code
    # path can forget it. The heading path is included so "billing" finds the Billing
    # section even when the word isn't in the chunk text, same as for embeddings.
    op.execute(
        """
        ALTER TABLE chunks ADD COLUMN tsv tsvector
        GENERATED ALWAYS AS (
            to_tsvector('english', coalesce(heading_path, '') || ' ' || content)
        ) STORED
        """
    )
    op.execute("CREATE INDEX ix_chunks_tsv ON chunks USING gin (tsv)")


def downgrade() -> None:
    op.execute("DROP INDEX ix_chunks_tsv")
    op.execute("ALTER TABLE chunks DROP COLUMN tsv")

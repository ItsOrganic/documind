"""eval_runs and eval_results

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-14
"""
from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "eval_runs",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("config", postgresql.JSONB(), nullable=False),
        sa.Column("git_sha", sa.Text()),
        sa.Column("started_at", sa.DateTime(), server_default=sa.func.now(), nullable=False),
        sa.Column("finished_at", sa.DateTime()),
        sa.Column("summary", postgresql.JSONB()),
    )
    op.create_table(
        "eval_results",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "run_id", sa.Uuid(), sa.ForeignKey("eval_runs.id", ondelete="CASCADE"), nullable=False
        ),
        sa.Column("item_id", sa.Text(), nullable=False),
        sa.Column("retrieved_ids", postgresql.ARRAY(sa.Uuid()), nullable=False),
        sa.Column("expected_ids", postgresql.ARRAY(sa.Uuid()), nullable=False),
        sa.Column("answer", sa.Text()),
        sa.Column("recall_at_5", sa.REAL()),
        sa.Column("rr", sa.REAL()),
        sa.Column("faithfulness", sa.REAL()),
        sa.Column("relevance", sa.Integer()),
        sa.Column("citation_precision", sa.REAL()),
        sa.Column("refused", sa.Boolean()),
        sa.Column("expected_refusal", sa.Boolean(), nullable=False),
        sa.Column("latency_ms", postgresql.JSONB()),
        sa.Column("details", postgresql.JSONB()),
    )
    op.create_index("ix_eval_results_run_id", "eval_results", ["run_id"])


def downgrade() -> None:
    op.drop_table("eval_results")
    op.drop_table("eval_runs")

"""Serving-math fix version on stored numbers; served steering scope (ENH-018 049, 2026-12-18).

- ``serving_math_version`` (String(16), nullable) on ``sensing_events``, ``circuit_edge_sensing_events``,
  ``jlens_watch_events``, ``probe_events`` and ``batches``: rows written after 049 store ``049.1``; null means computed
  before (FR-049.24; a batch created before 049 may carry SAE activations encoded the old way). No backfill: old rows
  are never rewritten (E1).
- ``steering_scope`` (String(16), not null, server default ``'all'``) on ``profiles`` and ``circuits`` (FR-049.14).

Downgrade drops the seven columns.

Revision ID: 048
Revises: 047
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "048"
down_revision = "047"
branch_labels = None
depends_on = None

EVENT_TABLES = ("sensing_events", "circuit_edge_sensing_events", "jlens_watch_events", "probe_events", "batches")
SCOPE_TABLES = ("profiles", "circuits")


def upgrade() -> None:
    for table in EVENT_TABLES:
        with op.batch_alter_table(table) as batch:
            batch.add_column(sa.Column("serving_math_version", sa.String(16), nullable=True))
    for table in SCOPE_TABLES:
        with op.batch_alter_table(table) as batch:
            batch.add_column(sa.Column("steering_scope", sa.String(16), nullable=False, server_default="all"))


def downgrade() -> None:
    for table in SCOPE_TABLES:
        with op.batch_alter_table(table) as batch:
            batch.drop_column("steering_scope")
    for table in EVENT_TABLES:
        with op.batch_alter_table(table) as batch:
            batch.drop_column("serving_math_version")

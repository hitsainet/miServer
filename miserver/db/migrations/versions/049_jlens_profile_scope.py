"""J-Lens profile scope (2026-12-19, operator decision for miForge 026 folds).

``scope`` (String(16), not null, server default ``'block_output'``) on ``jlens_profiles``, checked to
``('block_output', 'write')``. Every profile stored before keeps ``block_output``: what it served is unchanged.

Downgrade drops the column and its check.

Revision ID: 049
Revises: 048
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "049"
down_revision = "048"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("jlens_profiles") as batch:
        batch.add_column(sa.Column("scope", sa.String(16), nullable=False, server_default="block_output"))
        batch.create_check_constraint("ck_jlens_profiles_scope", "scope IN ('block_output', 'write')")


def downgrade() -> None:
    with op.batch_alter_table("jlens_profiles") as batch:
        batch.drop_constraint("ck_jlens_profiles_scope", type_="check")
        batch.drop_column("scope")

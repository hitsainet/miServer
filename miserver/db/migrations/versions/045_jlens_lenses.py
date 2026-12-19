"""J-Lens lenses, their overrides, and three approval actions (ENH-016 046, 2026-12-09).

- ``jlens_lenses``: one row per imported lens, unique by the received file's SHA-256 (FTDD §4.1).
- ``jlens_overrides``: the operator's override of a blocking gate per lens SHA-256 and use class; the partial unique
  index ``uq_jlens_override_standing`` keeps one standing row per pair (the database decides a race, M15).
- The action CHECK on ``approval_requests`` is dropped and created again with ``jlens_mount``, ``jlens_ungated_use``
  and ``jlens_override_revoke``, the list written out LITERALLY (044's precedent;
  ``tests/schema/test_approvals_migration.py`` pins it to the model).

Downgrade deletes every request of the three actions, restores 044's constraint and drops both tables.

Revision ID: 045
Revises: 044
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "045"
down_revision = "044"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_approval_requests_action"
PREVIOUS = ("model_load", "model_unload", "model_delete",
            "probe_limits_write", "capacity_measure", "code_rule_import",
            "telemetry_write", "model_context_write",
            "probe_session_delete", "batch_output_delete")
ADDED = ("jlens_mount", "jlens_ungated_use", "jlens_override_revoke")
ACTIONS = PREVIOUS + ADDED


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def upgrade() -> None:
    op.create_table(
        "jlens_lenses",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("slug", sa.String(200), nullable=True),
        sa.Column("lens_sha256", sa.String(64), nullable=True, unique=True),
        sa.Column("workbench_lens_sha256", sa.String(64), nullable=True),
        sa.Column("source", sa.String(16), nullable=False),
        sa.Column("repo_id", sa.String(200), nullable=True),
        sa.Column("requested_revision", sa.String(200), nullable=True),
        sa.Column("resolved_revision", sa.String(64), nullable=True),
        sa.Column("revision_source", sa.String(32), nullable=True),
        sa.Column("path_in_repo", sa.String(500), nullable=True),
        sa.Column("model_id", sa.String(200), nullable=True),
        sa.Column("d_model", sa.Integer, nullable=True),
        sa.Column("n_layers", sa.Integer, nullable=True),
        sa.Column("n_vocab", sa.Integer, nullable=True),
        sa.Column("fitted_layers", sa.JSON, nullable=True),
        sa.Column("file_dtype", sa.String(16), nullable=True),
        sa.Column("size_bytes", sa.BigInteger, nullable=True),
        sa.Column("file_mtime_ns", sa.BigInteger, nullable=True),
        sa.Column("identity", sa.JSON, nullable=True),
        sa.Column("gate", sa.JSON, nullable=True),
        sa.Column("workbench_override", sa.JSON, nullable=True),
        sa.Column("validation", sa.JSON, nullable=True),
        sa.Column("import_status", sa.String(16), nullable=False),
        sa.Column("import_error", sa.JSON, nullable=True),
        sa.Column("mounted", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("mount_fact", sa.JSON, nullable=True),
        sa.Column("mounted_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("stale", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("stale_reason", sa.String(32), nullable=True),
        sa.Column("stale_since", sa.DateTime(timezone=True), nullable=True),
        sa.Column("file_changed", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("source IN ('hub', 'local', 'handoff')", name="ck_jlens_lenses_source"),
        sa.CheckConstraint(
            "import_status IN ('importing', 'imported', 'failed')", name="ck_jlens_lenses_import_status"
        ),
    )
    op.create_table(
        "jlens_overrides",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("use_class", sa.String(16), nullable=False),
        sa.Column("approval_id", sa.String(40), nullable=False),
        sa.Column("approved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("reason", sa.String(1000), nullable=False),
        sa.Column("decided_in", sa.String(16), nullable=False),
        sa.Column("requested_by", sa.String(64), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_reason", sa.String(16), nullable=True),
        sa.Column("ended_approval_id", sa.String(40), nullable=True),
        sa.CheckConstraint("use_class IN ('watch', 'intervene')", name="ck_jlens_overrides_use_class"),
        sa.CheckConstraint("length(trim(reason)) > 0", name="ck_jlens_overrides_reason"),
        sa.CheckConstraint("decided_in = 'miserver'", name="ck_jlens_overrides_decided_in"),
        sa.CheckConstraint(
            "ended_reason IS NULL OR ended_reason IN ('revoked', 'lens_changed')",
            name="ck_jlens_overrides_ended_reason",
        ),
    )
    op.create_index(
        "uq_jlens_override_standing",
        "jlens_overrides",
        ["lens_sha256", "use_class"],
        unique=True,
        postgresql_where=sa.text("ended_at IS NULL"),
        sqlite_where=sa.text("ended_at IS NULL"),
    )
    op.create_index("ix_jlens_overrides_lens_sha256", "jlens_overrides", ["lens_sha256"])
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", ACTIONS))


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE action IN ("
               + ", ".join(f"'{a}'" for a in ADDED) + ")")
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", PREVIOUS))
    op.drop_index("ix_jlens_overrides_lens_sha256", table_name="jlens_overrides")
    op.drop_index("uq_jlens_override_standing", table_name="jlens_overrides")
    op.drop_table("jlens_overrides")
    op.drop_table("jlens_lenses")

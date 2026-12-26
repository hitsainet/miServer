"""J-Lens watchlists and their recorded results (ENH-016 047, 2026-12-10).

- ``jlens_watchlists``: one row per imported handoff watchlist entry, unique by the entry's canonical SHA-256; the
  lens is referenced by digest, not by foreign key (a watchlist may be imported before its lens).
- ``jlens_watch_events``: one row per ``jlens`` result, the stored ``mi.probe.result/v1`` object and its scalar
  projections; no text column (PD-047-7). Rows go with their watchlist (``ON DELETE CASCADE``). The partial unique
  index ``uq_jlens_watch_events_batch_line`` is the batch re-run backstop, as probe events have.

No approval action is added: the gated arm reuses 046's ``jlens_ungated_use``.

Downgrade drops both tables.

Revision ID: 046
Revises: 045
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "046"
down_revision = "045"
branch_labels = None
depends_on = None

DISARM_REASONS = ("model_unloaded", "restart", "jlens_override_revoked", "jlens_lens_unmounted",
                  "generation_thread_hung", "operator")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def upgrade() -> None:
    op.create_table(
        "jlens_watchlists",
        sa.Column("id", sa.String(24), primary_key=True),
        sa.Column("name", sa.String(255), nullable=False),
        sa.Column("entry", sa.JSON, nullable=False),
        sa.Column("entry_sha256", sa.String(64), nullable=False, unique=True),
        sa.Column("definition_id", sa.String(64), nullable=False),
        sa.Column("definition_version", sa.Integer, nullable=False),
        sa.Column("window_aggregation", sa.String(16), nullable=False),
        sa.Column("lens_slug", sa.String(255), nullable=False),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("lens_local_sha256", sa.String(64), nullable=False),
        sa.Column("layers", sa.JSON, nullable=False),
        sa.Column("n_concepts", sa.Integer, nullable=False),
        sa.Column("n_controls", sa.Integer, nullable=False),
        sa.Column("calibration_scope", sa.String(16), nullable=False),
        sa.Column("judge_warnings", sa.JSON, nullable=False),
        sa.Column("armed", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("armed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("armed_by", sa.String(64), nullable=True),
        sa.Column("armed_windows", sa.JSON, nullable=True),
        sa.Column("arm_reason", sa.String(1000), nullable=True),
        sa.Column("override_approval_id", sa.String(64), nullable=True),
        sa.Column("disarmed_reason", sa.String(64), nullable=True),
        sa.Column("last_cost", sa.JSON, nullable=True),
        sa.Column("parity", sa.JSON, nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint("window_aggregation IN ('mean', 'max')", name="ck_jlens_watchlists_aggregation"),
        sa.CheckConstraint(
            "disarmed_reason IS NULL OR " + _in("disarmed_reason", DISARM_REASONS),
            name="ck_jlens_watchlists_disarmed_reason",
        ),
    )
    op.create_index("ix_jlens_watchlists_lens_sha256", "jlens_watchlists", ["lens_sha256"])
    op.create_index("ix_jlens_watchlists_armed", "jlens_watchlists", ["armed"])
    op.create_table(
        "jlens_watch_events",
        sa.Column("id", sa.Integer, primary_key=True, autoincrement=True),
        sa.Column("watchlist_id", sa.String(24),
                  sa.ForeignKey("jlens_watchlists.id", ondelete="CASCADE"), nullable=False),
        sa.Column("result", sa.JSON, nullable=False),
        sa.Column("result_id", sa.String(36), nullable=False),
        sa.Column("request_id", sa.String(64), nullable=True),
        sa.Column("trace_id", sa.String(32), nullable=True),
        sa.Column("span_id", sa.String(16), nullable=True),
        sa.Column("batch_id", sa.String(32), nullable=True),
        sa.Column("batch_line", sa.Integer, nullable=True),
        sa.Column("event_time", sa.DateTime(timezone=True), nullable=False),
        sa.Column("origin", sa.String(8), nullable=False),
        sa.Column("window", sa.String(16), nullable=False),
        sa.Column("outcome", sa.String(16), nullable=False),
        sa.Column("reason", sa.String(64), nullable=True),
        sa.Column("fires", sa.Boolean, nullable=True),
        sa.Column("n_fired", sa.Integer, nullable=False),
        sa.Column("max_score", sa.Float, nullable=True),
        sa.Column("provisional", sa.Boolean, nullable=False),
        sa.Column("stale", sa.Boolean, nullable=False),
        sa.CheckConstraint("origin IN ('live', 'batch')", name="ck_jlens_watch_events_origin"),
    )
    op.create_index("ix_jlens_watch_events_watchlist_origin_time", "jlens_watch_events",
                    ["watchlist_id", "origin", "event_time"])
    op.create_index("ix_jlens_watch_events_request_id", "jlens_watch_events", ["request_id"])
    op.create_index("uq_jlens_watch_events_result_id", "jlens_watch_events", ["result_id"], unique=True)
    op.create_index(
        "uq_jlens_watch_events_batch_line",
        "jlens_watch_events",
        ["watchlist_id", "batch_id", "batch_line", "window"],
        unique=True,
        postgresql_where=sa.text("batch_id IS NOT NULL"),
        sqlite_where=sa.text("batch_id IS NOT NULL"),
    )


def downgrade() -> None:
    op.drop_index("uq_jlens_watch_events_batch_line", table_name="jlens_watch_events")
    op.drop_index("uq_jlens_watch_events_result_id", table_name="jlens_watch_events")
    op.drop_index("ix_jlens_watch_events_request_id", table_name="jlens_watch_events")
    op.drop_index("ix_jlens_watch_events_watchlist_origin_time", table_name="jlens_watch_events")
    op.drop_table("jlens_watch_events")
    op.drop_index("ix_jlens_watchlists_armed", table_name="jlens_watchlists")
    op.drop_index("ix_jlens_watchlists_lens_sha256", table_name="jlens_watchlists")
    op.drop_table("jlens_watchlists")

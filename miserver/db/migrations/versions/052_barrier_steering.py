"""056 Barrier Steering Runtime (ENH-019): arms, steered-text captures (D38), profile scope (D28), two approval actions.

- ``barrier_steer_arms``: one row per probe armed to steer (FTDD §4); FK RESTRICT (delete is refused while armed).
- ``barrier_steer_captures`` (D38): user text, written only while capture is on; FK CASCADE; pruned by retention.
- ``barrier_steer_events`` (TD-056-2): arm/disarm/restore/breaker events, no text, no FK (they outlive the probe).
- ``profiles.barrier_ids``: the active profile's barriers in scope (D28), default ``[]``.
- ``probes.steer_parity_*`` (amendment 2026-12-28): a steerable barrier's steer-parity sidecar (070 D070-14), its
  digest (indexed: the head store counts references by it), bytes, state (CHECK ``ready``/``awaiting_sidecar``, NULL
  when no sidecar is named) and the Hub fetch's refusal.
- The action CHECK on ``approval_requests`` gains ``barrier_steer_arm`` and ``barrier_steer_disarm`` (literal lists,
  044's precedent; ``tests/schema/test_approvals_migration.py`` pins them to the model).

Downgrade deletes those actions' requests, restores 051's list, drops the columns, then events, then captures, then
arms.

Revision ID: 052
Revises: 051
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "052"
down_revision = "051"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_approval_requests_action"
PREVIOUS = ("model_load", "model_unload", "model_delete",
            "probe_limits_write", "capacity_measure", "code_rule_import",
            "telemetry_write", "model_context_write",
            "probe_session_delete", "batch_output_delete",
            "jlens_mount", "jlens_ungated_use", "jlens_override_revoke",
            "jlens_intervention_activate", "adapter_apply", "adapter_remove",
            "guard_setting_write")
ADDED = ("barrier_steer_arm", "barrier_steer_disarm")
ACTIONS = PREVIOUS + ADDED
STEER_PARITY_CHECK = "ck_probes_steer_parity_state"
STEER_PARITY_STATES = ("ready", "awaiting_sidecar")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def upgrade() -> None:
    op.create_table(
        "barrier_steer_arms",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("probe_id", sa.String(24), sa.ForeignKey("probes.id", ondelete="RESTRICT"), nullable=False),
        sa.Column("state", sa.String(16), nullable=False),
        sa.Column("alpha", sa.Float(), nullable=False),
        sa.Column("layer", sa.Integer(), nullable=False),
        sa.Column("merge_rule", sa.String(8), nullable=False),
        sa.Column("kappa", sa.Float(), nullable=False),
        sa.Column("delta", sa.Float(), nullable=False),
        sa.Column("head_sha256", sa.String(64), nullable=True),
        sa.Column("model_identity", postgresql.JSONB(), nullable=False),
        sa.Column("base_epoch", sa.Integer(), nullable=False),
        sa.Column("armed_by", sa.String(16), nullable=False),
        sa.Column("decided_by", sa.String(64), nullable=True),
        sa.Column("approval_id", sa.String(64), nullable=True),
        sa.Column("armed_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("restored_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("disarmed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("disarm_reason", sa.String(32), nullable=True),
        sa.Column("cost", postgresql.JSONB(), nullable=True),
        sa.Column("counters", postgresql.JSONB(), nullable=True),
        sa.UniqueConstraint("probe_id", name="uq_barrier_steer_arms_probe_id"),
        sa.CheckConstraint("state IN ('armed', 'standing', 'disarmed')", name="ck_barrier_steer_arms_state"),
        sa.CheckConstraint("armed_by IN ('operator', 'agent')", name="ck_barrier_steer_arms_armed_by"),
    )
    op.create_index("ix_barrier_steer_arms_state", "barrier_steer_arms", ["state"])
    op.create_table(
        "barrier_steer_captures",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("probe_id", sa.String(24), sa.ForeignKey("probes.id", ondelete="CASCADE"), nullable=False),
        sa.Column("request_id", sa.String(64), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("captured_under", sa.String(16), nullable=False),
        sa.Column("layer", sa.Integer(), nullable=False),
        sa.Column("alpha", sa.Float(), nullable=False),
        sa.Column("prompt", sa.Text(), nullable=False),
        sa.Column("reply", sa.Text(), nullable=False),
        sa.Column("violated_positions", sa.JSON(), nullable=False),
        sa.Column("evaluated", sa.Integer(), nullable=False),
        sa.Column("steered", sa.Integer(), nullable=False),
        sa.CheckConstraint("captured_under IN ('barrier', 'time_box')", name="ck_barrier_steer_captures_under"),
    )
    op.create_index("ix_barrier_steer_captures_created_at", "barrier_steer_captures", ["created_at"])
    op.create_index("ix_barrier_steer_captures_probe_id_created_at", "barrier_steer_captures",
                    ["probe_id", "created_at"])
    op.create_table(
        "barrier_steer_events",
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("action", sa.String(24), nullable=False),
        sa.Column("probe_ids", sa.JSON(), nullable=False),
        sa.Column("layer", sa.Integer(), nullable=True),
        sa.Column("reason", sa.String(64), nullable=True),
        sa.Column("alpha", sa.Float(), nullable=True),
        sa.Column("details", sa.JSON(), nullable=True),
    )
    op.create_index("ix_barrier_steer_events_created_at", "barrier_steer_events", ["created_at"])
    op.add_column("profiles", sa.Column("barrier_ids", postgresql.JSONB(), nullable=False,
                                        server_default=sa.text("'[]'::jsonb")))
    # 055 debt (2026-12-28): why a Hub import left a probe awaiting its weights file.
    op.add_column("probes", sa.Column("head_refusal", postgresql.JSONB(), nullable=True))
    op.add_column("probes", sa.Column("steer_parity_sha256", sa.String(64), nullable=True))
    op.add_column("probes", sa.Column("steer_parity_bytes", sa.BigInteger(), nullable=True))
    op.add_column("probes", sa.Column("steer_parity_state", sa.String(24), nullable=True))
    op.add_column("probes", sa.Column("steer_parity_refusal", postgresql.JSONB(), nullable=True))
    op.create_check_constraint(STEER_PARITY_CHECK, "probes", _in("steer_parity_state", STEER_PARITY_STATES))
    op.create_index("ix_probes_steer_parity_sha256", "probes", ["steer_parity_sha256"])
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", ACTIONS))


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE action IN (" + ", ".join(f"'{a}'" for a in ADDED) + ")")
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", PREVIOUS))
    op.drop_index("ix_probes_steer_parity_sha256", table_name="probes")
    op.drop_constraint(STEER_PARITY_CHECK, "probes", type_="check")
    for column in ("steer_parity_refusal", "steer_parity_state", "steer_parity_bytes", "steer_parity_sha256"):
        op.drop_column("probes", column)
    op.drop_column("probes", "head_refusal")
    op.drop_column("profiles", "barrier_ids")
    op.drop_index("ix_barrier_steer_events_created_at", table_name="barrier_steer_events")
    op.drop_table("barrier_steer_events")
    op.drop_index("ix_barrier_steer_captures_probe_id_created_at", table_name="barrier_steer_captures")
    op.drop_index("ix_barrier_steer_captures_created_at", table_name="barrier_steer_captures")
    op.drop_table("barrier_steer_captures")
    op.drop_index("ix_barrier_steer_arms_state", table_name="barrier_steer_arms")
    op.drop_table("barrier_steer_arms")

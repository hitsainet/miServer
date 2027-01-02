"""Nonlinear probe heads: the architecture columns on ``probes`` (055 FR-055.11, FTDD §4.1, FTASKS 7.1); and the
approval action ``guard_setting_write`` (055 FR-055.7b, D36, FTASKS 3.8a).

``probes`` gains seven columns, every one a projection of the stored definition (``db/models/probe.py``):

- ``definition_kind`` String(48), not null, server default ``'mistudio.probe-definition/v1'``;
- ``architecture_type`` String(32), not null, server default ``'linear'``;
- ``capabilities`` JSON, nullable; existing rows get linear's triple;
- ``parameter_count`` BigInteger, nullable; existing rows get ``len(head.weights) + 1`` (+ ``len(attention_query)``
  when present), computed from ``definition`` in SQL on PostgreSQL and in Python elsewhere;
- ``head_sha256`` String(64), nullable, indexed (null for v1: its weights are inline);
- ``head_bytes`` BigInteger, nullable (null for v1);
- ``head_state`` String(24), not null, server default ``'ready'``, CHECK ``IN ('ready', 'awaiting_weights')``.

Every value is written out LITERALLY here (no import of runtime constants into a migration, 047's precedent).

The approvals action CHECK gains ``guard_setting_write`` (the list written out, 044/050's precedent;
``tests/schema/test_approvals_migration.py`` pins it to the model).

Downgrade REFUSES while any probe is not a v1 linear document (non-linear, or a v2 head by reference; naming the
count): dropping the columns would leave rows the v1
runtime would read as linear heads. With none, it drops the columns, deletes ``guard_setting_write`` requests and
restores 050's action list.

Revision ID: 051
Revises: 050
"""

from __future__ import annotations

import json

import sqlalchemy as sa
from alembic import op

revision = "051"
down_revision = "050"
branch_labels = None
depends_on = None

TABLE = "probes"
KIND_V1 = "mistudio.probe-definition/v1"
LINEAR_CAPABILITIES = {"streamable": True, "differentiable": True, "steerable": False}
HEAD_STATES = ("ready", "awaiting_weights")
HEAD_STATE_CHECK = "ck_probes_head_state"
HEAD_SHA_INDEX = "ix_probes_head_sha256"
COLUMNS = ("definition_kind", "architecture_type", "capabilities", "parameter_count",
           "head_sha256", "head_bytes", "head_state")

ACTION_CONSTRAINT = "ck_approval_requests_action"
PREVIOUS = ("model_load", "model_unload", "model_delete",
            "probe_limits_write", "capacity_measure", "code_rule_import",
            "telemetry_write", "model_context_write",
            "probe_session_delete", "batch_output_delete",
            "jlens_mount", "jlens_ungated_use", "jlens_override_revoke",
            "jlens_intervention_activate",
            "adapter_apply", "adapter_remove")
ADDED = ("guard_setting_write",)
ACTIONS = PREVIOUS + ADDED


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def _swap_action_check(actions: tuple[str, ...]) -> None:
    """Replace the approvals action CHECK (batch mode, so SQLite's table copy works too)."""
    with op.batch_alter_table("approval_requests") as batch:
        batch.drop_constraint(ACTION_CONSTRAINT, type_="check")
        batch.create_check_constraint(ACTION_CONSTRAINT, _in("action", actions))


def _json_type() -> sa.types.TypeEngine:
    from sqlalchemy.dialects.postgresql import JSONB

    return sa.JSON().with_variant(JSONB(), "postgresql")


def _parameter_count(definition: object) -> int | None:
    """``len(head.weights) + 1`` (+ ``len(head.attention_query)``) for a v1 definition; None when unreadable."""
    if isinstance(definition, str):
        definition = json.loads(definition)
    head = (definition or {}).get("head") if isinstance(definition, dict) else None
    weights = (head or {}).get("weights")
    if not isinstance(weights, list):
        return None
    query = head.get("attention_query")
    return len(weights) + 1 + (len(query) if isinstance(query, list) else 0)


def upgrade() -> None:
    with op.batch_alter_table(TABLE) as batch:
        batch.add_column(sa.Column("definition_kind", sa.String(48), nullable=False, server_default=KIND_V1))
        batch.add_column(sa.Column("architecture_type", sa.String(32), nullable=False, server_default="linear"))
        batch.add_column(sa.Column("capabilities", _json_type(), nullable=True))
        batch.add_column(sa.Column("parameter_count", sa.BigInteger(), nullable=True))
        batch.add_column(sa.Column("head_sha256", sa.String(64), nullable=True))
        batch.add_column(sa.Column("head_bytes", sa.BigInteger(), nullable=True))
        batch.add_column(sa.Column("head_state", sa.String(24), nullable=False, server_default="ready"))
        batch.create_check_constraint(HEAD_STATE_CHECK, _in("head_state", HEAD_STATES))
        batch.create_index(HEAD_SHA_INDEX, ["head_sha256"])

    bind = op.get_bind()
    caps = json.dumps(LINEAR_CAPABILITIES)
    if bind.dialect.name == "postgresql":
        op.execute(sa.text(
            "UPDATE probes SET capabilities = CAST(:caps AS jsonb), parameter_count = "
            "CASE WHEN jsonb_typeof(definition->'head'->'weights') = 'array' THEN "
            "jsonb_array_length(definition->'head'->'weights') + 1 + "
            "CASE WHEN jsonb_typeof(definition->'head'->'attention_query') = 'array' "
            "THEN jsonb_array_length(definition->'head'->'attention_query') ELSE 0 END "
            "ELSE NULL END"
        ).bindparams(caps=caps))
    else:
        rows = bind.execute(sa.text("SELECT id, definition FROM probes")).fetchall()
        for probe_id, definition in rows:
            bind.execute(
                sa.text("UPDATE probes SET capabilities = :caps, parameter_count = :n WHERE id = :id"),
                {"caps": caps, "n": _parameter_count(definition), "id": probe_id},
            )

    _swap_action_check(ACTIONS)


def downgrade() -> None:
    bind = op.get_bind()
    # Review 2026-12-27: a v2 `linear` probe carries its weights BY REFERENCE (no `head.weights`), so the v1 runtime
    # cannot build it either; any row that is not a v1 document refuses, not only a non-linear one.
    count = bind.execute(sa.text(
        "SELECT count(*) FROM probes WHERE architecture_type <> 'linear' OR definition_kind <> :v1 "
        "OR head_sha256 IS NOT NULL").bindparams(v1=KIND_V1)).scalar() or 0
    if count:
        raise RuntimeError(
            f"refusing to downgrade 051: {count} probe(s) are not v1 linear documents (a non-linear head, or weights "
            "held by reference); delete them first (the v1 runtime reads only inline linear heads)"
        )
    op.execute("DELETE FROM approval_requests WHERE action IN (" + ", ".join(f"'{a}'" for a in ADDED) + ")")
    _swap_action_check(PREVIOUS)
    with op.batch_alter_table(TABLE) as batch:
        batch.drop_index(HEAD_SHA_INDEX)
        batch.drop_constraint(HEAD_STATE_CHECK, type_="check")
        for column in reversed(COLUMNS):
            batch.drop_column(column)

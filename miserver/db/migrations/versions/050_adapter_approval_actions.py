"""The operator's adapter path: two approval actions (2026-12-23, operator decision for miForge 024 11.2).

The action CHECK on ``approval_requests`` gains ``adapter_apply`` and ``adapter_remove`` (the list written out
LITERALLY, 044's precedent; ``tests/schema/test_approvals_migration.py`` pins it to the model). No other schema
changes: the applied adapter is runtime state, as it was for the weights-token route (Feature 33).

Downgrade deletes those actions' requests and restores 047's list.

Revision ID: 050
Revises: 049
"""

from __future__ import annotations

from alembic import op

revision = "050"
down_revision = "049"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_approval_requests_action"
PREVIOUS = ("model_load", "model_unload", "model_delete",
            "probe_limits_write", "capacity_measure", "code_rule_import",
            "telemetry_write", "model_context_write",
            "probe_session_delete", "batch_output_delete",
            "jlens_mount", "jlens_ungated_use", "jlens_override_revoke",
            "jlens_intervention_activate")
ADDED = ("adapter_apply", "adapter_remove")
ACTIONS = PREVIOUS + ADDED


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def upgrade() -> None:
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", ACTIONS))


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE action IN (" + ", ".join(f"'{a}'" for a in ADDED) + ")")
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", PREVIOUS))

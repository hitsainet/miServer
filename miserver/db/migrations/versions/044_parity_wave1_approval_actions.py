"""Two approval actions for UI/MCP parity wave 1 (ENH-014 PW1, 2026-11-30).

An AI agent's delete of recorded text waits in miServer's approval queue (BRD D7):
- `probe_session_delete`: `DELETE /api/probes/sessions/{session_id}`, a session with its turns and the users' text
  recorded with them;
- `batch_output_delete`: `DELETE /v1/files/{file_id}` of a `batch_output` file, the generated text a batch produced
  (an uploaded input file is not gated).

The action CHECK constraint is dropped and created again with the two new names, its list written out LITERALLY (a
migration records what was applied; `tests/schema/test_approvals_migration.py` pins it to the model).

Downgrade deletes every request of the two actions and restores 042's constraint.

Revision ID: 044
Revises: 043
"""

from __future__ import annotations

from alembic import op

revision = "044"
down_revision = "043"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_approval_requests_action"
PREVIOUS = ("model_load", "model_unload", "model_delete",
            "probe_limits_write", "capacity_measure", "code_rule_import",
            "telemetry_write", "model_context_write")
ADDED = ("probe_session_delete", "batch_output_delete")
ACTIONS = PREVIOUS + ADDED


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def upgrade() -> None:
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", ACTIONS))


def downgrade() -> None:
    op.execute("DELETE FROM approval_requests WHERE action IN ("
               + ", ".join(f"'{a}'" for a in ADDED) + ")")
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", PREVIOUS))

"""J-Lens intervention profiles, owner-kinded layer claims, one approval action (ENH-016 048, 2026-12-10).

- ``jlens_profiles``: one row per imported intervention profile document (FTDD §4); the document is a file under
  ``<JLENS_ROOT>/profiles/``, the row keeps its SHA-256 and no vector.
- ``circuit_layer_claims`` is widened (PD-048-T1): ``owner_kind`` (server default ``'circuit'``, so every existing row
  reads as before), ``circuit_id`` nullable, ``jlens_profile_id`` (FK, cascade, indexed), and two CHECKs:
  ``ck_claim_one_owner`` and ``ck_claim_jlens_never_composed``. The partial unique index is unchanged, so a J-Lens
  claim and a circuit claim on one layer are decided by the database exactly as two circuits are.
- The action CHECK on ``approval_requests`` gains ``jlens_intervention_activate`` (the list written out LITERALLY,
  044's precedent; ``tests/schema/test_approvals_migration.py`` pins it to the model).

Downgrade REFUSES while any J-Lens claim row exists (it would violate the restored NOT NULL on ``circuit_id``);
otherwise it deletes the action's requests, restores the previous CHECK and drops the columns and the table.

Rebase note: written on 046's head (045); rebased onto 047's ``046_jlens_watchlists`` (2026-12-10), so
``down_revision`` is "046" (that migration adds no approval action, so ``PREVIOUS`` is unchanged).

Revision ID: 047
Revises: 046
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "047"
down_revision = "046"
branch_labels = None
depends_on = None

CONSTRAINT = "ck_approval_requests_action"
PREVIOUS = ("model_load", "model_unload", "model_delete",
            "probe_limits_write", "capacity_measure", "code_rule_import",
            "telemetry_write", "model_context_write",
            "probe_session_delete", "batch_output_delete",
            "jlens_mount", "jlens_ungated_use", "jlens_override_revoke")
ADDED = ("jlens_intervention_activate",)
ACTIONS = PREVIOUS + ADDED

ONE_OWNER = (
    "(owner_kind = 'circuit' AND circuit_id IS NOT NULL AND jlens_profile_id IS NULL) OR "
    "(owner_kind = 'jlens_profile' AND jlens_profile_id IS NOT NULL AND circuit_id IS NULL)"
)
NEVER_COMPOSED = "owner_kind <> 'jlens_profile' OR composed = false"


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


def upgrade() -> None:
    op.create_table(
        "jlens_profiles",
        sa.Column("id", sa.String(32), primary_key=True),
        sa.Column("name", sa.String(200), nullable=False),
        sa.Column("lens_id", sa.String(32), sa.ForeignKey("jlens_lenses.id", ondelete="CASCADE"), nullable=False),
        sa.Column("lens_sha256", sa.String(64), nullable=False),
        sa.Column("primitive", sa.String(32), nullable=False),
        sa.Column("direction_basis", sa.String(32), nullable=False),
        sa.Column("clamp_basis", sa.String(32), nullable=True),
        sa.Column("positions", sa.String(16), nullable=False),
        sa.Column("strength", sa.Float, nullable=True),
        sa.Column("layers", sa.JSON, nullable=False),
        sa.Column("layers_stated", sa.Boolean, nullable=False),
        sa.Column("tokens", sa.JSON, nullable=False),
        sa.Column("document_path", sa.String(500), nullable=False),
        sa.Column("document_sha256", sa.String(64), nullable=False),
        sa.Column("evidence", sa.JSON, nullable=True),
        sa.Column("acknowledgement", sa.JSON, nullable=True),
        sa.Column("direction_check", sa.String(16), nullable=False),
        sa.Column("direction_checked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("activated_by", sa.String(16), nullable=True),
        sa.Column("approval_id", sa.String(40), nullable=True),
        sa.Column("override_approval_id", sa.String(40), nullable=True),
        sa.Column("budget_acknowledged", sa.Boolean, nullable=False, server_default=sa.text("false")),
        sa.Column("mount_fact", sa.JSON, nullable=True),
        sa.Column("deactivated_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("deactivated_reason", sa.String(48), nullable=True),
        sa.Column("requests_served", sa.BigInteger, nullable=False, server_default=sa.text("0")),
        sa.Column("last_served_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.CheckConstraint(_in("primitive", ("additive", "projective_ablation", "clamp", "coordinate_swap")),
                           name="ck_jlens_profiles_primitive"),
        sa.CheckConstraint(_in("direction_basis", ("unembedding_row_mean_unit", "jacobian_pullback")),
                           name="ck_jlens_profiles_direction_basis"),
        sa.CheckConstraint("primitive <> 'clamp' OR (clamp_basis IS NOT NULL AND clamp_basis = 'authored_value')",
                           name="ck_jlens_profiles_clamp_basis"),
        sa.CheckConstraint(_in("positions", ("all", "prompt", "generated")), name="ck_jlens_profiles_positions"),
        sa.CheckConstraint(_in("direction_check", ("pass", "not_checked")),
                           name="ck_jlens_profiles_direction_check"),
        sa.CheckConstraint("activated_by IS NULL OR " + _in("activated_by", ("operator", "agent")),
                           name="ck_jlens_profiles_activated_by"),
    )
    op.create_index("ix_jlens_profiles_lens_id", "jlens_profiles", ["lens_id"])
    op.create_index("ix_jlens_profiles_document_sha256", "jlens_profiles", ["document_sha256"])

    with op.batch_alter_table("circuit_layer_claims") as b:
        b.add_column(sa.Column("owner_kind", sa.String(16), nullable=False, server_default="circuit"))
        b.alter_column("circuit_id", existing_type=sa.String(64), nullable=True)
        b.add_column(sa.Column("jlens_profile_id", sa.String(32), nullable=True))
        b.create_foreign_key("fk_circuit_layer_claims_jlens_profile_id", "jlens_profiles",
                             ["jlens_profile_id"], ["id"], ondelete="CASCADE")
        b.create_index("ix_circuit_layer_claims_jlens_profile_id", ["jlens_profile_id"])
        b.create_check_constraint("ck_claim_one_owner", ONE_OWNER)
        b.create_check_constraint("ck_claim_jlens_never_composed", NEVER_COMPOSED)

    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", ACTIONS))


def downgrade() -> None:
    held = op.get_bind().execute(
        sa.text("SELECT count(*) FROM circuit_layer_claims WHERE owner_kind = 'jlens_profile'")
    ).scalar()
    if held:
        raise RuntimeError(
            f"refusing to downgrade 047: {held} J-Lens claim row(s) exist in circuit_layer_claims; restoring "
            "NOT NULL on circuit_id would fail. Deactivate every J-Lens profile and delete those rows first."
        )
    op.execute("DELETE FROM approval_requests WHERE action IN (" + ", ".join(f"'{a}'" for a in ADDED) + ")")
    op.drop_constraint(CONSTRAINT, "approval_requests", type_="check")
    op.create_check_constraint(CONSTRAINT, "approval_requests", _in("action", PREVIOUS))
    with op.batch_alter_table("circuit_layer_claims") as b:
        b.drop_constraint("ck_claim_jlens_never_composed", type_="check")
        b.drop_constraint("ck_claim_one_owner", type_="check")
        b.drop_index("ix_circuit_layer_claims_jlens_profile_id")
        b.drop_constraint("fk_circuit_layer_claims_jlens_profile_id", type_="foreignkey")
        b.drop_column("jlens_profile_id")
        b.alter_column("circuit_id", existing_type=sa.String(64), nullable=False)
        b.drop_column("owner_kind")
    op.drop_index("ix_jlens_profiles_document_sha256", table_name="jlens_profiles")
    op.drop_index("ix_jlens_profiles_lens_id", table_name="jlens_profiles")
    op.drop_table("jlens_profiles")

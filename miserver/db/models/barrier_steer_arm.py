"""`barrier_steer_arms`: one row per barrier probe armed to steer (056 FPRD §5, FTDD §4, IC-056-7).

A row is the DURABLE half of an arm. The live half (the hook on the layer, the per-layer composition) is in
`services/barrier_steer_runtime.RUNTIME`, which a restart empties: `main.STALE_STATE_RESETS`'s
`reset_barrier_steer_standing` turns every `armed` row into `standing`, and `barrier_steer_arming.restore_standing`
decides each one at the next load completion (FR-056.30, FR-056.31).

No text is stored here: no prompt, reply or context (FR-056.39). Captured text lives only in
`barrier_steer_captures` (D38), a separate table with its own retention.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import JSON, CheckConstraint, DateTime, Float, ForeignKey, Index, Integer, String, UniqueConstraint, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from miserver.db.base import Base

JSONVariant = JSON().with_variant(JSONB(), "postgresql")

#: The states of an arm (FTDD §7).
ARM_STATES: tuple[str, ...] = ("armed", "standing", "disarmed")
#: Who armed it: the operator's confirm (D35) or an agent's approved request.
ARMED_BY: tuple[str, ...] = ("operator", "agent")
#: Every disarm reason a row may record (FTDD §7, FR-056.2/.28/.29/.31/.32, the breaker).
DISARM_REASONS: tuple[str, ...] = (
    "operator", "agent_approved", "breaker", "feature_disabled", "model_unloaded", "base_replaced",
    "identity_changed", "restore_parity_failed", "restore_refused", "probe_missing",
)


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


class BarrierSteerArm(Base):
    __tablename__ = "barrier_steer_arms"
    __table_args__ = (
        UniqueConstraint("probe_id", name="uq_barrier_steer_arms_probe_id"),
        CheckConstraint(_in("state", ARM_STATES), name="ck_barrier_steer_arms_state"),
        CheckConstraint(_in("armed_by", ARMED_BY), name="ck_barrier_steer_arms_armed_by"),
        Index("ix_barrier_steer_arms_state", "state"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    #: RESTRICT: the service refuses the delete first (`BARRIER_STEER_ARMED`); the FK is the backstop.
    probe_id: Mapped[str] = mapped_column(
        String(24), ForeignKey("probes.id", ondelete="RESTRICT"), nullable=False)
    state: Mapped[str] = mapped_column(String(16), nullable=False)
    alpha: Mapped[float] = mapped_column(Float, nullable=False)
    #: 0-based, copied from the definition.
    layer: Mapped[int] = mapped_column(Integer, nullable=False)
    merge_rule: Mapped[str] = mapped_column(String(8), nullable=False)
    kappa: Mapped[float] = mapped_column(Float, nullable=False)
    delta: Mapped[float] = mapped_column(Float, nullable=False)
    head_sha256: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    #: The identity facts the probe gate compares (`LoadedIdentity`, as a dict).
    model_identity: Mapped[dict[str, Any]] = mapped_column(JSONVariant, nullable=False)
    base_epoch: Mapped[int] = mapped_column(Integer, nullable=False)
    armed_by: Mapped[str] = mapped_column(String(16), nullable=False)
    #: `operator` for the operator's confirm (D35), else the approval's id.
    decided_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    approval_id: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    armed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now())
    restored_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    disarmed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    disarm_reason: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    #: `{device_uuid, device, ms_b1, ms_bn, rows_n}` measured at arm (FR-056.41).
    cost: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)
    #: Lifetime totals, updated at request finish (counts only).
    counters: Mapped[Optional[dict[str, Any]]] = mapped_column(JSONVariant, nullable=True)

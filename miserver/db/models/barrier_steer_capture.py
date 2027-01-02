"""Operator-enabled captures of steered text (056 D38, FPRD FR-056.53–FR-056.61, §5; migration by the 056 lead).

⚠ USER TEXT. A row holds the prompt and the visible steered reply of one request in which a steering barrier was
armed, in scope, captured (its id in `BARRIER_STEER_CAPTURE_PROBE_IDS`, or a time box `BARRIER_STEER_CAPTURE_UNTIL`
in force) and violated at least one generated position. Off by default: with the defaults no row is ever written.
It is never selected by any list but `GET /api/probes/steering/captures` and `miserver_barrier_steering_captures`
(`services/barrier_steer_capture.list_captures`), never emitted on a socket, never logged, never exported and never
in telemetry; the retention pass deletes it after `BARRIER_STEER_CAPTURE_RETENTION_DAYS` (7), and deleting the probe
deletes it (cascade). The precedent is Feature 36's `probe_transcripts`.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import (
    JSON,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from miserver.db.base import Base


class BarrierSteerCapture(Base):
    """⚠ USER TEXT. One captured request for one steering barrier. See the module doc."""

    __tablename__ = "barrier_steer_captures"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    probe_id: Mapped[str] = mapped_column(
        String(24), ForeignKey("probes.id", ondelete="CASCADE"), nullable=False
    )
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    #: `barrier` (the probe's id was listed) or `time_box` (captured under `BARRIER_STEER_CAPTURE_UNTIL`).
    captured_under: Mapped[str] = mapped_column(String(16), nullable=False)
    layer: Mapped[int] = mapped_column(Integer, nullable=False)
    alpha: Mapped[float] = mapped_column(Float, nullable=False)
    #: The request's messages as a JSON array of `{role, content}` (chat), or the prompt string (completions).
    prompt: Mapped[str] = mapped_column(Text, nullable=False)
    #: The visible steered reply (the first choice).
    reply: Mapped[str] = mapped_column(Text, nullable=False)
    #: 0-based generated-token positions where B < 0 before the update; the last prompt position is -1.
    violated_positions: Mapped[Any] = mapped_column(JSON, nullable=False)
    evaluated: Mapped[int] = mapped_column(Integer, nullable=False)
    steered: Mapped[int] = mapped_column(Integer, nullable=False)

    __table_args__ = (
        CheckConstraint("captured_under IN ('barrier', 'time_box')", name="ck_barrier_steer_captures_under"),
        Index("ix_barrier_steer_captures_created_at", "created_at"),
        Index("ix_barrier_steer_captures_probe_id_created_at", "probe_id", "created_at"),
    )

"""Barrier steering events (056 TD-056-2, FTDD §4): arm, re-arm, restore, disarm (every reason, `base_replaced` and
`breaker` included), restore refused, breaker trip.

One row per event, written when the event happens, so the record survives a pod restart (the in-memory ring in
`services/barrier_steer_arming.EVENTS` is only a cache of this process's events). No text: ids, the layer, α, the
reason and small facts. No foreign key on purpose: an event outlives the probe it names (an audit of a deleted probe's
arms and disarms stays readable). Read newest first by `GET /api/probes/steering` (`recent_events`).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import JSON, DateTime, Float, Index, Integer, String, func
from sqlalchemy.orm import Mapped, mapped_column

from miserver.db.base import Base


class BarrierSteerEvent(Base):
    """One steering event. See the module doc."""

    __tablename__ = "barrier_steer_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    #: `armed`, `restored`, `disarmed`, `restore_refused` or `breaker_tripped`.
    action: Mapped[str] = mapped_column(String(24), nullable=False)
    #: The probes the event names (a breaker trip names every barrier at its layer).
    probe_ids: Mapped[Any] = mapped_column(JSON, nullable=False)
    layer: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    reason: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    alpha: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    #: Small facts (`old_alpha`, `by`, `disarms`, `replacement`); never text.
    details: Mapped[Any] = mapped_column(JSON, nullable=True)

    __table_args__ = (Index("ix_barrier_steer_events_created_at", "created_at"),)

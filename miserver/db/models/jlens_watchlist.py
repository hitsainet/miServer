"""J-Lens watchlists and their recorded results (ENH-016 047, migration 046; FTDD §4).

``jlens_watchlists`` holds one row per imported handoff watchlist entry, keyed by ``jw_<12 hex>`` and unique by the
canonical-JSON SHA-256 of the entry as received (a re-import of the same bytes is a conflict). The lens is referenced
by digest, not by foreign key, so a watchlist can be imported before its lens: ``lens_sha256`` is the block's SHIPPED
digest (the one miServer's lens rows carry, 046 FR-046.5) and ``lens_local_sha256`` miWorkbench's local digest,
checked against the lens row's ``workbench_lens_sha256`` at arm (R1). ``armed`` and its companions are a PROJECTION of
the live registry (``jlens_watch_runtime.JLensWatchState``), reconciled at startup (``main.STALE_STATE_RESETS``) and at
unload.

``jlens_watch_events`` holds one row per ``jlens`` result (``mi.probe.result/v1``): the stored object and scalar
projections for filtering (PD-047-T3). There is NO text column (PD-047-7): a watch event stores scores and positions,
never decoded context and never a concept token's string.
"""

from __future__ import annotations

from datetime import datetime
from typing import Optional, Any

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from miserver.db.base import Base

#: Why an armed watchlist stopped (FTDD §4).
WATCHLIST_DISARM_REASONS: tuple[str, ...] = (
    "model_unloaded", "restart", "jlens_override_revoked", "jlens_lens_unmounted", "generation_thread_hung",
    "operator",
)
WATCH_EVENT_ORIGINS: tuple[str, ...] = ("live", "batch")
WINDOW_AGGREGATIONS: tuple[str, ...] = ("mean", "max")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


class JLensWatchlist(Base):
    __tablename__ = "jlens_watchlists"
    __table_args__ = (
        CheckConstraint(_in("window_aggregation", WINDOW_AGGREGATIONS), name="ck_jlens_watchlists_aggregation"),
        CheckConstraint(
            "disarmed_reason IS NULL OR " + _in("disarmed_reason", WATCHLIST_DISARM_REASONS),
            name="ck_jlens_watchlists_disarmed_reason",
        ),
        Index("ix_jlens_watchlists_lens_sha256", "lens_sha256"),
        Index("ix_jlens_watchlists_armed", "armed"),
    )

    #: ``jw_<12 hex>`` (IC-047-3).
    id: Mapped[str] = mapped_column(String(24), primary_key=True)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    #: The handoff watchlist entry as imported: the document, the scoring block, the calibration record.
    entry: Mapped[Any] = mapped_column(JSON, nullable=False)
    entry_sha256: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    definition_id: Mapped[str] = mapped_column(String(64), nullable=False)
    definition_version: Mapped[int] = mapped_column(Integer, nullable=False)
    window_aggregation: Mapped[str] = mapped_column(String(16), nullable=False)
    lens_slug: Mapped[str] = mapped_column(String(255), nullable=False)
    #: The block's ``lens.shipped_lens_sha256``: the digest miServer's lens rows carry (R1).
    lens_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    #: The block's ``lens.lens_sha256``: miWorkbench's local digest (R1).
    lens_local_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    layers: Mapped[Any] = mapped_column(JSON, nullable=False)
    n_concepts: Mapped[int] = mapped_column(Integer, nullable=False)
    n_controls: Mapped[int] = mapped_column(Integer, nullable=False)
    #: The window the thresholds were cut under (PD-047-6).
    calibration_scope: Mapped[str] = mapped_column(String(16), nullable=False)
    #: Codes from the calibration record (D49).
    judge_warnings: Mapped[Any] = mapped_column(JSON, nullable=False, default=list)
    armed: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    armed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    armed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    armed_windows: Mapped[Any] = mapped_column(JSON, nullable=True)
    arm_reason: Mapped[str | None] = mapped_column(String(1000), nullable=True)
    #: The override this arm ran under (D20).
    override_approval_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    disarmed_reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    #: Cost lines and the resident fingerprint they were measured on (as ``probes.last_cost``).
    last_cost: Mapped[Any] = mapped_column(JSON, nullable=True)
    #: The last parity report.
    parity: Mapped[Any] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class JLensWatchEvent(Base):
    __tablename__ = "jlens_watch_events"
    __table_args__ = (
        CheckConstraint(_in("origin", WATCH_EVENT_ORIGINS), name="ck_jlens_watch_events_origin"),
        Index("ix_jlens_watch_events_watchlist_origin_time", "watchlist_id", "origin", "event_time"),
        Index("ix_jlens_watch_events_request_id", "request_id"),
        Index("uq_jlens_watch_events_result_id", "result_id", unique=True),
        # The batch re-run backstop, as probe events have (migration 032).
        Index(
            "uq_jlens_watch_events_batch_line",
            "watchlist_id",
            "batch_id",
            "batch_line",
            "window",
            unique=True,
            postgresql_where=text("batch_id IS NOT NULL"),
            sqlite_where=text("batch_id IS NOT NULL"),
        ),
    )

    #: The result's ``source_event_id``.
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    watchlist_id: Mapped[str] = mapped_column(
        String(24), ForeignKey("jlens_watchlists.id", ondelete="CASCADE"), nullable=False
    )
    #: The stored ``mi.probe.result/v1`` object, without ``source_event_id`` (PD-047-T3).
    result: Mapped[Any] = mapped_column(JSON, nullable=False)
    #: UUIDv7.
    result_id: Mapped[str] = mapped_column(String(36), nullable=False)
    request_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    trace_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    span_id: Mapped[str | None] = mapped_column(String(16), nullable=True)
    batch_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    batch_line: Mapped[int | None] = mapped_column(Integer, nullable=True)
    #: Finalization time.
    event_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    origin: Mapped[str] = mapped_column(String(8), nullable=False, default="live")
    window: Mapped[str] = mapped_column(String(16), nullable=False)
    outcome: Mapped[str] = mapped_column(String(16), nullable=False)
    reason: Mapped[str | None] = mapped_column(String(64), nullable=True)
    #: ENH-018 049 (FR-049.24): `049.1` on rows written after the serving-math fixes, `049.2` since
    #: special tokens left windows (2026-12-18); null or an earlier version = computed before.
    serving_math_version: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    #: Null when not scored.
    fires: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    n_fired: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    max_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    provisional: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    stale: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

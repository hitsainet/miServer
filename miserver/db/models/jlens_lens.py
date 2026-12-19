"""J-Lens lenses and their ungated-use overrides (ENH-016 046, migration 045; FTDD §4.1).

``jlens_lenses`` holds one row per imported lens, keyed by ``jl_<12 hex>`` and unique by ``lens_sha256``, the
SHA-256 of the file miServer received (for a handoff: miWorkbench's SHIPPED digest, FR-046.5). A handoff's LOCAL
digest, the one miWorkbench's gate is bound to, is kept as ``workbench_lens_sha256`` (Reconciled 2026-12-09, R1;
IC-046-22). ``mounted``, ``mount_fact`` and the stale fields mirror in-process state, so startup resets them
(``main.STALE_STATE_RESETS``): nothing re-mounts after a restart.

``jlens_overrides`` records the operator's override of a blocking gate for one lens SHA-256 and one use class
(``watch`` or ``intervene``). One standing row per pair: the partial unique index ``uq_jlens_override_standing`` on
``(lens_sha256, use_class) WHERE ended_at IS NULL`` decides a race between two grants (PD-046-6, M15). Ended rows stay
as history (a lens delete keeps them). ``approval_id`` is always a real ``apr_`` id: an agent's approved request,
or the self-decided row the operator's own grant writes (PD-046-T7, IC-046-15).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, BigInteger, Boolean, CheckConstraint, DateTime, Index, Integer, String, func, text
from sqlalchemy.orm import Mapped, mapped_column

from miserver.db.base import Base

#: The use classes an override opens (BR-004).
JLENS_USE_CLASSES: tuple[str, ...] = ("watch", "intervene")
#: Why a standing override ended.
JLENS_OVERRIDE_END_REASONS: tuple[str, ...] = ("revoked", "lens_changed")
JLENS_SOURCES: tuple[str, ...] = ("hub", "local", "handoff")
JLENS_IMPORT_STATUSES: tuple[str, ...] = ("importing", "imported", "failed")
#: Longest operator reason stored with an override.
JLENS_REASON_MAX_CHARS = 1000


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


class JLensLens(Base):
    __tablename__ = "jlens_lenses"
    __table_args__ = (
        CheckConstraint(_in("source", JLENS_SOURCES), name="ck_jlens_lenses_source"),
        CheckConstraint(_in("import_status", JLENS_IMPORT_STATUSES), name="ck_jlens_lenses_import_status"),
    )

    #: ``jl_<12 hex>`` (IC-046-2).
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    slug: Mapped[str | None] = mapped_column(String(200), nullable=True)
    #: The received file's SHA-256. Null only while a Hub download is in flight.
    lens_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True, unique=True)
    #: A handoff's local digest (``lens.lens_sha256``), the one miWorkbench's gate binds; null otherwise.
    workbench_lens_sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    source: Mapped[str] = mapped_column(String(16), nullable=False)
    repo_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    requested_revision: Mapped[str | None] = mapped_column(String(200), nullable=True)
    resolved_revision: Mapped[str | None] = mapped_column(String(64), nullable=True)
    revision_source: Mapped[str | None] = mapped_column(String(32), nullable=True)
    path_in_repo: Mapped[str | None] = mapped_column(String(500), nullable=True)
    #: The lens's model as its ``config.yaml`` records it.
    model_id: Mapped[str | None] = mapped_column(String(200), nullable=True)
    d_model: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_layers: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_vocab: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fitted_layers: Mapped[Any] = mapped_column(JSON, nullable=True)
    file_dtype: Mapped[str | None] = mapped_column(String(16), nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    file_mtime_ns: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    #: The weights identity the lens was fitted on (vendored ``WeightsIdentity``), or null (D50).
    identity: Mapped[Any] = mapped_column(JSON, nullable=True)
    #: The handoff's gate record, stored as received; miServer never writes a decision.
    gate: Mapped[Any] = mapped_column(JSON, nullable=True)
    #: The handoff's miWorkbench override: shown, never used (M13).
    workbench_override: Mapped[Any] = mapped_column(JSON, nullable=True)
    #: class -> ``{status, detail, at, model, case}``.
    validation: Mapped[Any] = mapped_column(JSON, nullable=True)
    import_status: Mapped[str] = mapped_column(String(16), nullable=False)
    import_error: Mapped[Any] = mapped_column(JSON, nullable=True)
    mounted: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    mount_fact: Mapped[Any] = mapped_column(JSON, nullable=True)
    mounted_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    stale: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    stale_reason: Mapped[str | None] = mapped_column(String(32), nullable=True)
    stale_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    file_changed: Mapped[bool] = mapped_column(
        Boolean, nullable=False, default=False, server_default=text("false")
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )


class JLensOverride(Base):
    __tablename__ = "jlens_overrides"
    __table_args__ = (
        CheckConstraint(_in("use_class", JLENS_USE_CLASSES), name="ck_jlens_overrides_use_class"),
        CheckConstraint("length(trim(reason)) > 0", name="ck_jlens_overrides_reason"),
        CheckConstraint("decided_in = 'miserver'", name="ck_jlens_overrides_decided_in"),
        CheckConstraint(
            "ended_reason IS NULL OR " + _in("ended_reason", JLENS_OVERRIDE_END_REASONS),
            name="ck_jlens_overrides_ended_reason",
        ),
        Index(
            "uq_jlens_override_standing",
            "lens_sha256",
            "use_class",
            unique=True,
            postgresql_where=text("ended_at IS NULL"),
            sqlite_where=text("ended_at IS NULL"),
        ),
        Index("ix_jlens_overrides_lens_sha256", "lens_sha256"),
    )

    #: ``jo_<12 hex>`` (IC-046-2).
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    lens_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    use_class: Mapped[str] = mapped_column(String(16), nullable=False)
    approval_id: Mapped[str] = mapped_column(String(40), nullable=False)
    approved_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    reason: Mapped[str] = mapped_column(String(JLENS_REASON_MAX_CHARS), nullable=False)
    decided_in: Mapped[str] = mapped_column(String(16), nullable=False, default="miserver")
    #: ``operator`` or ``agent:<name>``.
    requested_by: Mapped[str] = mapped_column(String(64), nullable=False)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_reason: Mapped[str | None] = mapped_column(String(16), nullable=True)
    ended_approval_id: Mapped[str | None] = mapped_column(String(40), nullable=True)

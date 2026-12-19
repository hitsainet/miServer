"""J-Lens intervention profiles (ENH-016 048, migration 047; FTDD §4).

One row per imported ``miworkbench.jlens-intervention-profile/v1`` document. The document itself (vectors included)
is a file under ``<JLENS_ROOT>/profiles/<jp_id>.json`` whose SHA-256 the row keeps (IC-048-6); the row never holds a
vector, so it stays small and activation always re-reads and re-hashes the bytes it serves.

Invariants kept here:
- ``is_active`` flips true only after the layer claims and the hooks exist, and back to false before they are released
  (FTID §4). No single-active index: profiles on disjoint layers serve together (PD-048-6).
- ``clamp_basis`` is ``authored_value`` on every clamp (the CHECK), the only basis miServer serves.
- ``is_active`` mirrors in-process state (hooks), so startup resets it (``main.STALE_STATE_RESETS``, task 4.5).
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from sqlalchemy import JSON, BigInteger, Boolean, CheckConstraint, DateTime, Float, ForeignKey, String, func, text
from sqlalchemy.orm import Mapped, mapped_column

from miserver.db.base import Base

#: The four primitives miServer serves (FR-048.2), in miWorkbench's spelling.
JLENS_PRIMITIVES: tuple[str, ...] = ("additive", "projective_ablation", "clamp", "coordinate_swap")
#: The two direction bases (Reconciled 2026-12-09, R1).
JLENS_DIRECTION_BASES: tuple[str, ...] = ("unembedding_row_mean_unit", "jacobian_pullback")
JLENS_POSITIONS: tuple[str, ...] = ("all", "prompt", "generated")
JLENS_DIRECTION_CHECKS: tuple[str, ...] = ("pass", "not_checked")
JLENS_ACTIVATED_BY: tuple[str, ...] = ("operator", "agent")
#: Where the profile acts (2026-12-19): the block's output (default, every profile before) or its two write matrices.
JLENS_SCOPES: tuple[str, ...] = ("block_output", "write")


def _in(column: str, values: tuple[str, ...]) -> str:
    return f"{column} IN (" + ", ".join(f"'{v}'" for v in values) + ")"


class JLensProfile(Base):
    __tablename__ = "jlens_profiles"
    __table_args__ = (
        CheckConstraint(_in("primitive", JLENS_PRIMITIVES), name="ck_jlens_profiles_primitive"),
        CheckConstraint(_in("direction_basis", JLENS_DIRECTION_BASES), name="ck_jlens_profiles_direction_basis"),
        CheckConstraint("primitive <> 'clamp' OR (clamp_basis IS NOT NULL AND clamp_basis = 'authored_value')",
                        name="ck_jlens_profiles_clamp_basis"),
        CheckConstraint(_in("positions", JLENS_POSITIONS), name="ck_jlens_profiles_positions"),
        CheckConstraint(_in("scope", JLENS_SCOPES), name="ck_jlens_profiles_scope"),
        CheckConstraint(_in("direction_check", JLENS_DIRECTION_CHECKS), name="ck_jlens_profiles_direction_check"),
        CheckConstraint("activated_by IS NULL OR " + _in("activated_by", JLENS_ACTIVATED_BY),
                        name="ck_jlens_profiles_activated_by"),
    )

    #: ``jp_<12 hex>`` (IC-048-10).
    id: Mapped[str] = mapped_column(String(32), primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    lens_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("jlens_lenses.id", ondelete="CASCADE"), nullable=False, index=True)
    lens_sha256: Mapped[str] = mapped_column(String(64), nullable=False)
    primitive: Mapped[str] = mapped_column(String(32), nullable=False)
    direction_basis: Mapped[str] = mapped_column(String(32), nullable=False)
    clamp_basis: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    positions: Mapped[str] = mapped_column(String(16), nullable=False)
    scope: Mapped[str] = mapped_column(String(16), nullable=False, default="block_output",
                                       server_default=text("'block_output'"))
    strength: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    #: Sorted 0-based block indices.
    layers: Mapped[Any] = mapped_column(JSON, nullable=False)
    #: False when the swap's default rule chose the layers (IC-048-9).
    layers_stated: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    #: ``[{text, token_ids, role}]``; never a vector.
    tokens: Mapped[Any] = mapped_column(JSON, nullable=False)
    document_path: Mapped[str] = mapped_column(String(500), nullable=False)
    document_sha256: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    evidence: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    acknowledgement: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    direction_check: Mapped[str] = mapped_column(String(16), nullable=False, default="not_checked")
    direction_checked_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, server_default=text("false"))
    activated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    activated_by: Mapped[Optional[str]] = mapped_column(String(16), nullable=True)
    approval_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    override_approval_id: Mapped[Optional[str]] = mapped_column(String(40), nullable=True)
    budget_acknowledged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False,
                                                      server_default=text("false"))
    mount_fact: Mapped[Optional[Any]] = mapped_column(JSON, nullable=True)
    deactivated_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    deactivated_reason: Mapped[Optional[str]] = mapped_column(String(48), nullable=True)
    requests_served: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, server_default=text("0"))
    last_served_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now(), nullable=False)

    def __repr__(self) -> str:  # pragma: no cover - debug aid
        return f"<JLensProfile {self.id} {self.primitive} L{self.layers}{' active' if self.is_active else ''}>"

"""The J-Lens gate as miServer reads it, and the operator's overrides (ENH-016 046 FR-046.11 to FR-046.13; FTID §3.5).

**The gate** is miWorkbench's recorded decision, read only from a handoff and only when it is bound to this lens:
the record's bound digest must equal the row's ``workbench_lens_sha256`` (the handoff's LOCAL digest; R1,
IC-046-22). No record, a bare import, or a record for another digest reads ``ungated``. ``go`` and
``go_at_larger_scale`` open use; ``no_go`` and ``ungated`` block it (D18). The state is computed, never stored, and
miServer never writes a decision. miWorkbench's own override (``workbench_override``) is shown, never used (M13).

**Overrides** are miServer's: one standing row per lens SHA-256 and use class (``watch``, ``intervene``), the
database deciding a race (``uq_jlens_override_standing``; PD-046-6, M15). Every override names a real ``apr_`` id:
an agent's approved request, or the self-decided row the operator's own grant writes (PD-046-T7).

**Revocation** ends the row FIRST and commits, then runs every ``register_on_revoked`` callback in registration
order with ``(lens_id, use_class, override)``; a raising callback is logged at ERROR and listed, and the revocation
stands (a revocation must not be blockable).
"""

from __future__ import annotations

import secrets
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Literal, Optional

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from miserver.api.schemas.jlens_handoff import gate_bound_digest, gate_decision
from miserver.core.errors import JLensOverrideNotFoundError, JLensOverrideNotNeededError
from miserver.core.logging import get_logger
from miserver.db.models.jlens_lens import JLENS_USE_CLASSES, JLensLens, JLensOverride

logger = get_logger("miserver.jlens")

GateState = Literal["go", "go_at_larger_scale", "no_go", "ungated"]
OPEN_STATES: frozenset[str] = frozenset({"go", "go_at_larger_scale"})
#: FR-046.11: every lens answer, the status and every readout carry this note under ``go_at_larger_scale``.
LARGER_SCALE_NOTE = "the claim set did not replicate at this scale"

_LOCK = threading.Lock()
_ON_REVOKED: list[Callable[[str, str, Any], list[str]]] = []


def state(row: JLensLens) -> GateState:
    """The gate state for `row` (FR-046.11)."""
    if row.gate is None or not row.workbench_lens_sha256:
        return "ungated"
    if gate_bound_digest(row.gate) != row.workbench_lens_sha256:
        return "ungated"
    decision = gate_decision(row.gate)
    return decision if decision is not None else "ungated"  # type: ignore[return-value]


def note(gate_state: str) -> Optional[str]:
    """The note a gate state carries (FR-046.11): ``LARGER_SCALE_NOTE`` under ``go_at_larger_scale``, else None."""
    return LARGER_SCALE_NOTE if gate_state == "go_at_larger_scale" else None


def is_blocking(gate_state: str) -> bool:
    return gate_state not in OPEN_STATES


def refuse_if_open(row: JLensLens, gate_state: str) -> None:
    """`JLENS_OVERRIDE_NOT_NEEDED` (409) when miWorkbench's gate already opens use: nothing to override."""
    if not is_blocking(gate_state):
        raise JLensOverrideNotNeededError(
            "miWorkbench's gate already opens this lens's use; no override is recorded.",
            details={"lens_id": row.id, "lens_gate": gate_state},
        )


def new_override_id() -> str:
    return "jo_" + secrets.token_hex(6)


def register_on_revoked(cb: Callable[[str, str, Any], list[str]]) -> None:
    with _LOCK:
        if cb not in _ON_REVOKED:
            _ON_REVOKED.append(cb)


def revoked_callbacks() -> tuple[Callable[[str, str, Any], list[str]], ...]:
    with _LOCK:
        return tuple(_ON_REVOKED)


def _check_use_class(use_class: str) -> None:
    if use_class not in JLENS_USE_CLASSES:
        raise ValueError(f"unknown use class {use_class!r}")


async def standing_override(session: Any, lens_sha256: Optional[str], use_class: str) -> Optional[JLensOverride]:
    if not lens_sha256:
        return None
    return (await session.execute(select(JLensOverride).where(
        JLensOverride.lens_sha256 == lens_sha256, JLensOverride.use_class == use_class,
        JLensOverride.ended_at.is_(None),
    ))).scalar_one_or_none()


async def record_override(session: Any, row: JLensLens, use_class: str, *, reason: str, approval_id: str,
                          requested_by: str) -> JLensOverride:
    """Record (or answer) the standing override for `row` and `use_class`. Refused on an open gate."""
    _check_use_class(use_class)
    refuse_if_open(row, state(row))
    existing = await standing_override(session, row.lens_sha256, use_class)
    if existing is not None:
        return existing
    override = JLensOverride(
        id=new_override_id(), lens_sha256=row.lens_sha256, use_class=use_class, approval_id=approval_id,
        approved_at=datetime.now(timezone.utc), reason=reason.strip(), decided_in="miserver",
        requested_by=requested_by,
    )
    session.add(override)
    try:
        await session.commit()
    except IntegrityError:  # a concurrent grant won the race (uq_jlens_override_standing)
        await session.rollback()
        standing = await standing_override(session, row.lens_sha256, use_class)
        if standing is None:
            raise
        return standing
    logger.info("jlens_override_recorded", lens_id=row.id, use_class=use_class, approval_id=approval_id)
    return override


@dataclass
class RevokeReport:
    override: JLensOverride
    uses_stopped: list[str] = field(default_factory=list)
    failures: list[dict[str, str]] = field(default_factory=list)


async def revoke(session: Any, row: JLensLens, use_class: str, *, approval_id: Optional[str]) -> RevokeReport:
    """End the standing override, commit, then run every revoke callback (FR-046.13)."""
    _check_use_class(use_class)
    override = await standing_override(session, row.lens_sha256, use_class)
    if override is None:
        raise JLensOverrideNotFoundError(
            "No standing override for this lens and use class.", details={"lens_id": row.id, "use_class": use_class}
        )
    override.ended_at = datetime.now(timezone.utc)
    override.ended_reason = "revoked"
    override.ended_approval_id = approval_id
    await session.commit()
    report = RevokeReport(override=override)
    for cb in revoked_callbacks():
        try:
            stopped = cb(row.id, use_class, override)
            report.uses_stopped.extend(stopped or [])
        except Exception as exc:  # noqa: BLE001 - listed, logged; the revocation stands
            name = getattr(cb, "__qualname__", repr(cb))
            logger.error("jlens_revoke_callback_failed", lens_id=row.id, use_class=use_class, callback=name,
                         exc_info=True)
            report.failures.append({"callback": name, "error": type(exc).__name__})
    logger.info("jlens_override_revoked", lens_id=row.id, use_class=use_class, stopped=len(report.uses_stopped),
                failures=len(report.failures))
    return report

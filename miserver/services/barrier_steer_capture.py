"""Operator-enabled capture of steered text (056 D38; FPRD FR-056.53–FR-056.61; FTDD §6.12).

⚠ THE ONE PLACE 056 HANDLES USER TEXT. Off by default (`BARRIER_STEER_CAPTURE_PROBE_IDS = []`,
`BARRIER_STEER_CAPTURE_UNTIL = None`): then `begin` decides nothing, `pending()` is False, and no row is written.

Flow, per request:
1. `begin(request, armed_in_scope, request_id)` at admission (`SteeringMixin._open_barrier_scope`, inside the slot):
   the settings are read ONCE (`decide`, FR-056.55: armed AND in scope AND (listed OR now < UNTIL)); the decision and
   the request's prompt text are kept in a ContextVar for this request only.
2. `finish(request_id=, reply_text=)` from the finish path of every generation site (`_record_probe_shielded`, both
   stream and non-stream), after the response is complete: takes the ledger's snapshot NOW (synchronously, before
   the ledger can close) and returns the coroutine `write_captures(...)` that inserts one `BarrierSteerCapture` per
   captured barrier with at least one violated position (FR-056.58). Never from the hook.
3. `list_captures` serves FR-056.59's route and MCP tool — the ONLY readers of the text.
4. `prune_barrier_steer_captures` runs in `run_retention_pass` (`services/probe_sessions.py`), FR-056.61.

⚠ NEVER LOGGED, NEVER BROADCAST, NEVER EXPORTED (FR-056.60). Log lines here carry counts and type names only
(`capture_rows=<n>`); nothing here emits an event, a socket message or a telemetry record. No module that broadcasts,
exports or records telemetry imports this one or its model (module-graph test, FTDD §6.12).
"""

from __future__ import annotations

import contextvars
import json
import logging
from collections.abc import Coroutine, Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

MAX_LIST = 200


@dataclass(frozen=True)
class _Pending:
    decided: dict[str, str]          # probe_id -> "barrier" | "time_box"
    prompt_text: str
    request_id: str | None


_PENDING: contextvars.ContextVar[_Pending | None] = contextvars.ContextVar("barrier_capture_pending",
                                                                                default=None)


def _now() -> datetime:
    return datetime.now(UTC)


def _aware(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        return None
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def decide(probe_ids: Iterable[str], now: datetime) -> dict[str, str]:
    """FR-056.55: for each of `probe_ids` (armed AND in scope, the caller's guarantee), `barrier` when the id is in
    `BARRIER_STEER_CAPTURE_PROBE_IDS`, else `time_box` while `now < BARRIER_STEER_CAPTURE_UNTIL`; otherwise absent."""
    from miserver.core.config import settings

    listed = {str(p) for p in (settings.BARRIER_STEER_CAPTURE_PROBE_IDS or [])}
    until = _aware(settings.BARRIER_STEER_CAPTURE_UNTIL)
    boxed = until is not None and _aware(now) < until  # type: ignore[operator]
    out: dict[str, str] = {}
    for pid in probe_ids:
        pid = str(pid)
        if pid in listed:
            out[pid] = "barrier"
        elif boxed:
            out[pid] = "time_box"
    return out


def capture_active(probe_ids: Iterable[str], now: datetime) -> frozenset[str]:
    """The ids among `probe_ids` whose text is captured at `now` (INTERFACES.md name)."""
    return frozenset(decide(probe_ids, now))


def _prompt_text(request: Any) -> str:
    """The request's prompt as stored: chat → a JSON array of `{role, content}` (FTID decision: the raw messages, not
    the template's rendering); completions → the prompt string (a list is JSON)."""
    messages = getattr(request, "messages", None)
    if messages is not None:
        rows = []
        for m in messages:
            dump = m.model_dump(mode="json") if hasattr(m, "model_dump") else dict(m)
            rows.append({"role": dump.get("role"), "content": dump.get("content")})
        return json.dumps(rows, ensure_ascii=False)
    prompt = getattr(request, "prompt", None)
    if isinstance(prompt, str):
        return prompt
    return json.dumps(prompt, ensure_ascii=False)


def begin(request: Any, armed_in_scope: Iterable[Any], request_id: str | None = None) -> None:
    """Decide this request's capture ONCE (FR-056.55), at admission. Clears any earlier request's decision."""
    _PENDING.set(None)
    ids = sorted({str(getattr(a, "probe_id", a)) for a in armed_in_scope})
    if not ids:
        return
    try:
        decided = decide(ids, _now())
        if decided:
            _PENDING.set(_Pending(decided=decided, prompt_text=_prompt_text(request), request_id=request_id))
    except Exception as exc:  # noqa: BLE001 - capture never fails a request
        logger.warning("barrier_capture_decide_failed error=%s", type(exc).__name__)


def pending() -> bool:
    return _PENDING.get() is not None


def finish(*, request_id: str | None = None, reply_text: str | None = None,
           n_rows: int | None = None) -> Coroutine[Any, Any, int]:
    """Take the ledger snapshot NOW and return the write (FR-056.58). Clears the decision (one write per request).

    A batched request (`n_rows` > 1: several prompts in one forward) is NOT captured (review LOW-4, 2026-12-28): the
    ledger pools every row's violated positions, so no stored row could pair one prompt with its own reply and its
    own positions. The decision is cleared and one log line says so, with counts only."""
    pend = _PENDING.get()
    _PENDING.set(None)
    if pend is not None and n_rows is not None and int(n_rows) > 1:
        logger.info("barrier_capture_skipped reason=batched rows=%d", int(n_rows))
        pend = None
    snapshot = None
    if pend is not None:
        from miserver.services.barrier_steer_results import snapshot_now

        snapshot = snapshot_now()
    return write_captures(snapshot, pend.prompt_text if pend else "", reply_text or "",
                          request_id=(pend.request_id if pend and pend.request_id else request_id),
                          decided=pend.decided if pend else {})


async def write_captures(snapshot: Any, prompt_text: str, reply_text: str, *, request_id: str | None = None,
                         decided: dict[str, str] | None = None, session_factory: Any = None) -> int:
    """Insert one row per captured barrier with ≥ 1 violated position. Returns the row count. Never raises, never
    logs the text (only `capture_rows=<n>` and an error's type name)."""
    decided = decided or {}
    rows: list[dict[str, Any]] = []
    for m in getattr(snapshot, "members", ()) or ():
        positions = [int(p) for p in (getattr(m, "violated_positions", ()) or ())]
        if int(getattr(m, "violated", 0) or 0) < 1 or not positions:
            continue
        for pid in sorted(m.probe_ids):
            under = decided.get(str(pid))
            if under is None:
                continue
            rows.append({"probe_id": str(pid), "request_id": request_id, "captured_under": under, "layer": int(m.layer),
                             "alpha": float(m.alpha), "prompt": prompt_text, "reply": reply_text,
                             "violated_positions": positions, "evaluated": int(m.evaluated), "steered": int(m.steered)})
    if not rows:
        return 0
    try:
        from miserver.db.models.barrier_steer_capture import BarrierSteerCapture

        if session_factory is None:
            from miserver.db.base import async_session_factory as session_factory
        async with session_factory() as db:
            db.add_all([BarrierSteerCapture(**r) for r in rows])
            await db.commit()
        logger.info("barrier_capture_written capture_rows=%d", len(rows))
        return len(rows)
    except Exception as exc:  # noqa: BLE001
        logger.warning("barrier_capture_write_failed error=%s capture_rows=%d", type(exc).__name__, len(rows))
        return 0


def _row(r: Any) -> dict[str, Any]:
    return {"id": r.id, "probe_id": r.probe_id, "request_id": r.request_id,
            "created_at": _aware(r.created_at).isoformat() if r.created_at else None,  # type: ignore[union-attr]
            "captured_under": r.captured_under, "layer": r.layer, "alpha": r.alpha, "prompt": r.prompt,
            "reply": r.reply, "violated_positions": list(r.violated_positions or []), "evaluated": r.evaluated,
            "steered": r.steered}


async def list_captures(session: Any, probe_id: str | None = None, limit: int = 50, *,
                        since: datetime | None = None, until: datetime | None = None) -> list[dict[str, Any]]:
    """FR-056.59's read, newest first, `limit` ≤ 200. ⚠ RETURNS USER TEXT: only the captures route and tool call it."""
    from sqlalchemy import select

    from miserver.db.models.barrier_steer_capture import BarrierSteerCapture as C

    q = select(C)
    if probe_id is not None:
        q = q.where(C.probe_id == probe_id)
    if since is not None:
        q = q.where(C.created_at >= since)
    if until is not None:
        q = q.where(C.created_at < until)
    q = q.order_by(C.created_at.desc(), C.id.desc()).limit(max(1, min(int(limit), MAX_LIST)))
    return [_row(r) for r in (await session.execute(q)).scalars().all()]


async def prune_barrier_steer_captures(db: Any, *, max_age: timedelta, now: datetime) -> int:
    """FR-056.61: delete captures created before `now - max_age`, in batches. Returns rows removed (counts only)."""
    from sqlalchemy import delete, select

    from miserver.db.models.barrier_steer_capture import BarrierSteerCapture as C

    cutoff = _aware(now) - max_age  # type: ignore[operator]
    removed = 0
    while True:
        ids = (await db.execute(select(C.id).where(C.created_at < cutoff).limit(1000))).scalars().all()
        if not ids:
            return removed
        await db.execute(delete(C).where(C.id.in_(ids)))
        removed += len(ids)

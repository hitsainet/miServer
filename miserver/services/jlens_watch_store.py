"""Recording, pruning and reading J-Lens watch results (ENH-016 047 FR-047.15, FR-047.16, FR-047.18; FTDD §4).

A watch result is stored in `jlens_watch_events` in the SAME session and commit as the request's probe events
(`ProbeEventService.record`). Every column is a projection of the stored `result` object, written in the same
statement (as `behaviour_verdict_store.columns`), so a row can never say something the response did not.

⚠ NO TEXT (PD-047-7). The table has no text column and the `jlens` result has no text field: concepts are indexes.

Retention (PD-047-4): the probe retention settings. The age rule is table-wide; the cap is PER WATCHLIST and PER
ORIGIN, so one busy watchlist never evicts another's history and a batch run never evicts the live rows (IC-047-8).
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable, Optional, Sequence

from sqlalchemy import delete, select

from miserver.db.models.jlens_watchlist import JLensWatchEvent
from miserver.core.serving_math import version_for

logger = logging.getLogger(__name__)


def _when(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=timezone.utc)


def columns(result: Any) -> dict[str, Any]:
    """The `jlens_watch_events` row of one result: every column a projection of the stored object."""
    from miserver.services.probe_result import stored_result

    data = stored_result(result)
    scores = [c.get("score") for c in data.get("concepts") or () if c.get("score") is not None]
    return {
        "watchlist_id": data["watchlist_id"],
        "result": data,
        "result_id": data["result_id"],
        "request_id": data.get("request_id"),
        "trace_id": data.get("trace_id"),
        "span_id": data.get("span_id"),
        "batch_id": data.get("batch_id"),
        "batch_line": data.get("batch_line"),
        "event_time": _when(data["event_time"]),
        "origin": "batch" if data.get("origin") == "batch" else "live",
        "window": data["window"],
        "outcome": data["outcome"],
        "reason": data.get("reason"),
        "fires": data.get("fires"),
        "n_fired": int(data.get("n_fired") or 0),
        "max_score": max(scores) if scores else None,
        "provisional": bool(data.get("provisional")),
        "stale": bool(data.get("stale")),
    }


def watch_results(results: Iterable[Any]) -> list[Any]:
    """The request's `role: watch` results (048's interventions are stored elsewhere)."""
    return [r for r in results or () if getattr(r, "kind", "probe") == "jlens" and getattr(r, "role", None) == "watch"
            and getattr(r, "watchlist_id", None)]


def rows_for(results: Iterable[Any]) -> list[JLensWatchEvent]:
    return [JLensWatchEvent(**columns(r), serving_math_version=version_for("watch_event"))  # FR-049.24
            for r in watch_results(results)]


async def without_recorded_batch(session: Any, results: Sequence[Any]) -> list[Any]:
    """Batch watch results whose (watchlist, batch, line, window) is not already recorded (a re-run)."""
    out = []
    for r in results:
        found = (await session.execute(select(JLensWatchEvent.id).where(
            JLensWatchEvent.watchlist_id == r.watchlist_id, JLensWatchEvent.batch_id == r.batch_id,
            JLensWatchEvent.batch_line == r.batch_line, JLensWatchEvent.window == r.window).limit(1))).first()
        if found is None:
            out.append(r)
    return out


async def prune(session: Any, *, max_age_days: Optional[float], live_cap: int, batch_cap: int,
                watchlist_ids: Optional[Iterable[str]] = None) -> int:
    """The age rule table-wide, then each watchlist's cap per origin (the probe events' rule). Raises; the caller
    logs it."""
    removed = 0
    if max_age_days is not None and max_age_days > 0:
        cutoff = datetime.now(timezone.utc) - timedelta(days=float(max_age_days))
        result = await session.execute(delete(JLensWatchEvent).where(JLensWatchEvent.event_time < cutoff)
                                       .execution_options(synchronize_session=False))
        removed += int(result.rowcount or 0)
    if watchlist_ids is None:
        watchlist_ids = [r[0] for r in (await session.execute(select(JLensWatchEvent.watchlist_id).distinct())).all()]
    for wid in watchlist_ids:
        for origin, cap in (("live", live_cap), ("batch", batch_cap)):
            if cap is None or cap <= 0:
                continue
            # ⚠ PER WATCHLIST AND PER ORIGIN (M27): both predicates in the keep-set AND in the delete.
            keep = (select(JLensWatchEvent.id)
                    .where(JLensWatchEvent.watchlist_id == wid, JLensWatchEvent.origin == origin)
                    .order_by(JLensWatchEvent.event_time.desc(), JLensWatchEvent.id.desc())
                    .limit(cap))
            result = await session.execute(delete(JLensWatchEvent).where(
                JLensWatchEvent.watchlist_id == wid, JLensWatchEvent.origin == origin,
                JLensWatchEvent.id.not_in(keep.scalar_subquery()),
            ).execution_options(synchronize_session=False))
            removed += int(result.rowcount or 0)
    return removed


def watch_summary(row: Any, *, with_version: bool = True) -> dict[str, Any]:
    """One recorded watch result as the socket carries it: the stored object plus the row's id (FR-047.17).

    ⚠ CONTRACT FIELDS ONLY. Built from the stored object, which has no text field; nothing from the watchlist row
    (its name, its concept tokens) is added here (M28). Beside the object, like `id` and `created_at`, the row's
    ENH-018 049 (FR-049.24) `serving_math_version` and, for a row written before 049, its `computed_before` label
    (049-C review F2). The socket message passes `with_version=False`: it carries results recorded this request (so
    always the current `049.2`), and its contract is the strict `mi.probe.result/v1` object.
    """
    from miserver.core.serving_math import computed_before
    from miserver.services.probe_result import recorded_from_row

    when = getattr(row, "event_time", None)
    version = getattr(row, "serving_math_version", None)
    out = {"kind": "jlens", "id": getattr(row, "id", None),
           "created_at": when.isoformat() if hasattr(when, "isoformat") else when,
           **(recorded_from_row(row) or {})}
    if with_version:
        out["serving_math_version"] = version
        out["computed_before"] = computed_before("watch_event", version)
    return out


# --- the events API (FR-047.18) ----------------------------------------------------------------------------------


async def page(session: Any, *, watchlist_id: Optional[str] = None, since: Optional[datetime] = None,
               until: Optional[datetime] = None, fired_only: bool = False, after_id: Optional[int] = None,
               limit: int = 100) -> list[JLensWatchEvent]:
    """Newest first by row id (rows are inserted in finalization order), keyset after `after_id`; `limit` rows."""
    q = select(JLensWatchEvent)
    if watchlist_id is not None:
        q = q.where(JLensWatchEvent.watchlist_id == watchlist_id)
    if since is not None:
        q = q.where(JLensWatchEvent.event_time >= since)
    if until is not None:
        q = q.where(JLensWatchEvent.event_time <= until)
    if fired_only:
        q = q.where(JLensWatchEvent.fires.is_(True))
    if after_id is not None:
        q = q.where(JLensWatchEvent.id < int(after_id))
    q = q.order_by(JLensWatchEvent.id.desc()).limit(limit)
    return list((await session.execute(q)).scalars().all())


async def counts(session: Any, watchlist_id: str) -> dict[str, Any]:
    """`{results_total, results_fired, last_result_at}` of one watchlist's recorded results (`GET /watchlists`)."""
    from sqlalchemy import case, func

    total, fired, last = (await session.execute(
        select(func.count(JLensWatchEvent.id),
               func.coalesce(func.sum(case((JLensWatchEvent.fires.is_(True), 1), else_=0)), 0),
               func.max(JLensWatchEvent.event_time))
        .where(JLensWatchEvent.watchlist_id == watchlist_id))).one()
    return {"results_total": int(total or 0), "results_fired": int(fired or 0), "last_result_at": last}


async def get(session: Any, event_id: int) -> Optional[JLensWatchEvent]:
    return await session.get(JLensWatchEvent, event_id)


async def clear(session: Any, *, watchlist_id: Optional[str]) -> int:
    """Delete one watchlist's recorded results, or every watchlist's when `watchlist_id` is None (the route requires
    `all=true` for that)."""
    q = delete(JLensWatchEvent)
    if watchlist_id is not None:
        q = q.where(JLensWatchEvent.watchlist_id == watchlist_id)
    result = await session.execute(q.execution_options(synchronize_session=False))
    await session.commit()
    return int(result.rowcount or 0)

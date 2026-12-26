"""The J-Lens intervention result (ENH-016 048 FR-048.14, FTDD §6.8, PD-048-8).

For each profile whose write hook changed at least one position of THIS request (the write ledger, never what is
active: "report what ran"), one `kind: "jlens"` result with `role: "intervention"`, built on 047's result kind. It
carries no concept, no token text and no vector: ids, digests, the gate, the primitive and the layers.

Where it goes (PD-048-8: never stored as a row):
- with a probe context (something armed): it joins the context's results in `_probe_publish_results`, before the one
  sort, so it rides the request's one `probe:results` message from `ProbeEventService.record` (no row written);
- with no context (nothing armed): `publish_without_context` sends one `probe:results` message carrying only the
  intervention results, and the telemetry records. No `record()` call.
Both paths: `millm.probe.jlens.results` counted HERE (the builder is the counting point, as 047's is) with
`role=intervention` and `profile_id` admitted only while the profile is installed and not inert; one
`mi.probe.result` log record per result (every intervention result is a hit); the span attribute
`millm.probe.jlens.profile_id` (IC-048-3: one string, the sorted ids, comma-joined); `requests_served` and
`last_served_at` updated, one UPDATE per profile that ran.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

#: The fields every result of one build shares (047's `_SHARED`, minus `steering_ref`: an intervention result names
#: its own profile).
_SHARED = ("event_time", "completed_at", "origin", "producer", "request_id", "trace_id", "span_id", "batch_id",
           "batch_line", "engine", "execution_mode")


def ran_now() -> dict[str, int]:
    """{profile_id: positions changed} for this request, from the write ledger. Never raises."""
    try:
        from miserver.services.jlens_write_ledger import LEDGER

        return LEDGER.snapshot()
    except Exception as exc:  # noqa: BLE001 - a result must never fail a request
        logger.warning("jlens_intervention_ledger_unreadable error=%s", type(exc).__name__)
        return {}


def admitted_ids() -> set[str]:
    """The profile ids a counter may name: installed and not inert now (FR-048.14, FR-047.24)."""
    from miserver.services.jlens_runtime import JLensRuntime

    return {p.profile_id for p in JLensRuntime().installed() if not p.inert}


def intervention(shared: dict[str, Any], ran: Optional[dict[str, int]] = None, *,
                 served_model: Optional[str] = None) -> list[Any]:
    """One `role: "intervention"` result per profile that ran (sorted by id). Counts each one (the counting point).

    `shared` is `probe_result.shared_fields(...)` for this request; `ran` the ledger snapshot (read now when None).
    """
    from miserver.api.schemas.probe_result import JLensResult, SteeringRef
    from miserver.services.jlens_runtime import JLensRuntime
    from miserver.services.jlens_write_ledger import LEDGER
    from miserver.services.probe_result import _MODEL, _or_unknown, uuid7

    ran = ran_now() if ran is None else ran
    if not ran:
        return []
    runtime = JLensRuntime()
    common = {k: shared[k] for k in _SHARED if k in shared}
    model = _or_unknown(served_model, _MODEL)
    results: list[Any] = []
    for pid in sorted(ran):
        p = runtime.get(pid)
        if p is None or not p.lens_id or not p.lens_sha256:
            # It ran and was forgotten before the result was built: the steering header still names it; a result
            # needs the lens it ran through, which only the installed profile carries.
            logger.warning("jlens_intervention_result_unbuildable profile_id=%s", pid)
            continue
        layers = list(p.layers) or LEDGER.layers_changed(pid)
        results.append(JLensResult(
            **common,
            result_id=str(uuid7()),
            role="intervention",
            profile_id=pid,
            lens_id=p.lens_id,
            lens_sha256=p.lens_sha256,
            lens_gate=p.gate if p.gate in ("go", "go_at_larger_scale", "no_go", "ungated") else "ungated",
            ungated_override=bool(p.override),
            override_approval_id=p.override_approval_id if p.override else None,
            identity_check="match" if p.identity_check == "match" else "not_checked",
            stale=False,
            primitive=p.primitive,
            layers=[int(x) for x in layers],
            concepts=[],
            n_concepts=0,
            steering_ref=SteeringRef(kind="jlens", id=pid),
            served_model=model,
            scored=True,
            n_scored_tokens=int(ran[pid]),
            window="all",
            outcome="completed",
            status="final",
        ))
    from miserver import telemetry

    # ⚠ THE COUNTING POINT for intervention results (FR-048.14): each minted result counted once, `profile_id`
    # admitted only for a profile installed and not inert now.
    telemetry.observe(results, admitted_ids=admitted_ids())
    telemetry.note_jlens_profiles([r.profile_id for r in results])
    for r in results:  # G-G (2026-12-19): the per-profile counters GET /api/jlens/profiles/{id} reads
        runtime.count(r.profile_id, r.n_scored_tokens)
    return results


def interventions_of(results: Any) -> list[Any]:
    """The request's `role: intervention` results (never stored as rows, PD-048-8)."""
    return [r for r in results or () if getattr(r, "kind", "probe") == "jlens"
            and getattr(r, "role", None) == "intervention"]


def build_without_context(request_id: Optional[str]) -> list[Any]:
    """The results-only path's build (nothing armed, so no probe context). Called inside the request, before the
    ledger can be reset by the next one. Never raises."""
    try:
        ran = ran_now()
        if not ran:
            return []
        from types import SimpleNamespace

        from miserver.services.probe_result import shared_fields

        try:
            from miserver.telemetry import capture_trace

            trace = capture_trace()
        except Exception:  # noqa: BLE001
            trace = None
        return intervention(shared_fields(SimpleNamespace(request_id=request_id, trace=trace)), ran)
    except Exception as exc:  # noqa: BLE001
        from miserver.services.probe_result import strict_results

        if strict_results():
            raise
        logger.warning("jlens_intervention_result_build_failed error=%s", type(exc).__name__)
        return []


def summary(result: Any) -> dict[str, Any]:
    """One intervention result as the socket carries it: the finalized contract object (no row id: never stored)."""
    from miserver.api.schemas.probe_result import wire

    return wire(result)


def emit_records(results: Any) -> None:
    """One `mi.probe.result` log record per intervention result (every one is a hit). Never raises."""
    from miserver import telemetry

    if results and telemetry.any_signal_on():
        telemetry.emit_results(list(results))


async def note_served(results: Any) -> None:
    """`requests_served += 1` and `last_served_at = now` per profile that ran: one UPDATE each. Never raises."""
    ids = sorted({r.profile_id for r in interventions_of(results)})
    if not ids:
        return
    try:
        from datetime import datetime, timezone

        from sqlalchemy import update

        from miserver.db.base import async_session_factory
        from miserver.db.models.jlens_profile import JLensProfile

        now = datetime.now(timezone.utc)
        async with async_session_factory() as session:
            for pid in ids:
                await session.execute(update(JLensProfile).where(JLensProfile.id == pid).values(
                    requests_served=JLensProfile.requests_served + 1, last_served_at=now))
            await session.commit()
    except Exception as exc:  # noqa: BLE001 - a counter never fails a request
        logger.warning("jlens_requests_served_update_failed error=%s", type(exc).__name__)


async def publish_without_context(results: list[Any], *, live: bool = True) -> None:
    """The results-only path (FR-048.14 AC 2, FTDD §6.8): one `probe:results` message carrying the intervention
    results, their log records and the row counters. No `record()` call. Never raises."""
    if not results:
        return
    try:
        emit_records(results)
        if live:
            from miserver.services.probe_event_service import ProbeEventService

            # No repository: the emit reads only the process-wide throttle state (`shared_state()`).
            ProbeEventService(None, None)._emit_request(results[0].request_id, [summary(r) for r in results])
    except Exception as exc:  # noqa: BLE001
        logger.warning("jlens_intervention_publish_failed error=%s", type(exc).__name__)
    await note_served(results)

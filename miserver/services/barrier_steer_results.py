"""What a steering barrier did in one request, on every surface (056 FTDD §6.10; FPRD FR-056.35–FR-056.39).

⚠ REPORT WHAT RAN (`services/steering_report.py`). Every function here reads the request ledger's snapshot
(`barrier_steer_ledger.LEDGER.snapshot()`, cached by the ledger so every surface reads one copy), never the armed set:
a barrier the hook never ran on in this request (zero generated positions, out of scope, a llama.cpp path) is not
reported (M39).

Surfaces, all from one snapshot:
- `header_items` → `X-miLLM-Steering` members of kind `barrier` (IC-056-3), appended by `SteeringStateReader._describe`
  before its early `none` return;
- `body_object` → the `miserver_barrier` object on a non-streaming body (`api/provenance.finish_body`) and in the
  terminal steering chunk of a stream (`_steering_stream_chunk`) (IC-056-4); `None` when nothing ran, so an unarmed
  server's responses are byte-identical;
- `build` → one `probe-result-v1` result per barrier, `kind: "barrier"`, `role: "intervention"` (IC-056-5), joined in
  `_probe_publish_results` or sent alone on the results-only path (`publish_without_context`), never stored as a row;
  THE counting point of the barrier counters (FR-056.38).

⚠ NO TEXT (FR-056.39). Nothing here takes the prompt, the reply, a token id or a hidden-state value: only ids, the
layer, α, the merge rule, counts and the extremes of B and the step, rounded to 6 significant digits. The captured
text of D38 lives only in `barrier_steer_capture` and its table; this module never imports either (module-graph test).
"""

from __future__ import annotations

import contextvars
import logging
import math
from typing import Any, Optional

logger = logging.getLogger(__name__)

_SHARED = ("event_time", "completed_at", "origin", "producer", "request_id", "trace_id", "span_id", "batch_id",
           "batch_line", "engine", "execution_mode")


def _sig6(value: Any) -> float | None:
    """A number rounded to 6 significant digits; `None` for a missing or non-finite one."""
    if value is None or isinstance(value, bool):
        return None
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(v):
        return None
    return float(f"{v:.6g}")


def snapshot_now() -> Any:
    """The request ledger's snapshot (None when nothing armed was in scope). Never raises."""
    try:
        from miserver.services.barrier_steer_ledger import LEDGER

        return LEDGER.snapshot()
    except Exception as exc:  # noqa: BLE001 - a report must never fail a request
        logger.warning("barrier_steer_ledger_unreadable error=%s", type(exc).__name__)
        return None


def ran(snapshot: Any) -> list[Any]:
    """The members whose hook evaluated at least one generated position (FR-056.35), by layer."""
    if snapshot is None:
        return []
    members = [m for m in getattr(snapshot, "members", ()) or () if int(getattr(m, "evaluated", 0) or 0) > 0]
    return sorted(members, key=lambda m: int(m.layer))


def provisional() -> bool:
    """The served weights differ from the base the barrier was accepted on (043 `served_weights`)."""
    try:
        from miserver.services.resident_identity import served_weights

        return bool(served_weights().differs_from_base)
    except Exception:  # noqa: BLE001 - unknown weights are "provisional", never a silent claim of base
        return True


def header_items(snapshot: Any, changed: bool = False) -> list[Any]:
    """One `barrier` member per steering barrier that ran (a layer's members share the layer's counts)."""
    from miserver.core.steering_state import SteeringItem

    members = ran(snapshot)
    if not members:
        return []
    prov = provisional()
    items = []
    for m in members:
        for pid in sorted(m.probe_ids):
            items.append(SteeringItem(
                kind="barrier", probe_id=str(pid), layer=int(m.layer), alpha=float(m.alpha), merge=str(m.merge_rule),
                evaluated=int(m.evaluated), violated=int(m.violated), steered=int(m.steered),
                failed=bool(m.failed), provisional=prov, changed=changed,
            ))
    return items


def body_object(snapshot: Any) -> dict[str, Any] | None:
    """IC-056-4: the `miserver_barrier` object, or None when no barrier ran (the unarmed body stays byte-identical)."""
    members = ran(snapshot)
    if not members:
        return None

    def _min(key: str) -> float | None:
        vals = [v for v in (_sig6(getattr(m, key, None)) for m in members) if v is not None]
        return min(vals) if vals else None

    def _max(key: str) -> float | None:
        vals = [v for v in (_sig6(getattr(m, key, None)) for m in members) if v is not None]
        return max(vals) if vals else None

    failures = [m.failure for m in members if getattr(m, "failed", False) and getattr(m, "failure", None)]
    return {
        "barriers": [{"probe_id": str(pid), "layer": int(m.layer), "alpha": _sig6(m.alpha),
                      "merge_rule": str(m.merge_rule)}
                     for m in members for pid in sorted(m.probe_ids)],
        "evaluated": sum(int(m.evaluated) for m in members),
        "violated": sum(int(m.violated) for m in members),
        "steered": sum(int(m.steered) for m in members),
        "min_b_before": _min("b_min_before"),
        "min_b_after": _min("b_min_after"),
        "max_step_norm": _max("max_step_norm"),
        "grad_degenerate": sum(int(getattr(m, "grad_degenerate", 0) or 0) for m in members),
        "nonfinite": sum(int(getattr(m, "nonfinite", 0) or 0) for m in members),
        "qp_kkt_max": _max("qp_kkt_max"),
        "failed": any(bool(getattr(m, "failed", False)) for m in members),
        "failure": str(failures[0]) if failures else None,
        "provisional": provisional(),
    }


_BODY: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar("miserver_barrier_body",
                                                                                   default=None)


def publish_body(snapshot: Any) -> None:
    """Set THIS request's `miserver_barrier` object from the snapshot its steering report was described from
    (`_describe_steering`, inside the slot). The non-streaming body is finished after the slot is released, when
    the ledger is already closed, so `api/provenance.finish_body` reads this, never the ledger."""
    try:
        _BODY.set(body_object(snapshot))
    except Exception as exc:  # noqa: BLE001
        logger.warning("barrier_body_object_failed error=%s", type(exc).__name__)
        _BODY.set(None)


def current_body() -> dict[str, Any] | None:
    return _BODY.get()


def admitted_ids() -> set[str]:
    """The probe ids a counter may name: armed to steer now (FR-056.38, as `probe_id` elsewhere)."""
    try:
        from miserver.services.barrier_steer_runtime import RUNTIME

        return {str(a.probe_id) for a in RUNTIME.armed_snapshot()}
    except Exception:  # noqa: BLE001
        return set()


def build(shared: dict[str, Any], snapshot: Any = None, *, served_model: str | None = None) -> list[Any]:
    """One `kind: "barrier"` result per steering barrier that ran (sorted by layer, then id). THE counting point."""
    from miserver.api.schemas.probe_result import BarrierB, BarrierCounts, BarrierResult
    from miserver.services.probe_result import _MODEL, _or_unknown, uuid7

    snapshot = snapshot_now() if snapshot is None else snapshot
    members = ran(snapshot)
    if not members:
        return []
    common = {k: shared[k] for k in _SHARED if k in shared}
    model = _or_unknown(served_model, _MODEL)
    prov = provisional()
    results: list[Any] = []
    for m in members:
        for pid in sorted(m.probe_ids):
            results.append(BarrierResult(
                **common,
                result_id=str(uuid7()),
                probe_id=str(pid),
                layer=int(m.layer),
                alpha=float(_sig6(m.alpha) or m.alpha),
                merge_rule=str(m.merge_rule),
                counts=BarrierCounts(evaluated=int(m.evaluated), violated=int(m.violated), steered=int(m.steered),
                                     grad_degenerate=int(getattr(m, "grad_degenerate", 0) or 0),
                                     nonfinite=int(getattr(m, "nonfinite", 0) or 0)),
                b=BarrierB(min_before=_sig6(getattr(m, "b_min_before", None)),
                           min_after=_sig6(getattr(m, "b_min_after", None))),
                max_step_norm=_sig6(getattr(m, "max_step_norm", None)),
                qp_kkt_max=_sig6(getattr(m, "qp_kkt_max", None)),
                failed=bool(getattr(m, "failed", False)),
                failure=getattr(m, "failure", None) if getattr(m, "failed", False) else None,
                provisional=prov,
                served_model=model,
                window="all",
                outcome="completed",
                status="final",
            ))
    from miserver import telemetry

    # ⚠ THE COUNTING POINT (FR-056.38): each minted result counted once; `probe_id` admitted only while armed.
    telemetry.observe(results, admitted_ids=admitted_ids())
    return results


def barrier_results_of(results: Any) -> list[Any]:
    """The request's `kind: barrier` results (never stored as rows)."""
    return [r for r in results or () if getattr(r, "kind", "probe") == "barrier"]


def build_without_context(request_id: str | None) -> list[Any]:
    """The results-only path's build (nothing else armed, so no probe context). Called inside the request, before
    the ledger is closed. Never raises (raises under strict results)."""
    try:
        snapshot = snapshot_now()
        if not ran(snapshot):
            return []
        from types import SimpleNamespace

        from miserver.services.probe_result import shared_fields

        try:
            from miserver.telemetry import capture_trace

            trace = capture_trace()
        except Exception:  # noqa: BLE001
            trace = None
        return build(shared_fields(SimpleNamespace(request_id=request_id, trace=trace)), snapshot)
    except Exception as exc:  # noqa: BLE001
        from miserver.services.probe_result import strict_results

        if strict_results():
            raise
        logger.warning("barrier_result_build_failed error=%s", type(exc).__name__)
        return []


async def publish_without_context(results: list[Any], *, live: bool = True) -> None:
    """One `probe:results` message carrying the barrier results, and their log records. No row. Never raises."""
    if not results:
        return
    try:
        from miserver import telemetry
        from miserver.api.schemas.probe_result import wire

        if telemetry.any_signal_on():
            telemetry.emit_results(list(results))
        if live:
            from miserver.services.probe_event_service import ProbeEventService

            ProbeEventService(None, None)._emit_request(results[0].request_id, [wire(r) for r in results])
    except Exception as exc:  # noqa: BLE001
        logger.warning("barrier_result_publish_failed error=%s", type(exc).__name__)

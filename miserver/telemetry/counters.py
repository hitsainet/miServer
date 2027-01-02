"""The probe coverage counters (FR-38.18, FR-38.19; FTDD §6.4): in-process, capped, always on.

Prometheus renders them whether or not OpenTelemetry export is on (`render_prometheus`); when
metrics export is on, observable OTel instruments read the same store (`pipeline.py`).

⚠ COUNTED IN THE BUILDER, ONCE PER MINTED RESULT (`probe_result.build_probe_results`), so a result
is counted before any sampling, persistence or export can lose it. `expected` +1 and the outcome
counter +1 with its reason, for every result; threshold crossings ONLY for a completed thresholded
result whose verdict is true — a skip is never a "no", and never a crossing (control M18).

⚠ BOUNDED (D38.40). Each instrument admits at most `TELEMETRY_SERIES_CAP` distinct attribute
tuples; the next tuple folds into the single overflow series `{"otel.metric.overflow": true}`
(the OTel specification's overflow attribute — the SDK 1.45.1 has no cardinality limit of its
own) and `series_overflow` +1. Identifier dimensions (`probe_id`) are admitted only for probes the
builder actually evaluated at that moment (armed for live and batch traffic, the scored set for
the stateless route); anything else folds into overflow. Never a request, result, trace, user id,
free text or token position (FR-18 of the OTel BRD).

No OpenTelemetry import (D38.17).
"""

from __future__ import annotations

import threading
from collections.abc import Iterable
from typing import Any

from miserver.telemetry import allowlist

EXPECTED = "millm.probe.evaluations.expected"
EVALUATIONS = "millm.probe.evaluations"
CROSSINGS = "millm.probe.threshold_crossings"
STATELESS = "millm.probe.stateless.evaluations"
OVERFLOW_INSTRUMENT = "millm.probe.series_overflow"
#: ENH-016 047 FR-047.23/24: every `jlens` result, and the watch results with a concept over threshold.
JLENS_RESULTS = "millm.probe.jlens.results"
JLENS_HITS = "millm.probe.jlens.hits"
#: IC-047-10: both subject keys are always present; the one a result does not use carries `none`
#: (as `behaviour` does), so `filter` never drops a `None` and overflows the tuple. NO concept key, ever.
JLENS_DIMS = ("watchlist_id", "profile_id", "role", "outcome", "reason", "window", "gate", "stale")
JLENS_HIT_DIMS = ("watchlist_id", "profile_id", "role", "window", "gate", "stale")

#: 056 FR-056.38 (IC-056-6): barrier steering. Counted ONCE per minted `barrier` result (`barrier_steer_results.build`,
#: the counting point), by the result's counts; `breaker_trips` by the runtime. No text, no position, no request id.
BARRIER_EVALUATED = "millm.probe.barrier.evaluated"
BARRIER_VIOLATED = "millm.probe.barrier.violated"
BARRIER_STEERED = "millm.probe.barrier.steered"
BARRIER_FAILURES = "millm.probe.barrier.failures"
BARRIER_BREAKER_TRIPS = "millm.probe.barrier.breaker_trips"
#: A histogram kept as cumulative bucket counts (`le`), one observation per result (its max step norm).
BARRIER_STEP_NORM = "millm.probe.barrier.step_norm"
BARRIER_DIMS = ("probe_id", "layer", "merge_rule", "role")

#: Instrument → (Prometheus name, help, dimension keys).
INSTRUMENTS: dict[str, tuple[str, str, tuple[str, ...]]] = {
    EXPECTED: (
        "millm_probe_evaluations_expected_total",
        "Probe results minted (one per armed probe and window per request)",
        ("probe_id", "behaviour", "kind", "window", "engine", "execution_mode", "origin"),
    ),
    EVALUATIONS: (
        "millm_probe_evaluations_total",
        "Probe results by outcome and reason",
        ("probe_id", "behaviour", "kind", "window", "engine", "execution_mode", "origin",
         "outcome", "reason"),
    ),
    CROSSINGS: (
        "millm_probe_threshold_crossings_total",
        "Completed thresholded probe results whose verdict was true",
        ("probe_id", "behaviour", "kind", "window", "origin"),
    ),
    STATELESS: (
        "millm_probe_stateless_evaluations_total",
        "Probe results of the stateless score route by outcome and reason",
        ("probe_id", "behaviour", "kind", "window", "outcome", "reason"),
    ),
    JLENS_RESULTS: (
        "millm_probe_jlens_results_total",
        "J-Lens results minted (one per armed watchlist or profile and window per request)",
        JLENS_DIMS,
    ),
    JLENS_HITS: (
        "millm_probe_jlens_hits_total",
        "Completed J-Lens watch results with at least one concept over its threshold",
        JLENS_HIT_DIMS,
    ),
    BARRIER_EVALUATED: ("millm_probe_barrier_evaluated_total",
                        "Generated positions a steering barrier's hook evaluated", BARRIER_DIMS),
    BARRIER_VIOLATED: ("millm_probe_barrier_violated_total",
                       "Evaluated positions whose composed barrier value was below zero", BARRIER_DIMS),
    BARRIER_STEERED: ("millm_probe_barrier_steered_total",
                      "Violated positions a steering barrier changed", BARRIER_DIMS),
    BARRIER_FAILURES: ("millm_probe_barrier_failures_total",
                       "Requests in which a steering barrier's hook failed, by failure code", (*BARRIER_DIMS, "code")),
    BARRIER_BREAKER_TRIPS: ("millm_probe_barrier_breaker_trips_total",
                            "Steering-barrier breaker trips", BARRIER_DIMS),
    BARRIER_STEP_NORM: ("millm_probe_barrier_step_norm_bucket",
                        "Steering-barrier results by their largest step norm (cumulative buckets)",
                        (*BARRIER_DIMS, "le")),
}
OVERFLOW_ATTRS: tuple[tuple[str, Any], ...] = (("otel.metric.overflow", True),)


class CounterStore:
    """`(instrument, attribute tuple) → int` behind one lock, with a per-instrument series cap."""

    def __init__(self, series_cap: int = 2000) -> None:
        self._lock = threading.Lock()
        self.series_cap = int(series_cap)
        self._values: dict[str, dict[tuple[Any, ...], int]] = {name: {} for name in INSTRUMENTS}
        self.series_overflow = 0

    # ── writing ──────────────────────────────────────────────────────────────────

    def _admit(self, instrument: str, attrs: tuple[Any, ...]) -> tuple[Any, ...]:
        """The tuple itself when it is already a series or there is room; else overflow."""
        series = self._values[instrument]
        if attrs in series or len(series) < self.series_cap:
            return attrs
        self.series_overflow += 1
        return OVERFLOW_ATTRS

    def add(self, instrument: str, attrs: dict[str, Any], value: int = 1,
            admitted: bool = True) -> None:
        names = INSTRUMENTS[instrument][2]
        kept, dropped = allowlist.filter("metric", {k: attrs.get(k) for k in names})
        with self._lock:
            if not admitted or dropped or len(kept) != len(names):
                # An identifier that is not armed, or a value the allowlist refused: never its
                # own series.
                self.series_overflow += 1
                key = OVERFLOW_ATTRS
            else:
                key = self._admit(instrument, tuple((k, kept[k]) for k in names))
            series = self._values[instrument]
            series[key] = series.get(key, 0) + value

    def observe(self, results: Iterable[Any], admitted_ids: set[str] | None = None) -> None:
        """Count each minted result once (module doc). `admitted_ids`: the probe ids the builder
        evaluated; `None` admits every id (tests)."""
        for result in results:
            data = result if isinstance(result, dict) else _fields(result)
            if data.get("kind") == "jlens":
                self._observe_jlens(data, admitted_ids)
                continue
            if data.get("kind") == "barrier":
                self._observe_barrier(data, admitted_ids)
                continue
            behaviour = (data.get("behaviour") or {}).get("key") or "none"
            base = {
                "probe_id": data.get("probe_id"),
                "behaviour": behaviour,
                "kind": data.get("kind", "probe"),
                "window": data.get("window"),
                "engine": data.get("engine"),
                "execution_mode": data.get("execution_mode"),
                "origin": data.get("origin"),
            }
            outcome = {"outcome": data.get("outcome"), "reason": data.get("reason") or "none"}
            admitted = admitted_ids is None or data.get("probe_id") in admitted_ids
            if data.get("origin") == "stateless":
                self.add(STATELESS, {**base, **outcome}, admitted=admitted)
                continue
            self.add(EXPECTED, base, admitted=admitted)
            self.add(EVALUATIONS, {**base, **outcome}, admitted=admitted)
            # ⚠ ONLY a completed result with a threshold and verdict true (M18): a skip, a failure
            # or an interruption is never a crossing, and neither is a probe that only ranks.
            if (data.get("outcome") == "completed" and data.get("threshold") is not None
                    and data.get("verdict") is True):
                self.add(CROSSINGS, base, admitted=admitted)

    def _observe_jlens(self, data: dict[str, Any], admitted_ids: set[str] | None) -> None:
        """047 FR-047.23: one `jlens` result → `results` +1; a completed watch result with a concept
        over threshold → `hits` +1. The subject id is admitted only when the builder evaluated it
        (armed), as `probe_id` is; any other id folds into overflow (FR-047.24)."""
        subject = data.get("watchlist_id") or data.get("profile_id")
        base = {
            "watchlist_id": data.get("watchlist_id") or "none",
            "profile_id": data.get("profile_id") or "none",
            "role": data.get("role"),
            "window": data.get("window"),
            "gate": jlens_gate_dimension(data),
            "stale": bool(data.get("stale")),
        }
        admitted = admitted_ids is None or subject in admitted_ids
        self.add(JLENS_RESULTS, {**base, "outcome": data.get("outcome"),
                                 "reason": data.get("reason") or "none"}, admitted=admitted)
        if (data.get("role") == "watch" and data.get("outcome") == "completed"
                and int(data.get("n_fired") or 0) >= 1):
            self.add(JLENS_HITS, base, admitted=admitted)

    def _observe_barrier(self, data: dict[str, Any], admitted_ids: set[str] | None) -> None:
        """056 FR-056.38: one `barrier` result → its three counts added, a failure counted by code, and its max step
        norm observed once in the bucketed histogram. `probe_id` admitted only while the barrier is armed."""
        from miserver.telemetry.allowlist import BARRIER_STEP_BUCKETS

        base = {"probe_id": data.get("probe_id"), "layer": data.get("layer"),
                "merge_rule": data.get("merge_rule"), "role": "intervention"}
        admitted = admitted_ids is None or data.get("probe_id") in admitted_ids
        counts = data.get("counts") or {}
        for instrument, key in ((BARRIER_EVALUATED, "evaluated"), (BARRIER_VIOLATED, "violated"),
                                (BARRIER_STEERED, "steered")):
            self.add(instrument, base, int(counts.get(key) or 0), admitted=admitted)
        if data.get("failed") and data.get("failure"):
            self.add(BARRIER_FAILURES, {**base, "code": data.get("failure")}, admitted=admitted)
        norm = data.get("max_step_norm")
        if isinstance(norm, (int, float)) and not isinstance(norm, bool):
            for bound in BARRIER_STEP_BUCKETS:
                if bound == "+Inf" or float(norm) <= float(bound):
                    self.add(BARRIER_STEP_NORM, {**base, "le": bound}, admitted=admitted)

    def count_breaker_trip(self, probe_id: str, layer: int, merge_rule: str) -> None:
        """056 FR-056.38: the runtime's breaker tripped for this barrier (called by the breaker callback)."""
        self.add(BARRIER_BREAKER_TRIPS, {"probe_id": probe_id, "layer": int(layer), "merge_rule": merge_rule,
                                         "role": "intervention"})

    def count_overflow(self, n: int = 1) -> None:
        with self._lock:
            self.series_overflow += n

    # ── reading ──────────────────────────────────────────────────────────────────

    def snapshot(self) -> dict[str, dict[tuple[Any, ...], int]]:
        with self._lock:
            return {name: dict(series) for name, series in self._values.items()}

    def series_count(self, instrument: str) -> int:
        with self._lock:
            return len(self._values[instrument])

    def total(self, instrument: str, **match: Any) -> int:
        with self._lock:
            return sum(v for k, v in self._values[instrument].items()
                       if all(dict(k).get(a) == b for a, b in match.items()))

    def render_prometheus(self) -> list[str]:
        """The store as Prometheus text lines (label values escaped). Present with telemetry off."""
        snap = self.snapshot()
        lines: list[str] = []
        for instrument, (prom, help_text, _names) in INSTRUMENTS.items():
            lines.append(f"# HELP {prom} {help_text}")
            lines.append(f"# TYPE {prom} counter")
            for attrs, value in sorted(snap[instrument].items(), key=lambda kv: repr(kv[0])):
                labels = ",".join(f'{_label(k)}="{_escape(v)}"' for k, v in attrs)
                lines.append(f"{prom}{{{labels}}} {value}" if labels else f"{prom} {value}")
            lines.append("")
        lines.append("# HELP millm_probe_series_overflow_total Probe measurements folded into "
                     "the overflow series (cap or unadmitted identifier)")
        lines.append("# TYPE millm_probe_series_overflow_total counter")
        lines.append(f"millm_probe_series_overflow_total {self.series_overflow}")
        lines.append("")
        return lines

    def reset(self, series_cap: int | None = None) -> None:
        with self._lock:
            if series_cap is not None:
                self.series_cap = int(series_cap)
            self._values = {name: {} for name in INSTRUMENTS}
            self.series_overflow = 0


def _label(name: str) -> str:
    return name.replace(".", "_")


def _escape(value: Any) -> str:
    text = "true" if value is True else "false" if value is False else str(value)
    return text.replace("\\", "\\\\").replace("\n", "\\n").replace('"', '\\"')


def jlens_gate_dimension(data: dict[str, Any]) -> Any:
    """FTID §7: `go`/`go_at_larger_scale` as is; an override folds into `ungated_override` or
    `no_go_override`. A closed lens with no override cannot be armed; its raw value is refused by
    the allowlist and counted as overflow, never its own series."""
    gate = data.get("lens_gate")
    if data.get("ungated_override") and gate in ("ungated", "no_go"):
        return f"{gate}_override"
    return gate


def _fields(result: Any) -> dict[str, Any]:
    if getattr(result, "kind", "probe") == "barrier":
        counts: Any = getattr(result, "counts", None)
        dumped: Any = counts.model_dump() if counts is not None and hasattr(counts, "model_dump") else (counts or {})
        return {"kind": "barrier", "probe_id": getattr(result, "probe_id", None),
                "layer": getattr(result, "layer", None), "merge_rule": getattr(result, "merge_rule", None),
                "counts": dumped,
                "failed": getattr(result, "failed", False), "failure": getattr(result, "failure", None),
                "max_step_norm": getattr(result, "max_step_norm", None)}
    if getattr(result, "kind", "probe") == "jlens":
        return {k: getattr(result, k, None) for k in (
            "kind", "role", "watchlist_id", "profile_id", "window", "outcome", "reason",
            "lens_gate", "ungated_override", "stale", "n_fired")}
    behaviour = getattr(result, "behaviour", None)
    return {
        "probe_id": getattr(result, "probe_id", None),
        "behaviour": {"key": getattr(behaviour, "key", None)} if behaviour is not None else None,
        "kind": getattr(result, "kind", "probe"),
        "window": getattr(result, "window", None),
        "engine": getattr(result, "engine", None),
        "execution_mode": getattr(result, "execution_mode", None),
        "origin": getattr(result, "origin", None),
        "outcome": getattr(result, "outcome", None),
        "reason": getattr(result, "reason", None),
        "threshold": getattr(result, "threshold", None),
        "verdict": getattr(result, "verdict", None),
    }


#: The process store. `configure()` sets its cap from `TELEMETRY_SERIES_CAP`.
STORE = CounterStore()

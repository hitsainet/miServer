"""Where each serving-math threshold comes from (ENH-018 049 FR-049.23; FPRD section 10).

One row per constant: its declared value, the live place it is read from, and its source, either `measured` (with
where) or `to_be_measured` (with the experiment that would set it), or an operator decision. The answers that show a
threshold (sensing status, steering status, parity reports, `GET /api/serving-math`) show its source beside it.
`test_threshold_sources.py` compares every declared value with the live constant, so a constant changed without its
row fails. 050's register (FR-050.16) takes this table over.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Optional


@dataclass(frozen=True)
class ThresholdSource:
    name: str
    value: Any
    #: `{kind, ref}`: kind is `measured`, `to_be_measured` or `operator_decision`; ref says where or which experiment.
    source: dict[str, str]
    #: Reads the live constant (the comparison `test_threshold_sources.py` makes).
    live: Callable[[], Any]
    experiment: Optional[str] = None

    def as_json(self) -> dict[str, Any]:
        out = {"name": self.name, "value": self.value, "source": dict(self.source)}
        if self.experiment:
            out["experiment"] = self.experiment
        return out


def _setting(name: str) -> Callable[[], Any]:
    def read() -> Any:
        from miserver.core.config import settings

        return getattr(settings, name)

    return read


def _attr(module: str, name: str) -> Callable[[], Any]:
    def read() -> Any:
        import importlib

        return getattr(importlib.import_module(module), name)

    return read


def _tbm(experiment: str) -> dict[str, str]:
    return {"kind": "to_be_measured", "ref": experiment}


SOURCES: tuple[ThresholdSource, ...] = (
    ThresholdSource("STEERING_RANGE", 300.0, _tbm("relative-strength-study"),
                    _attr("miserver.core.steering_range", "STEERING_RANGE"), "relative-strength-study"),
    ThresholdSource("CIRCUIT_INTENSITY_MAX", 2.0, _tbm("relative-strength-study"),
                    _setting("CIRCUIT_INTENSITY_MAX"), "relative-strength-study"),
    ThresholdSource("SENSING_THETA_FLOOR", 0.01,
                    {"kind": "to_be_measured", "ref": "sensing-floor-study",
                     "equals": "miWorkbench circuit_capture_service capture floor"},
                    _setting("SENSING_THETA_FLOOR"), "sensing-floor-study"),
    ThresholdSource("CIRCUIT_SENSING_THETA_FLOOR", 0.01, _tbm("sensing-floor-study"),
                    _setting("CIRCUIT_SENSING_THETA_FLOOR"), "sensing-floor-study"),
    ThresholdSource("SENSING_EPSILON", 0.1, _tbm("sensing-floor-study"), _setting("SENSING_EPSILON"),
                    "sensing-floor-study"),
    ThresholdSource("CIRCUIT_SENSING_EPSILON", 0.1, _tbm("sensing-floor-study"), _setting("CIRCUIT_SENSING_EPSILON"),
                    "sensing-floor-study"),
    ThresholdSource("CIRCUIT_SENSING_MAX_TOKEN_LAG", 8, _tbm("edge-lag"), _setting("CIRCUIT_SENSING_MAX_TOKEN_LAG"),
                    "edge-lag"),
    ThresholdSource("PROBE_PARITY_SCORE_TOLERANCE", 0.10,
                    {"kind": "measured", "ref": "core/config.py (2026-09-27, 16 vectors, fp16 against bf16)"},
                    _setting("PROBE_PARITY_SCORE_TOLERANCE"), "parity-verdict-flip"),
    ThresholdSource("PROBE_PARITY_MATCHED_DTYPE_FLOOR", 0.10, {"kind": "measured", "ref": "core/config.py"},
                    _setting("PROBE_PARITY_MATCHED_DTYPE_FLOOR"), "parity-verdict-flip"),
    ThresholdSource("PROBE_PARITY_MATCHED_RELATIVE_FLOOR", 0.006,
                    {"kind": "measured", "ref": "core/config.py (2026-10-03, 48 vectors)"},
                    _setting("PROBE_PARITY_MATCHED_RELATIVE_FLOOR"), "parity-verdict-flip"),
    ThresholdSource("PROBE_PARITY_MIN_ROBUST_FRACTION", 0.25, _tbm("parity-power"),
                    _setting("PROBE_PARITY_MIN_ROBUST_FRACTION"), "parity-power"),
    ThresholdSource("PRODUCER_PRECISION_GAP", 0.015, {"kind": "measured", "ref": "services/probe_sae_slice.py"},
                    _attr("miserver.services.probe_sae_slice", "PRODUCER_PRECISION_GAP")),
    ThresholdSource("FLIP_RISK_SIGMAS", 3.0, {"kind": "measured", "ref": "services/probe_sae_slice.py"},
                    _attr("miserver.services.probe_sae_slice", "FLIP_RISK_SIGMAS")),
    ThresholdSource("PROBE_SLOWDOWN_BUDGET_PCT", 5.0, {"kind": "operator_decision", "ref": "ENH-006 D83"},
                    _setting("PROBE_SLOWDOWN_BUDGET_PCT")),
)

BY_NAME: dict[str, ThresholdSource] = {s.name: s for s in SOURCES}


def source_of(name: str) -> dict[str, str]:
    return dict(BY_NAME[name].source)


def entries(*names: str) -> list[dict[str, Any]]:
    """The named rows as answers carry them, with the LIVE value (so an answer never shows a stale literal)."""
    return [{**BY_NAME[n].as_json(), "value": BY_NAME[n].live()} for n in names]


def all_entries() -> list[dict[str, Any]]:
    return entries(*BY_NAME)

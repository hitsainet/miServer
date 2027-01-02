"""The serving parity rule, named once (ENH-018 049 FR-049.21, F-13; FTDD section 4.6).

> **Serving parity rule `miserver.parity-rule/1`.** A test vector passes when `|got - expected| <= max(document
> tolerance, floor)`. The comparison is inclusive. `got - expected` is the worst combined difference over reproducible
> positions (`max_gated_diff`). The floor depends on the kind: `probe` uses `PROBE_PARITY_SCORE_TOLERANCE` when
> precisions differ and `max(PROBE_PARITY_MATCHED_DTYPE_FLOOR, PROBE_PARITY_MATCHED_RELATIVE_FLOOR x |bar|)` when they
> match; `watchlist` uses no floor (0). A later feature adds a kind with its own measured floor; it never changes
> another kind's floor.

Both gates call this module: the probe gate (`probe_parity.ParityReport`) and the watchlist arm
(`jlens_watch_arming.run_parity`). Before 049 each compared inline, and the two inclusive `<=` lived apart.

`within_of_bar` is the verdict-flip count (FR-049.22): how many expected scores lie within the gate tolerance of the
bar, so a pass at that tolerance could still flip their verdict. Reported, never gated.
"""

from __future__ import annotations

from typing import Optional

RULE_ID = "miserver.parity-rule/1"
KINDS: tuple[str, ...] = ("probe", "watchlist")


def floor(kind: str, *, dtype_matched: Optional[bool] = None, threshold: Optional[float] = None) -> float:
    """The kind's floor. `probe`: cross-precision floor, or the matched floor scaled by `|bar|`; `watchlist`: 0."""
    from miserver.core.config import settings

    if kind == "watchlist":
        return 0.0
    if kind != "probe":
        raise ValueError(f"parity rule: unknown kind {kind!r}")
    if dtype_matched is True:
        relative = settings.PROBE_PARITY_MATCHED_RELATIVE_FLOOR * abs(float(threshold)) if threshold is not None \
            else 0.0
        return max(settings.PROBE_PARITY_MATCHED_DTYPE_FLOOR, relative)
    return settings.PROBE_PARITY_SCORE_TOLERANCE


def gate_tolerance(kind: str, document_tolerance: float, *, dtype_matched: Optional[bool] = None,
                   threshold: Optional[float] = None) -> float:
    """`max(document tolerance, floor)`: a document asking for more slack gets it; one asking for less than an
    independent implementation can meet does not make the detector unusable."""
    return max(float(document_tolerance), floor(kind, dtype_matched=dtype_matched, threshold=threshold))


def passes(worst: float, tolerance: float) -> bool:
    """Inclusive: a difference exactly at the gate passes."""
    return worst <= tolerance


def within_of_bar(expected: float, bar: float, tolerance: float) -> bool:
    """True when `expected` lies within the gate tolerance of the bar (inclusive): a verdict that could flip."""
    return abs(float(expected) - float(bar)) <= tolerance

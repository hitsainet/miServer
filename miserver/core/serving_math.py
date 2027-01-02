"""The serving-math fix version and its "computed before" labels (ENH-018 049 FR-049.24, .25; FTDD section 2).

Every stored number the 049 fixes change carries `serving_math_version`: rows written after 049 store `049.1`; a null
row was computed before, and its answer says so with the kind's fixes. Old rows are never rewritten (E1).

A kind whose numbers a LATER fix changes carries its own version (`KIND_VERSION`): its rows store that version, and a
row stamped with an earlier one is labelled with the fixes it predates. `watch_event` is `049.2` since 2026-12-18: a
watch window's average leaves out the tokenizer's special tokens (BOS and every `all_special_ids` position), as
miWorkbench calibrates the thresholds. `probe_event` is `049.3` since 2027-01-01: with probes armed on several layers, a
probe above the lowest one scored the chat template's prefix its definition leaves out (`all` window).
"""

from __future__ import annotations

from typing import Optional

FIX_VERSION = "049.1"

#: Per stored kind, the fixes that change its numbers (FTDD section 2, "Stored artifacts").
KIND_FIXES: dict[str, tuple[str, ...]] = {
    "sensing_event": ("encode", "sensing floor"),
    "circuit_edge_event": ("encode", "sensing floor"),
    "watch_event": ("watchlist bias", "special tokens left out of windows"),
    "probe_event": ("TopK slice", "template prefix left out on every layer"),
    "batch_activations": ("encode",),
}

#: Per kind, a version later than `FIX_VERSION` and the fixes it adds (the tail of `KIND_FIXES[kind]`).
KIND_VERSION: dict[str, tuple[str, tuple[str, ...]]] = {
    "watch_event": ("049.2", ("special tokens left out of windows",)),
    "probe_event": ("049.3", ("template prefix left out on every layer",)),
}

#: Per kind, where the operator re-runs it (UI; MCP).
KIND_RERUN: dict[str, dict[str, str]] = {
    "sensing_event": {"ui": "re-arm sensing on the Clusters page", "tool": "miserver_sensing_enable"},
    "circuit_edge_event": {"ui": "re-arm on the Circuits page", "tool": "miserver_circuit_sensing_enable"},
    "watch_event": {"ui": "re-arm on the J-Lens page", "tool": "miserver_arm_watchlist"},
    "probe_event": {"ui": "rebuild in miWorkbench", "tool": "miserver_import_probe"},
    "batch_activations": {"ui": "resubmit the batch", "tool": "miserver_submit_batch"},
}


def version_for(kind: str) -> str:
    """The version a row of `kind` is stamped with now."""
    return KIND_VERSION[kind][0] if kind in KIND_VERSION else FIX_VERSION


def label(kind: str, version: Optional[str] = None) -> str:
    """The "computed before" label of a `kind` row stamped `version` (None: written before 049, every fix)."""
    fixes = KIND_FIXES[kind] if version is None or kind not in KIND_VERSION else KIND_VERSION[kind][1]
    return f"computed before ENH-018 fix {version_for(kind)} ({', '.join(fixes)})"


def computed_before(kind: str, version: Optional[str]) -> Optional[str]:
    """The label for a row computed before its kind's current version; None for a current row."""
    return None if version == version_for(kind) else label(kind, version)

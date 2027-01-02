"""ENH-016 hints (046 12.1, 047 13.1, 048 9.1): each J-Lens, watchlist and intervention-profile refusal names the
tool that resolves it as `error.next`, and the published `next-tool-hints.json` carries every one.

Service tests assert the hint at the raise sites that run the real code (mount room, watch budget and measurement,
contention, activation steps); a route test asserts it reaches the envelope. This file holds the class defaults and
the contention map, which every raise site inherits."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from miserver.core import errors, next_tools

ROOT = Path(__file__).resolve().parents[3]

CLASS_HINTS = {
    "ModelNotResidentError": "miserver_load_model",
    "JLensUngatedError": "miserver_request_jlens_ungated_override",
    "JLensNoGoError": "miserver_request_jlens_ungated_override",
    "JLensNotMountedError": "miserver_mount_jlens_lens",
    "JLensLensStaleError": "miserver_mount_jlens_lens",
    "WatchlistOverBudgetError": "miserver_disarm_watchlist",
    "JLensLayerBudgetError": "miserver_activate_jlens_profile",
}


@pytest.mark.parametrize("name", sorted(CLASS_HINTS))
def test_each_refusal_class_names_its_fix(name):
    cls = getattr(errors, name)
    assert cls.__dict__.get("next_tool") == CLASS_HINTS[name]
    assert cls("m").next_tool == CLASS_HINTS[name]


@pytest.mark.parametrize("kind,hint", [
    ("jlens_profile", "miserver_deactivate_jlens_profile"),
    ("circuit", "miserver_deactivate_circuit"),
    ("profile", "miserver_deactivate_profile"),
    ("cluster", "miserver_deactivate_cluster"),  # review 2026-12-12: `_incumbents` names an active cluster so
    ("manual", None),
])
def test_contention_names_the_incumbents_deactivate_tool(kind, hint):
    exc = errors.JLensLayerContentionError(contended_layers=[3], incumbents=[{"kind": kind, "id": "x", "name": "n"}])
    assert exc.next_tool == hint
    assert errors.JLensLayerContentionError(contended_layers=[3], incumbents=[]).next_tool is None


def test_every_new_hint_is_published():
    published = set(json.loads((ROOT / "docs" / "schemas" / "next-tool-hints.json").read_text())["next_tools"])
    wanted = set(CLASS_HINTS.values()) | {
        "miserver_deactivate_jlens_profile", "miserver_deactivate_circuit", "miserver_deactivate_profile",
        "miserver_deactivate_cluster", "miserver_unmount_jlens_lens", "miserver_measure_probe_capacity"}
    assert wanted <= published == next_tools.ALL

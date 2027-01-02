"""ENH-016 hints (046 12.2, 047 13.2, 048 9.2): every tool name the J-Lens recipes and the published hints name is a
tool of miWorkbench's LIVE registry (each miServer category registered on a real MCP server, as `server.py` does).

Cross-repo: skips loudly without the miWorkbench checkout; fails under `MISERVER_REQUIRE_CROSS_REPO_CHECKS=1`. The
recipes are `0xcc/handoff/046_recipe_for_miworkbench.md` (mount and read) and the "arming a watchlist in miServer"
section of `0xcc/reviews/047_controls_2026-12-10.md`; `0xcc/` is dev-internal, so a stripped checkout skips.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from tests.unit.test_mcp_contract_consistency import _all_registered_miserver_tools

ROOT = Path(__file__).resolve().parents[2]
TOOL = re.compile(r"\bmiserver_[a-z0-9_]+\b")
RECIPE_046 = ROOT / "0xcc" / "handoff" / "046_recipe_for_miworkbench.md"
RECORD_047 = ROOT / "0xcc" / "reviews" / "047_controls_2026-12-10.md"
HEADING_047 = "### Recipe for miWorkbench's Agent Operator Guide §5"


def _recipe_names() -> dict[str, set[str]]:
    if not RECIPE_046.is_file() or not RECORD_047.is_file():
        pytest.skip("0xcc/ is not in this checkout (dev-internal; the public mirror strips it)")
    text = RECORD_047.read_text(encoding="utf-8")
    start = text.index(HEADING_047)
    nxt = [i for i in (text.find("\n### ", start + 1), text.find("\n## ", start + 1)) if i != -1]
    section = text[start:min(nxt)] if nxt else text[start:]
    names_046 = set(TOOL.findall(RECIPE_046.read_text(encoding="utf-8"))) - {"miserver_jlens"}  # the category
    return {"046": names_046, "047": set(TOOL.findall(section))}


def test_the_recipes_name_only_live_tools():
    recipes = _recipe_names()
    assert len(recipes["046"]) >= 8 and len(recipes["047"]) >= 5, f"the recipe walk read too little: {recipes}"
    live = set(_all_registered_miserver_tools())
    missing = {k: sorted(v - live) for k, v in recipes.items() if v - live}
    assert not missing, f"recipe tools absent from miWorkbench's live registry: {missing}"


def test_every_published_hint_is_a_live_tool():
    """Each `miserver_*` hint is a relay in miWorkbench's live miServer categories. A hint without the prefix is one of
    miWorkbench's own tools (056 11.2: `start_barrier_acceptance`); the cross-repo job resolves EVERY name against
    miWorkbench's deployed server in `test_ui_mcp_parity_relays.py::test_every_published_hint_is_a_deployed_tool`."""
    hints = set(json.loads((ROOT / "docs" / "schemas" / "next-tool-hints.json").read_text())["next_tools"])
    assert len(hints) >= 36
    relays = {h for h in hints if h.startswith("miserver_")}
    live = set(_all_registered_miserver_tools())
    assert relays <= live, sorted(relays - live)

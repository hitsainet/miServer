"""The UI/MCP parity guard for miServer, miForge half: the hot-update protocol's INTERNAL callers (ENH-014 PW0,
miServer's share, train PW1-S-b; PW0 FPRD FR-13, FR-21; BRD D9).

Nine `/api/weights/*` routes are miForge's hot-update protocol under a trainer token: neither the admin UI nor an
agent calls them, so both sides are INTERNAL records naming miForge's client. Each is proven from miForge's own code
by AST (never a text search): the client's `OPS` table maps the op to the route, `WeightsClient.call` reads the table,
and miForge's hot-update code calls the op. Deleting the call site, or re-pointing the table entry, is a red.

Runs in `backend-tests.yml` job `adapter-manifest-sync` (miForge checked out, `MISERVER_REQUIRE_CROSS_REPO_CHECKS=1`,
pytest only: this file and what it imports are standard library). SKIPS LOUDLY without miForge, FAILS under the switch.
"""

from __future__ import annotations

import pytest

from tests.support.parity import backings, guard as g
from tests.support.parity.exemptions import EXEMPTIONS, HOT_UPDATE_OPS

FORGE = g.sibling("miForge")
RECORDS = [e for e in EXEMPTIONS if e.kind == "INTERNAL" and e.backing["repo"] == "miForge"]


@pytest.fixture(scope="module")
def forge():
    if not (FORGE / "backend" / "src" / "training" / "hotupdate").is_dir():
        reason = f"miForge is not checked out at {FORGE}; set MIFORGE_REPO"
        if g.require_cross_repo():
            pytest.fail(f"MISERVER_REQUIRE_CROSS_REPO_CHECKS=1 and the hot-update callers cannot be read: {reason}")
        pytest.skip(f"UNVERIFIED, not verified-clean: {reason}")
    return FORGE


def test_every_hot_update_route_has_both_records():
    assert sorted((e.path, e.side) for e in RECORDS) == sorted(
        (f"/api/weights/{op}", side) for op in HOT_UPDATE_OPS for side in ("ui", "mcp"))


@pytest.mark.parametrize("e", RECORDS, ids=lambda e: f"{e.path} {e.side}")
def test_internal_names_its_miforge_caller(e, forge):
    assert backings.check_internal(e, forge) == []

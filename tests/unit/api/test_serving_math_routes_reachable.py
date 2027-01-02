"""ENH-018 049 (FR-049.25, .26): both serving-math routes are in the LIVE app (its OpenAPI route table, never a scrape
of the router module), so deleting the `include_router` line fails here."""

from __future__ import annotations

from tests.support.parity.guard import live_routes

BOTH = {("GET", "/api/serving-math"), ("GET", "/api/serving-math/rerun")}


def test_the_live_app_serves_both_routes():
    from miserver.main import create_app

    routes = {r for r in live_routes(create_app()) if r[1].startswith("/api/serving-math")}
    assert routes == BOTH

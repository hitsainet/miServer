"""ENH-016 048 task 6.8 (FR-048.6, FR-048.20; NC M32): the six profile routes are in the LIVE app, the activate
route is gated by `jlens_intervention_activate` with its executor registered, and the action is in both
`APPROVAL_ACTIONS` and the database's `APPROVAL_ACTION_NAMES`.

The route table is the live app (`create_app()`, `register_routes`), never a scrape of the router module: removing a
route decorator or the router's `include_router` line turns these red. The describer's binding is proven by
behaviour in `tests/unit/api/test_jlens_profile_routes.py` (an agent's activation of a missing profile answers the
route's 404, never a pending 202). Each route's typed answer is read from the answers contract the validator holds
(the committed file), so it goes green only once the contract is regenerated with the routes.
"""

from __future__ import annotations

from tests.support.parity.guard import live_routes

SIX = {
    ("POST", "/api/jlens/profiles/import"),
    ("GET", "/api/jlens/profiles"),
    ("GET", "/api/jlens/profiles/{}"),
    ("POST", "/api/jlens/profiles/{}/activate"),
    ("POST", "/api/jlens/profiles/{}/deactivate"),
    ("POST", "/api/jlens/profiles/{}/scope"),
    ("PATCH", "/api/jlens/profiles/{}"),
    ("DELETE", "/api/jlens/profiles/{}"),
}
TYPED = {
    "POST /api/jlens/profiles/import": "JLensProfileDetail",
    "GET /api/jlens/profiles": "list_JLensProfileSummary__",
    "GET /api/jlens/profiles/{profile_id}": "JLensProfileDetail",
    "POST /api/jlens/profiles/{profile_id}/activate": "JLensProfileActivation",
    "POST /api/jlens/profiles/{profile_id}/deactivate": "JLensProfileDeactivation",
    "POST /api/jlens/profiles/{profile_id}/scope": "JLensProfileDetail",
    "PATCH /api/jlens/profiles/{profile_id}": "JLensProfileDetail",
    "DELETE /api/jlens/profiles/{profile_id}": "JLensProfileDeleted",
}
ACTIVATE = "miserver.api.routes.management.jlens.activate_profile"


def test_the_live_app_serves_every_profile_route():
    from miserver.main import create_app

    assert {r for r in live_routes(create_app()) if r[1].startswith("/api/jlens/profiles")} == SIX


def test_only_activate_is_gated_and_by_its_action():
    from miserver.main import create_app

    paths = create_app().openapi()["paths"]
    marked = {(m, p): op["x-approval-action"] for p, ops in paths.items() if p.startswith("/api/jlens/profiles")
              for m, op in ops.items() if isinstance(op, dict) and "x-approval-action" in op}
    assert marked == {("post", "/api/jlens/profiles/{profile_id}/activate"): "jlens_intervention_activate"}


def test_the_action_and_its_executor_are_registered():
    import miserver.main  # noqa: F401  (imports every router, so every executor registers)
    from miserver.api.approval_gate import APPROVAL_ACTIONS, EXECUTORS
    from miserver.db.models.approval import APPROVAL_ACTION_NAMES

    assert "jlens_intervention_activate" in APPROVAL_ACTIONS
    assert "jlens_intervention_activate" in APPROVAL_ACTION_NAMES
    profile_executors = {k: e.action for k, e in EXECUTORS.items() if e.action == "jlens_intervention_activate"}
    assert profile_executors == {ACTIVATE: "jlens_intervention_activate"}
    assert set(EXECUTORS[ACTIVATE].value_params) == {"profile_id", "body"}


def test_every_profile_route_has_its_typed_answer_and_activate_its_202():
    from tests.support.answer_validator import _contract

    doc = _contract()
    entries = {k: v for k, v in doc["responses"].items() if k.split(" ", 1)[1].startswith("/api/jlens/profiles")}
    assert {k: v["200"]["$ref"] for k, v in entries.items()} == {
        k: f"#/$defs/ApiResponse_{m}_" if not m.endswith("__") else f"#/$defs/ApiResponse_{m}" for k, m in TYPED.items()}
    assert {k for k, v in entries.items() if "202" in v} == {"POST /api/jlens/profiles/{profile_id}/activate"}
    assert entries["POST /api/jlens/profiles/{profile_id}/activate"]["202"]["$ref"] == (
        "#/$defs/ApiResponse_ApprovalPending_")

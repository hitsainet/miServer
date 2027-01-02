"""Every gated route declares the pending approval it answers an agent (044 FR-044.7, TD1).

`gated_responses(...)` (`approval_gate.py`) is the one place the pending 202 is declared. The guard reads the
LIVE gate table (`gated_routes(app)`): the set of operations whose 202 declares the pending answer must EQUAL
it, and the status each route passed must equal its own. Then each of the 12 routes is called twice through
the live app: as an agent (202, `X-miLLM-Approval: pending`, a body the validator accepts against the 202
entry) and as the operator (its own entry). The answer validator checks both bodies; the test asserts it saw
them, with the payload, so a validator that skipped gated endpoints would go red here.
"""

from __future__ import annotations

import re

import pytest
from fastapi import FastAPI
from fastapi.routing import APIRoute, iter_route_contexts
from jsonschema import Draft202012Validator

from miserver.api.approval_gate import APPROVAL_HEADER, gated_routes
from miserver.api.routes import register_routes
from tests.support import answer_validator
from tests.unit.api.test_approval_gate_coverage import (
    CALLS,
    GGUF_ACTIONS,
    RESIDENT_ACTIONS,
    prepare,
)
from tests.unit.approval_fixtures import AGENT, harness, make_gguf_model, make_model  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture


def _key(method: str, path: str) -> str:
    return f"{method} {re.sub(r'\{(\w+):\w+\}', r'{\1}', path)}"


@pytest.fixture(scope="module")
def app() -> FastAPI:
    app = FastAPI()
    register_routes(app)
    return app


def _pending_ref(app: FastAPI) -> str:
    """The component of the pending envelope, read off a route whose own status is not 202."""
    spec = app.openapi()
    ref = spec["paths"]["/api/models/{model_id}/unload"]["post"]["responses"]["202"]["content"][
        "application/json"
    ]["schema"]["$ref"]
    assert ref.endswith("ApiResponse_ApprovalPending_"), ref
    return ref


def _declares_pending(spec: dict, path: str, method: str, pending: str) -> bool:
    op = spec["paths"][path][method.lower()]
    schema = (
        op.get("responses", {})
        .get("202", {})
        .get("content", {})
        .get("application/json", {})
        .get("schema", {})
    )
    if schema.get("$ref") == pending:
        return True
    name = schema.get("$ref", "").removeprefix("#/components/schemas/")
    union = spec["components"]["schemas"].get(name, {})
    return pending in [m.get("$ref") for m in union.get("anyOf", [])]


def test_the_routes_declaring_the_pending_202_are_the_live_gated_set(app: FastAPI):
    spec = app.openapi()
    pending = _pending_ref(app)
    declaring = {
        _key(m.upper(), p)
        for p, ops in spec["paths"].items()
        for m in ops
        if _declares_pending(spec, p, m, pending)
    }
    gated = {_key(m, p) for m, p, _ in gated_routes(app)}
    # 10, the two deletes of ENH-014 PW1 (migration 044), the two J-Lens overrides (045), the J-Lens mount (046)
    assert len(gated) == 21  # 056 adds the barrier steer arm and disarm; 048 adds the profile activation; migration 050 the adapter apply and remove
    assert declaring == gated, {
        "undeclared": sorted(gated - declaring),
        "extra": sorted(declaring - gated),
    }


def test_each_route_passed_its_own_status(app: FastAPI):
    """A route whose own status is 202 gets the union; any other gets the plain pending 202."""
    spec = app.openapi()
    pending = _pending_ref(app)
    for ctx in iter_route_contexts(app.routes):
        if not isinstance(ctx.original_route, APIRoute):
            continue
        if not getattr(ctx.endpoint, "__miserver_approval_action__", None):
            continue
        path = re.sub(r"\{(\w+):\w+\}", r"{\1}", str(ctx.path))
        for method in ctx.methods or ():
            schema = spec["paths"][path][method.lower()]["responses"]["202"]["content"][
                "application/json"
            ]["schema"]
            own = ctx.original_route.status_code or 200
            if own == 202:
                assert schema["$ref"] != pending and _declares_pending(
                    spec, path, method, pending
                ), path
            else:
                assert schema["$ref"] == pending, (method, path, own)


#: The live gate table's routes, each with its call: (action, METHOD path) -> call(h, headers).
def _environment(method: str):
    def call(h, headers):
        if method == "PUT /api/environment":
            return h.client.put(
                "/api/environment",
                json={"values": {"TELEMETRY_TRACES_SAMPLER_RATIO": 0.5}, "reason": "pilot"},
                headers=headers,
            )
        # A delete needs an override to delete: the operator sets one first (not an agent: no row).
        set_first = h.client.put(
            "/api/environment/TELEMETRY_TRACES_SAMPLER_RATIO",
            json={"value": 0.5, "reason": "pilot"},
        )
        assert set_first.status_code == 200, set_first.text
        return h.client.delete(
            "/api/environment/TELEMETRY_TRACES_SAMPLER_RATIO",
            params={"reason": "pilot"},
            headers=headers,
        )

    return call


ROUTES = {
    "POST /api/models/{model_id}/load": ("model_load", CALLS["model_load"][0]),
    "POST /api/models/{model_id}/unload": ("model_unload", CALLS["model_unload"][0]),
    "DELETE /api/models/{model_id}": ("model_delete", CALLS["model_delete"][0]),
    "PUT /api/models/{model_id}/probe-limits": (
        "probe_limits_write",
        CALLS["probe_limits_write"][0],
    ),
    "POST /api/models/{model_id}/probe-capacity/measure": (
        "capacity_measure",
        CALLS["capacity_measure"][0],
    ),
    "POST /api/rule-sets/import": ("code_rule_import", CALLS["code_rule_import"][0]),
    "PUT /api/models/{model_id}/context-ceiling": (
        "model_context_write",
        CALLS["model_context_write"][0],
    ),
    "PUT /api/environment/{key}": ("telemetry_write", CALLS["telemetry_write"][0]),
    "PUT /api/environment": ("telemetry_write", _environment("PUT /api/environment")),
    "DELETE /api/environment/{key}": (
        "telemetry_write",
        _environment("DELETE /api/environment/{key}"),
    ),
    "DELETE /api/probes/sessions/{session_id}": (
        "probe_session_delete",
        CALLS["probe_session_delete"][0],
    ),
    "DELETE /v1/files/{file_id}": ("batch_output_delete", CALLS["batch_output_delete"][0]),
    "POST /api/jlens/lenses/{lens_id}/override": ("jlens_ungated_use", CALLS["jlens_ungated_use"][0]),
    "DELETE /api/jlens/lenses/{lens_id}/override/{use_class}": (
        "jlens_override_revoke",
        CALLS["jlens_override_revoke"][0],
    ),
    "POST /api/jlens/lenses/{lens_id}/mount": ("jlens_mount", CALLS["jlens_mount"][0]),
    # ENH-016 047 (review R047-11): the watchlist arm shares `jlens_ungated_use` with the override route.
    "POST /api/jlens/watchlists/{watchlist_id}/arm": ("jlens_ungated_use", lambda h, headers: _arm_watchlist(h, headers)),
    # ENH-016 048 (FR-048.6): the profile activation (migration 047's action).
    "POST /api/jlens/profiles/{profile_id}/activate": ("jlens_intervention_activate",
                                                        CALLS["jlens_intervention_activate"][0]),
    # Migration 050 (2026-12-23): the operator's adapter apply and remove.
    "POST /api/adapter/apply": ("adapter_apply", CALLS["adapter_apply"][0]),
    "POST /api/adapter/remove": ("adapter_remove", CALLS["adapter_remove"][0]),
    # 056 (ENH-019 D35): the barrier steering arm and disarm.
    "POST /api/probes/{probe_id}/steer": ("barrier_steer_arm", CALLS["barrier_steer_arm"][0]),
    "POST /api/probes/{probe_id}/steer/disarm": ("barrier_steer_disarm", CALLS["barrier_steer_disarm"][0]),
}
#: Gated routes whose OPERATOR call cannot answer 200/202 here: the watchlist arm runs its gates on a resident model
#: (`test_jlens_watch_arm_routes.py` covers the operator's arm and its answer).
OPERATOR_NEEDS_A_MODEL = {"POST /api/jlens/watchlists/{watchlist_id}/arm"}


def _arm_watchlist(h, headers):
    """Import a watchlist on the seeded NO-GO lens (no standing override), then arm it."""
    from tests.support.jlens_watch_fixtures import complete_entry
    from tests.unit.parity_wave1_fixtures import JLENS_ID
    from tests.unit.services.test_jlens_gate import lens_row

    entry = complete_entry()
    entry["scoring"]["lens"]["shipped_lens_sha256"] = lens_row("no_go", lens_id=JLENS_ID).lens_sha256
    imported = h.client.post("/api/jlens/watchlists/import", json=entry)
    assert imported.status_code == 200, imported.text
    return h.client.post(f"/api/jlens/watchlists/{imported.json()['data']['watchlist_id']}/arm", json={},
                         headers=headers)


def test_every_gated_route_has_a_call_here(app: FastAPI):
    assert set(ROUTES) == {_key(m, p) for m, p, _ in gated_routes(app)}


class _Seen:
    """Records what the answer validator checked (the payload and the count), around the real check."""

    def __init__(self, monkeypatch) -> None:
        self.calls: list[tuple[str, str, dict]] = []
        real = answer_validator.check_body

        def check_body(key, status, body):
            self.calls.append((key, str(status), body))
            return real(key, status, body)

        monkeypatch.setattr(answer_validator, "check_body", check_body)


async def _arrange(h, action: str) -> None:
    h.holder["row"] = await (make_gguf_model if action in GGUF_ACTIONS else make_model)(h.db)
    if action in RESIDENT_ACTIONS:
        h.make_resident(h.holder["row"])
    await prepare(h, action)


@pytest.mark.parametrize("key", sorted(ROUTES))
async def test_an_agent_call_answers_the_declared_pending_202(harness, monkeypatch, key):  # noqa: F811
    action, call = ROUTES[key]
    await _arrange(harness, action)
    seen = _Seen(monkeypatch)
    response = call(harness, AGENT)
    assert response.status_code == 202, response.text
    assert response.headers[APPROVAL_HEADER] == "pending"
    body = response.json()
    assert [c for c in seen.calls if c[0] == key] == [(key, "202", body)], seen.calls
    assert body["data"]["status"] == "pending" and body["data"]["action"] == action


@pytest.mark.parametrize("key", sorted(ROUTES))
async def test_the_operator_call_answers_its_own_entry(harness, monkeypatch, key):  # noqa: F811
    if key in OPERATOR_NEEDS_A_MODEL:
        pytest.skip("the operator's arm needs a resident model: test_jlens_watch_arm_routes.py")
    action, call = ROUTES[key]
    harness.holder["row"] = await (make_gguf_model if action in GGUF_ACTIONS else make_model)(
        harness.db
    )
    await prepare(harness, action)
    seen = _Seen(monkeypatch)
    response = call(harness, {})
    assert response.status_code in (200, 202), response.text
    assert APPROVAL_HEADER not in response.headers
    assert [(k, s) for k, s, _ in seen.calls if k == key] == [(key, str(response.status_code))]


def test_the_load_union_is_exclusive():
    """FR-044.7: each sampled 202 answer matches exactly ONE member of the load union (anyOf, told apart by
    the pending answer's required `approval_id` and `status: pending`, which `ModelStatus` never holds)."""
    contract = answer_validator._contract()
    entry = contract["responses"]["POST /api/models/{model_id}/load"]["202"]
    union = contract["$defs"][entry["$ref"].removeprefix("#/$defs/")]
    members = union["anyOf"]
    assert len(members) == 2
    registry = answer_validator._registry()
    validators = [
        Draft202012Validator(
            {"$ref": contract["$id"] + "#/$defs/" + m["$ref"].removeprefix("#/$defs/")},
            registry=registry,
        )
        for m in members
    ]
    pending = {
        "success": True,
        "error": None,
        "data": {
            "approval_id": "apr_" + "0" * 32,
            "status": "pending",
            "action": "model_load",
            "summary": {"Model": "x"},
            "request_digest": "sha256:" + "0" * 64,
            "expires_at": "2026-11-26T00:00:00+00:00",
            "hint": "h",
        },
    }
    matches = [not list(v.iter_errors(pending)) for v in validators]
    assert matches.count(True) == 1, matches

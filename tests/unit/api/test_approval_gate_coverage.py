"""ENH-008 L1, L2: every gated route, called by an agent, waits; called by the operator, runs.

The gated set is read from the LIVE app's OpenAPI (`x-approval-action`, published by
`mark_gated_routes` from the mounted route table) and must equal both the registered actions and
the CHECK constraint's list. Each row then calls its route through the live app:

* with `X-miLLM-Agent`: 202, `X-miLLM-Approval: pending`, exactly ONE stored row, and the work did
  NOT run (the service mock has 0 calls; nothing written to the database);
* without it: the route runs as before (the mock called once, with the request's arguments), and
  nothing is stored.

Controls (recorded in `0xcc/reviews/enh008_controls_2026-10-28.md`):
* delete one `@requires_approval_when_agent` line            -> `test_the_live_gated_set_*` red,
  and that route's `test_an_agent_call_waits_*` red (the work runs, 200, no row)
* `mark_gated_routes(app)` removed from `register_routes`     -> `test_the_live_gated_set_*` red
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from sqlalchemy import func, select

from miserver.api.approval_gate import APPROVAL_ACTIONS, APPROVAL_HEADER
from miserver.db.models.approval import APPROVAL_ACTION_NAMES
from miserver.db.models.probe_capacity import ModelProbeLimits
from miserver.db.models.rule_set import RuleSet
from miserver.rules import runner_contract as rc
from tests.support import rule_set_factory as rf
from tests.unit.api.test_rule_code_followup import code_document, envelope, rule_set_with_code
from tests.unit.approval_fixtures import (  # noqa: F401
    AGENT,
    harness,
    make_gguf_model,
    make_model,
    rows,
)
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.parity_wave1_fixtures import JLENS_ID, jlens_overrides, seed_jlens
from tests.unit.parity_wave1_fixtures import SESSION_ID, file_status, seed_batch_file, seed_session, session_counts

EXPECTED = {
    ("post", "/api/models/{model_id}/load"): "model_load",
    ("post", "/api/models/{model_id}/unload"): "model_unload",
    ("delete", "/api/models/{model_id}"): "model_delete",
    ("put", "/api/models/{model_id}/probe-limits"): "probe_limits_write",
    ("post", "/api/models/{model_id}/probe-capacity/measure"): "capacity_measure",
    ("post", "/api/rule-sets/import"): "code_rule_import",
    # ENH-006 D76: an agent's write that names a telemetry setting (the predicate; other keys run).
    ("put", "/api/environment"): "telemetry_write",
    ("put", "/api/environment/{key}"): "telemetry_write",
    ("delete", "/api/environment/{key}"): "telemetry_write",
    # Migration 042 (2026-11-21): a GGUF model's stored context ceiling.
    ("put", "/api/models/{model_id}/context-ceiling"): "model_context_write",
    # Migration 044 (ENH-014 PW1, BRD D7): deletes of recorded text; the file delete only for a result file.
    ("delete", "/api/probes/sessions/{session_id}"): "probe_session_delete",
    ("delete", "/v1/files/{file_id}"): "batch_output_delete",
    # Migration 045 (ENH-016 046): J-Lens overrides and their revocation.
    ("post", "/api/jlens/lenses/{lens_id}/override"): "jlens_ungated_use",
    ("delete", "/api/jlens/lenses/{lens_id}/override/{use_class}"): "jlens_override_revoke",
    # ENH-016 046 (FR-046.14): an agent's mount waits; the operator's runs at once.
    ("post", "/api/jlens/lenses/{lens_id}/mount"): "jlens_mount",
    # ENH-016 047 (FR-047.6): an agent's arm on a blocking lens with no standing watch override waits.
    ("post", "/api/jlens/watchlists/{watchlist_id}/arm"): "jlens_ungated_use",
    # ENH-016 048 (FR-048.6): an agent's profile activation waits (migration 047's action).
    ("post", "/api/jlens/profiles/{profile_id}/activate"): "jlens_intervention_activate",
    # Migration 050 (2026-12-23): the operator's adapter apply and remove (no weights token).
    ("post", "/api/adapter/apply"): "adapter_apply",
    ("post", "/api/adapter/remove"): "adapter_remove",
    # 056 (ENH-019 D35): arming a barrier to steer, and an agent's disarm, decided one by one.
    ("post", "/api/probes/{probe_id}/steer"): "barrier_steer_arm",
    ("post", "/api/probes/{probe_id}/steer/disarm"): "barrier_steer_disarm",
}
#: The actions whose OPERATOR call records its own decided approval (PD-046-T7): a J-Lens override names a real
#: `apr_` id whoever granted it.
SELF_RECORDED = {"jlens_ungated_use", "jlens_override_revoke"}
#: The actions whose route needs a GGUF row (a ceiling on a transformers row is refused, 422).
GGUF_ACTIONS = {"model_context_write"}
#: The actions refused at filing unless the row is the resident model (2026-11-21: an unload or a
#: capacity measurement of a model that is not loaded could only fail).
RESIDENT_ACTIONS = {"model_unload", "capacity_measure", "adapter_apply", "adapter_remove"}
ACTIONS = sorted(set(EXPECTED.values()) | {"guard_setting_write"})  # 055 D36: an `x-approval-also` action


def _code_body() -> bytes:
    code = code_document()
    return envelope(rule_set_with_code("enh008-gate", code), code)


async def _limits(h) -> int:
    async with h.db() as session:
        return (await session.execute(
            select(func.count()).select_from(ModelProbeLimits))).scalar_one()


async def _env_overrides(h) -> int:
    from miserver.db.models.env_override import EnvOverride

    async with h.db() as session:
        return (await session.execute(select(func.count()).select_from(EnvOverride))).scalar_one()


async def _rule_sets(h) -> int:
    async with h.db() as session:
        return (await session.execute(select(func.count()).select_from(RuleSet))).scalar_one()


#: action -> (call(h, headers) -> response, ran(h) -> number of times the work ran)
def _calls() -> dict[str, tuple[Callable[..., Any], Callable[..., Any]]]:
    def load(h, headers):
        return h.client.post(f"/api/models/{h.holder['row'].id}/load", json={"gpu": "auto"},
                             headers=headers)

    def unload(h, headers):
        return h.client.post(f"/api/models/{h.holder['row'].id}/unload", headers=headers)

    def delete(h, headers):
        return h.client.delete(f"/api/models/{h.holder['row'].id}", headers=headers)

    def limits(h, headers):
        return h.client.put(f"/api/models/{h.holder['row'].id}/probe-limits",
                            json={"max_behaviours": 3, "reason": "pilot"}, headers=headers)

    def measure(h, headers):
        return h.client.post(f"/api/models/{h.holder['row'].id}/probe-capacity/measure",
                             headers=headers)

    def code_import(h, headers):
        return h.client.post("/api/rule-sets/import", content=_code_body(),
                             headers={**headers, "content-type": "application/json"})

    def telemetry(h, headers):
        return h.client.put("/api/environment/TELEMETRY_TRACES_SAMPLER_RATIO",
                            json={"value": 0.5, "reason": "pilot"}, headers=headers)

    def guard(h, headers):
        # 055 D36: a guard setting on the same route waits as its own action (`x-approval-also`).
        return h.client.put("/api/environment/PROBE_HEAD_MAX_BYTES",
                            json={"value": 16 * 1024 * 1024, "reason": "pilot"}, headers=headers)

    def context(h, headers):
        return h.client.put(f"/api/models/{h.holder['row'].id}/context-ceiling",
                            json={"context_ceiling": "max"}, headers=headers)

    def session_delete(h, headers):
        return h.client.delete(f"/api/probes/sessions/{SESSION_ID}", params={"events": "delete"},
                               headers=headers)

    async def session_gone(h) -> int:
        return 1 if await session_counts(h.db) == (0, 0, 0) else 0

    def output_delete(h, headers):
        return h.client.delete(f"/v1/files/{h.holder['file_id']}", headers=headers)

    async def output_gone(h) -> int:
        deleted = await file_status(h, h.holder["file_id"]) == "deleted"
        return 1 if deleted and not h.holder["file_path"].exists() else 0

    def override(h, headers):
        return h.client.post(f"/api/jlens/lenses/{JLENS_ID}/override",
                             json={"use_class": "watch", "reason": "pilot"}, headers=headers)

    def revoke(h, headers):
        return h.client.delete(f"/api/jlens/lenses/{JLENS_ID}/override/watch", headers=headers)

    def mount(h, headers):
        return h.client.post(f"/api/jlens/lenses/{JLENS_ID}/mount", json={"place_all": True}, headers=headers)

    async def n(mock) -> int:
        return mock.await_count

    async def mounted(h) -> int:
        """The mount ran, and with the route's payload: the lens id and `place_all` (a count alone passes a call
        that sent the wrong arguments)."""
        mock = h.holder["mount"]
        for call in mock.await_args_list:
            assert call.args[2] == JLENS_ID and call.kwargs == {"place_all": True}, call
        return mock.await_count

    def activate(h, headers):
        return h.client.post(f"/api/jlens/profiles/{PROFILE_ID}/activate",
                             json={"acknowledge_layer_budget": True, "reason": "demo"}, headers=headers)

    async def activated(h) -> int:
        """The activation ran with the route's payload (a count alone passes a call with the wrong arguments)."""
        mock = h.holder["activate"]
        for call in mock.await_args_list:
            assert call.args[2] == PROFILE_ID, call
            assert call.kwargs["acknowledge_layer_budget"] is True and call.kwargs["reason"] == "demo", call
        return mock.await_count

    def adapter_apply(h, headers):
        return h.client.post("/api/adapter/apply", json={"path": ADAPTER_REL}, headers=headers)

    async def adapter_applied(h) -> int:
        """The load ran with the route's path and an operator identity (payload, not only a count)."""
        mock = h.holder["adapter_load"]
        for call in mock.await_args_list:
            assert call.args[0].role == "operator" and call.args[1] == ADAPTER_REL, call
        return mock.await_count

    def adapter_remove(h, headers):
        return h.client.post("/api/adapter/remove", headers=headers)

    async def adapter_removed(h) -> int:
        mock = h.holder["adapter_unload"]
        for call in mock.await_args_list:
            assert call.args[0].role == "operator", call
        return mock.await_count

    def steer_arm(h, headers):
        body = {"alpha": 0.5} if headers else {"alpha": 0.5, "confirm_token": BARRIER_TOKEN}
        return h.client.post(f"/api/probes/{BARRIER_ID}/steer", json=body, headers=headers)

    async def steer_armed(h) -> int:
        """The arm ran with the route's probe, alpha and the operator as the arming actor (payload and count)."""
        mock = h.holder["barrier_arm"]
        for call in mock.await_args_list:
            assert call.args[1:3] == (BARRIER_ID, 0.5) and call.kwargs["by"] == "operator", call
        return mock.await_count

    def steer_disarm(h, headers):
        return h.client.post(f"/api/probes/{BARRIER_ID}/steer/disarm", headers=headers)

    async def steer_disarmed(h) -> int:
        mock = h.holder["barrier_disarm"]
        for call in mock.await_args_list:
            assert call.args[1:] == (BARRIER_ID, "operator"), call
        return mock.await_count

    return {
        "barrier_steer_arm": (steer_arm, steer_armed),
        "barrier_steer_disarm": (steer_disarm, steer_disarmed),
        "adapter_apply": (adapter_apply, adapter_applied),
        "adapter_remove": (adapter_remove, adapter_removed),
        "jlens_intervention_activate": (activate, activated),
        "model_load": (load, lambda h: n(h.service.load_model)),
        "model_unload": (unload, lambda h: n(h.service.unload_model)),
        "model_delete": (delete, lambda h: n(h.service.delete_model)),
        "probe_limits_write": (limits, _limits),
        "capacity_measure": (measure, lambda h: n(h.measure)),
        "code_rule_import": (code_import, _rule_sets),
        "telemetry_write": (telemetry, _env_overrides),
        "guard_setting_write": (guard, _env_overrides),
        "model_context_write": (context, lambda h: n(h.service.set_context_ceiling)),
        "probe_session_delete": (session_delete, session_gone),
        "batch_output_delete": (output_delete, output_gone),
        "jlens_ungated_use": (override, lambda h: jlens_overrides(h.db, ended=False)),
        "jlens_override_revoke": (revoke, lambda h: jlens_overrides(h.db, ended=True)),
        "jlens_mount": (mount, mounted),
    }


BARRIER_ID = "pr_barrier0001"
BARRIER_TOKEN = "c" * 32


async def _seed_barrier(h) -> None:
    """A steerable barrier probe; the arming service's gates, preview, arm and disarm replaced by recorders (the
    gate walk and the install are `test_barrier_steer_arming.py`'s; here only the approval wiring is under test)."""
    from contextlib import asynccontextmanager
    from unittest.mock import AsyncMock

    from miserver.services import barrier_steer_arming as arming
    from tests.unit.barrier_steer_fixtures import make_probe

    await make_probe(h.db, BARRIER_ID)

    class _Admission:
        @asynccontextmanager
        async def hold_admission(self):
            yield

    async def _check(session, probe_id, alpha=None):
        return {"probe_id": probe_id, "alpha": alpha}

    async def _facts(session, plan):
        return {"probe": {"id": plan["probe_id"]}, "alpha": plan["alpha"]}

    async def _preview(session, probe_id, alpha=None):
        return {"refusal": None, "confirm_token": BARRIER_TOKEN}

    h.holder["barrier_arm"] = AsyncMock(return_value={
        "probe_id": BARRIER_ID, "state": "armed", "layer": 2, "alpha": 0.5, "merge_rule": "max",
        "alpha_composed": 0.5, "changed": True, "decided_by": "operator"})
    h.holder["barrier_disarm"] = AsyncMock(return_value={
        "probe_id": BARRIER_ID, "changed": True, "state": "disarmed", "reason": "operator"})
    for name, value in (("check", _check), ("facts", _facts), ("preview", _preview),
                        ("arm", h.holder["barrier_arm"]), ("disarm", h.holder["barrier_disarm"]),
                        ("_inference", lambda: _Admission()), ("_row", AsyncMock(return_value=None))):
        h.monkeypatch.setattr(arming, name, value)


CALLS = _calls()


async def _seed_result_file(h) -> None:
    await seed_batch_file(h, "batch_output")


async def _seed_mountable(h) -> None:
    """A lens row, and `jlens_mount.mount` replaced by a recorder answering that row: the real mount needs a
    resident model and a fitted file, which `test_jlens_mount_routes.py` provides; here only the gate is tested."""
    from unittest.mock import AsyncMock

    from miserver.services import jlens_mount, jlens_store

    await seed_jlens(h.db)

    async def answer(session, inference, lens_id, *, place_all=False):
        return await jlens_store.get_row(session, lens_id)

    h.holder["mount"] = AsyncMock(side_effect=answer)
    h.monkeypatch.setattr(jlens_mount, "mount", h.holder["mount"])


PROFILE_ID = "jp_0123456789ab"


async def _seed_activatable(h) -> None:
    """048: the profile service replaced by recorders (a profile row, facts that pass every refusal, and an
    activation answering a valid `JLensProfileActivation`): the real pipeline needs a resident model and a mounted
    lens, which `test_jlens_profile_activation.py` provides; here only the gate is tested."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock

    from miserver.services import jlens_profile_service as svc

    row = SimpleNamespace(id=PROFILE_ID, name="swap-demo", lens_id="jl_fixture", lens_sha256="ab" * 32,
                          primitive="coordinate_swap", layers=[1, 2], evidence={}, direction_check="pass")

    async def get(session, profile_id):
        return row

    async def gather(session, r, *, acknowledged=False):
        return {}

    def check(facts):
        return {"budget": {"requested": 2, "budget": 1, "acknowledged": True}, "lens_gate": "go",
                "ungated_override": False, "override_approval_id": None, "layers": [1, 2], "identity": "match"}

    answer = {"profile_id": PROFILE_ID, "active": True, "layers": [1, 2], "primitive": "coordinate_swap",
              "lens_gate": "go", "ungated_override": False, "override_approval_id": None, "identity_check": "match",
              "budget": {"requested": 2, "budget": 1, "acknowledged": True}, "claims": [1, 2],
              "direction_check": "pass", "applied_epoch": None, "already_active": False}
    h.holder["activate"] = AsyncMock(return_value=answer)
    for name, value in (("get", get), ("gather_facts", gather), ("check_activation", check),
                        ("activate", h.holder["activate"])):
        h.monkeypatch.setattr(svc, name, value)


ADAPTER_REL = "run/adapters/step-000050"


def _seed_adapter(applied: bool):
    """050: the adapter service replaced by recorders over a real directory (the describer resolves the path in
    the service's roots); `test_operator_adapter_routes.py` runs the real service over a real tiny model."""

    async def seed(h) -> None:
        import tempfile
        from pathlib import Path
        from types import SimpleNamespace
        from unittest.mock import AsyncMock

        from miserver.services import adapter_service
        from miserver.services.adapter_artifact import ADAPTER_FILES

        root = Path(tempfile.mkdtemp(prefix="adapter-gate-"))
        (root / ADAPTER_REL).mkdir(parents=True)
        for name in ADAPTER_FILES:
            (root / ADAPTER_REL / name).write_bytes(b"")
        info = {"name": "base:run:adapter-50", "manifest_sha256": "ab" * 32}
        h.holder["adapter_load"] = AsyncMock(return_value={
            "adapter": {**info, "weights_sha256": "cd" * 32, "base": {"name": "base"}, "rank": 8, "alpha": 16.0,
                        "scaling": 2.0, "target_count": 4},
            "resolved_model_name": info["name"], "held_ms": 1.0})
        h.holder["adapter_unload"] = AsyncMock(return_value={"unloaded": info, "resolved_model_name": "base",
                                                             "held_ms": 1.0})
        stub = SimpleNamespace(load=h.holder["adapter_load"], unload=h.holder["adapter_unload"],
                               roots=lambda: [("primary", str(root))],
                               resident_base_for=AsyncMock(return_value=None))
        current = SimpleNamespace(name=info["name"], root_relative=ADAPTER_REL, base_name="base") if applied else None
        h.monkeypatch.setattr(adapter_service, "_service", stub)
        h.monkeypatch.setattr(adapter_service, "get_adapter_state", lambda: SimpleNamespace(current=current))

    return seed


#: action -> what its route needs before the call (ENH-014 PW1): a session to delete, a result file to delete.
PREPARE: dict[str, Callable[..., Any]] = {
    "probe_session_delete": lambda h: seed_session(h.db),
    "batch_output_delete": _seed_result_file,
    "jlens_ungated_use": lambda h: seed_jlens(h.db),
    "jlens_override_revoke": lambda h: seed_jlens(h.db, standing=True),
    "jlens_mount": _seed_mountable,
    "jlens_intervention_activate": _seed_activatable,
    "adapter_apply": _seed_adapter(applied=False),
    "adapter_remove": _seed_adapter(applied=True),
    "barrier_steer_arm": _seed_barrier,
    "barrier_steer_disarm": _seed_barrier,
}


async def prepare(h, action: str) -> None:
    if action in PREPARE:
        await PREPARE[action](h)


async def test_the_live_gated_set_is_the_registered_set(harness):  # noqa: F811
    spec = harness.app.openapi()
    live = {(method, path): op["x-approval-action"]
            for path, ops in spec["paths"].items() for method, op in ops.items()
            if isinstance(op, dict) and "x-approval-action" in op}
    assert live == EXPECTED
    # 055 D36: a route's further actions are published as `x-approval-also`.
    also = {a["action"] for ops in spec["paths"].values() for op in ops.values()
            if isinstance(op, dict) for a in op.get("x-approval-also", [])}
    assert also == {"guard_setting_write"}
    assert set(live.values()) | also == set(APPROVAL_ACTIONS) == set(APPROVAL_ACTION_NAMES)
    assert set(CALLS) == set(APPROVAL_ACTIONS), "every action has a call below"


@pytest.mark.parametrize("action", ACTIONS)
async def test_an_agent_call_waits_and_does_not_run(harness, action):  # noqa: F811
    h = harness
    h.holder["row"] = await (make_gguf_model if action in GGUF_ACTIONS else make_model)(h.db)
    if action in RESIDENT_ACTIONS:
        h.make_resident(h.holder["row"])
    await prepare(h, action)
    call, ran = CALLS[action]
    response = call(h, AGENT)
    assert response.status_code == 202, response.text
    assert response.headers[APPROVAL_HEADER] == "pending"
    data = response.json()["data"]
    assert data["status"] == "pending" and data["action"] == action
    assert data["approval_id"].startswith("apr_")
    assert data["request_digest"].startswith("sha256:")
    assert data["hint"] == "Waiting for the operator to approve this in miServer's Approvals page."
    (stored,) = await rows(h.db)
    assert (stored.id, stored.action, stored.status, stored.requested_by) == (
        data["approval_id"], action, "pending", "agent:test-bot")
    assert await ran(h) == 0, "an agent's gated call must not run before it is approved"


@pytest.mark.parametrize("action", ACTIONS)
async def test_the_operator_call_runs_unchanged(harness, action):  # noqa: F811
    h = harness
    h.holder["row"] = await (make_gguf_model if action in GGUF_ACTIONS else make_model)(h.db)
    await prepare(h, action)
    call, ran = CALLS[action]
    response = call(h, {})
    assert response.status_code in (200, 202), response.text
    assert APPROVAL_HEADER not in response.headers
    if action in SELF_RECORDED:
        (own,) = await rows(h.db)
        assert (own.action, own.status, own.requested_by, own.decided_by) == (action, "executed", "operator",
                                                                               "operator")
    else:
        assert await rows(h.db) == []
    assert await ran(h) == 1


async def test_the_operator_load_passes_its_arguments_through(harness):  # noqa: F811
    h = harness
    h.holder["row"] = row = await make_model(h.db)
    h.client.post(f"/api/models/{row.id}/load", json={"gpu": "all"},
                  headers={"X-miLLM-Lease": "lease-op"})
    h.service.load_model.assert_awaited_once_with(
        row.id, gpu="all", lease_id="lease-op", context_ceiling=None)


@pytest.mark.parametrize("value", ["", "mcp", "agent:", "  agent:x  ", "agent:" + "y" * 200])
async def test_any_agent_header_value_gates(harness, value):  # noqa: F811
    """Fail closed: whatever the header says, the call is an agent's; the name is a label."""
    h = harness
    h.holder["row"] = await make_model(h.db)
    h.make_resident(h.holder["row"])
    response = h.client.post(f"/api/models/{h.holder['row'].id}/unload",
                             headers={"X-miLLM-Agent": value})
    assert response.status_code == 202, response.text
    (stored,) = await rows(h.db)
    assert stored.requested_by.startswith("agent") and len(stored.requested_by) <= 64
    assert h.service.unload_model.await_count == 0


async def test_an_unknown_model_is_refused_before_anything_is_stored(harness):  # noqa: F811
    h = harness
    response = h.client.post("/api/models/999/load", headers=AGENT)
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "MODEL_NOT_FOUND"
    assert await rows(h.db) == []


async def test_the_actions_route_lists_what_the_live_app_gates(harness):  # noqa: F811
    data = harness.client.get("/api/approvals/actions").json()["data"]
    listed = {a["action"]: a for a in data["actions"]}
    assert set(listed) == set(APPROVAL_ACTIONS)
    assert listed["model_load"]["routes"] == ["POST /api/models/{model_id}/load"]
    assert listed["model_delete"]["label"] == "Delete a model from miServer"


async def test_the_code_rule_card_carries_the_full_source(harness):  # noqa: F811
    h = harness
    code = code_document()
    response = h.client.post("/api/rule-sets/import", content=_code_body(),
                             headers={**AGENT, "content-type": "application/json"})
    summary = response.json()["data"]["summary"]
    (module,) = summary["code_modules"]
    assert module["code_sha256"] == rc.code_sha256(code)
    assert module["source"] == code["source"]
    assert module["functions"] == sorted(f["name"] for f in code["functions"])
    assert module["runner_contract"] == rc.contract_format()
    assert summary["Revocation"] == "miServer asks for each import; there is no revoked state here."
    assert "passed" in summary["Cases"]
    # the declarative document of a plain set never asks (L7 has the rest)
    plain = h.client.post("/api/rule-sets/import", content=json.dumps(rf.document("enh008-p")),
                          headers={**AGENT, "content-type": "application/json"})
    assert plain.status_code == 200, plain.text

"""ENH-014 PW1 DEF-5: five routes record WHO called them (train PW1-S), through the live app.

A behaviour's verdict attach and detach, its rule-signal set and clear, and a rule-set delete passed `by="operator"`
for every caller, so the attachment history named the operator for an agent's change. Each route now passes
`approval_gate.actor_label(request)`: `agent:<name>` (or `agent`) for an agent's call, `operator` otherwise.

The store functions behind the routes are replaced by recorders (payload and call count asserted); what they do with
`by` is their own tested behaviour (039's history tests).
"""

from __future__ import annotations

from typing import Any

import pytest
from fastapi.testclient import TestClient

from miserver.main import create_app
from miserver.services import behaviour_verdict_store, rule_set_service
from tests.support import answer_validator

RULE_SET_ID = "rs_" + "a" * 12


def _record(monkeypatch, module, name: str, calls: list[dict[str, Any]]) -> None:
    async def recorder(*args, **kwargs):
        calls.append({"fn": name, "by": kwargs.get("by"), "reason": kwargs.get("reason")})
        return {}

    monkeypatch.setattr(module, name, recorder)


#: (method, path, body or None, query, module, function)
ROUTES = [
    ("PUT", "/api/probes/behaviours/pii/verdict", {"definition": {"kind": "x"}, "reason": "r"}, {},
     behaviour_verdict_store, "attach"),
    ("DELETE", "/api/probes/behaviours/pii/verdict", None, {"reason": "r"}, behaviour_verdict_store, "clear"),
    ("PUT", "/api/probes/behaviours/pii/rule-signals", {"rule_set_ids": [RULE_SET_ID], "reason": "r"}, {},
     rule_set_service, "set_attachment"),
    ("DELETE", "/api/probes/behaviours/pii/rule-signals", None, {"reason": "r"}, rule_set_service,
     "clear_attachment"),
    ("DELETE", f"/api/rule-sets/{RULE_SET_ID}", None, {"reason": "r"}, rule_set_service, "delete_rule_set"),
]


@pytest.mark.parametrize(("method", "path", "body", "query", "module", "fn"), ROUTES,
                         ids=[f"{r[0]} {r[1]}" for r in ROUTES])
@pytest.mark.parametrize(("headers", "want"), [
    ({"X-miLLM-Agent": "agent:test-bot"}, "agent:test-bot"),
    ({"X-miLLM-Agent": ""}, "agent"),
    ({}, "operator"),
])
def test_the_route_records_its_caller(monkeypatch, method, path, body, query, module, fn, headers, want):
    calls: list[dict[str, Any]] = []
    _record(monkeypatch, module, fn, calls)
    # The recorder's `{}` is not an answer miServer sends, so the session's answer validator is not asked about it
    # (the routes' real answers are checked by their own tests and by `test_relayed_routes_answer.py`).
    monkeypatch.setattr(answer_validator, "check_body", lambda *a, **k: None)
    client = TestClient(create_app())
    r = client.request(method, path, json=body, params=query, headers=headers)
    assert r.status_code == 200, r.text
    assert calls == [{"fn": fn, "by": want, "reason": "r"}]

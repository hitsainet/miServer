"""ENH-014 PW1 DEF-1 (FPRD FR-10, Q-D1): `POST /api/monitoring/configure` changes only the fields the request names.

Before PW1 the request model defaulted every field (`enabled` true, `features` null, `history_size` 100) and the
service stored `features` whatever it was given, so the admin UI's top-K control (which sends `{top_k}` alone) turned
monitoring on, dropped the feature selection and resized the history. The route now passes only
`request.model_fields_set`; an explicit `"features": null` still means every feature.

Through the live app, with a real `MonitoringService` over a recorded SAE side (`enable_monitoring` is the SAE hook).
Also Q-E1's twin: the deprecated alias `POST /api/saes/monitoring` and the route reach the SAME
`MonitoringService.configure`, once each, and the alias is marked deprecated in the OpenAPI document.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from miserver.api.dependencies import get_monitoring_service
from miserver.main import create_app
from miserver.services.monitoring_service import MonitoringService


@pytest.fixture
def setup():
    state = SimpleNamespace(monitoring_enabled=False)
    sae = MagicMock()
    sae.get_attachment_status.side_effect = lambda: SimpleNamespace(
        is_attached=True, sae_id="sae-x", monitoring_enabled=state.monitoring_enabled)

    def enable(enabled, features):
        state.monitoring_enabled = enabled

    sae.enable_monitoring.side_effect = enable
    service = MonitoringService(sae_service=sae, emitter=MagicMock(), history_size=300, throttle_ms=0)
    service._monitored_features = [1, 2]
    app = create_app()
    app.dependency_overrides[get_monitoring_service] = lambda: service
    return SimpleNamespace(client=TestClient(app), service=service, sae=sae, state=state, app=app)


def _state(s) -> dict:
    r = s.client.get("/api/monitoring")
    assert r.status_code == 200, r.text
    return r.json()["data"]


def test_naming_only_top_k_changes_only_top_k(setup):
    r = setup.client.post("/api/monitoring/configure", json={"top_k": 25})
    assert r.status_code == 200, r.text
    data = _state(setup)
    assert data["top_k"] == 25
    assert data["enabled"] is False, "top-K must not turn monitoring on"
    assert data["monitored_features"] == [1, 2], "top-K must not drop the feature selection"
    assert data["history_size"] == 300, "top-K must not resize the history"
    assert setup.sae.enable_monitoring.call_count == 0


def test_naming_only_features_changes_only_features(setup):
    r = setup.client.post("/api/monitoring/configure", json={"features": [7]})
    assert r.status_code == 200, r.text
    data = _state(setup)
    assert data["monitored_features"] == [7]
    assert data["enabled"] is False and data["history_size"] == 300
    setup.sae.enable_monitoring.assert_called_once_with(False, [7])


def test_an_explicit_null_still_means_every_feature(setup):
    setup.client.post("/api/monitoring/configure", json={"features": None})
    assert _state(setup)["monitored_features"] is None


def test_naming_only_history_size_changes_only_history_size(setup):
    setup.client.post("/api/monitoring/configure", json={"history_size": 40})
    data = _state(setup)
    assert data["history_size"] == 40 and data["monitored_features"] == [1, 2] and data["enabled"] is False


def test_naming_enabled_turns_it_on_and_keeps_the_rest(setup):
    setup.client.post("/api/monitoring/configure", json={"enabled": True})
    data = _state(setup)
    assert data["enabled"] is True and data["monitored_features"] == [1, 2] and data["history_size"] == 300


def test_both_routes_reach_the_same_configure_once_each(setup, monkeypatch):
    calls: list[dict] = []
    monkeypatch.setattr(setup.service, "configure", lambda **kw: calls.append(kw))
    a = setup.client.post("/api/monitoring/configure", json={"enabled": True, "features": [3]})
    b = setup.client.post("/api/saes/monitoring", json={"enabled": True, "features": [3]})
    assert a.status_code == 200 and b.status_code == 200, (a.text, b.text)
    assert calls == [{"enabled": True, "features": [3]}, {"enabled": True, "features": [3]}]


def test_the_alias_is_deprecated_and_the_route_is_not(setup):
    paths = setup.app.openapi()["paths"]
    assert paths["/api/saes/monitoring"]["post"].get("deprecated") is True
    assert not paths["/api/monitoring/configure"]["post"].get("deprecated")

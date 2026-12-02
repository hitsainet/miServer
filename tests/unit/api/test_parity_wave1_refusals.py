"""ENH-014 PW1's agent refusals in code (train PW1-S; BRD D1; FPRD FR-19, FR-21, FR-23), through the REAL app.

- FR-19: `PUT` and `DELETE /api/settings/hf-token` refuse an agent (403 `settings_operator_only`) before anything is
  read or stored, whatever the agent header says (a name, an empty value, a malformed one). The operator's calls are
  unchanged.
- FR-21: the four download and preview routes refuse an agent's body carrying `hf_token`, and the token test refuses
  one carrying `token` (403 `hf_token_from_agent`); the service behind each route is a recorder that must NOT be called
  (so no Hub call is made). The same body without the agent header is accepted, and an agent's body without a token
  runs.
- FR-23: an agent's write naming any operator-only setting is refused on all three environment routes and the stored
  value is unchanged; the operator's write of the same key applies; an agent's write of an ordinary key applies; and a
  save mixing a telemetry key with an operator-only key is refused at once, never filed as an approval.

Controls (train PW1-S record): each refusal line removed in turn turns its cases red; a key removed from
`AGENT_REFUSED_KEYS` turns that key's cases red.
"""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from sqlalchemy import func, select

from miserver.core.config import settings
from miserver.db.models.approval import ApprovalRequest
from miserver.db.models.env_override import EnvOverride
from miserver.services import hf_token
from miserver.services import runtime_settings as rs
from tests.unit.batch_fixtures import app_with_db, batch_db, client_for  # noqa: F401
from tests.unit.services.test_runtime_settings import VALID_VALUES

AGENT_HEADERS = [{"X-miLLM-Agent": "agent:test-bot"}, {"X-miLLM-Agent": ""}, {"X-miLLM-Agent": "  \x7f!!"}]
TOKEN = "hf_FAKEpw1s0000000000000000000000000tok1"
KEY = "fake-settings-key-" + "0" * 30


@pytest.fixture(autouse=True)
def _settings_key(monkeypatch):
    from miserver.core import secret_box

    monkeypatch.setenv(secret_box.KEY_ENV, KEY)
    monkeypatch.setattr(settings, "HF_TOKEN", None)
    monkeypatch.delenv("HF_TOKEN", raising=False)


def _refused(response, code: str) -> None:
    assert response.status_code == 403, response.text
    assert response.json()["error"]["code"] == code, response.text


# ── FR-19: saving and clearing the HF token are the operator's ─────────────────────────────────────────────────


@pytest.mark.parametrize("headers", AGENT_HEADERS)
async def test_an_agent_cannot_save_the_token(batch_db, headers):  # noqa: F811
    async with client_for(app_with_db(batch_db)) as c:
        r = await c.put("/api/settings/hf-token", json={"token": TOKEN}, headers=headers)
        _refused(r, "settings_operator_only")
        assert TOKEN not in r.text
        status = (await c.get("/api/settings/hf-token")).json()["data"]
    assert status["stored"] is False, status


@pytest.mark.parametrize("headers", AGENT_HEADERS)
async def test_an_agent_cannot_clear_the_token(batch_db, headers):  # noqa: F811
    async with client_for(app_with_db(batch_db)) as c:
        saved = await c.put("/api/settings/hf-token", json={"token": TOKEN})
        assert saved.status_code == 200, saved.text
        _refused(await c.delete("/api/settings/hf-token", headers=headers), "settings_operator_only")
        status = (await c.get("/api/settings/hf-token")).json()["data"]
    assert status["stored"] is True, status


async def test_the_operator_saves_and_clears_as_before(batch_db):  # noqa: F811
    async with client_for(app_with_db(batch_db)) as c:
        assert (await c.put("/api/settings/hf-token", json={"token": TOKEN})).json()["data"]["stored"] is True
        assert (await c.delete("/api/settings/hf-token")).json()["data"]["stored"] is False


# ── FR-21: no token reaches miServer from an agent ────────────────────────────────────────────────────────────


def _recorders() -> tuple[Any, Any]:
    """A model service and an SAE service whose download and preview record calls (the Hub boundary)."""
    from miserver.api.schemas.sae import PreviewSAEResponse

    models = MagicMock()
    models.download_model = AsyncMock(side_effect=RuntimeError("recorded: no Hub call in this test"))
    models.preview_model = AsyncMock(return_value={"name": "m", "params": ""})
    saes = MagicMock()
    saes.start_download = AsyncMock(return_value=MagicMock(sae_id="sae_x", status="downloading", message="m"))
    saes.preview_repository = AsyncMock(return_value=PreviewSAEResponse(
        repository_id="org/sae", revision="main", files=[], total_files=0))
    return models, saes


#: (route, body with the token, the recorder attribute the route calls, the token's field name)
TOKEN_ROUTES = [
    ("/api/models", {"source": "huggingface", "repo_id": "org/model", "quantization": "FP16"}, ("m", "download_model")),
    ("/api/models/preview", {"repo_id": "org/model"}, ("m", "preview_model")),
    ("/api/saes/download", {"repository_id": "org/sae"}, ("s", "start_download")),
    ("/api/saes/preview", {"repository_id": "org/sae"}, ("s", "preview_repository")),
]


def _app(batch_db, models, saes):  # noqa: F811
    from miserver.api.dependencies import get_model_service, get_sae_service

    return app_with_db(batch_db, {get_model_service: lambda: models, get_sae_service: lambda: saes})


@pytest.mark.parametrize(("path", "body", "target"), TOKEN_ROUTES, ids=[r[0] for r in TOKEN_ROUTES])
@pytest.mark.parametrize("headers", AGENT_HEADERS[:2])
async def test_an_agent_body_carrying_a_token_is_refused_before_the_hub(batch_db, path, body, target, headers):  # noqa: F811
    models, saes = _recorders()
    async with client_for(_app(batch_db, models, saes)) as c:
        r = await c.post(path, json={**body, "hf_token": TOKEN}, headers=headers)
    _refused(r, "hf_token_from_agent")
    assert TOKEN not in r.text
    holder = models if target[0] == "m" else saes
    assert getattr(holder, target[1]).await_count == 0, "the Hub boundary was reached"


@pytest.mark.parametrize(("path", "body", "target"), TOKEN_ROUTES, ids=[r[0] for r in TOKEN_ROUTES])
async def test_the_operator_may_still_send_a_token(batch_db, path, body, target):  # noqa: F811
    models, saes = _recorders()
    async with client_for(_app(batch_db, models, saes)) as c:
        r = await c.post(path, json={**body, "hf_token": TOKEN})
    holder = models if target[0] == "m" else saes
    assert getattr(holder, target[1]).await_count == 1, r.text
    assert r.status_code != 403, r.text


@pytest.mark.parametrize(("path", "body", "target"), TOKEN_ROUTES, ids=[r[0] for r in TOKEN_ROUTES])
async def test_an_agent_body_without_a_token_runs(batch_db, path, body, target):  # noqa: F811
    models, saes = _recorders()
    async with client_for(_app(batch_db, models, saes)) as c:
        r = await c.post(path, json=body, headers=AGENT_HEADERS[0])
    holder = models if target[0] == "m" else saes
    assert getattr(holder, target[1]).await_count == 1, r.text
    assert r.status_code != 403, r.text


async def test_the_token_test_refuses_an_agents_token_and_checks_the_saved_one(batch_db, monkeypatch):  # noqa: F811
    seen: list[Any] = []

    async def check(session, raw=None):
        seen.append(raw)
        return {"ok": True, "user": "u", "source": "saved", "verified_at": "2026-11-30T00:00:00Z"}

    monkeypatch.setattr(hf_token, "check_token", check)
    async with client_for(app_with_db(batch_db)) as c:
        refused = await c.post("/api/settings/hf-token/test", json={"token": TOKEN}, headers=AGENT_HEADERS[0])
        _refused(refused, "hf_token_from_agent")
        assert seen == []
        bare = await c.post("/api/settings/hf-token/test", headers=AGENT_HEADERS[0])
        assert bare.status_code == 200, bare.text
        operator = await c.post("/api/settings/hf-token/test", json={"token": TOKEN})
        assert operator.status_code == 200, operator.text
    assert seen == [None, TOKEN]


# ── FR-23: operator-only environment keys ─────────────────────────────────────────────────────────────────────


def test_the_set_is_the_designs_and_every_key_is_writable_at_run_time():
    assert rs.AGENT_REFUSED_KEYS <= rs.RUNTIME_KEYS
    assert not rs.AGENT_REFUSED_KEYS & rs.TELEMETRY_KEYS
    assert len(rs.AGENT_REFUSED_KEYS) == 18
    assert set(VALID_VALUES) >= rs.AGENT_REFUSED_KEYS


async def _overrides(factory, key: str) -> int:
    async with factory() as session:
        return (await session.execute(
            select(func.count()).select_from(EnvOverride).where(EnvOverride.key == key))).scalar_one()


async def _approvals(factory) -> int:
    async with factory() as session:
        return (await session.execute(select(func.count()).select_from(ApprovalRequest))).scalar_one()


@pytest.fixture
def restore_settings():
    before = {k: getattr(settings, k) for k in rs.RUNTIME_KEYS if hasattr(settings, k)}
    yield
    for k, v in before.items():
        setattr(settings, k, v)


@pytest.mark.parametrize("key", sorted(rs.AGENT_REFUSED_KEYS))
async def test_an_agent_cannot_write_an_operator_only_key_on_any_route(batch_db, restore_settings, key):  # noqa: F811
    value = VALID_VALUES[key]
    before = getattr(settings, key)
    async with client_for(app_with_db(batch_db)) as c:
        _refused(await c.put("/api/environment", json={"values": {key: value}}, headers=AGENT_HEADERS[0]),
                 "settings_operator_only")
        _refused(await c.put("/api/environment", json={"reset": [key]}, headers=AGENT_HEADERS[0]),
                 "settings_operator_only")
        _refused(await c.put(f"/api/environment/{key}", json={"value": value}, headers=AGENT_HEADERS[1]),
                 "settings_operator_only")
        assert await _overrides(batch_db, key) == 0
        assert getattr(settings, key) == before
        # The operator's write applies; the agent may not undo it either.
        applied = await c.put(f"/api/environment/{key}", json={"value": value})
        assert applied.status_code == 200, applied.text
        assert await _overrides(batch_db, key) == 1
        _refused(await c.delete(f"/api/environment/{key}", headers=AGENT_HEADERS[0]), "settings_operator_only")
        assert await _overrides(batch_db, key) == 1


async def test_an_agent_may_write_an_ordinary_key(batch_db, restore_settings):  # noqa: F811
    async with client_for(app_with_db(batch_db)) as c:
        r = await c.put("/api/environment", json={"values": {"MAX_PENDING_REQUESTS": 3}}, headers=AGENT_HEADERS[0])
    assert r.status_code == 200, r.text
    assert await _overrides(batch_db, "MAX_PENDING_REQUESTS") == 1


async def test_a_save_mixing_telemetry_and_an_operator_only_key_is_refused_not_filed(batch_db, restore_settings):  # noqa: F811
    body = {"values": {"TELEMETRY_TRACES_SAMPLER_RATIO": 0.5, "PROBE_TRANSCRIPTS": VALID_VALUES["PROBE_TRANSCRIPTS"]}}
    async with client_for(app_with_db(batch_db)) as c:
        r = await c.put("/api/environment", json=body, headers=AGENT_HEADERS[0])
        _refused(r, "settings_operator_only")
        assert await _approvals(batch_db) == 0
        # a telemetry key alone still waits for the operator (ENH-006 D76, unchanged)
        waiting = await c.put("/api/environment", json={"values": {"TELEMETRY_TRACES_SAMPLER_RATIO": 0.5}},
                              headers=AGENT_HEADERS[0])
    assert waiting.status_code == 202, waiting.text
    assert await _approvals(batch_db) == 1


async def test_a_near_miss_spelling_is_still_refused(batch_db, restore_settings):  # noqa: F811
    async with client_for(app_with_db(batch_db)) as c:
        r = await c.put("/api/environment/ probe_transcripts ", json={"value": "on"}, headers=AGENT_HEADERS[0])
    _refused(r, "settings_operator_only")


@pytest.mark.parametrize(("path", "body", "target"), TOKEN_ROUTES, ids=[r[0] for r in TOKEN_ROUTES])
async def test_an_empty_token_from_an_agent_is_refused_too(batch_db, path, body, target):  # noqa: F811
    """PW1-S-b review (control K9 survived): the rule is "any non-null value refuses", so a blank token is refused as
    well (an agent sends no token field at all), before the Hub boundary."""
    models, saes = _recorders()
    async with client_for(_app(batch_db, models, saes)) as c:
        _refused(await c.post(path, json={**body, "hf_token": ""}, headers=AGENT_HEADERS[0]), "hf_token_from_agent")
    holder = models if target[0] == "m" else saes
    assert getattr(holder, target[1]).await_count == 0

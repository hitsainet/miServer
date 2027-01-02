"""057 tasks 6.1, 6.2, 6.4 and 6.5, through the LIVE app: the model-names setting and its approval, the refusal
that must not be retried, the manual's rows, and `GET /api/agent-endpoints/status`.

MUTATION CONTROLS: M-3 (the key dropped from `GUARD_KEYS`), M-18 (a retry delay added to "no model loaded"), and
the status router's line removed.
"""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from miserver.core.config import Settings, settings
from miserver.services import runtime_settings as rs
from miserver.services.agent_requests import errors
from miserver.services.agent_requests.names import resolve_agent_model
from miserver.services.agent_requests.stats import STATS
from tests.unit.approval_fixtures import AGENT, harness, rows  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

KEY = "AGENT_MODEL_NAMES"
URL = f"/api/environment/{KEY}"
STATUS = "/api/agent-endpoints/status"
REFUSALS = [e for e in vars(errors).values()
            if isinstance(e, type) and issubclass(e, errors.AgentRefusal) and e is not errors.AgentRefusal]


@pytest.fixture(autouse=True)
def _clean():
    STATS.clear()
    yield
    STATS.clear()


class TestTheSetting:
    def test_it_is_empty_by_default_and_applies_to_the_next_request(self):
        assert Settings().AGENT_MODEL_NAMES == []
        assert rs.RUNTIME_SPECS[KEY].effect == "next request" and rs.RUNTIME_SPECS[KEY].kind == "list"
        assert "It does not load anything." in rs.RUNTIME_SPECS[KEY].description

    @pytest.mark.asyncio
    async def test_a_saved_name_means_the_loaded_model_at_once(self, harness):  # noqa: F811
        loaded = SimpleNamespace(get_loaded_model_info=lambda: SimpleNamespace(name="served", model_id=1))
        with pytest.raises(errors.AgentModelUnknownError):
            resolve_agent_model("coder", loaded, settings.AGENT_MODEL_NAMES)
        saved = harness.client.put(URL, json={"value": ["coder", " coder ", "helper"]})
        assert saved.status_code == 200, saved.text
        assert settings.AGENT_MODEL_NAMES == ["coder", "helper"]
        assert await rows(harness.db) == []  # the operator's own write files no approval
        assert resolve_agent_model("coder", loaded, settings.AGENT_MODEL_NAMES) == "served"

    @pytest.mark.parametrize("bad", ["coder", [""], [3], ["x" * 65], [f"m{i}" for i in range(257)]])
    def test_a_bad_list_is_refused_in_words_that_fit_names(self, bad):
        with pytest.raises(rs.SettingInvalidError) as caught:
            rs.validate_change(KEY, bad)
        assert KEY in caught.value.message and not re.search(r"\bids?\b", caught.value.message)


    @pytest.mark.parametrize("text, names", [
        ("", []), ("[]", []), ("a, b,,a", ["a", "b"]), ('["a", " b "]', ["a", "b"])])
    def test_the_environment_may_write_a_list_or_commas(self, monkeypatch, text, names):
        monkeypatch.setenv(KEY, text)
        assert Settings().AGENT_MODEL_NAMES == names

    @pytest.mark.parametrize("text", ['["a"', '{"a": 1}', "[1]", "[" * 100_000], ids=["open", "object", "number", "deep"])
    def test_a_value_that_cannot_be_read_warns_and_never_stops_the_server(self, monkeypatch, text):
        monkeypatch.setenv(KEY, text)
        with pytest.warns(UserWarning, match=KEY):
            assert Settings().AGENT_MODEL_NAMES == []


class TestAnAgentsChangeWaits:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("url, body", [(URL, {"value": ["coder"]}),
                                           ("/api/environment", {"values": {KEY: ["coder"]}})])
    async def test_a_write_changes_nothing_until_approved(self, harness, url, body):  # noqa: F811
        answer = harness.client.put(url, json=body, headers=AGENT)
        assert answer.status_code == 202 and answer.json()["data"]["action"] == "guard_setting_write", answer.text
        assert settings.AGENT_MODEL_NAMES == []
        assert len(await rows(harness.db)) == 1
        approved = harness.client.post(f"/api/approvals/{answer.json()['data']['approval_id']}/approve")
        assert approved.json()["data"]["status"] == "executed", approved.text
        assert settings.AGENT_MODEL_NAMES == ["coder"]

    @pytest.mark.asyncio
    async def test_a_clear_waits_too(self, harness):  # noqa: F811
        assert harness.client.put(URL, json={"value": ["coder"]}).status_code == 200
        for send in (lambda: harness.client.delete(URL, headers=AGENT),
                     lambda: harness.client.put(URL, json={"value": []}, headers=AGENT)):
            before = len(await rows(harness.db))
            answer = send()
            assert answer.status_code == 202, answer.text
            assert settings.AGENT_MODEL_NAMES == ["coder"] and len(await rows(harness.db)) == before + 1
        approved = harness.client.post(f"/api/approvals/{answer.json()['data']['approval_id']}/approve")
        assert approved.json()["data"]["status"] == "executed", approved.text
        assert settings.AGENT_MODEL_NAMES == []


class TestNoModelIsNotRetried:
    @pytest.fixture
    def client(self, monkeypatch):
        import miserver.api.retry_after as module
        from miserver.main import create_app

        self.log = MagicMock()
        monkeypatch.setattr(module, "logger", self.log)
        app = create_app()

        async def raised():
            raise errors.AgentNoModelError("No model is loaded.")

        async def written(value: str):
            return JSONResponse({"type": "error"}, status_code=503, headers={"X-Should-Retry": value})

        app.add_api_route("/v1/_test/raised", raised, methods=["GET"])
        app.add_api_route("/api/_test/raised", raised, methods=["GET"])
        app.add_api_route("/v1/_test/written", written, methods=["GET"])
        return TestClient(app)

    @pytest.mark.parametrize("path", ["/v1/_test/raised", "/api/_test/raised", "/v1/_test/written?value=false"])
    def test_it_carries_no_delay_and_raises_no_warning(self, client, path):
        answer = client.get(path)
        assert answer.status_code == 503 and answer.headers["x-should-retry"] == "false"
        assert "retry-after" not in answer.headers
        self.log.warning.assert_not_called()

    def test_any_other_value_keeps_the_safety_net(self, client):
        assert client.get("/v1/_test/written?value=true").headers["retry-after"] == str(settings.RETRY_AFTER_FALLBACK_S)
        self.log.warning.assert_called_once()

    def test_the_management_form_names_the_tool_that_helps(self, client):
        assert client.get("/api/_test/raised").json()["error"]["next"] == "miserver_load_model"


def test_each_refusal_has_a_row_in_the_manual_with_its_status_and_next_step():
    page = Path(__file__).resolve().parents[3] / "manual" / "docs" / "reference" / "error-codes.md"
    found = {m[1]: (int(m[2]), m[3]) for m in
             re.finditer(r"^\| `(AGENT_\w+)` \| (\d{3}) \| (.*) \|$", page.read_text(encoding="utf-8"), re.M)}
    assert len(REFUSALS) == 5 and set(found) == {e.code for e in REFUSALS}
    for error in REFUSALS:
        status, meaning = found[error.code]
        assert status == error.status_code and "**Next:**" in meaning, error.code


class TestTheStatusRoute:
    def test_the_live_app_serves_it(self):
        from miserver.main import create_app
        from tests.support.parity.guard import live_routes

        assert {r for r in live_routes(create_app()) if r[1].startswith("/api/agent-endpoints")} == {("GET", STATUS)}

    def test_nothing_measured_is_null_never_zero(self, monkeypatch):
        from miserver.main import create_app

        monkeypatch.setattr(settings, KEY, ["coder"])
        data = TestClient(create_app()).get(STATUS).json()["data"]
        assert datetime.fromisoformat(data.pop("since")).utcoffset() is not None
        assert data == {"model_names": ["coder"], "endpoints": [], "mismatches": [],
                        "prompt_tokens": {"total": 0, "read": None, "reused": None}}

    def test_it_answers_what_was_counted(self):
        from miserver.main import create_app

        STATS.request("messages")
        STATS.error("messages", "AGENT_PROMPT_TOO_LONG")
        STATS.mismatch("Edit", "pattern")
        STATS.prompt(100, 30)
        data = TestClient(create_app()).get(STATUS).json()["data"]
        assert data["endpoints"] == [{"endpoint": "messages", "requests": 1, "errors": {"AGENT_PROMPT_TOO_LONG": 1}}]
        assert data["mismatches"] == [{"tool": "Edit", "keyword": "pattern", "count": 1}]
        assert data["prompt_tokens"] == {"total": 100, "read": 30, "reused": 70}


def test_the_header_is_read_in_any_case():
    from miserver.core.backpressure import retry_forbidden

    assert retry_forbidden({"X-Should-Retry": " FALSE "})
    assert not any(retry_forbidden(h) for h in (None, {}, {"x-should-retry": "true"}, {"x-other": "false"}))

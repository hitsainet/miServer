"""The `rule_runner` block of the LIVE `GET /api/health/detailed` (039 desk F-1, train S-2, 2026-11-28).

`runner_client.health()` had no production caller, so nothing the API served said whether the `rule-runner` sidecar
was up, failing closed, or gone. The detailed health now reads the worker's own `health` frame over the real socket
protocol (`tests/support/stub_runner.py`) and reports `ok`, `refused` (with the worker's status) or `unreachable`.
Reported only: code rules run after the response (D41), so the overall `status` is unchanged by it.

Controls (record `0xcc/reviews/train_s2_2026-11-28.md`): the block's assembly removed from `detailed_health_check`,
and the call to `runner_client.health` replaced: each turns these red.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient

from miserver.core.config import settings
from tests.support.stub_runner import StubRunner

# DEBT-043-d: the route opens the application's session factory; give it a real, empty database.
pytestmark = pytest.mark.usefixtures("app_db")


def _detailed(monkeypatch, socket_path) -> dict:
    from miserver.api.dependencies import get_inference_service, get_model_loader
    from miserver.main import create_app

    monkeypatch.setattr(settings, "RULE_RUNNER_SOCKET", str(socket_path))
    app = create_app()
    app.dependency_overrides[get_model_loader] = lambda: MagicMock(is_loaded=False)
    app.dependency_overrides[get_inference_service] = lambda: MagicMock()
    response = TestClient(app).get("/api/health/detailed")
    assert response.status_code == 200, response.text
    return response.json()


def test_a_worker_that_answers_ok_reads_ok(monkeypatch):
    with StubRunner() as stub:
        body = _detailed(monkeypatch, stub.socket)
        asked = [r["op"] for r in stub.received]
    assert body["rule_runner"] == {"state": "ok", "reason": None}
    assert asked == ["health"], "the route did not ask the worker"


def test_a_worker_failing_closed_reads_refused_with_its_status_and_nothing_else(monkeypatch):
    frame = {"status": "bundle_digest_mismatch", "pid": 7, "contract": "midataworks.runner/v1",
             "bundle_digest": "sha256:" + "0" * 64, "cached_modules": 3}
    with StubRunner(health=frame) as stub:
        body = _detailed(monkeypatch, stub.socket)
    assert body["rule_runner"] == {"state": "refused", "reason": "bundle_digest_mismatch"}


def test_a_down_worker_reads_unreachable_and_the_health_still_answers(monkeypatch, tmp_path):
    body = _detailed(monkeypatch, tmp_path / "absent.sock")
    assert body["rule_runner"] == {"state": "unreachable", "reason": "rule_worker_unavailable"}
    assert body["status"] == _detailed(monkeypatch, tmp_path / "absent.sock")["status"]


def test_the_runner_never_changes_the_overall_status(monkeypatch, tmp_path):
    with StubRunner() as stub:
        up = _detailed(monkeypatch, stub.socket)["status"]
    down = _detailed(monkeypatch, tmp_path / "absent.sock")["status"]
    assert up == down


def test_a_worker_that_never_answers_reads_unreachable_within_the_wait(monkeypatch):
    import time

    from miserver.api.routes.system import health

    async def _never(_path):
        import asyncio

        await asyncio.sleep(30)

    monkeypatch.setattr(health, "RULE_RUNNER_HEALTH_WAIT_S", 0.2)
    with patch("miserver.rules.runner_client.health", new=_never):
        started = time.monotonic()
        body = _detailed(monkeypatch, "/nonexistent")
    assert time.monotonic() - started < 10
    assert body["rule_runner"] == {"state": "unreachable", "reason": "rule_worker_unavailable"}


def test_the_route_asks_the_configured_socket_once(monkeypatch):
    seen = AsyncMock(return_value={"status": "ok"})
    with patch("miserver.rules.runner_client.health", new=seen):
        body = _detailed(monkeypatch, "/run/somewhere/runner.sock")
    assert body["rule_runner"]["state"] == "ok"
    seen.assert_awaited_once_with("/run/somewhere/runner.sock")


# ----------------------------------------------------------------------------- review of train S-2 (2026-11-28)


@pytest.mark.parametrize(
    "status",
    ["bundle_mismatch detail=/opt/miserver/runner-bundle/snapshot.wasm", "Traceback (most recent call last):",
     "x" * 65, "BUNDLE", "", 5, None, ["bundle_mismatch"]],
    ids=["a path", "a message", "over-long", "upper-case", "empty", "a number", "absent", "a list"],
)
def test_a_status_that_is_not_one_word_is_not_passed_on(monkeypatch, status):
    """Only a status WORD reaches `reason`: free text (a cut of it too) could carry the runner's internals."""
    frame = {"pid": 7, "bundle_digest": "sha256:" + "0" * 64}
    if status is not None:
        frame["status"] = status
    with StubRunner(health=frame) as stub:
        body = _detailed(monkeypatch, stub.socket)
    assert body["rule_runner"] == {"state": "refused", "reason": "rule_error"}


def test_a_status_word_of_the_longest_allowed_length_is_passed_on(monkeypatch):
    with StubRunner(health={"status": "s" * 64}) as stub:
        body = _detailed(monkeypatch, stub.socket)
    assert body["rule_runner"] == {"state": "refused", "reason": "s" * 64}


@pytest.mark.parametrize("answer", [RuntimeError("socket layer"), ["status", "ok"], "ok"],
                         ids=["raises", "a list frame", "a string frame"])
def test_a_client_that_raises_or_answers_a_non_frame_reads_unreachable(monkeypatch, answer):
    """`runner_client.health` says it never raises and returns a dict; the block holds either way."""
    seen = AsyncMock(side_effect=answer) if isinstance(answer, Exception) else AsyncMock(return_value=answer)
    with patch("miserver.rules.runner_client.health", new=seen):
        body = _detailed(monkeypatch, "/run/somewhere/runner.sock")
    assert body["rule_runner"] == {"state": "unreachable", "reason": "rule_worker_unavailable"}


def test_a_worker_that_takes_the_connection_and_never_answers_is_bounded_by_the_shipped_wait(monkeypatch, tmp_path):
    """The real client over a real socket that accepts and stays silent, with the SHIPPED wait (not patched): the
    route's own wait ends it, not the client's 5 s reply margin. The wait is the manual's "within a second"."""
    import socket
    import threading
    import time

    from miserver.api.dependencies import get_inference_service, get_model_loader
    from miserver.api.routes.system import health
    from miserver.main import create_app
    from miserver.rules import runner_client

    assert health.RULE_RUNNER_HEALTH_WAIT_S == 1.0  # manual/docs/getting-started/rule-runner.md: "within a second"
    path = tmp_path / "silent.sock"
    server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    server.bind(str(path))
    server.listen(4)
    held: list[socket.socket] = []
    stop = threading.Event()

    def _accept() -> None:
        server.settimeout(0.1)
        while not stop.is_set():
            try:
                held.append(server.accept()[0])
            except OSError:
                continue

    thread = threading.Thread(target=_accept, daemon=True)
    thread.start()
    try:
        monkeypatch.setattr(settings, "RULE_RUNNER_SOCKET", str(path))
        app = create_app()
        app.dependency_overrides[get_model_loader] = lambda: MagicMock(is_loaded=False)
        app.dependency_overrides[get_inference_service] = lambda: MagicMock()
        client = TestClient(app)
        client.get("/api/health/detailed")  # warm: first-call imports are not the wait
        started = time.monotonic()
        response = client.get("/api/health/detailed")
        elapsed = time.monotonic() - started
    finally:
        stop.set()
        thread.join(timeout=5)
        for conn in held:
            conn.close()
        server.close()
    assert response.status_code == 200, response.text
    assert response.json()["rule_runner"] == {"state": "unreachable", "reason": "rule_worker_unavailable"}
    assert held, "the silent worker was never connected to: the route did not ask it"
    # Relative to the mechanism, not a bare wall-clock budget: at least the route's wait, and ended by it, well
    # before the client's own margin would have ended it.
    assert health.RULE_RUNNER_HEALTH_WAIT_S * 0.8 < elapsed < runner_client.REPLY_MARGIN_S, elapsed

"""056 TD-056-3 / FTASKS 12.2: the barrier overhead harness runs end to end on the CPU against a fake miServer.

The run itself needs an operator-approved GPU window; this proves the script is ready: preconditions read from the
status answer, the armed runs see the barrier evaluate and the disarmed runs do not, the barrier is re-armed at its
own α through the preview's confirm token, and the record carries each figure. A precondition that does not hold
measures nothing (exit 2).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "tests" / "hardware"))
import barrier_steer_acceptance as h  # noqa: E402

PID = "pr_barrier0001"


class FakeServer:
    def __init__(self, *, enabled: bool = True) -> None:
        self.enabled, self.armed, self.calls = enabled, True, []

    def status(self) -> dict:
        layers = [{"layer": 12, "merge_rule": "lse", "barriers": [
            {"probe_id": PID, "alpha": 0.05, "cost_ms_b1": 0.4, "cost_ms_bn": 1.2, "cost_device": "GPU-x",
             "cost_f64_bytes": 800}]}] if self.armed else []
        return {"enabled": self.enabled, "layers": layers, "observed_ms_per_position": 9.5,
                "scope": {"barrier_ids": [PID], "comparison": None}}

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path, method = request.url.path, request.method
        self.calls.append((method, path))
        if path == "/api/probes/steering":
            return httpx.Response(200, json={"data": self.status()})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "served-model"}]})
        if path in ("/v1/chat/completions", "/v1/completions"):
            body = json.loads(request.content)
            rows = len(body["prompt"]) if "prompt" in body else 1
            out = {"usage": {"completion_tokens": 10 * rows}}
            if self.armed:
                out["miserver_barrier"] = {"evaluated": 10 * rows, "steered": 1}
            return httpx.Response(200, json=out)
        if path == f"/api/probes/{PID}/steer/disarm":
            self.armed = False
            return httpx.Response(200, json={"data": {"changed": True}})
        if path == f"/api/probes/{PID}/steer/preview":
            return httpx.Response(200, json={"data": {"refusal": None, "confirm_token": "tok"}})
        if path == f"/api/probes/{PID}/steer":
            body = json.loads(request.content)
            assert body == {"alpha": 0.05, "confirm_token": "tok"}
            self.armed = True
            return httpx.Response(200, json={"data": {"changed": True}})
        return httpx.Response(404)


def _run(server: FakeServer, tmp_path: Path) -> tuple[int, dict]:
    out = tmp_path / "rec.json"
    client = httpx.Client(base_url="http://fake", transport=httpx.MockTransport(server))
    code = h.main(["--base", "http://fake", "--probe-id", PID, "--node-idle-checked-by", "test, now, fake",
                   "--requests", "2", "--warmup", "1", "--rows-n", "4", "--out", str(out)], client=client)
    return code, json.loads(out.read_text())


def test_the_overhead_section_runs_armed_then_disarmed_and_rearms_at_the_same_alpha(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "cards", lambda: [{"uuid": "GPU-x"}])
    server = FakeServer()
    code, rec = _run(server, tmp_path)
    assert code == 0, rec["checks"]
    assert server.armed  # the server ends as it began
    assert [c for c in server.calls if c[1].startswith(f"/api/probes/{PID}")] == [
        ("POST", f"/api/probes/{PID}/steer/disarm"), ("GET", f"/api/probes/{PID}/steer/preview"),
        ("POST", f"/api/probes/{PID}/steer")]
    assert set(rec["runs"]) == {"armed_b1", "armed_b4", "disarmed_b1", "disarmed_b4"}
    assert rec["runs"]["armed_b4"]["rows"] == 4 and rec["runs"]["armed_b4"]["barrier_evaluated"] > 0
    assert rec["runs"]["disarmed_b1"]["barrier_evaluated"] == 0
    assert rec["arm_time"] == {"ms_b1": 0.4, "ms_bn": 1.2, "device": "GPU-x", "f64_bytes": 800}
    assert {c["check"] for c in rec["checks"]} == {"preconditions", "overhead_b1", "overhead_b4", "rearm"}


def test_a_precondition_that_does_not_hold_measures_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(h, "cards", lambda: [])
    server = FakeServer(enabled=False)
    code, rec = _run(server, tmp_path)
    assert code == 2 and "runs" not in rec
    assert not any(p.startswith("/v1/c") or "disarm" in p for _, p in server.calls)


def test_cards_are_named_by_uuid():
    class Done:
        stdout = "GPU-247aa582-0d1b-e161-8156-983ed1fefc57, NVIDIA GeForce RTX 3090, 1000 MiB, 24576 MiB\n"

    assert h.cards(lambda *a, **k: Done()) == [{"uuid": "GPU-247aa582-0d1b-e161-8156-983ed1fefc57",
                                                 "name": "NVIDIA GeForce RTX 3090", "memory_used": "1000 MiB",
                                                 "memory_total": "24576 MiB"}]

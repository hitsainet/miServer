"""055 FTASKS 8.1 (FR-055.22, IC-055-14, FTASKS 3.8): the seven head fields on every probe answer, the import answer's
size facts and `next` while awaiting, and the status answer's `architectures` (live registry) and `head_ceiling`.

Every answer here is also held to the committed answers contract in its strict form (the autouse validator), so a
field emitted but not declared, or declared but not emitted, is red.
"""

from __future__ import annotations

import pytest

from miserver.core.config import settings
from miserver.ml import probe_architectures
from miserver.services import probe_head_ceiling as ceiling_module
from tests.support.probe_weights import v2_document
from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.probe_fixtures import probe_definition

SEVEN = ("definition_kind", "architecture_type", "capabilities", "parameter_count", "head_sha256", "head_bytes",
         "head_state")


@pytest.fixture
def no_model(monkeypatch):
    monkeypatch.setattr(ceiling_module, "_served", lambda: None)
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", None)


def test_a_v2_import_answers_its_head_facts_and_where_the_file_goes(client, no_model, monkeypatch):  # noqa: F811
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 50 * 1024 * 1024)
    doc, data = v2_document()
    response = client.post("/api/probes/import", json=doc)
    assert response.status_code == 200, response.text
    answer = response.json()["data"]
    weights = doc["head"]["weights_file"]
    assert answer["definition_kind"] == "mistudio.probe-definition/v2"
    assert answer["architecture_type"] == "mlp"
    assert answer["capabilities"] == doc["architecture"]["capabilities"]
    assert answer["parameter_count"] == doc["architecture"]["params"]["parameter_count"]
    assert (answer["head_sha256"], answer["head_bytes"]) == (weights["sha256"], weights["bytes"])
    assert answer["head_state"] == "awaiting_weights"
    assert answer["ceiling"] == {"bytes": 50 * 1024 * 1024, "source": "override"}
    assert isinstance(answer["free_bytes"], int)
    assert answer["next"] == {"route": f"PUT /api/probes/{answer['id']}/weights",
                              "tool": "miserver_upload_probe_weights", "bytes": weights["bytes"], "file": "weights"}
    # The list and the detail carry the same seven.
    listed = next(p for p in client.get("/api/probes").json()["data"] if p["id"] == answer["id"])
    detail = client.get(f"/api/probes/{answer['id']}").json()["data"]
    for key in SEVEN:
        assert listed[key] == answer[key] == detail[key], key


def test_a_v1_import_answers_linear_ready_with_no_size_facts(client, no_model):  # noqa: F811
    answer = client.post("/api/probes/import", json=probe_definition(name="v1-answer")).json()["data"]
    assert (answer["definition_kind"], answer["architecture_type"], answer["head_state"]) == (
        "mistudio.probe-definition/v1", "linear", "ready")
    assert answer["head_sha256"] is None and answer["head_bytes"] is None
    assert "next" not in answer and "ceiling" not in answer and "free_bytes" not in answer


def test_status_lists_the_live_registry_and_the_served_ceiling(client, no_model, monkeypatch):  # noqa: F811
    status = client.get("/api/probes/status").json()["data"]
    assert status["architectures"] == [
        # 056 registers `barrier_mlp`, the steerable head (FR-056.1).
        {"type": "barrier_mlp", "capabilities": {"streamable": True, "differentiable": True, "steerable": True},
         "armable": True},
        {"type": "linear", "capabilities": {"streamable": True, "differentiable": True, "steerable": False},
         "armable": True},
        {"type": "mlp", "capabilities": {"streamable": True, "differentiable": True, "steerable": False},
         "armable": True},
    ]
    assert status["head_ceiling"] is None  # no override, no model served
    # From the LIVE registry: a type registered with capabilities but no head class is listed, not armable.
    monkeypatch.setitem(probe_architectures.CAPABILITIES, "zz_test",
                        probe_architectures.Capabilities(streamable=True, differentiable=False, steerable=False))
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 4 * 1024 * 1024)
    status = client.get("/api/probes/status").json()["data"]
    assert status["architectures"][-1] == {
        "type": "zz_test", "capabilities": {"streamable": True, "differentiable": False, "steerable": False},
        "armable": False}
    assert status["head_ceiling"] == {"bytes": 4 * 1024 * 1024, "source": "override"}

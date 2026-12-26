"""G4 (2026-12-19 Cisco->Juniper demo): `POST /api/models/{id}/load` takes `gpu_uuid`.

The UUID is checked against the LIVE enumeration (`list_gpus`, faked here by `fake_gpus`): at the operator's call,
before an agent's approval is filed (the describer), and again when the approved load runs. Unknown -> 422
`GPU_UUID_UNKNOWN` with `details.live_gpu_uuids`. The payload stored for the approval carries it, the card shows it,
and the load is placed on exactly that card (`gpu=<uuid>`, which the service honours or refuses, never moves).

MUTATION CONTROLS (each must turn this file red; run 2026-12-19, see the commit message):
  U1 the route's `require_live_gpu_uuid(request.gpu_uuid)` line removed  -> unknown/vanished tests
  U2 the route passes `request.gpu` instead of `request.wanted_gpu`       -> reaches-the-service tests
  U3 the describer's live check removed                                   -> agent-unknown test
  U4 the describer compares the resident by `gpu` only (not `gpu_uuid`)  -> resident-reload test
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
from pydantic import ValidationError

from miserver.api.schemas.model import ModelLoadRequest
from miserver.db.models.model import ModelStatus
from miserver.services import approval_service
from tests.support.factories import make_model as make_model_obj
from tests.support.fake_gpus import NODE_UUIDS, RTX_3090, TI_3080, fake_gpus
from tests.unit.approval_fixtures import AGENT, harness, make_model, rows  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

NODE = ((TI_3080, 11_000, 12_288), (RTX_3090, 23_000, 24_576))
UNKNOWN = "GPU-00000000-0000-0000-0000-000000000000"


class TestTheSchema:
    def test_normalised_and_blank_is_null(self):
        assert ModelLoadRequest(gpu_uuid=NODE_UUIDS[1][4:].upper()).gpu_uuid == NODE_UUIDS[1]
        assert ModelLoadRequest(gpu_uuid="  ").gpu_uuid is None
        assert ModelLoadRequest(gpu_uuid=NODE_UUIDS[0]).wanted_gpu == NODE_UUIDS[0]
        assert ModelLoadRequest(gpu=1).wanted_gpu == 1

    @pytest.mark.parametrize("body", [{"gpu_uuid": 3}, {"gpu_uuid": NODE_UUIDS[0], "gpu": 0}])
    def test_refused(self, body):
        with pytest.raises(ValidationError):
            ModelLoadRequest(**body)


def _client(service):
    from fastapi.testclient import TestClient

    from miserver.api.dependencies import get_model_service
    from miserver.main import create_app

    app = create_app()
    app.dependency_overrides[get_model_service] = lambda: service
    return TestClient(app)


def _service():
    svc = MagicMock()
    svc.load_model = AsyncMock(return_value=make_model_obj(id=3, status=ModelStatus.LOADING))
    return svc


class TestTheOperatorRoute:
    @pytest.mark.parametrize("card", [0, 1])
    def test_a_live_uuid_reaches_the_service_as_that_card(self, card):
        svc = _service()
        with fake_gpus(*NODE):
            r = _client(svc).post("/api/models/3/load", json={"gpu_uuid": NODE_UUIDS[card]})
        assert r.status_code == 202, r.text
        svc.load_model.assert_awaited_once_with(3, gpu=NODE_UUIDS[card], lease_id=None, context_ceiling=None)

    def test_an_unknown_uuid_is_422_with_the_live_list_and_nothing_loads(self):
        svc = _service()
        with fake_gpus(*NODE):
            r = _client(svc).post("/api/models/3/load", json={"gpu_uuid": UNKNOWN})
        assert r.status_code == 422, r.text
        err = r.json()["error"]
        assert err["code"] == "GPU_UUID_UNKNOWN"
        assert err["details"]["gpu_uuid"] == UNKNOWN
        assert err["details"]["live_gpu_uuids"] == NODE_UUIDS[:2]
        assert svc.load_model.await_count == 0

    def test_omitted_is_the_current_behaviour(self):
        svc = _service()
        with fake_gpus(*NODE):
            r = _client(svc).post("/api/models/3/load", json={"context_ceiling": None})
        assert r.status_code == 202, r.text
        svc.load_model.assert_awaited_once_with(3, gpu=None, lease_id=None, context_ceiling=None)

    def test_both_gpu_and_gpu_uuid_is_a_validation_error(self):
        svc = _service()
        with fake_gpus(*NODE):
            r = _client(svc).post("/api/models/3/load", json={"gpu_uuid": NODE_UUIDS[0], "gpu": 1})
        assert r.status_code == 422 and "not both" in r.text, r.text  # the route's existing body-validation shape
        assert svc.load_model.await_count == 0


async def test_an_agent_load_carries_the_uuid_shows_the_card_and_runs_on_it(harness):  # noqa: F811
    h = harness
    h.holder["row"] = row = await make_model(h.db)
    with fake_gpus(*NODE):
        r = h.client.post(f"/api/models/{row.id}/load", json={"gpu_uuid": NODE_UUIDS[1]}, headers=AGENT)
        assert r.status_code == 202, r.text
        data = r.json()["data"]
        assert data["summary"]["Graphics card"] == (
            f"{RTX_3090} ({NODE_UUIDS[1]}), this card only; checked again when the load runs")
        (filed,) = await rows(h.db)
        assert filed.payload["request"]["gpu_uuid"] == NODE_UUIDS[1]
        assert h.client.post(f"/api/approvals/{data['approval_id']}/approve").status_code == 202
        await approval_service.wait_all()
    (after,) = await rows(h.db)
    assert after.status == "executed", (after.status, after.error)
    h.service.load_model.assert_awaited_once_with(row.id, gpu=NODE_UUIDS[1], lease_id=None, context_ceiling=None)


async def test_an_agent_load_naming_an_unknown_card_files_nothing(harness):  # noqa: F811
    h = harness
    h.holder["row"] = row = await make_model(h.db)
    with fake_gpus(*NODE):
        r = h.client.post(f"/api/models/{row.id}/load", json={"gpu_uuid": UNKNOWN}, headers=AGENT)
    assert r.status_code == 422, r.text
    assert r.json()["error"]["code"] == "GPU_UUID_UNKNOWN"
    assert await rows(h.db) == []


async def test_a_card_gone_by_approval_is_refused_when_the_load_runs(harness):  # noqa: F811
    h = harness
    h.holder["row"] = row = await make_model(h.db)
    with fake_gpus(*NODE):
        r = h.client.post(f"/api/models/{row.id}/load", json={"gpu_uuid": NODE_UUIDS[1]}, headers=AGENT)
    assert r.status_code == 202, r.text
    with fake_gpus(NODE[0]):  # the card with that UUID is no longer visible
        assert h.client.post(f"/api/approvals/{r.json()['data']['approval_id']}/approve").status_code == 202
        await approval_service.wait_all()
    (after,) = await rows(h.db)
    assert after.status == "failed", (after.status, after.error)
    assert "GPU_UUID_UNKNOWN" in str(after.error)
    assert h.service.load_model.await_count == 0


async def test_the_resident_named_on_another_card_by_uuid_is_a_reload(harness):  # noqa: F811
    """The describer compares the resident against the card the UUID names (U4: compare given `gpu` only would
    read "automatic" and refuse this as a load that changes nothing)."""
    from unittest.mock import patch

    from miserver.core.config import settings
    from tests.unit.approval_fixtures import make_gguf_model

    h = harness
    h.holder["row"] = row = await make_gguf_model(h.db)
    h.make_resident(row, context_length=32_768, gpu_indices=[0],
                    load_decisions={"context": {"ceiling": 32_768, "ceiling_source": "server", "loaded": 32_768}})
    with patch.object(settings, "GGUF_CONTEXT_LENGTH", 32_768), fake_gpus(*NODE):
        r = h.client.post(f"/api/models/{row.id}/load", json={"gpu_uuid": NODE_UUIDS[1]}, headers=AGENT)
    assert r.status_code == 202, r.text
    assert r.json()["data"]["summary"]["Reloads"].endswith(
        f"and loaded again on {RTX_3090} ({NODE_UUIDS[1]}), this card only; checked again when the load runs")

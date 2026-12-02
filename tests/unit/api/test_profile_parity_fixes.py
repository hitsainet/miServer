"""ENH-014 PW1 profile fixes (train PW1-S): DEF-4, DEF-7 and FR-3's clear form (BC-7, BC-8), through the live app.

- DEF-4: a blank description is stored as none on create, import and update; an update with a blank description
  CLEARS it (before, a description could not be cleared, and "" was stored as "").
- FR-3 / BC-7: an update with an empty `model_id` clears it; a missing key leaves every column unchanged.
- DEF-7: save-current records the loaded model's Hugging Face repository id (it recorded no model at all), and none
  when nothing is loaded.

The SAE side of save-current is a recorded `SAEService` (an attached SAE at layer 12 with two steered features); the
model is a real row made resident in `LoadedModelState`.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from miserver.api.dependencies import get_sae_service
from tests.unit.approval_fixtures import harness, make_model  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture


@pytest.fixture
def h(harness):  # noqa: F811
    sae = MagicMock()
    sae.get_attachment_status.return_value = SimpleNamespace(is_attached=True, sae_id="sae_attached", layer=12)
    sae.get_steering_values.return_value = {5: 2.0, 9: -1.5}
    harness.app.dependency_overrides[get_sae_service] = lambda: sae
    return harness


def _profile(h, **body) -> dict:
    r = h.client.post("/api/profiles", json={"name": "p1", **body})
    assert r.status_code == 200, r.text
    return r.json()["data"]


@pytest.mark.parametrize("blank", ["", "   "])
def test_a_blank_description_is_stored_as_none_on_create(h, blank):
    assert _profile(h, description=blank)["description"] is None


def test_a_blank_description_is_stored_as_none_on_import(h):
    r = h.client.post("/api/profiles/import", json={"name": "imp", "description": "  ", "steering": {"3": 1.0}})
    assert r.status_code == 200, r.text
    assert r.json()["data"]["description"] is None


def test_a_blank_description_in_an_update_clears_it(h):
    made = _profile(h, description="kept until cleared", model_id="org/model")
    r = h.client.patch(f"/api/profiles/{made['id']}", json={"description": ""})
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["description"] is None
    assert data["model_id"] == "org/model", "a field not named must not change"


def test_an_empty_model_id_in_an_update_clears_it_and_a_null_leaves_it(h):
    made = _profile(h, model_id="org/model", description="d")
    kept = h.client.patch(f"/api/profiles/{made['id']}", json={"model_id": None, "name": "p1b"}).json()["data"]
    assert kept["model_id"] == "org/model" and kept["description"] == "d"
    cleared = h.client.patch(f"/api/profiles/{made['id']}", json={"model_id": ""}).json()["data"]
    assert cleared["model_id"] is None and cleared["description"] == "d"


async def test_save_current_records_the_loaded_models_repository_id(h):
    row = await make_model(h.db)
    h.make_resident(row)
    r = h.client.post("/api/profiles/save-current", json={"name": "saved-now", "description": ""})
    assert r.status_code == 200, r.text
    data = r.json()["data"]
    assert data["model_id"] == row.repo_id == "LiquidAI/LFM2.5-1.2B-Instruct"
    assert (data["sae_id"], data["layer"], data["description"]) == ("sae_attached", 12, None)
    assert data["steering"] == {"5": 2.0, "9": -1.5} or data["steering"] == {5: 2.0, 9: -1.5}


def test_save_current_with_nothing_loaded_records_no_model(h):
    r = h.client.post("/api/profiles/save-current", json={"name": "saved-unloaded"})
    assert r.status_code == 200, r.text
    assert r.json()["data"]["model_id"] is None

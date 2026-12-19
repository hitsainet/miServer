"""`served_identity.loaded_at` (miForge 026 live equivalence): the UTC time the served weights were loaded or
attached. Set by a load (and every reload), an in-place checkpoint copy, an adapter applied or removed; cleared by an
unload. miForge compares it across a measurement, so a reload that left it unchanged would pass a stale measurement."""

from __future__ import annotations

import time
from datetime import datetime

import pytest

import miserver.services.resident_identity as ri
from miserver.api.schemas.weights import ServedWeightsIdentity
from miserver.ml.model_loader import LoadedModel, LoadedModelState


class _Weights:
    def to(self, device: str) -> "_Weights":
        return self


def _loaded(model_id: int = 1) -> LoadedModel:
    return LoadedModel(model_id=model_id, model_name=f"row-{model_id}", model=_Weights(), tokenizer=None,
                       loaded_at=datetime(2026, 10, 14), device="cpu")


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    state = LoadedModelState()
    state._loaded, state._unloading = None, False
    monkeypatch.setattr(ri, "_base_replaced", [])
    monkeypatch.setattr(ri, "_loaded_at", None)
    yield
    state._loaded, state._unloading = None, False


def _stamp() -> str:
    ident = ri.served_identity()
    assert ident is not None
    return ident["loaded_at"]


def test_a_load_stamps_utc_and_a_reload_moves_it():
    LoadedModelState().set(_loaded(1))
    first = _stamp()
    assert first.endswith("Z") and datetime.fromisoformat(first.replace("Z", "+00:00")).utcoffset().total_seconds() == 0
    time.sleep(0.002)
    LoadedModelState().set(_loaded(1))  # the same model, loaded again
    second = _stamp()
    assert second > first


def test_an_unload_clears_it():
    state = LoadedModelState()
    state.set(_loaded(1))
    assert ri.loaded_at() is not None
    state.clear()
    assert ri.loaded_at() is None and ri.served_identity() is None


def test_an_adapter_removed_moves_it(monkeypatch):
    from miserver.services import adapter_service

    LoadedModelState().set(_loaded(1))
    before = _stamp()
    time.sleep(0.002)
    state = adapter_service.AdapterState()
    monkeypatch.setattr(adapter_service.LoraHookSet, "detach", staticmethod(lambda handles: None))
    monkeypatch.setattr(adapter_service.LoraHookSet, "reset_after_change", staticmethod(lambda: None))
    state._current = type("_A", (), {"handles": None})()
    assert state.take() is not None
    assert _stamp() > before


def test_the_status_schema_carries_it():
    LoadedModelState().set(_loaded(1))
    ident = ri.served_identity()
    assert ServedWeightsIdentity.model_validate(ident).model_dump()["loaded_at"] == ident["loaded_at"]


def test_an_adapter_applied_moves_it(monkeypatch):
    from miserver.services import adapter_service

    loaded = _loaded(1)
    LoadedModelState().set(loaded)
    before = _stamp()
    time.sleep(0.002)
    monkeypatch.setattr(adapter_service.LoraHookSet, "install", staticmethod(lambda model, prepared: None))
    state = adapter_service.AdapterState()
    applied = type("_A", (), {"handles": None, "prepared": None})()
    state.commit(applied, loaded, ri.base_epoch())
    assert state._current is applied
    assert _stamp() > before


def test_the_identity_carries_the_recorded_stamp():
    LoadedModelState().set(_loaded(1))
    assert ri.loaded_at() is not None
    assert ri.served_identity()["loaded_at"] == ri.loaded_at()

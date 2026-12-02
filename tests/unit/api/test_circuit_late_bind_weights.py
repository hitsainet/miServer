"""A circuit imported with nothing attached and served later on an SAE with other weights is refused (train S-2).

Operator decision LATE-BIND-CIRCUITS (2026-11-28, suite `0xcc/decisions_2026-11-28.md`): the rule train S-1 applied to
clusters holds for circuits. A layer a circuit's import did not bind (nothing compatible was attached there) compared
no weights at import; when its definition's `weights_sha256` and the SAE the serve would steer there are both known and
differ, the serve is refused, on every path that serves a circuit, with that path's existing refusal (no answer
contract change):

* `POST /api/circuits/{id}/activate`, full and slice serves, alone and beside another serving circuit (concurrent
  serving, with and without `allow_layer_overlap`): `VALIDATION_ERROR`, 422, the management envelope;
* `PUT /api/circuits/active/intensity` (a re-apply is a fresh arm): the same;
* a per-request dial (`steering_intensity` on `/v1/chat/completions`) over the active circuit: `invalid_feature_index`,
  400, the OpenAI envelope, as that path refuses a cluster on the wrong SAE. A batch row runs the same service code.

A layer bound at import keeps its `warn` verdict and serves (E11-6): never re-judged. The import's bind record lives
in the row's `provenance` (`bound_layers_at_import`), because activation rewrites `per_sae_warnings`.

Real routes, a real `InferenceService` over a tiny real Llama, two real `LoadedSAE`s hooked at layers 0 and 1, the real
serving math, SQLite. Each refusal is checked on the SAEs themselves: nothing was steered, nothing claimed.

Controls (record `0xcc/reviews/train_s2_2026-11-28.md`): each path's check removed, the wrong hash compared, bound
layers re-judged, the import record not written: each turns tests here red.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from tests.unit.f25_fixtures import make_client, make_service, model_row, word_model, word_tokenizer
from tests.unit.f28_fixtures import (
    SAE_A,
    SAE_B,
    attach,
    clean_state,  # noqa: F401 - fixture
    db,  # noqa: F401 - fixture
    no_cuda,
)

FIXTURE = Path(__file__).resolve().parents[2] / "fixtures" / "real_circuit_definition.json"
#: One declared hash per layer, so a comparison that reads the other layer's reference is caught.
H_L0 = hashlib.sha256(b"sae weights, layer 0, run A").hexdigest()
H_L1 = hashlib.sha256(b"sae weights, layer 1, run A").hexdigest()
H_OTHER = hashlib.sha256(b"sae weights, run B (same shape)").hexdigest()
CHAT = {"model": "tiny", "messages": [{"role": "user", "content": "w1 w2"}], "max_tokens": 2, "temperature": 0.0}


def two_layer_doc(name: str = "late", *, declared: tuple[str | None, str | None] = (H_L0, H_L1)) -> dict:
    """The shipped fixture re-pointed at the two attached SAEs (features 3 at L0 and 5 at L1)."""
    doc = copy.deepcopy(json.loads(FIXTURE.read_text()))
    doc["name"] = name
    doc["saes"] = [
        {**doc["saes"][0], "mistudio_sae_id": SAE_A, "layer": 0, "n_features": 8, "d_model": 16},
        {**doc["saes"][1], "mistudio_sae_id": SAE_B, "layer": 1, "n_features": 8, "d_model": 16},
    ]
    for ref, digest in zip(doc["saes"], declared, strict=True):
        if digest is not None:
            ref["weights_sha256"] = digest
    doc["members"][0]["layer"] = 0
    doc["members"][0]["feature"].update(feature_idx=3, strength=2.0)
    doc["members"][1]["layer"] = 1
    doc["members"][1]["feature"].update(feature_idx=5, strength=4.0)
    edge = doc["edges"][0]
    edge["up"].update(layer=0, feature_idx=3)
    edge["down"].update(layer=1, feature_idx=5)
    doc["budget"] = {"formula_id": doc["budget"]["formula_id"], "layers": {}, "intensity": 1.0,
                     "intensity_range": [0.0, 2.0]}
    return doc


def one_layer_doc(name: str, layer: int, declared: str | None, feature_idx: int) -> dict:
    """A circuit on one layer (two features there, one edge between them)."""
    doc = two_layer_doc(name)
    ref = {**doc["saes"][layer]}
    ref.pop("weights_sha256", None)
    if declared is not None:
        ref["weights_sha256"] = declared
    doc["saes"] = [ref]
    doc["members"] = [
        {**doc["members"][layer], "layer": layer, "feature": {**doc["members"][layer]["feature"],
                                                              "feature_idx": feature_idx, "strength": 2.0}},
        {**doc["members"][layer], "layer": layer, "feature": {**doc["members"][layer]["feature"],
                                                              "feature_idx": feature_idx + 1, "strength": 1.0}},
    ]
    doc["edges"][0]["up"].update(layer=layer, feature_idx=feature_idx)
    doc["edges"][0]["down"].update(layer=layer, feature_idx=feature_idx + 1)
    return doc


class Harness:
    def __init__(self, db_factory) -> None:
        from miserver.api.dependencies import get_cluster_service, get_db, get_sae_service
        from miserver.services.sae_service import AttachedSAEState, SAEService

        self.model = word_model()
        self.svc = make_service(self.model, word_tokenizer())
        self.client, _ = make_client(self.svc, model_row())
        sae_service = SAEService.__new__(SAEService)
        sae_service._sae_state = AttachedSAEState()
        self.cluster_service = MagicMock()
        self.cluster_service.get_active_cluster = AsyncMock(return_value=None)
        self.cluster_service.import_definition = AsyncMock(side_effect=AssertionError("a slice was served"))
        self.client.app.dependency_overrides[get_sae_service] = lambda: sae_service
        self.client.app.dependency_overrides[get_cluster_service] = lambda: self.cluster_service

        async def _db():
            async with db_factory() as session:
                yield session

        self.client.app.dependency_overrides[get_db] = _db
        self.served = None

    def attach(self, l0: str | None, l1: str | None, *, layers=(0, 1)):
        """Hook real SAEs at `layers`, their recorded weights hashes `l0` / `l1`."""
        entries = [(sid, layer, 11 + layer) for sid, layer in ((SAE_A, 0), (SAE_B, 1)) if layer in layers]
        self.served = attach(self.model, entries)
        for (_, layer), sae in self.served.saes.items():
            sae.weights_sha256 = (l0, l1)[layer]
        return self.served

    def sae(self, layer: int):
        return self.served.sae((SAE_A, SAE_B)[layer], layer)

    def steering(self) -> list[tuple[int, dict, bool]]:
        return [(layer, self.sae(layer).get_steering_values(), self.sae(layer).is_steering_enabled)
                for layer in sorted(layer for _, layer in self.served.saes)]

    def import_(self, doc: dict) -> dict:
        r = self.client.post("/api/circuits/import", json=doc)
        assert r.status_code == 200 and r.json()["success"], r.text
        return r.json()["data"]

    def activate(self, cid: str, **params):
        return self.client.post(f"/api/circuits/{cid}/activate", params=params)

    def row(self, cid: str) -> dict:
        rows = self.client.get("/api/circuits").json()["data"]["circuits"]
        return next(r for r in rows if r["id"] == cid)

    def claims(self) -> list:
        return self.client.get("/api/circuits/claims").json()["data"]

    def remove(self) -> None:
        if self.served is not None:
            for h in self.served.handles:
                h.remove()


@pytest.fixture
def h(clean_state, db):  # noqa: F811
    harness = Harness(db)
    yield harness
    harness.remove()


def _refusal(r, status: int = 422) -> dict:
    assert r.status_code == status, r.text
    body = r.json()
    assert body["success"] is False, body
    assert body["error"]["code"] == "VALIDATION_ERROR", body
    return body["error"]


def _claimed_layers(claims, cid: str) -> set[int]:
    rows = claims["claims"] if isinstance(claims, dict) else claims
    return {int(c["layer"]) for c in rows if c["circuit_id"] == cid}


# ----------------------------------------------------------------------------- activation, full serve


@pytest.mark.parametrize("other", [0, 1], ids=["L0-other", "L1-other"])
def test_a_late_full_activation_on_other_weights_is_refused_and_steers_nothing(h, other):
    cid = h.import_(two_layer_doc())["id"]  # nothing attached: both layers unbound
    hashes = [H_L0, H_L1]
    hashes[other] = H_OTHER
    h.attach(*hashes)

    error = _refusal(h.activate(cid))
    details = error["details"]
    assert {k: details[k] for k in ("circuit_id", "late_bind_weights_mismatch")} == {
        "circuit_id": cid,
        "late_bind_weights_mismatch": [{
            "layer": other, "attached_sae_id": (SAE_A, SAE_B)[other],
            "declared_weights_sha256": (H_L0, H_L1)[other], "attached_weights_sha256": H_OTHER,
        }],
    }
    assert (H_L0, H_L1)[other][:12] in error["message"] and H_OTHER[:12] in error["message"]
    # Each member's SAE, the matching one too: nothing steered, nothing claimed, the row not active.
    assert h.steering() == [(0, {}, False), (1, {}, False)]
    assert _claimed_layers(h.claims(), cid) == set()
    assert h.row(cid)["is_active"] is False


def test_both_layers_on_other_weights_are_both_named(h):
    cid = h.import_(two_layer_doc())["id"]
    h.attach(H_OTHER, H_OTHER)
    error = _refusal(h.activate(cid))
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [0, 1]
    assert h.steering() == [(0, {}, False), (1, {}, False)]


@pytest.mark.parametrize(
    "declared, attached",
    [((H_L0, H_L1), (H_L0, H_L1)), ((None, None), (H_OTHER, H_OTHER)), ((H_L0, H_L1), (None, None))],
    ids=["equal", "definition-silent", "sae-unknown"],
)
def test_a_late_activation_with_equal_or_unknown_weights_serves_through_each_sae(h, declared, attached):
    """The positive control: the refusal above is the weights, not the late bind itself."""
    cid = h.import_(two_layer_doc(declared=declared))["id"]
    h.attach(*attached)
    r = h.activate(cid)
    assert r.status_code == 200 and r.json()["success"], r.text
    assert r.json()["data"]["serving_mode"] == "full"
    assert h.steering() == [(0, {3: pytest.approx(2.0)}, True), (1, {5: pytest.approx(4.0)}, True)]


def test_a_circuit_bound_at_import_to_other_weights_keeps_its_warn_and_serves(h):
    """E11-6: the import compared the hashes, warned and bound. Activation does not re-judge it."""
    h.attach(H_OTHER, H_OTHER)
    imported = h.import_(two_layer_doc())
    assert {w["verdict"] for w in imported["per_sae_warnings"]} == {"warn"}
    r = h.activate(imported["id"])
    assert r.status_code == 200 and r.json()["success"], r.text
    assert {w["verdict"] for w in r.json()["data"]["per_sae_warnings"]} == {"warn"}
    assert h.steering() == [(0, {3: pytest.approx(2.0)}, True), (1, {5: pytest.approx(4.0)}, True)]


def test_one_layer_bound_at_import_one_late_judges_only_the_late_one(h):
    """L0 attached at import (bound, other weights: warn); L1 attached later with other weights: refused for L1."""
    h.attach(H_OTHER, None, layers=(0,))
    imported = h.import_(two_layer_doc())
    assert {w["layer"]: w["verdict"] for w in imported["per_sae_warnings"]} == {0: "warn", 1: "unbound"}
    l1 = attach(h.model, [(SAE_B, 1, 12)])
    l1.sae(SAE_B, 1).weights_sha256 = H_OTHER
    h.served.saes.update(l1.saes)
    h.served.handles.extend(l1.handles)
    error = _refusal(h.activate(imported["id"]))
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [1]
    assert h.steering() == [(0, {}, False), (1, {}, False)]


def test_the_import_record_outlives_an_activation(h):
    """Activation rewrites `per_sae_warnings` to `bind`; a later serve on other weights is still a late bind."""
    cid = h.import_(two_layer_doc())["id"]
    h.attach(H_L0, H_L1)
    assert h.activate(cid).json()["success"]
    assert {w["verdict"] for w in h.row(cid)["per_sae_warnings"]} == {"bind"}
    assert h.client.post(f"/api/circuits/{cid}/deactivate").json()["success"]
    h.sae(1).weights_sha256 = H_OTHER  # the SAE at L1 is now another file of the same shape
    error = _refusal(h.activate(cid))
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [1]
    assert h.steering() == [(0, {}, False), (1, {}, False)]


# ----------------------------------------------------------------------------- activation, slice serve


def test_a_late_slice_activation_on_other_weights_is_refused_before_the_slice_is_made(h):
    """Only L0 attached: the serve would be the L0 slice (a cluster bound at ITS import, which would only warn)."""
    cid = h.import_(two_layer_doc())["id"]
    h.attach(H_OTHER, None, layers=(0,))
    error = _refusal(h.activate(cid))
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [0]
    h.cluster_service.import_definition.assert_not_awaited()
    assert h.steering() == [(0, {}, False)]


# ----------------------------------------------------------------------------- concurrent serving


def test_a_second_circuit_late_on_other_weights_is_refused_and_the_first_keeps_serving(h):
    late = h.import_(one_layer_doc("late-L1", 1, H_L1, 5))["id"]
    h.attach(H_L0, H_OTHER)
    first = h.import_(one_layer_doc("first-L0", 0, H_L0, 3))["id"]
    assert h.activate(first).json()["success"]
    before = h.steering()
    assert before[0][1] and before[1] == (1, {}, False)

    error = _refusal(h.activate(late))
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [1]
    assert h.steering() == before
    assert _claimed_layers(h.claims(), first) == {0} and _claimed_layers(h.claims(), late) == set()


def test_an_overlapping_late_circuit_on_other_weights_is_refused_even_with_the_override(h, monkeypatch):
    from miserver.core.config import settings

    monkeypatch.setattr(settings, "CIRCUIT_ALLOW_CONCURRENT", True)
    late = h.import_(two_layer_doc("late-both", declared=(H_L0, H_L1)))["id"]
    h.attach(H_L0, H_OTHER)
    first = h.import_(one_layer_doc("first-L0", 0, H_L0, 6))["id"]
    assert h.activate(first).json()["success"]
    before = h.steering()

    error = _refusal(h.activate(late, allow_layer_overlap="true"))
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [1]
    assert h.steering() == before
    assert _claimed_layers(h.claims(), late) == set()


# ----------------------------------------------------------------------------- the management dial


def _serving_then_swapped(h) -> str:
    """A late circuit served on its own weights; then L1's SAE is another file of the same shape, under it."""
    cid = h.import_(two_layer_doc())["id"]
    h.attach(H_L0, H_L1)
    assert h.activate(cid).json()["success"]
    h.sae(1).weights_sha256 = H_OTHER
    return cid


def test_the_management_dial_refuses_a_late_layer_now_on_other_weights(h):
    cid = _serving_then_swapped(h)
    before = h.steering()
    r = h.client.put("/api/circuits/active/intensity", json={"intensity": 0.5})
    error = _refusal(r)
    assert error["details"]["circuit_id"] == cid
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [1]
    assert h.steering() == before
    assert h.row(cid)["intensity"] == pytest.approx(1.0)  # refused before the DB write


def test_the_management_dial_reapplies_a_circuit_bound_at_import(h):
    h.attach(H_OTHER, H_OTHER)
    cid = h.import_(two_layer_doc())["id"]
    assert h.activate(cid).json()["success"]
    r = h.client.put("/api/circuits/active/intensity", json={"intensity": 0.5})
    assert r.status_code == 200 and r.json()["success"] and r.json()["data"]["reapplied"] is True, r.text
    assert h.steering() == [(0, {3: pytest.approx(1.0)}, True), (1, {5: pytest.approx(2.0)}, True)]


# ----------------------------------------------------------------------------- the per-request dial


def _dial(h, value):
    with no_cuda():
        return h.client.post("/v1/chat/completions", json={**CHAT, "steering_intensity": value})


def test_a_request_dial_refuses_a_late_layer_now_on_other_weights(h):
    _serving_then_swapped(h)
    before = h.steering()
    r = _dial(h, 0.5)
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["code"] == "invalid_feature_index"
    assert H_L1[:12] in error["message"] and H_OTHER[:12] in error["message"]
    assert h.steering() == before


def test_a_request_dial_over_a_circuit_bound_at_import_still_dials(h):
    h.attach(H_OTHER, H_OTHER)
    cid = h.import_(two_layer_doc())["id"]
    assert h.activate(cid).json()["success"]
    r = _dial(h, 0.5)
    assert r.status_code == 200, r.text
    assert r.headers["X-miLLM-Steering"] == f'circuit;id="{cid}";intensity="0.5"'


async def test_a_batch_row_carries_the_request_dial_refusal(h):
    """A batch row runs `create_chat_completion` and answers with the route's own handler (FR-26.6.7)."""
    from miserver.core.errors import InvalidFeatureIndexError
    from miserver.services.batch.executors import error_response
    from tests.unit.f28_fixtures import chat

    _serving_then_swapped(h)
    before = h.steering()
    with no_cuda(), pytest.raises(InvalidFeatureIndexError) as refused:
        await h.svc.create_chat_completion(chat(steering_intensity=0.5))
    assert h.steering() == before
    status, body = await error_response("/v1/chat/completions", refused.value)
    assert status == 400 and body["error"]["code"] == "invalid_feature_index"


# ----------------------------------------------------------------------------- the record itself


async def test_the_import_records_which_layers_it_bound(h, db):  # noqa: F811
    from miserver.db.repositories.circuit_repository import CircuitRepository
    from miserver.services.circuit_service import BOUND_AT_IMPORT

    h.attach(H_L0, None, layers=(0,))
    cid = h.import_(two_layer_doc())["id"]
    async with db() as session:
        assert (await CircuitRepository(session).get(cid)).provenance[BOUND_AT_IMPORT] == [0]


@pytest.mark.parametrize("stored, refused", [("unbound", True), ("bind", False)])
def test_a_row_from_before_the_record_reads_its_stored_verdicts(stored, refused):
    """A row imported before `bound_layers_at_import`: its `per_sae_warnings` (the import's, until an activation)."""
    from types import SimpleNamespace

    from miserver.api.schemas.circuit import CircuitDefinitionV1
    from miserver.services.circuit_service import late_bind_weight_mismatches

    row = SimpleNamespace(provenance={"origin": "file"},
                          per_sae_warnings=[{"layer": 0, "verdict": stored}, {"layer": 1, "verdict": "bind"}])
    definition = CircuitDefinitionV1.model_validate(two_layer_doc())
    entry = SimpleNamespace(layer=0, sae_id=SAE_A, sae=SimpleNamespace(weights_sha256=H_OTHER))
    assert bool(late_bind_weight_mismatches(row, definition, [entry])) is refused


# ----------------------------------------------------------------------------- rows from before the record (review)


async def _as_a_row_from_before_the_record(db, cid: str) -> None:  # noqa: F811
    """Strip `bound_layers_at_import` from a stored row: what a circuit imported before train S-2 looks like."""
    from miserver.db.repositories.circuit_repository import CircuitRepository
    from miserver.services.circuit_service import BOUND_AT_IMPORT

    async with db() as session:
        repo = CircuitRepository(session)
        row = await repo.get(cid)
        provenance = {k: v for k, v in (row.provenance or {}).items() if k != BOUND_AT_IMPORT}
        await repo.update(cid, provenance=provenance)
        assert BOUND_AT_IMPORT not in ((await repo.get(cid)).provenance or {})


async def _stored_record(db, cid: str):  # noqa: F811
    from miserver.db.repositories.circuit_repository import CircuitRepository
    from miserver.services.circuit_service import BOUND_AT_IMPORT

    async with db() as session:
        return ((await CircuitRepository(session).get(cid)).provenance or {}).get(BOUND_AT_IMPORT)


async def test_a_row_from_before_the_record_keeps_its_import_view_after_its_first_activation(h, db):  # noqa: F811
    """Review of train S-2: the first activation of an old row rewrites `per_sae_warnings` (its only import record),
    so it must write `bound_layers_at_import` from the stored verdicts first. Without that write a late layer reads
    bound after one serve, and a later serve on other weights slips through."""
    cid = h.import_(two_layer_doc())["id"]  # nothing attached: both layers unbound at import
    await _as_a_row_from_before_the_record(db, cid)
    h.attach(H_L0, H_L1)
    assert h.activate(cid).json()["success"]
    assert {w["verdict"] for w in h.row(cid)["per_sae_warnings"]} == {"bind"}
    assert await _stored_record(db, cid) == []  # the import's view, read from the verdicts before the rewrite
    assert h.client.post(f"/api/circuits/{cid}/deactivate").json()["success"]
    h.sae(1).weights_sha256 = H_OTHER
    error = _refusal(h.activate(cid))
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [1]
    assert h.steering() == [(0, {}, False), (1, {}, False)]


async def test_a_row_from_before_the_record_that_its_import_bound_with_a_warn_still_serves(h, db):  # noqa: F811
    """E11-6 on an old row: its import bound both layers to other weights (`warn`). It is not refused, and its first
    activation records both layers as bound at import."""
    h.attach(H_OTHER, H_OTHER)
    imported = h.import_(two_layer_doc())
    assert {w["verdict"] for w in imported["per_sae_warnings"]} == {"warn"}
    await _as_a_row_from_before_the_record(db, imported["id"])
    r = h.activate(imported["id"])
    assert r.status_code == 200 and r.json()["success"], r.text
    assert h.steering() == [(0, {3: pytest.approx(2.0)}, True), (1, {5: pytest.approx(4.0)}, True)]
    assert await _stored_record(db, imported["id"]) == [0, 1]


def test_a_recorded_layer_that_is_not_an_integer_is_ignored():
    """`True` is an `int` in Python: a record holding it must not read as layer 1 bound."""
    from types import SimpleNamespace

    from miserver.api.schemas.circuit import CircuitDefinitionV1
    from miserver.services.circuit_service import BOUND_AT_IMPORT, late_bind_weight_mismatches

    definition = CircuitDefinitionV1.model_validate(two_layer_doc())
    entry = SimpleNamespace(layer=1, sae_id=SAE_B, sae=SimpleNamespace(weights_sha256=H_OTHER))
    for recorded, refused in (([True, "1", 1.0], True), ([1], False)):
        row = SimpleNamespace(provenance={BOUND_AT_IMPORT: recorded}, per_sae_warnings=[{"layer": 1, "verdict": "bind"}])
        assert bool(late_bind_weight_mismatches(row, definition, [entry])) is refused, recorded


def test_a_streamed_request_dial_refuses_a_late_layer_now_on_other_weights(h):
    """Review of train S-2: the dial on a STREAMED request runs inside the generator (headers are already sent), so
    the refusal is the stream's error chunk with the same code; nothing is steered."""
    _serving_then_swapped(h)
    before = h.steering()
    with no_cuda():
        r = h.client.post("/v1/chat/completions", json={**CHAT, "stream": True, "steering_intensity": 0.5})
    events = [line[len("data: "):] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]" and len(events) == 2, events  # the error chunk is the stream's only event
    error = json.loads(events[0])["error"]
    assert error["code"] == "invalid_feature_index", error
    assert H_L1[:12] in error["message"] and H_OTHER[:12] in error["message"]
    assert h.steering() == before

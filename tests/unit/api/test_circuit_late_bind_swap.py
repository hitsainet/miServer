# ruff: noqa: F811 - pytest fixtures imported from the S-1/S-2 late-bind files are redefined as arguments
"""A circuit layer bound at import and since steered through ANOTHER SAE is judged as a late bind (train S-3).

Operator decision LATE-BIND-SWAP (2026-11-28, suite `0xcc/decisions_2026-11-28.md`): "bound at import" means the exact
SAE whose weights the import compared. Train S-2 judged it per layer (`provenance.bound_layers_at_import`), so a circuit
imported with SAE A attached at L1 kept its warn and served when A was later replaced at L1 by a same-shape SAE B with
other weights. Now the import also records WHICH SAE each bound layer compared (`provenance.bound_saes_at_import`: id
and `weights_sha256`), and a serve through any other SAE there (another id, or the same id whose known hash is not
the recorded one) is judged as a late bind: refused when the definition's hash and the SAE's are both known and
differ, with each path's existing refusal (no answer-contract change), the refusal naming the import's SAE
(`import_sae_id`, `import_weights_sha256`). The same SAE keeps its warn (E11-6); an unknown hash is not compared.

Paths, as S-2 covers them: activation (full, slice, concurrent, overlap), `PUT /api/circuits/active/intensity`, a
request's `steering_intensity` (chat, streamed chat, a batch row). The dial and intensity paths meet a swapped SAE
under a SERVING circuit only if the registry changes without a detach (RR-8 deactivates the circuit on a detach); the
tests replace the registry entry under the circuit to reach them, as defence in depth.

Real routes, a real `InferenceService` over a tiny real Llama, real `LoadedSAE`s hooked into it, the real serving math,
SQLite (the S-2 harness, `test_circuit_late_bind_weights.py`).

Controls: record `0xcc/reviews/train_s3_2026-11-28.md`.
"""

from __future__ import annotations

import json

import pytest

from tests.unit.api.test_circuit_late_bind_weights import (  # noqa: F401 - fixtures
    CHAT,
    H_L0,
    H_L1,
    H_OTHER,
    _claimed_layers,
    _refusal,
    clean_state,
    db,
    h,
    one_layer_doc,
    two_layer_doc,
)
from tests.unit.f28_fixtures import SAE_A, SAE_B, attach, no_cuda

SAE_C = "sae_gamma"
SAE_D = "sae_delta"


def swap(h, layer: int, sae_id: str, weights_sha256: str | None, *, seed: int = 31) -> None:
    """Replace whatever SAE is attached at `layer` with a real SAE `sae_id` (same shape) whose hash is `weights_sha256`.

    Removes the old entry from the registry and its hook from the model (what a detach leaves), then hooks the new
    one. Works under a serving circuit too: nothing here touches the circuit's row.
    """
    from miserver.services.sae_service import AttachedSAEState

    state = AttachedSAEState()
    old = state.by_layer(layer)
    assert old is not None, f"nothing attached at L{layer}"
    state.clear(old.sae_id, layer)
    h.served.saes.pop((old.sae_id, layer), None)
    new = attach(h.model, [(sae_id, layer, seed + layer)])
    new.sae(sae_id, layer).weights_sha256 = weights_sha256
    h.served.saes.update(new.saes)
    h.served.handles.extend(new.handles)


def steering() -> list[tuple[str, int, dict, bool]]:
    """Every attached entry's (id, layer, values, enabled), by layer."""
    from miserver.services.sae_service import AttachedSAEState

    return sorted(
        ((e.sae_id, e.layer, e.sae.get_steering_values(), e.sae.is_steering_enabled)
         for e in AttachedSAEState().entries()),
        key=lambda t: t[1],
    )


def _bound_at_import(h, doc=None) -> str:
    """A circuit imported with A (its declared weights) at L0 and B (its declared weights) at L1: both bind."""
    h.attach(H_L0, H_L1)
    imported = h.import_(doc or two_layer_doc())
    assert {w["layer"]: w["verdict"] for w in imported["per_sae_warnings"]} == {0: "bind", 1: "bind"}
    return imported["id"]


def _swap_item(layer: int, now: str, import_id: str, import_hash) -> dict:
    return {
        "layer": layer, "attached_sae_id": now,
        "declared_weights_sha256": (H_L0, H_L1)[layer], "attached_weights_sha256": H_OTHER,
        "import_sae_id": import_id, "import_weights_sha256": import_hash,
    }


async def _stored_provenance(db, cid: str) -> dict:  # noqa: F811
    from miserver.db.repositories.circuit_repository import CircuitRepository

    async with db() as session:
        return (await CircuitRepository(session).get(cid)).provenance or {}


# ----------------------------------------------------------------------------- activation, full serve


@pytest.mark.parametrize("layer", [0, 1], ids=["L0", "L1"])
def test_a_layer_bound_at_import_then_swapped_for_other_weights_is_refused(h, layer):
    cid = _bound_at_import(h)
    swap(h, layer, SAE_C, H_OTHER)

    error = _refusal(h.activate(cid))
    assert error["details"]["circuit_id"] == cid
    assert error["details"]["late_bind_weights_mismatch"] == [
        _swap_item(layer, SAE_C, (SAE_A, SAE_B)[layer], (H_L0, H_L1)[layer])
    ]
    assert (H_L0, H_L1)[layer][:12] in error["message"] and H_OTHER[:12] in error["message"]
    assert (SAE_A, SAE_B)[layer] in error["message"]  # the import's SAE is named
    assert all(values == {} and not enabled for _, _, values, enabled in steering())
    assert _claimed_layers(h.claims(), cid) == set()
    assert h.row(cid)["is_active"] is False


def test_the_same_sae_reattached_keeps_serving(h):
    """E11-6: a detach and re-attach of the SAE the import compared is that SAE: not judged."""
    h.attach(H_OTHER, H_OTHER)  # other weights than declared: the import warns at both layers
    cid = h.import_(two_layer_doc())["id"]
    swap(h, 1, SAE_B, H_OTHER)  # the same SAE, the same file, hooked again
    r = h.activate(cid)
    assert r.status_code == 200 and r.json()["success"], r.text
    assert {w["verdict"] for w in r.json()["data"]["per_sae_warnings"]} == {"warn"}
    assert [(sid, values) for sid, _, values, _ in steering()] == [
        (SAE_A, {3: pytest.approx(2.0)}), (SAE_B, {5: pytest.approx(4.0)})
    ]


def test_the_same_id_with_other_weights_is_another_sae(h):
    """An SAE re-downloaded under the same id from a moved revision is another file: its known hash differs from the
    recorded one, so the layer is judged, and it differs from the declared one: refused."""
    cid = _bound_at_import(h)
    h.sae(1).weights_sha256 = H_OTHER
    error = _refusal(h.activate(cid))
    assert error["details"]["late_bind_weights_mismatch"] == [_swap_item(1, SAE_B, SAE_B, H_L1)]


def test_a_swap_is_judged_against_the_definition_not_the_import(h):
    """The import bound L1 to other weights (warn); the SAE now there is the one the definition was built on. A late
    bind compares the definition's hash, so it serves, though it is not the import's SAE."""
    h.attach(H_L0, H_OTHER)
    cid = h.import_(two_layer_doc())["id"]
    swap(h, 1, SAE_C, H_L1)
    r = h.activate(cid)
    assert r.status_code == 200 and r.json()["success"], r.text
    assert [(sid, values) for sid, _, values, _ in steering()] == [
        (SAE_A, {3: pytest.approx(2.0)}), (SAE_C, {5: pytest.approx(4.0)})
    ]


@pytest.mark.parametrize(
    "declared, now",
    [((H_L0, H_L1), None), ((H_L0, None), H_OTHER)],
    ids=["swapped-in-sae-unknown", "definition-silent-at-L1"],
)
def test_a_swap_with_an_unknown_hash_serves(h, declared, now):
    h.attach(H_L0, H_L1)
    cid = h.import_(two_layer_doc(declared=declared))["id"]
    swap(h, 1, SAE_C, now)
    r = h.activate(cid)
    assert r.status_code == 200 and r.json()["success"], r.text
    assert steering()[1][:3] == (SAE_C, 1, {5: pytest.approx(4.0)})


def test_a_recorded_hash_that_was_unknown_compares_the_id_alone(h):
    """The import's SAE had no hash: the same id later reporting one is still that SAE (warn kept, as before)."""
    h.attach(H_L0, None)
    cid = h.import_(two_layer_doc())["id"]
    h.sae(1).weights_sha256 = H_OTHER
    r = h.activate(cid)
    assert r.status_code == 200 and r.json()["success"], r.text


# ----------------------------------------------------------------------------- slice and concurrent serving


def test_a_slice_serve_through_a_swapped_layer_is_refused_before_the_slice_is_made(h):
    h.attach(H_L0, None, layers=(0,))  # only L0 attached: L0 binds to A, L1 unbound
    cid = h.import_(two_layer_doc())["id"]
    swap(h, 0, SAE_C, H_OTHER)
    error = _refusal(h.activate(cid))
    assert error["details"]["late_bind_weights_mismatch"] == [_swap_item(0, SAE_C, SAE_A, H_L0)]
    h.cluster_service.import_definition.assert_not_awaited()
    assert steering() == [(SAE_C, 0, {}, False)]


def test_a_second_circuit_on_a_swapped_layer_is_refused_and_the_first_keeps_serving(h):
    h.attach(H_L0, H_L1)
    second = h.import_(one_layer_doc("second-L1", 1, H_L1, 5))["id"]  # bound to B at L1
    first = h.import_(one_layer_doc("first-L0", 0, H_L0, 3))["id"]
    assert h.activate(first).json()["success"]
    swap(h, 1, SAE_C, H_OTHER)
    before = steering()
    assert before[0][2] and before[1] == (SAE_C, 1, {}, False)

    error = _refusal(h.activate(second))
    assert error["details"]["late_bind_weights_mismatch"] == [_swap_item(1, SAE_C, SAE_B, H_L1)]
    assert steering() == before
    assert _claimed_layers(h.claims(), first) == {0} and _claimed_layers(h.claims(), second) == set()


def test_an_overlapping_circuit_on_a_swapped_layer_is_refused_even_with_the_override(h, monkeypatch):
    from miserver.core.config import settings

    monkeypatch.setattr(settings, "CIRCUIT_ALLOW_CONCURRENT", True)
    h.attach(H_L0, H_L1)
    both = h.import_(two_layer_doc("both"))["id"]
    first = h.import_(one_layer_doc("first-L0", 0, H_L0, 6))["id"]
    assert h.activate(first).json()["success"]
    swap(h, 1, SAE_C, H_OTHER)
    before = steering()

    error = _refusal(h.activate(both, allow_layer_overlap="true"))
    assert [m["layer"] for m in error["details"]["late_bind_weights_mismatch"]] == [1]
    assert steering() == before
    assert _claimed_layers(h.claims(), both) == set()


# ----------------------------------------------------------------------------- the dials, under a serving circuit


def _serving_then_swapped(h) -> str:
    """A circuit bound at import, serving; then L1's SAE replaced under it by another SAE with other weights."""
    cid = _bound_at_import(h)
    assert h.activate(cid).json()["success"]
    swap(h, 1, SAE_C, H_OTHER)
    return cid


def test_the_management_dial_refuses_a_swapped_layer(h):
    cid = _serving_then_swapped(h)
    before = steering()
    error = _refusal(h.client.put("/api/circuits/active/intensity", json={"intensity": 0.5}))
    assert error["details"]["circuit_id"] == cid
    assert error["details"]["late_bind_weights_mismatch"] == [_swap_item(1, SAE_C, SAE_B, H_L1)]
    assert steering() == before
    assert h.row(cid)["intensity"] == pytest.approx(1.0)  # refused before the DB write


def test_the_management_dial_reapplies_when_the_same_saes_are_attached(h):
    cid = _bound_at_import(h)
    assert h.activate(cid).json()["success"]
    r = h.client.put("/api/circuits/active/intensity", json={"intensity": 0.5})
    assert r.status_code == 200 and r.json()["data"]["reapplied"] is True, r.text


def _dial(h, value, **extra):
    with no_cuda():
        return h.client.post("/v1/chat/completions", json={**CHAT, "steering_intensity": value, **extra})


def test_a_request_dial_refuses_a_swapped_layer(h):
    _serving_then_swapped(h)
    before = steering()
    r = _dial(h, 0.5)
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["code"] == "invalid_feature_index"
    assert H_L1[:12] in error["message"] and H_OTHER[:12] in error["message"] and SAE_B in error["message"]
    assert steering() == before


def test_a_request_dial_with_the_same_saes_dials(h):
    cid = _bound_at_import(h)
    assert h.activate(cid).json()["success"]
    r = _dial(h, 0.5)
    assert r.status_code == 200, r.text
    assert r.headers["X-miLLM-Steering"] == f'circuit;id="{cid}";intensity="0.5"'


def test_a_streamed_request_dial_refuses_a_swapped_layer(h):
    _serving_then_swapped(h)
    before = steering()
    r = _dial(h, 0.5, stream=True)
    events = [line[len("data: "):] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]" and len(events) == 2, events
    error = json.loads(events[0])["error"]
    assert error["code"] == "invalid_feature_index", error
    assert H_OTHER[:12] in error["message"]
    assert steering() == before


async def test_a_batch_row_refuses_a_swapped_layer(h):
    from miserver.core.errors import InvalidFeatureIndexError
    from miserver.services.batch.executors import error_response
    from tests.unit.f28_fixtures import chat

    _serving_then_swapped(h)
    before = steering()
    with no_cuda(), pytest.raises(InvalidFeatureIndexError) as refused:
        await h.svc.create_chat_completion(chat(steering_intensity=0.5))
    assert refused.value.details["late_bind_weights_mismatch"] == [_swap_item(1, SAE_C, SAE_B, H_L1)]
    assert steering() == before
    status, body = await error_response("/v1/chat/completions", refused.value)
    assert status == 400 and body["error"]["code"] == "invalid_feature_index"


# ----------------------------------------------------------------------------- the record


async def test_the_import_records_which_sae_each_bound_layer_compared(h, db):  # noqa: F811
    from miserver.services.circuit_service import SAES_AT_IMPORT

    h.attach(H_L0, None, layers=(0,))
    cid = h.import_(two_layer_doc())["id"]
    assert (await _stored_provenance(db, cid))[SAES_AT_IMPORT] == [
        {"layer": 0, "sae_id": SAE_A, "weights_sha256": H_L0}
    ]


async def test_activation_keeps_the_imports_sae_not_its_own(h, db):  # noqa: F811
    """A swap to the definition's own weights serves (judged, equal); the record still names the import's SAE, so a
    later swap is reported against it."""
    from miserver.services.circuit_service import SAES_AT_IMPORT

    cid = _bound_at_import(h)
    swap(h, 1, SAE_C, H_L1)
    assert h.activate(cid).json()["success"]
    assert {w["layer"]: w["sae_id"] for w in h.row(cid)["per_sae_warnings"]} == {0: SAE_A, 1: SAE_C}
    assert (await _stored_provenance(db, cid))[SAES_AT_IMPORT] == [
        {"layer": 0, "sae_id": SAE_A, "weights_sha256": H_L0},
        {"layer": 1, "sae_id": SAE_B, "weights_sha256": H_L1},
    ]
    assert h.client.post(f"/api/circuits/{cid}/deactivate").json()["success"]
    swap(h, 1, SAE_D, H_OTHER)
    error = _refusal(h.activate(cid))
    assert error["details"]["late_bind_weights_mismatch"] == [_swap_item(1, SAE_D, SAE_B, H_L1)]


# ----------------------------------------------------------------------------- rows from before the record


async def _as_a_row_from_before_s3(db, cid: str, *, verdict_ids: bool = True) -> None:  # noqa: F811
    """Strip `bound_saes_at_import` (what a row imported by train S-2 holds); optionally the verdicts' SAE ids too."""
    from miserver.db.repositories.circuit_repository import CircuitRepository
    from miserver.services.circuit_service import SAES_AT_IMPORT

    async with db() as session:
        repo = CircuitRepository(session)
        row = await repo.get(cid)
        provenance = {k: v for k, v in (row.provenance or {}).items() if k != SAES_AT_IMPORT}
        verdicts = [dict(v) for v in row.per_sae_warnings or []]
        if not verdict_ids:
            for v in verdicts:
                v.pop("sae_id", None)
        await repo.update(cid, provenance=provenance, per_sae_warnings=verdicts)


async def test_a_row_from_before_the_record_reads_the_imports_sae_from_its_verdicts(h, db):  # noqa: F811
    """The fallback: a row without `bound_saes_at_import` reads its stored `bind`/`warn` verdicts' SAE ids (the
    import's until its first activation), with no hash. Another SAE at a bound layer is judged."""
    cid = _bound_at_import(h)
    await _as_a_row_from_before_s3(db, cid)
    swap(h, 1, SAE_C, H_OTHER)
    error = _refusal(h.activate(cid))
    assert error["details"]["late_bind_weights_mismatch"] == [_swap_item(1, SAE_C, SAE_B, None)]


async def test_a_row_from_before_the_record_records_that_reading_at_its_first_activation(h, db):  # noqa: F811
    """Its first activation rewrites the verdicts (to the SAEs it served), so it writes the reading first: a later
    swap is still reported against the import's SAE, not the one that first activation served."""
    from miserver.services.circuit_service import SAES_AT_IMPORT

    cid = _bound_at_import(h)
    await _as_a_row_from_before_s3(db, cid)
    swap(h, 1, SAE_C, H_L1)  # the definition's weights: judged, equal, serves
    assert h.activate(cid).json()["success"]
    assert (await _stored_provenance(db, cid))[SAES_AT_IMPORT] == [
        {"layer": 0, "sae_id": SAE_A, "weights_sha256": None},
        {"layer": 1, "sae_id": SAE_B, "weights_sha256": None},
    ]
    assert h.client.post(f"/api/circuits/{cid}/deactivate").json()["success"]
    swap(h, 1, SAE_D, H_OTHER)
    error = _refusal(h.activate(cid))
    assert error["details"]["late_bind_weights_mismatch"] == [_swap_item(1, SAE_D, SAE_B, None)]


async def test_a_row_from_before_the_record_with_no_sae_in_its_verdicts_keeps_its_warn(h, db):  # noqa: F811
    """Nothing names the import's SAE: the bound layer is not judged (S-2's behaviour, the documented residue)."""
    cid = _bound_at_import(h)
    await _as_a_row_from_before_s3(db, cid, verdict_ids=False)
    swap(h, 1, SAE_C, H_OTHER)
    r = h.activate(cid)
    assert r.status_code == 200 and r.json()["success"], r.text


def test_a_malformed_record_entry_names_no_sae():
    """`True` is an `int`; a record entry without a string id, or with a bool layer, names nothing."""
    from types import SimpleNamespace

    from miserver.services.circuit_service import SAES_AT_IMPORT, saes_at_import

    row = SimpleNamespace(per_sae_warnings=[], provenance={SAES_AT_IMPORT: [
        {"layer": True, "sae_id": SAE_B}, {"layer": 0, "sae_id": None}, {"layer": "1", "sae_id": SAE_B}, "x",
        {"layer": 2, "sae_id": SAE_C, "weights_sha256": "not-a-hash"},
    ]})
    assert saes_at_import(row) == {2: {"sae_id": SAE_C, "weights_sha256": None}}


def test_the_fallback_reads_only_the_verdicts_that_bound():
    """An `unbound` verdict names the DEFINITION's SAE id and a `block` one an SAE that did not bind; neither is an SAE
    the import compared, so a row from before the record reads neither as the import's SAE (review of train S-3: the
    filter's removal survived every route test)."""
    from types import SimpleNamespace

    from miserver.services.circuit_service import saes_at_import

    row = SimpleNamespace(provenance={"origin": "file"}, per_sae_warnings=[
        {"layer": 0, "verdict": "block", "sae_id": SAE_A},
        {"layer": 1, "verdict": "unbound", "sae_id": SAE_B},
        {"layer": 2, "verdict": "warn", "sae_id": SAE_C},
        {"layer": 3, "verdict": "bind", "sae_id": SAE_D},
    ])
    assert saes_at_import(row) == {2: {"sae_id": SAE_C, "weights_sha256": None},
                                   3: {"sae_id": SAE_D, "weights_sha256": None}}

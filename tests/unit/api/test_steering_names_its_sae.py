"""DEF-8 (operator ENH015-DEF8, 2026-12-01; train S-7; ENH-014 PW1 FPRD O-3): the global steering routes say which
attached SAE they act on, and can be told which.

Through the LIVE app (`create_app`), with two REAL `LoadedSAE`s hooked into the served tiny model: `sae_alpha` at
layer 0 (attached first) and `sae_beta` at layer 1 (`test_relayed_routes_answer._saes`).

- `SteeringStatus` names the SAE its values belong to (`sae_id`, `layer`): the first attached when no target is named
  (old behaviour), and the named one otherwise; both null when no SAE is attached.
- Every `/api/saes/steering*` route takes an optional target (`sae_id`, `layer`: body fields of the two POST writes,
  query parameters of the rest) and touches ONLY that entry's SAE; the other attached SAE's values and switch are
  unchanged.
- A target matching no attached entry is refused (400 `SAE_NOT_ATTACHED`, naming what is attached), and one matching
  several (an SAE attached at two layers, named without its layer) is refused (400 `INVALID_PARAMETER`); nothing is
  written either way.
"""

from __future__ import annotations

import pytest

from tests.unit.api.test_relayed_routes_answer import SAE_A, SAE_B, _saes, ctx  # noqa: F401 - fixture

STEERING = "/api/saes/steering"


def _sae(c, sae_id: str, layer: int):
    return c.extra["saes"].saes[(sae_id, layer)]


def _state(c) -> dict[str, tuple[bool, dict[int, float]]]:
    return {sid: (_sae(c, sid, layer).is_steering_enabled, _sae(c, sid, layer).get_steering_values())
            for sid, layer in ((SAE_A, 0), (SAE_B, 1))}


def _ok(response) -> dict:
    assert response.status_code == 200, response.text
    return response.json()["data"]


async def test_without_a_target_the_first_attached_sae_is_steered_and_named(ctx):  # noqa: F811
    _saes(ctx)
    data = _ok(ctx.client.post(STEERING, json={"feature_idx": 3, "value": 4.0}))
    assert (data["sae_id"], data["layer"]) == (SAE_A, 0)
    assert data["values"] == {"3": 4.0} and data["enabled"] is True
    assert _state(ctx) == {SAE_A: (True, {3: 4.0}), SAE_B: (False, {})}
    got = _ok(ctx.client.get(STEERING))
    assert (got["sae_id"], got["layer"], got["values"]) == (SAE_A, 0, {"3": 4.0})


async def test_with_no_sae_attached_the_answer_names_none(ctx):  # noqa: F811
    data = _ok(ctx.client.get(STEERING))
    assert data == {"enabled": False, "values": {}, "sae_id": None, "layer": None,
                    # ENH-018 049 (FR-049.15, FR-049.11): the unit, the norms and the range are always named.
                    "strength_unit": "raw_decoder_absolute", "norms": {},
                    "range": {"value": 300.0, "source": {"kind": "to_be_measured", "ref": "relative-strength-study"}}}


async def test_a_post_naming_the_second_sae_steers_only_it(ctx):  # noqa: F811
    _saes(ctx)
    data = _ok(ctx.client.post(STEERING, json={"feature_idx": 2, "value": -3.0, "sae_id": SAE_B}))
    assert (data["sae_id"], data["layer"], data["values"]) == (SAE_B, 1, {"2": -3.0})
    assert _state(ctx) == {SAE_A: (False, {}), SAE_B: (True, {2: -3.0})}


async def test_a_batch_naming_a_layer_steers_the_sae_at_that_layer(ctx):  # noqa: F811
    _saes(ctx)
    data = _ok(ctx.client.post(f"{STEERING}/batch", json={"steering": {"1": 1.5, "4": 2.0}, "layer": 1}))
    assert (data["sae_id"], data["layer"]) == (SAE_B, 1)
    assert _state(ctx) == {SAE_A: (False, {}), SAE_B: (True, {1: 1.5, 4: 2.0})}


async def test_the_query_routes_act_on_the_named_sae_only(ctx):  # noqa: F811
    _saes(ctx)
    _ok(ctx.client.post(f"{STEERING}/batch", json={"steering": {"1": 1.0, "2": 2.0}}))  # alpha, the first
    _ok(ctx.client.post(f"{STEERING}/batch", json={"steering": {"5": 5.0, "6": 6.0}, "sae_id": SAE_B}))
    target = {"sae_id": SAE_B, "layer": 1}
    got = _ok(ctx.client.get(STEERING, params=target))
    assert (got["sae_id"], got["values"]) == (SAE_B, {"5": 5.0, "6": 6.0})
    off = _ok(ctx.client.post(f"{STEERING}/disable", params=target))
    assert (off["sae_id"], off["enabled"]) == (SAE_B, False)
    assert _state(ctx) == {SAE_A: (True, {1: 1.0, 2: 2.0}), SAE_B: (False, {5: 5.0, 6: 6.0})}
    on = _ok(ctx.client.post(f"{STEERING}/enable", params=target))
    assert (on["sae_id"], on["enabled"]) == (SAE_B, True)
    one = _ok(ctx.client.delete(f"{STEERING}/5", params=target))
    assert (one["sae_id"], one["values"]) == (SAE_B, {"6": 6.0})
    gone = _ok(ctx.client.delete(STEERING, params={"sae_id": SAE_B}))
    assert (gone["sae_id"], gone["layer"], gone["values"], gone["enabled"]) == (SAE_B, 1, {}, False)
    assert _state(ctx) == {SAE_A: (True, {1: 1.0, 2: 2.0}), SAE_B: (False, {})}


@pytest.mark.parametrize(("method", "path", "kw"), [
    ("post", STEERING, {"json": {"feature_idx": 1, "value": 1.0, "sae_id": "sae_absent"}}),
    ("post", f"{STEERING}/batch", {"json": {"steering": {"1": 1.0}, "layer": 7}}),
    ("get", STEERING, {"params": {"sae_id": SAE_A, "layer": 1}}),
    ("post", f"{STEERING}/enable", {"params": {"sae_id": "sae_absent"}}),
    ("delete", STEERING, {"params": {"layer": 9}}),
])
async def test_a_target_that_is_not_attached_is_refused_and_nothing_moves(ctx, method, path, kw):  # noqa: F811
    _saes(ctx)
    before = _state(ctx)
    response = getattr(ctx.client, method)(path, **kw)
    assert response.status_code == 400, response.text
    error = response.json()["error"]
    assert error["code"] == "SAE_NOT_ATTACHED"
    assert error["details"]["attached"] == [{"sae_id": SAE_A, "layer": 0}, {"sae_id": SAE_B, "layer": 1}]
    assert _state(ctx) == before


async def test_an_sae_attached_at_two_layers_named_without_its_layer_is_refused(ctx):  # noqa: F811
    from tests.unit.f28_fixtures import attach

    _saes(ctx)
    attach(ctx.h.model, [(SAE_A, 1, 13)])  # alpha now at layers 0 and 1
    before = _state(ctx)
    response = ctx.client.post(STEERING, json={"feature_idx": 1, "value": 1.0, "sae_id": SAE_A})
    assert response.status_code == 400, response.text
    assert response.json()["error"]["code"] == "INVALID_PARAMETER"
    assert "Name both sae_id and layer" in response.json()["error"]["message"]
    assert _state(ctx) == before
    named = _ok(ctx.client.post(STEERING, json={"feature_idx": 1, "value": 1.0, "sae_id": SAE_A, "layer": 1}))
    assert (named["sae_id"], named["layer"]) == (SAE_A, 1)
    assert _state(ctx) == before, "layer 0's alpha and beta are untouched"


async def test_a_targeted_write_broadcasts_the_first_sae_state_unmixed(ctx, monkeypatch):  # noqa: F811
    """Review S-7 F1: `steering:update` has no SAE field and describes the FIRST attached SAE (the shared store and
    the status bar read it). A write on another SAE must not broadcast THAT SAE's switch beside the first SAE's
    values: disabling beta while alpha steers once told every client alpha was off."""
    from miserver.api.routes.management import saes as saes_route

    sent: list[dict] = []

    async def capture(**kw):
        sent.append(kw)

    monkeypatch.setattr(saes_route.progress_emitter, "emit_steering_changed", capture)
    _saes(ctx)
    _ok(ctx.client.post(STEERING, json={"feature_idx": 3, "value": 4.0}))  # alpha on, {3: 4.0}
    assert sent == [{"enabled": True, "values": {"3": 4.0}, "active_count": 1}]
    _ok(ctx.client.post(STEERING, json={"feature_idx": 2, "value": 1.0, "sae_id": SAE_B}))
    _ok(ctx.client.post(f"{STEERING}/disable", params={"sae_id": SAE_B}))
    _ok(ctx.client.delete(STEERING, params={"sae_id": SAE_B}))
    assert len(sent) == 4
    assert all(s == {"enabled": True, "values": {"3": 4.0}, "active_count": 1} for s in sent[1:]), sent
    _ok(ctx.client.post(f"{STEERING}/disable"))  # untargeted: alpha itself, as before
    assert sent[-1] == {"enabled": False, "values": {"3": 4.0}, "active_count": 1}


async def test_clearing_the_last_feature_turns_that_sae_off(ctx):  # noqa: F811
    """Review S-7 F2 (mutation D6 survived the whole API suite): removing the last steered feature disables steering
    on THAT SAE, so the answer is never "enabled" with an empty, no-op delta; a feature left keeps it on."""
    _saes(ctx)
    _ok(ctx.client.post(f"{STEERING}/batch", json={"steering": {"1": 1.0, "2": 2.0}}))
    _ok(ctx.client.post(f"{STEERING}/batch", json={"steering": {"5": 5.0}, "sae_id": SAE_B}))
    kept = _ok(ctx.client.delete(f"{STEERING}/1"))
    assert (kept["enabled"], kept["values"]) == (True, {"2": 2.0})
    last = _ok(ctx.client.delete(f"{STEERING}/5", params={"sae_id": SAE_B}))
    assert (last["sae_id"], last["enabled"], last["values"]) == (SAE_B, False, {})
    assert _state(ctx) == {SAE_A: (True, {2: 2.0}), SAE_B: (False, {})}
    first_last = _ok(ctx.client.delete(f"{STEERING}/2"))
    assert (first_last["sae_id"], first_last["enabled"]) == (SAE_A, False)
    assert _state(ctx)[SAE_A] == (False, {})

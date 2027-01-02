"""ENH-016 048 tasks 3.1, 3.3, 3.6, 3.7, 3.8 (FR-048.5, .7, .9, .13, .18): activation in FR-048.5's order, the seven
refusals (no claim, no hook, inactive row), the gate rules (D18, the override), the activation-time direction recheck
(M18, M36), deactivation (handles 0, epoch bump, claims released, deferred removal reaped at admission), the ledger
wiring at dispatch, the `jlens` report item, and several profiles on disjoint layers.

Real pieces: the 4-layer tiny Llama resident, a lens imported through the real store, the real session and claim
registry, lane C's real `JLensWriteHooker` and primitives. Faked: the admission slot (a counting context manager) and
the lens gate state (046's `jlens_gate.state`, which reads a miWorkbench gate record the fixture lens lacks).
"""

from __future__ import annotations

import contextlib
from pathlib import Path

import pytest
import sqlalchemy as sa
import torch

from miserver.core.config import settings
from miserver.core.errors import (
    InsufficientMemoryError,
    JLensDirectionMismatchError,
    JLensLayerBudgetError,
    JLensLayerContentionError,
    JLensLensStaleError,
    JLensNoGoError,
    JLensNotMountedError,
    JLensUngatedError,
    ModelNotResidentError,
)
from miserver.db.models.circuit_layer_claim import CircuitLayerClaim
from miserver.db.models.jlens_profile import JLensProfile
from miserver.ml.layer_resolution import get_layer
from miserver.services import jlens_gate, jlens_mount, jlens_store
from miserver.services import jlens_profile_service as svc
from miserver.services.jlens_runtime import JLensRuntime
from miserver.services.jlens_write_ledger import LEDGER
from tests.support import jlens_mount_fixtures as mf
from tests.support import jlens_profile_fixtures as pf

pytestmark = pytest.mark.usefixtures("app_db")
LOCAL = "1" * 64
IDENTITY = {"repo_id": mf.REPO, "revision": "a" * 40, "quantization": "FP32"}


class Slot:
    def __init__(self) -> None:
        self.entered = 0

    @contextlib.asynccontextmanager
    async def hold_admission(self):
        self.entered += 1
        yield


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    JLensRuntime().reset()
    LEDGER.reset()
    yield root
    for p in JLensRuntime().installed():
        for h in p.handles.values():
            h.remove()
    JLensRuntime().reset()
    jlens_mount.reset_for_tests()
    mf.clear()


@pytest.fixture
async def world(app_db, jroot, monkeypatch):
    loaded = mf.install()
    row = await mf.import_lens(app_db, jroot, identity=IDENTITY)
    W = loaded.model.get_output_embeddings().weight.detach()
    gate = {"state": "go"}
    monkeypatch.setattr(jlens_gate, "state", lambda _row: gate["state"])
    lens = pf.mount_host(row.id, row.lens_sha256, {L: torch.zeros(1) for L in (0, 1, 2, 3)})

    def doc(**kw):
        ids = kw.pop("ids", [40])
        layers = kw.pop("layers", [2])
        dirs = kw.pop("directions", None) or [pf.direction("w40", ids, layers, [pf.mean_row_unit(W, ids)])]
        return pf.profile(shipped=row.lens_sha256, local=LOCAL, directions=dirs, layers=layers, **kw)

    async def imported(**kw):
        async with app_db() as s:
            return await svc.import_(s, doc(**kw))

    return type("W", (), {"row": row, "W": W, "doc": staticmethod(doc), "loaded": loaded, "gate": gate,
                          "lens": lens, "imported": staticmethod(imported)})


async def _activate(app_db, pid, slot=None, **kw):
    kw.setdefault("acknowledge_layer_budget", True)  # the 4-layer fixture's budget is 1 layer
    async with app_db() as s:
        return await svc.activate(s, slot or Slot(), pid, **kw)


async def _live_claims(app_db):
    async with app_db() as s:
        return (await s.execute(sa.select(CircuitLayerClaim).where(
            CircuitLayerClaim.released_at.is_(None)))).scalars().all()


async def _row(app_db, pid):
    async with app_db() as s:
        return await s.get(JLensProfile, pid)


def _hooks(model, layer) -> int:
    return len(get_layer(model, layer)._forward_hooks)


# --- 3.1 the happy path and the order -------------------------------------------------------------------------


async def test_activation_claims_installs_one_hook_per_layer_marks_active_and_bumps_the_epoch(app_db, world):
    from miserver.services.sae_service import AttachedSAEState

    row = await world.imported(layers=[1, 2])
    slot = Slot()
    before = AttachedSAEState().steering_epoch
    ans = await _activate(app_db, row.id, slot)
    assert slot.entered == 1
    assert ans["active"] and ans["claims"] == [1, 2] and ans["lens_gate"] == "go" and ans["ungated_override"] is False
    assert sorted(c.layer for c in await _live_claims(app_db)) == [1, 2]
    assert [_hooks(world.loaded.model, L) for L in (0, 1, 2, 3)] == [0, 1, 1, 0]
    assert JLensRuntime().handle_count(row.id) == 2
    assert AttachedSAEState().steering_epoch == before + 1
    stored = await _row(app_db, row.id)
    assert stored.is_active and stored.direction_check == "pass" and stored.mount_fact is not None
    again = await _activate(app_db, row.id)  # idempotent
    assert again["already_active"] and JLensRuntime().handle_count(row.id) == 2


async def test_go_at_larger_scale_activates_with_no_override_and_says_so(app_db, world):  # D18, M9
    world.gate["state"] = "go_at_larger_scale"
    row = await world.imported()
    ans = await _activate(app_db, row.id)
    assert ans["lens_gate"] == "go_at_larger_scale" and ans["ungated_override"] is False


async def test_an_ungated_lens_with_a_standing_override_activates_and_carries_it(app_db, world, monkeypatch):
    world.gate["state"] = "ungated"
    row = await world.imported()

    async def standing(_s, sha, use):
        assert sha == world.row.lens_sha256 and use == "intervene"
        return type("O", (), {"id": "jo_1", "approval_id": "apr_override"})

    monkeypatch.setattr(jlens_gate, "standing_override", standing)
    ans = await _activate(app_db, row.id)
    assert ans["ungated_override"] is True and ans["override_approval_id"] == "apr_override"
    assert JLensRuntime().get(row.id).override is True
    assert (await _row(app_db, row.id)).override_approval_id == "apr_override"


async def test_an_unrecorded_identity_is_ungated_and_needs_the_override(app_db, world):  # D50
    async with app_db() as s:
        from miserver.db.models.jlens_lens import JLensLens

        (await s.get(JLensLens, world.row.id)).identity = None
        await s.commit()
    row = await world.imported()
    with pytest.raises(JLensUngatedError) as info:
        await _activate(app_db, row.id)
    assert info.value.details["identity"] == "not_checked"


def _facts(**kw) -> svc.ActivationFacts:
    base = dict(profile_id="jp_x", name="p", layers=[2], primitive="additive", positions="all", mounted=True,
                gate="go", n_layers=4, lens_id="L", lens_sha256="s")
    base.update(kw)
    return svc.ActivationFacts(**base)


SEVEN = [
    ("resident", dict(resident_error=ModelNotResidentError("x", details={})), ModelNotResidentError),
    ("mounted", dict(mounted=False), JLensNotMountedError),
    ("stale", dict(stale=True, stale_reason="weights_committed"), JLensLensStaleError),
    ("ungated", dict(gate="ungated"), JLensUngatedError),
    ("no_go", dict(gate="no_go"), JLensNoGoError),
    ("contention", dict(incumbents=[{"kind": "circuit", "id": "c1", "name": "c", "layers": [2]}]),
     JLensLayerContentionError),
    ("budget", dict(layers=[0, 1, 2], n_layers=4), JLensLayerBudgetError),
    ("directions", dict(direction_error=JLensDirectionMismatchError("x", details={"reason": "cosine"})),
     JLensDirectionMismatchError),
    ("room", dict(room_error=InsufficientMemoryError("x", details={"gpu_uuid": "GPU-1"})), InsufficientMemoryError),
]


#: 048 9.1: each refusal's `error.next` (the room step's hint is `_room_error`'s, tested below; directions have none).
NEXT = {"resident": "miserver_load_model", "mounted": "miserver_mount_jlens_lens", "stale": "miserver_mount_jlens_lens",
        "ungated": "miserver_request_jlens_ungated_override", "no_go": "miserver_request_jlens_ungated_override",
        "contention": "miserver_deactivate_circuit", "budget": "miserver_activate_jlens_profile",
        "directions": None, "room": None}


@pytest.mark.parametrize("name,kw,err", SEVEN, ids=[s[0] for s in SEVEN])
def test_check_activation_refuses_each_step_with_every_later_step_satisfied(name, kw, err):
    with pytest.raises(err) as info:
        svc.check_activation(_facts(**kw))
    assert info.value.next_tool == NEXT[name]
    # the pre-fix detail named a tool no registry has (`miserver_jlens_override`); the hint is `error.next` now
    assert "next_tool" not in info.value.details


def test_a_room_refusal_names_the_unmount_tool(monkeypatch):
    """048 9.1: `_room_error` keeps the card's facts and adds the unmount hint."""
    from miserver.services import card_room

    def no_room(model, device, mb, what, **kw):
        raise InsufficientMemoryError("no room", details={"gpu_uuid": "GPU-fixture"})

    monkeypatch.setattr(svc, "_direction_bytes_by_device", lambda doc, model, layers: {"cuda:0": ("cuda:0", 1)})
    monkeypatch.setattr(card_room, "refuse_without_room", no_room)
    exc = svc._room_error(None, None, [2])
    assert isinstance(exc, InsufficientMemoryError) and exc.details == {"gpu_uuid": "GPU-fixture"}
    assert exc.next_tool == "miserver_unmount_jlens_lens" and exc.message == "no room"


def test_check_activation_runs_the_steps_in_fr_048_5_order():
    every = {k: v for _n, kw, _e in SEVEN for k, v in kw.items() if k not in ("gate", "layers", "n_layers")}
    every.update(gate="ungated", layers=[0, 1, 2], n_layers=4)
    order = []
    f = _facts(**every)
    for _name, kw, err in SEVEN:
        if _name == "no_go":
            continue
        with pytest.raises(err):
            svc.check_activation(f)
        order.append(err.__name__)
        # satisfy this step and go on
        for k in kw:
            setattr(f, k, _facts().__dict__[k] if k in _facts().__dict__ else None)
        if _name == "ungated":
            f.gate = "go"
        if _name == "budget":
            f.layers, f.n_layers = [2], 4
    assert order == [e.__name__ for n, _k, e in SEVEN if n != "no_go"]
    svc.check_activation(f)


async def test_a_refused_activation_leaves_no_claim_no_hook_and_an_inactive_row(app_db, world):
    world.gate["state"] = "no_go"
    row = await world.imported()
    with pytest.raises(JLensNoGoError):
        await _activate(app_db, row.id)
    assert await _live_claims(app_db) == []
    assert _hooks(world.loaded.model, 2) == 0 and JLensRuntime().get(row.id) is None
    assert not (await _row(app_db, row.id)).is_active


async def test_a_failure_after_the_claim_unwinds_claim_and_handles(app_db, world):
    row = await world.imported(layers=[1, 2])

    class Boom:
        def __init__(self):
            from miserver.ml.jlens_write_hooker import JLensWriteHooker

            self.real, self.n = JLensWriteHooker(), 0

        def install(self, *a, **k):
            self.n += 1
            if self.n == 2:
                raise RuntimeError("second layer fails")
            return self.real.install(*a, **k)

    with pytest.raises(RuntimeError):
        await _activate(app_db, row.id, hooker=Boom())
    assert await _live_claims(app_db) == [] and _hooks(world.loaded.model, 1) == 0
    assert JLensRuntime().get(row.id) is None and not (await _row(app_db, row.id)).is_active


async def test_the_directions_are_rechecked_at_activation_even_when_the_row_says_pass(app_db, world):  # M18
    row = await world.imported()
    assert row.direction_check == "pass"
    with torch.no_grad():  # the unembedding changed in place since import (no stale transition on this path)
        world.loaded.model.get_output_embeddings().weight.mul_(-1.0)
    with pytest.raises(JLensDirectionMismatchError):
        await _activate(app_db, row.id)
    assert await _live_claims(app_db) == []


async def test_an_altered_stored_file_is_refused_at_activation(app_db, world):  # M36
    row = await world.imported()
    path = Path(row.document_path)
    path.write_bytes(path.read_bytes().replace(b'"strength":4.0', b'"strength":5.0'))
    with pytest.raises(JLensDirectionMismatchError) as info:
        await _activate(app_db, row.id)
    assert info.value.details["reason"] == "sha256"


async def test_a_jlens_holder_second_is_refused_naming_the_first(app_db, world):  # 1.7 J-Lens second, M11
    a = await world.imported(layers=[2], profile_id="pa")
    b = await world.imported(layers=[2], profile_id="pb", strength=3.0)
    await _activate(app_db, a.id)
    with pytest.raises(JLensLayerContentionError) as info:
        await _activate(app_db, b.id)
    assert [(i["kind"], i["id"]) for i in info.value.details["all_incumbents"]] == [("jlens_profile", a.id)]


async def test_a_circuit_holder_refuses_a_jlens_activation_on_its_layer(app_db, world):  # 1.7 circuit first
    from miserver.services.circuit_claim_registry import CircuitClaimRegistry

    row = await world.imported(layers=[2])
    from tests.unit.services.test_jlens_coexistence import _circuit

    async with app_db() as s:
        await _circuit(s, "circ_1", layers=(2,))
        await CircuitClaimRegistry(s).claim("circ_1", {2})
        await s.commit()
    with pytest.raises(JLensLayerContentionError) as info:
        await _activate(app_db, row.id)
    assert info.value.details["incumbent"]["kind"] == "circuit"


# --- 3.3 deactivation -----------------------------------------------------------------------------------------


async def test_deactivation_under_the_slot_removes_every_handle_releases_and_bumps(app_db, world):  # M24, M25
    from miserver.services.sae_service import AttachedSAEState

    row = await world.imported(layers=[1, 2])
    await _activate(app_db, row.id)
    before = AttachedSAEState().steering_epoch
    async with app_db() as s:
        ans = await svc.deactivate(s, row.id, reason="operator", inference=Slot())
    assert ans["handles_pending_removal"] is False and ans["released_layers"] == [1, 2]
    assert _hooks(world.loaded.model, 1) == 0 and _hooks(world.loaded.model, 2) == 0
    assert JLensRuntime().get(row.id) is None
    assert AttachedSAEState().steering_epoch == before + 1
    assert await _live_claims(app_db) == []
    stored = await _row(app_db, row.id)
    assert not stored.is_active and stored.deactivated_reason == "operator"


async def test_deactivation_without_the_slot_is_inert_at_once_and_reaped_at_the_next_admission(app_db, world):
    row = await world.imported()
    await _activate(app_db, row.id)
    async with app_db() as s:
        ans = await svc.deactivate(s, row.id, inference=None)
    assert ans["handles_pending_removal"] is True
    p = JLensRuntime().get(row.id)
    assert p.inert and p.removal_pending and 2 not in JLensRuntime().held_layers()
    assert JLensRuntime().reap() == [row.id]
    assert _hooks(world.loaded.model, 2) == 0 and JLensRuntime().get(row.id) is None


async def test_a_request_admitted_before_a_deactivation_reports_changed(app_db, world):  # FR-048.9
    from miserver.services.sae_service import AttachedSAEState
    from miserver.services.steering_report import RequestSteeringRecord, SteeringSnapshot, SteeringStateReader

    row = await world.imported()
    await _activate(app_db, row.id)
    rec = RequestSteeringRecord(kind="none", epoch_at_admission=AttachedSAEState().steering_epoch)
    LEDGER.reset()
    ids = world.loaded.tokenizer("w40 w41", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        world.loaded.model(ids)
    async with app_db() as s:
        await svc.deactivate(s, row.id, inference=None)
    report = await SteeringStateReader().describe(SteeringSnapshot.capture(), rec)
    assert report.header.startswith("jlens;") and report.header.endswith(";changed")


# --- 3.6, 3.7, 3.8 the ledger, the report, wiring, several profiles -------------------------------------------


async def test_a_jlens_only_request_reports_the_item_from_what_the_hook_recorded(app_db, world):  # M6, M7
    from miserver.services.steering_report import SteeringSnapshot, SteeringStateReader

    row = await world.imported(layers=[1, 2])
    await _activate(app_db, row.id)
    LEDGER.reset()
    ids = world.loaded.tokenizer("w40 w41 w42", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        world.loaded.model(ids)
    assert LEDGER.snapshot() == {row.id: 2 * ids.shape[1]}
    report = await SteeringStateReader().describe(SteeringSnapshot.capture())
    assert report.header == f'jlens;id="{row.id}";primitive=additive;layers=2;gate=go'


async def test_no_position_changed_means_no_item(app_db, world):  # M6: never built from the active rows
    from miserver.services.steering_report import SteeringSnapshot, SteeringStateReader

    row = await world.imported(directions=[pf.direction("w40", [40], [2], [pf.mean_row_unit(world.W, [40])],
                                                        positions="generated")])
    await _activate(app_db, row.id)
    LEDGER.reset()
    ids = world.loaded.tokenizer("w40 w41", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        world.loaded.model(ids)  # the prefill only: no generated token
    assert LEDGER.snapshot() == {}
    assert (await SteeringStateReader().describe(SteeringSnapshot.capture())).header == "none"


async def test_override_and_unrecorded_identity_ride_the_header():  # M10, IC-048-7
    from miserver.core.steering_state import SteeringItem, serialize_steering_header

    item = SteeringItem(kind="jlens", jlens_id="jp_1", primitive="clamp", layers=3, gate="ungated", override=True,
                        identity="not_checked")
    assert serialize_steering_header([item]) == \
        'jlens;id="jp_1";primitive=clamp;layers=3;gate=ungated;override;identity=not_checked'


async def test_dispatch_resets_the_ledger_once_and_suppresses_an_explicitly_unsteered_request(monkeypatch):
    # 3.7 wiring (call count and payload) and M5.
    from types import SimpleNamespace

    from miserver.services.inference_service import InferenceService

    svc_ = InferenceService.__new__(InferenceService)
    monkeypatch.setattr(svc_, "_current_steering_epoch", lambda: 0, raising=False)
    monkeypatch.setattr(svc_, "_apply_explicit_unsteered", lambda rid: {"unsteered": rid}, raising=False)
    calls = []
    real_reset = LEDGER.reset
    monkeypatch.setattr(LEDGER, "reset", lambda *a, **k: (calls.append((a, k)), real_reset(*a, **k))[1])
    LEDGER.record("jp_stale", 1, 3)  # what a previous request left
    req = SimpleNamespace(steering=SimpleNamespace(features=[]))
    assert await svc_._dispatch_request_steering(req, "r1") == {"unsteered": "r1"}
    assert calls == [((), {})] and LEDGER.snapshot() == {} and LEDGER.suppressed()
    calls.clear()
    assert await svc_._dispatch_request_steering(SimpleNamespace(), "r2") is None
    assert calls == [((), {})] and not LEDGER.suppressed()


async def test_admission_reaps_deferred_handles(app_db, world):  # 3.3 wiring in `_admit`
    from miserver.services.inference_service import InferenceService

    row = await world.imported()
    await _activate(app_db, row.id)
    async with app_db() as s:
        await svc.deactivate(s, row.id, inference=None)
    inference = InferenceService()
    async with inference.hold_admission():
        pass
    assert _hooks(world.loaded.model, 2) == 0 and JLensRuntime().get(row.id) is None


async def test_profiles_on_disjoint_layers_run_together_and_each_is_reported(app_db, world):  # 3.8
    from miserver.services.steering_report import SteeringSnapshot, SteeringStateReader

    a = await world.imported(layers=[1], profile_id="pa")
    b = await world.imported(layers=[3], profile_id="pb", primitive="projective_ablation", strength=None)
    await _activate(app_db, a.id)
    await _activate(app_db, b.id)
    LEDGER.reset()
    ids = world.loaded.tokenizer("w40 w41", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        world.loaded.model(ids)
    header = (await SteeringStateReader().describe(SteeringSnapshot.capture())).header
    items = header.split(", ")
    assert len(items) == 2 and {i.split(";")[1] for i in items} == {f'id="{a.id}"', f'id="{b.id}"'}
    assert "intensity" not in header  # PD-048-6: no dial applies


async def test_deleting_an_active_profile_removes_its_hooks_at_once(app_db, world):  # M25 (the in-slot branch)
    row = await world.imported(layers=[1, 2])
    await _activate(app_db, row.id)
    async with app_db() as s:
        assert (await svc.delete(s, row.id))["deactivated"] is True
    assert _hooks(world.loaded.model, 1) == 0 and _hooks(world.loaded.model, 2) == 0


# ── review R048 (independent reviewer, 2026-12-10): pins for round-1 mutation survivors ─────────────────────────


async def test_deactivation_releases_the_lens_use(app_db, world):  # R048-3 (mutation DC-drop)
    """An active profile is a use of its lens; deactivation must end it, or an agent's unmount stays refused forever."""
    row = await world.imported()
    await _activate(app_db, row.id)
    assert jlens_mount.uses(world.row.id), "activation registered no lens use: the check below proves nothing"
    async with app_db() as s:
        await svc.deactivate(s, row.id, reason="operator", inference=Slot())
    assert jlens_mount.uses(world.row.id) == []


async def test_activating_over_live_sae_steering_is_refused_and_claims_nothing(app_db, world):  # R048-4 (inc-sae)
    """J-Lens second over manual SAE steering on the layer: refused, naming the holder; nothing claimed or hooked."""
    from miserver.services.sae_service import AttachedSAEState
    from tests.unit.services.test_circuit_import_workflow import attach, make_sae

    AttachedSAEState().reset_for_tests()
    try:
        sae = make_sae(d_sae=16)
        attach("sae-2", 2, sae)
        sae.set_steering(1, 2.0)
        sae.enable_steering(True)
        row = await world.imported(layers=[2])
        with pytest.raises(JLensLayerContentionError) as exc:
            await _activate(app_db, row.id)
        assert exc.value.details["all_incumbents"] == [{"kind": "manual", "id": "sae-2", "name": None, "layers": [2]}]
        assert await _live_claims(app_db) == [] and _hooks(world.loaded.model, 2) == 0
        assert JLensRuntime().get(row.id) is None
        sae.enable_steering(False)  # steering off is no incumbent
        await _activate(app_db, row.id)
        assert _hooks(world.loaded.model, 2) == 1
    finally:
        AttachedSAEState().reset_for_tests()


async def test_a_profiles_own_claims_are_never_its_incumbents(app_db, world):  # R048-5 (inc-self)
    from miserver.services.circuit_claim_registry import CircuitClaimRegistry

    row = await world.imported(layers=[2])
    async with app_db() as s:
        await CircuitClaimRegistry(s).claim_for_jlens(row.id, {2})
        await s.commit()
        assert await svc._incumbents(s, row.id, {2}) == []
        other = await svc._incumbents(s, "jp_ffffffffffff", {2})
    assert [(h["kind"], h["id"]) for h in other] == [("jlens_profile", row.id)]


# --- ENH-016 B2: the budget from the lens's workspace band ----------------------------------------------------


def _band_report(directory: Path, workspace_start, motor_start) -> None:
    import json

    bounds = None if workspace_start is None else {"workspace_start": workspace_start, "motor_start": motor_start}
    (directory / jlens_store.BAND_REPORT_FILENAME).write_text(
        json.dumps({"model_id": mf.REPO, "boundaries": bounds, "profiles": []}), encoding="utf-8")


async def test_a_band_report_beside_the_lens_sets_the_budget_and_is_echoed(app_db, world, jroot):
    """Imported beside the lens (the real store copies it), the band [1, 3) holds fitted layers 1 and 2: a two-layer
    profile on them activates WITHOUT acknowledgement, and the answer says the budget came from the band."""
    _band_report(jroot / "incoming" / "tiny", 1, 3)
    async with app_db() as s:  # re-import of the same bytes: ingest copies the report into the managed directory
        await jlens_store.import_lens(s, local_path=str(jroot / "incoming" / "tiny"))
    assert (jlens_store.lens_dir(world.row.lens_sha256) / jlens_store.BAND_REPORT_FILENAME).is_file()
    row = await world.imported(layers=[1, 2])
    ans = await _activate(app_db, row.id, acknowledge_layer_budget=False)
    assert ans["active"]
    assert ans["budget"] == {"requested": 2, "budget": 2, "acknowledged": False, "source": "workspace_band"}


async def test_without_a_band_report_the_quarter_rule_refuses_the_same_profile(app_db, world):
    row = await world.imported(layers=[1, 2])
    with pytest.raises(JLensLayerBudgetError) as info:
        await _activate(app_db, row.id, acknowledge_layer_budget=False)
    d = info.value.details
    assert (d["requested"], d["budget"], d["source"]) == (2, 1, "quarter")


async def test_a_band_report_with_no_boundaries_is_no_band(app_db, world):
    _band_report(jlens_store.lens_dir(world.row.lens_sha256), None, None)
    row = await world.imported(layers=[1, 2])
    with pytest.raises(JLensLayerBudgetError) as info:
        await _activate(app_db, row.id, acknowledge_layer_budget=False)
    assert info.value.details["source"] == "quarter"


async def test_over_the_band_is_refused_naming_the_band_never_capped(app_db, world):
    _band_report(jlens_store.lens_dir(world.row.lens_sha256), 2, 3)  # one fitted layer in the band
    row = await world.imported(layers=[1, 2])
    with pytest.raises(JLensLayerBudgetError) as info:
        await _activate(app_db, row.id, acknowledge_layer_budget=False)
    d = info.value.details
    assert (d["requested"], d["budget"], d["source"]) == (2, 1, "workspace_band")
    assert d["band"] == {"workspace_start": 2, "motor_start": 3} and d["layers"] == [1, 2]
    ans = await _activate(app_db, row.id, acknowledge_layer_budget=True)
    assert ans["claims"] == [1, 2]  # acknowledged: every requested layer, none dropped


# --- F2 (2026-12-18): the intervention result reports the mount's identity check ------------------------------


async def _ran_once(world, row):
    from miserver.services import jlens_results
    from miserver.services.probe_result import shared_fields

    LEDGER.reset()
    ids = world.loaded.tokenizer("w40 w41", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        world.loaded.model(ids)
    [result] = jlens_results.intervention(shared_fields(None))
    assert result.profile_id == row.id
    return result


async def test_the_intervention_result_carries_the_mounts_identity_match(app_db, world):
    """F2: the result read `not_checked` for every lens with a recorded identity, because activation never read the
    mount's check. Drop the read in `gather_facts` (or the install's `identity_check=`) -> red."""
    world.lens.fact = {"identity_check": {"result": "match"}}
    row = await world.imported()
    ans = await _activate(app_db, row.id)
    assert ans["identity_check"] == "match"
    assert JLensRuntime().get(row.id).identity_check == "match"
    assert (await _ran_once(world, row)).identity_check == "match"
    from miserver.services.steering_report import SteeringSnapshot, SteeringStateReader

    # The header's `identity` flag stays the unrecorded-identity marker (IC-048-7): a match adds nothing.
    assert ";identity" not in (await SteeringStateReader().describe(SteeringSnapshot.capture())).header


async def test_a_mount_that_did_not_check_reports_not_checked(app_db, world):
    world.lens.fact = {"identity_check": {"result": "not_checked"}}
    row = await world.imported()
    await _activate(app_db, row.id)
    assert (await _ran_once(world, row)).identity_check == "not_checked"

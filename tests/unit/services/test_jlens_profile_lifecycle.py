"""ENH-016 048 P4 (tasks 4.1 to 4.6, and 6.8's callbacks): stale, revocation, lens change, unmount, unload, restart
(FR-048.16, FR-048.17; FTDD §6.7).

The world is P3's (`test_jlens_profile_activation.world`): the 4-layer tiny Llama resident, a lens imported through
the real store and mounted, a profile activated through the real path (claims, hooks, runtime). 046's four registries
hold only what `jlens_profile_service.wire()` registers (the lifespan test runs the REAL `main.lifespan` and reads
the live registries after it).

Negative controls (`0xcc/reviews/048_controls_2026-12-10.md` §P4): M19 to M23 and each `wire()` line.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest
import sqlalchemy as sa
import torch

from miserver.core.errors import JLensInUseError, JLensLensStaleError
from miserver.db.models.circuit_layer_claim import CircuitLayerClaim
from miserver.db.models.jlens_lens import JLensLens
from miserver.db.models.jlens_profile import JLensProfile
from miserver.services import jlens_gate, jlens_mount, jlens_stale
from miserver.services import jlens_profile_service as svc
from miserver.services.jlens_runtime import JLensRuntime
from miserver.services.weight_barrier import get_weight_barrier
from tests.support import jlens_profile_fixtures as pf
from tests.unit.services.test_jlens_profile_activation import (  # noqa: F401 - fixtures
    _activate,
    _hooks,
    jroot,
    world,
)

pytestmark = pytest.mark.usefixtures("app_db")


@pytest.fixture(autouse=True)
def _registries(monkeypatch):
    """046's four registries hold only what 048 registers, the way the app registers it."""
    monkeypatch.setattr(jlens_stale, "_ON_STALE", [])
    monkeypatch.setattr(jlens_gate, "_ON_REVOKED", [])
    monkeypatch.setattr(jlens_mount, "_ON_UNMOUNT", [])
    monkeypatch.setattr(jlens_mount, "_ON_LENS_CHANGED", [])
    svc.wire()
    get_weight_barrier().reset("test")
    yield
    get_weight_barrier().reset("test")


async def _row(app_db, pid):
    async with app_db() as s:
        return await s.get(JLensProfile, pid)


async def _live_claims(app_db):
    async with app_db() as s:
        return (await s.execute(sa.select(CircuitLayerClaim).where(
            CircuitLayerClaim.released_at.is_(None)))).scalars().all()


def _logits(world):
    ids = world.loaded.tokenizer("w40 w41 w40", return_tensors="pt")["input_ids"]
    with torch.no_grad():
        return world.loaded.model(ids).logits.clone()


async def _active(app_db, world, **kw):
    row = await world.imported(**kw)
    await _activate(app_db, row.id)
    assert JLensRuntime().get(row.id) is not None and (await _row(app_db, row.id)).is_active
    return row


async def _assert_gone(app_db, world, pid, reason, layers=(2,)):
    await jlens_mount.settle()
    stored = await _row(app_db, pid)
    assert (stored.is_active, stored.deactivated_reason) == (False, reason)
    assert await _live_claims(app_db) == []
    assert 2 not in JLensRuntime().held_layers()
    assert jlens_mount.Owner("profile", pid) not in jlens_mount.uses(world.row.id)


# --- 4.1 stale (M19, M20) ---------------------------------------------------------------------------------------


async def test_a_raw_commit_then_a_request_runs_unsteered_and_the_row_reads_stale(app_db, world):
    """M19 (the stale registration) and M20 (`evaluate()` not run at admission): each turns this red."""
    from miserver.services.inference_service import InferenceService

    unsteered = _logits(world)
    world.lens.fact = jlens_stale.fact_now()
    row = await _active(app_db, world)
    assert not torch.equal(_logits(world), unsteered)  # the profile steers
    barrier = get_weight_barrier()
    with barrier._lock:
        barrier._steps_since_load += 1  # a raw commit: `steps_since_load` +1
    async with InferenceService().hold_admission():
        served = _logits(world)
    assert torch.equal(served, unsteered)
    await _assert_gone(app_db, world, row.id, "stale:weights_committed")
    async with InferenceService().hold_admission():  # the next admission reaps the handles
        pass
    assert _hooks(world.loaded.model, 2) == 0 and JLensRuntime().get(row.id) is None
    with pytest.raises(JLensLensStaleError):
        await _activate(app_db, row.id)


# --- 4.2 revocation and lens change (M21) -----------------------------------------------------------------------


async def _record_override(app_db, world):
    world.gate["state"] = "ungated"
    async with app_db() as s:
        lens_row = await s.get(JLensLens, world.row.id)
        await jlens_gate.record_override(s, lens_row, "intervene", reason="pilot", approval_id="apr_o",
                                         requested_by="operator")


async def test_revoking_the_intervene_override_deactivates_the_profiles_that_used_it(app_db, world):
    """M21: the revocation registration removed → red (the payload names the profile)."""
    await _record_override(app_db, world)
    row = await _active(app_db, world)
    assert JLensRuntime().get(row.id).override is True
    async with app_db() as s:
        lens_row = await s.get(JLensLens, world.row.id)
        report = await jlens_gate.revoke(s, lens_row, "intervene", approval_id=None)
    assert report.uses_stopped == [row.id] and report.failures == []
    assert JLensRuntime().get(row.id).inert
    await _assert_gone(app_db, world, row.id, "override_revoked")


async def test_revoking_another_use_class_or_on_an_open_lens_stops_nothing(app_db, world):
    row = await _active(app_db, world)  # gate "go": no override
    assert svc._on_revoked(world.row.id, "intervene", None) == []
    assert svc._on_revoked(world.row.id, "watch", None) == []
    assert not JLensRuntime().get(row.id).inert


async def test_revoking_the_watch_override_leaves_a_profile_on_an_intervene_override_running(app_db, world):
    """The use-class filter: a `watch` revocation never stops an intervention profile (negative control)."""
    await _record_override(app_db, world)
    row = await _active(app_db, world)
    assert JLensRuntime().get(row.id).override is True
    assert svc._on_revoked(world.row.id, "watch", None) == []
    assert not JLensRuntime().get(row.id).inert and (await _row(app_db, row.id)).is_active


async def test_a_changed_lens_file_deactivates_the_profiles_with_lens_changed(app_db, world):
    """The lens-changed registration removed → the unmount callback answers instead, `lens_unmounted` → red."""
    row = await _active(app_db, world)
    await jlens_mount.lens_changed(world.row.id)
    await _assert_gone(app_db, world, row.id, "lens_changed")


async def test_a_callback_acts_only_on_profiles_of_its_lens(app_db, world):
    row = await _active(app_db, world)
    assert svc._deactivate_admitted("jl_other", "lens_unmounted") == []
    assert not JLensRuntime().get(row.id).inert and (await _row(app_db, row.id)).is_active


# --- 4.3 unmount; lens delete --------------------------------------------------------------------------------------


async def test_an_operator_unmount_deactivates_the_profiles_first(app_db, world):
    """The unmount registration removed → red."""
    row = await _active(app_db, world)
    async with app_db() as s:
        stopped = await jlens_mount.unmount(s, world.row.id, reason="operator")
    assert stopped == [f"profile:{row.id}"]
    await _assert_gone(app_db, world, row.id, "lens_unmounted")


async def test_an_agent_unmount_is_refused_while_a_profile_uses_the_lens(app_db, world):
    row = await _active(app_db, world)
    with pytest.raises(JLensInUseError) as info:
        jlens_mount.unmount_memory(world.row.id, "agent", agent=True)
    assert info.value.details["uses"] == [f"profile:{row.id}"]
    assert not JLensRuntime().get(row.id).inert


async def test_a_lens_delete_with_an_active_profile_is_refused_jlens_in_use(app_db, world):
    """IC-048-8: even with the lens unmounted (memory gone), an active row is never cascaded away."""
    from miserver.api.routes.management.jlens import delete_lens

    row = await _active(app_db, world)
    jlens_mount.reset_for_tests()  # the lens is not mounted; the row still reads active
    async with app_db() as s:
        (await s.get(JLensLens, world.row.id)).mounted = False
        await s.commit()
    async with app_db() as s:
        with pytest.raises(JLensInUseError) as info:
            await delete_lens(world.row.id, s)
    assert info.value.details["uses"] == [f"profile:{row.id}"]
    assert (await _row(app_db, row.id)) is not None


# --- 4.4 unload (M22) -------------------------------------------------------------------------------------------------


async def test_unload_teardown_deactivates_every_profile_first_and_the_card_names_them(app_db, world):
    """M22: the teardown step removed → red. `read_dependents` names the profile before the unload."""
    from miserver.services import unload_teardown

    row = await _active(app_db, world, layers=[1, 2])
    async with app_db() as s:
        before = await unload_teardown.read_dependents(s)
    assert [(d.id, d.kind) for d in before.jlens_profiles] == [(row.id, "jlens_profile")]
    report = await unload_teardown.release_dependents(1, session_factory=app_db)
    assert report.failures == []
    assert any(row.id in words for words in report.deactivated_profiles)
    stored = await _row(app_db, row.id)
    assert (stored.is_active, stored.deactivated_reason) == (False, "unload")
    assert [_hooks(world.loaded.model, L) for L in (0, 1, 2, 3)] == [0, 0, 0, 0]
    assert JLensRuntime().installed() == [] and await _live_claims(app_db) == []
    async with app_db() as s:
        assert (await unload_teardown.read_dependents(s)).jlens_profiles == ()


async def test_the_unload_approval_card_names_the_profiles(app_db, world):
    from miserver.services import approval_facts

    row = await _active(app_db, world)
    async with app_db() as s:
        facts = await approval_facts._unload_effects(s, None, after="x")
    assert row.id in facts["J-Lens intervention profiles it deactivates"]


# --- 4.5, 4.6, 6.8: restart and the live registries (M23) -------------------------------------------------------


async def test_the_lifespan_resets_active_rows_releases_claims_and_registers_each_callback_once(
        app_db, world, monkeypatch):
    """M23 (the reset entry) and each line of `wire()` and its lifespan call: each turns this red. The registries
    are read after the REAL lifespan ran; then each registered callback is CALLED from the live registry and its
    payload (the profile ids and reason) asserted."""
    import miserver.main as main

    row = await _active(app_db, world)
    JLensRuntime().reset()  # the process ended: memory is gone; the row and the claim still say active
    jlens_mount.reset_for_tests()
    assert (await _row(app_db, row.id)).is_active and len(await _live_claims(app_db)) == 1
    monkeypatch.setattr(jlens_stale, "_ON_STALE", [])
    monkeypatch.setattr(jlens_gate, "_ON_REVOKED", [])
    monkeypatch.setattr(jlens_mount, "_ON_UNMOUNT", [])
    monkeypatch.setattr(jlens_mount, "_ON_LENS_CHANGED", [])
    monkeypatch.setattr(main, "start_batch_api", AsyncMock())
    monkeypatch.setattr(main, "stop_batch_api", AsyncMock())
    monkeypatch.setattr(main, "disarm_probes_on_startup", AsyncMock(return_value=[]))
    monkeypatch.setattr(main.settings, "AUTO_LOAD_MODEL", None, raising=False)
    async with main.lifespan(MagicMock()):
        stale = [cb for cb in jlens_stale.stale_callbacks() if cb is svc._on_stale]
        revoked = [cb for cb in jlens_gate.revoked_callbacks() if cb is svc._on_revoked]
        changed = [cb for cb in jlens_mount.lens_changed_callbacks() if cb is svc._on_lens_changed]
        unmount = [cb for cb in jlens_mount.unmount_callbacks() if cb is svc._on_unmount]
        registered = (len(stale), len(revoked), len(changed), len(unmount))
        assert registered == (1, 1, 1, 1)
        stored = await _row(app_db, row.id)
        assert (stored.is_active, stored.deactivated_reason) == (False, "restart") and stored.deactivated_at is not None
        assert await _live_claims(app_db) == []

        # Still inside the lifespan (its shutdown unloads the model).
        # The payload each live callback carries: the profile ids it stops and the reason on their rows.
        cases = [(stale[0], ("sha", "weights_committed"), "stale:weights_committed"),
                 (changed[0], ("sha",), "lens_changed"),
                 (unmount[0], ("sha", "operator"), "lens_unmounted")]
        for cb, extra, reason in cases:
            if jlens_mount.get(world.row.id) is None:
                pf.mount_host(world.row.id, world.row.lens_sha256, {L: torch.zeros(1) for L in (0, 1, 2, 3)})
            await _activate(app_db, row.id)
            cb(world.row.id, *extra)
            assert JLensRuntime().get(row.id).inert
            await _assert_gone(app_db, world, row.id, reason)
            JLensRuntime().reap()
        await _record_override(app_db, world)
        await _activate(app_db, row.id)
        assert revoked[0](world.row.id, "intervene", None) == [row.id]
        await _assert_gone(app_db, world, row.id, "override_revoked")


async def test_unload_removes_hooks_of_a_profile_marked_for_removal_whose_row_is_already_inactive(app_db, world):
    """Review R048-6 (mutation unl-mem): a callback deactivation (stale, unmount) marks the handles for the next
    admission's reap and writes the row inactive; an unload before that admission must still take the hooks off
    the model it is about to drop."""
    from miserver.services import unload_teardown

    row = await _active(app_db, world, layers=[1, 2])
    JLensRuntime().mark_for_removal(row.id)
    async with app_db() as s:
        stored = await s.get(JLensProfile, row.id)
        await svc.deactivate_core(s, stored, "stale:test", defer_removal=True)
        await s.commit()
    assert [_hooks(world.loaded.model, L) for L in (1, 2)] == [1, 1], "nothing pending: the check proves nothing"
    report = await unload_teardown.release_dependents(1, session_factory=app_db)
    assert report.failures == []
    assert [_hooks(world.loaded.model, L) for L in (0, 1, 2, 3)] == [0, 0, 0, 0]
    assert JLensRuntime().installed() == []

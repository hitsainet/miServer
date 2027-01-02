"""056 FTASKS 6.1–6.7 (FR-056.2, .29–.33; FTDD §6.9): what happens to a steering barrier when the world changes.

Setting off (`feature_disabled`), unload step −2 (`model_unloaded`, the card naming them), base replacement
(`base_replaced`, the callback registered once), restart (`STALE_STATE_RESETS`, by SQL effect on a seeded table),
restore at load completion (same identity → armed; other identity; parity failure; a breaker-disarmed row never
restored), the breaker callback (alert only by default; disarms when the setting says so), delete refused while armed.
"""

from __future__ import annotations

import pytest
from sqlalchemy import text

from miserver.core.config import settings
from miserver.services import barrier_steer_arming as arming
from miserver.services import resident_identity
from tests.unit.barrier_steer_fixtures import IDENTITY, arm_rows, make_probe, rig  # noqa: F401
from tests.unit.f28_fixtures import db  # noqa: F401

PID, PID2 = "pr_barrier0001", "pr_barrier0002"


async def _arm_two(rig) -> None:  # noqa: ANN001
    await make_probe(rig.db, PID, layer=1)
    await make_probe(rig.db, PID2, layer=2)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
        await arming.arm(session, PID2, 0.1, by="agent", approval_id="apr_1")
    assert rig.runtime.handles == 2


async def _states(rig) -> dict[str, tuple[str, str | None]]:  # noqa: ANN001
    return {r.probe_id: (r.state, r.disarm_reason) for r in await arm_rows(rig.db)}


# ── 6.1 the setting (FR-056.2; NC M31) ──────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_setting_off_disarms_every_barrier_and_on_arms_nothing(rig):  # noqa: F811
    from miserver.services import runtime_settings as rs

    await _arm_two(rig)
    async with rig.db() as session:
        await rs.save_changes(session, {"BARRIER_STEERING_ENABLED": False})
    assert rig.runtime.handles == 0 and not arming.armed_entries()
    assert await _states(rig) == {PID: ("disarmed", "feature_disabled"), PID2: ("disarmed", "feature_disabled")}
    async with rig.db() as session:
        await rs.save_changes(session, {"BARRIER_STEERING_ENABLED": True})
    assert rig.runtime.handles == 0 and not arming.armed_entries()
    assert sum(1 for e in arming.EVENTS if e["reason"] == "feature_disabled") == 2


# ── 6.2 unload (FR-056.29; NC M33) ──────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_unload_disarms_every_barrier_first_and_the_card_names_them(rig):  # noqa: F811
    from miserver.services import approval_facts, unload_teardown

    await _arm_two(rig)
    words = approval_facts._steering_barrier_words()
    assert PID in words and PID2 in words and "a later load does not arm them again" in words
    report = await unload_teardown.release_dependents(1, session_factory=rig.db)
    assert sorted(report.disarmed_barriers) == [PID, PID2]
    assert rig.runtime.handles == 0
    assert await _states(rig) == {PID: ("disarmed", "model_unloaded"), PID2: ("disarmed", "model_unloaded")}
    assert approval_facts._steering_barrier_words() == "none"


@pytest.mark.asyncio
async def test_unload_removes_the_hooks_even_when_the_rows_cannot_be_written(rig, monkeypatch):  # noqa: F811
    from miserver.services import unload_teardown

    await _arm_two(rig)

    async def _broken(session, probe_ids, reason, *, states=("armed",)):  # noqa: ANN001, ANN202, ARG001
        raise RuntimeError("database down")

    monkeypatch.setattr(arming, "_mark_disarmed", _broken)
    report = await unload_teardown.release_dependents(1, session_factory=rig.db)
    assert rig.runtime.handles == 0 and not arming.armed_entries()
    assert any("steering barriers" in f for f in report.failures)


# ── 6.3 base replaced (FR-056.32; NC M37) ───────────────────────────────────────────────────────────────────────


def test_the_base_replaced_callback_is_registered_exactly_once():
    callbacks = resident_identity.base_replaced_callbacks()
    assert callbacks.count(arming.on_base_replaced) == 1


@pytest.mark.asyncio
async def test_a_base_replacement_disarms_every_barrier_before_the_weights_move(rig):  # noqa: F811
    await _arm_two(rig)
    resident_identity.fire_base_replaced("checkpoint_load")
    assert rig.runtime.handles == 0 and not arming.armed_entries()  # synchronously, inside the callback
    await arming.settle()
    assert await _states(rig) == {PID: ("disarmed", "base_replaced"), PID2: ("disarmed", "base_replaced")}


# ── 6.4 restart (FR-056.30; NC M34) ─────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_restart_reset_is_in_the_live_list_and_turns_armed_rows_standing(rig):  # noqa: F811
    from miserver.main import STALE_STATE_RESETS

    entries = [e for e in STALE_STATE_RESETS if e[0] == "reset_barrier_steer_standing"]
    assert entries == [arming.STALE_RESET]
    await _arm_two(rig)
    async with rig.db() as session:
        await arming.disarm(session, PID2, "breaker")
    async with rig.db() as session:
        await session.execute(text(entries[0][1]))
        await session.commit()
    assert await _states(rig) == {PID: ("standing", None), PID2: ("disarmed", "breaker")}


# ── 6.5 restore (FR-056.31; NCs M35, M36, M23a) ─────────────────────────────────────────────────────────────────


async def _restart(rig) -> None:  # noqa: ANN001
    """What a restart leaves: no live state, every armed row standing."""
    from miserver.main import STALE_STATE_RESETS

    arming._ARMED.clear()
    rig.runtime.compositions.clear()
    arming.set_active_scope(None)
    names = ("reset_barrier_steer_standing", "deactivated_stale_profiles")
    async with rig.db() as session:
        for sql in [e[1] for e in STALE_STATE_RESETS if e[0] in names]:
            await session.execute(text(sql))
        await session.commit()


async def _passes(*args):  # noqa: ANN002, ANN202, ARG001
    return True


async def _fails(*args):  # noqa: ANN002, ANN202, ARG001
    return False


@pytest.mark.asyncio
async def test_restore_rearms_a_standing_barrier_of_the_same_identity(rig):  # noqa: F811
    await _arm_two(rig)
    await _restart(rig)
    outcomes = await arming.restore_standing(1, parity=_passes)
    assert sorted(o["outcome"] for o in outcomes) == ["restored", "restored"]
    assert rig.runtime.handles == 2 and {e.probe_id for e in arming.armed_entries()} == {PID, PID2}
    rows = {r.probe_id: r for r in await arm_rows(rig.db)}
    assert rows[PID].state == "armed" and rows[PID].restored_at is not None
    assert rows[PID2].armed_by == "agent" and rows[PID2].approval_id == "apr_1"  # no new approval
    assert sum(1 for e in arming.EVENTS if e["action"] == "restored") == 2


@pytest.mark.asyncio
@pytest.mark.parametrize(("steering", "barrier_ids", "kept"), [
    ({}, [PID], True),  # names a barrier, no feature steering: nothing of it lived in memory
    ({"3": 5.0}, [PID], False),  # its feature steering lived in an attached SAE, which a restart ends (RR-1)
    ({"3": 5.0}, [], False),
    ({}, [], False),
])
async def test_a_restored_barrier_is_in_scope_again_only_through_a_barrier_only_profile(
        rig, steering, barrier_ids, kept):  # noqa: F811
    """056 finding D, live 2026-12-30: the restart switched the naming profile off, so the barrier came back armed and
    steered nothing."""
    from miserver.db.models.profile import Profile

    async with rig.db() as session:
        session.add(Profile(id="prof_b", name="guard", steering=steering, barrier_ids=barrier_ids, is_active=True))
        await session.commit()
    await _arm_two(rig)
    await _restart(rig)
    await arming.restore_standing(1, parity=_passes)
    assert {e.probe_id for e in arming.armed_entries()} == {PID, PID2}
    assert arming.scoped_probe_ids() == (frozenset({PID}) if kept else frozenset())
    async with rig.db() as session:
        assert (await session.get(Profile, "prof_b")).is_active is kept


@pytest.mark.asyncio
async def test_restore_of_another_identity_disarms_identity_changed(rig, monkeypatch):  # noqa: F811
    from dataclasses import replace
    from types import SimpleNamespace

    await _arm_two(rig)
    await _restart(rig)
    other = replace(IDENTITY, hf_id="org/other")

    async def _loaded(session):  # noqa: ANN001, ANN202, ARG001
        return other, SimpleNamespace(), None

    monkeypatch.setattr(arming, "_loaded", _loaded)
    outcomes = await arming.restore_standing(1, parity=_passes)
    assert {o["reason"] for o in outcomes} == {"identity_changed"}
    assert rig.runtime.handles == 0
    assert await _states(rig) == {PID: ("disarmed", "identity_changed"), PID2: ("disarmed", "identity_changed")}


@pytest.mark.asyncio
async def test_restore_with_failing_parity_disarms_restore_parity_failed(rig):  # noqa: F811
    await _arm_two(rig)
    await _restart(rig)
    await arming.restore_standing(1, parity=_fails)
    assert rig.runtime.handles == 0
    assert await _states(rig) == {PID: ("disarmed", "restore_parity_failed"),
                                  PID2: ("disarmed", "restore_parity_failed")}


@pytest.mark.asyncio
async def test_a_breaker_disarmed_barrier_is_never_restored(rig):  # noqa: F811
    await _arm_two(rig)
    async with rig.db() as session:
        await arming.disarm(session, PID, "breaker")
    await _restart(rig)
    await arming.restore_standing(1, parity=_passes)
    assert await _states(rig) == {PID: ("disarmed", "breaker"), PID2: ("armed", None)}
    assert {e.probe_id for e in arming.armed_entries()} == {PID2}


@pytest.mark.asyncio
async def test_restore_never_raises(rig, monkeypatch):  # noqa: F811
    await _arm_two(rig)
    await _restart(rig)

    async def _boom(session):  # noqa: ANN001, ANN202, ARG001
        raise RuntimeError("no model")

    monkeypatch.setattr(arming, "_loaded", _boom)
    assert await arming.restore_standing(1, parity=_passes) == []


# ── 6.6 breaker (FR-056.25/.26) ─────────────────────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_breaker_alerts_and_disarms_nothing_by_default(rig):  # noqa: F811
    await _arm_two(rig)
    assert settings.BARRIER_STEER_BREAKER_DISARMS is False
    arming.on_breaker(1, (PID,))
    await arming.settle()
    assert rig.runtime.handles == 2
    assert any(e["action"] == "breaker_tripped" and e["layer"] == 1 for e in arming.EVENTS)


@pytest.mark.asyncio
async def test_the_breaker_disarms_its_layer_after_the_slot_when_set(rig, monkeypatch):  # noqa: F811
    await _arm_two(rig)
    monkeypatch.setattr(settings, "BARRIER_STEER_BREAKER_DISARMS", True)
    holds = rig.inference.holds
    arming.on_breaker(1, (PID,))
    await arming.settle()
    assert rig.inference.holds == holds + 1  # it waited for the admission slot
    assert await _states(rig) == {PID: ("disarmed", "breaker"), PID2: ("armed", None)}
    assert {e.probe_id for e in arming.armed_entries()} == {PID2}


def test_wire_breaker_registers_the_callback_with_the_runtime(monkeypatch):
    from tests.unit.barrier_steer_fixtures import FakeRuntime

    runtime = FakeRuntime()
    monkeypatch.setattr(arming, "_runtime", lambda: runtime)
    assert arming.wire_breaker() is True and runtime.breaker is arming.on_breaker


# ── 6.7 delete refused while armed (FR-056.33) ──────────────────────────────────────────────────────────────────


@pytest.mark.asyncio
async def test_delete_is_refused_while_armed_or_standing_and_allowed_after_disarm(rig):  # noqa: F811
    from miserver.db.repositories.probe_repository import ProbeRepository
    from miserver.services.probe_service import ProbeService

    await make_probe(rig.db, PID)
    async with rig.db() as session:
        await arming.arm(session, PID, 0.1, by="operator")
    async with rig.db() as session:
        with pytest.raises(Exception) as caught:
            await ProbeService(ProbeRepository(session)).delete(PID)
        assert caught.value.code == "BARRIER_STEER_ARMED" and caught.value.details["next"] == "miserver_disarm_barrier_steering"
    await _restart(rig)  # standing: a later load would restore it
    async with rig.db() as session:
        with pytest.raises(Exception) as caught:
            await ProbeService(ProbeRepository(session)).delete(PID)
        assert caught.value.code == "BARRIER_STEER_ARMED"
        await arming.disarm(session, PID, "operator")
    async with rig.db() as session:
        (row,) = await arm_rows(rig.db)
        await session.delete(await session.get(type(row), row.id))  # RESTRICT: the arm row goes with an explicit delete
        await session.commit()
        assert await ProbeService(ProbeRepository(session)).delete(PID) is True

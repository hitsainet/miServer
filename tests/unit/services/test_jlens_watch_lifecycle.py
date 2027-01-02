"""Watchlist lifecycle and the stale lens (ENH-016 047 P6: tasks 8.1 to 8.6; FR-047.25, FR-047.26).

The world is P3's (`test_jlens_watch_arming.world`): the 4-layer Llama resident, a lens row and the lens mounted, and a
watchlist armed through the REAL arming path (rows, placed layers, hooks). 046's callbacks are registered the way the
app registers them (`register_runtime_hooks`, called by `main.lifespan`; the live-registry test runs the lifespan).

* The stale table: base, a commit, a save, an in-place checkpoint load, an adapter, a reload of the base. In every
  row the watch result's `stale`/`stale_reason`/`provisional`, the watchlist's status entry and the lens's state agree.
* Unload: the rows are marked beside the probe rows (`ModelService.unload_model`), the hooks gone, nothing re-arms.
* Hang: the guard marks the rows and releases the lens layers.
* Restart: the lifespan's `STALE_STATE_RESETS` entry clears an armed row (`restart`).
* Revocation of the `watch` override and an operator unmount disarm at once, rows marked, layers released; a request
  in flight records its skip code.

Negative controls (`0xcc/reviews/047_controls_2026-12-10.md` §P6): M38 to M44 and the lifespan call.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import torch
from sqlalchemy import select

import miserver.db.base as db_base
from miserver.db.models.jlens_lens import JLensLens
from miserver.db.models.jlens_watchlist import JLensWatchlist
from miserver.ml.model_loader import LoadedModelState
from miserver.services import jlens_gate, jlens_mount, jlens_stale, jlens_watch_arming, resident_identity
from miserver.services import jlens_watch_runtime as runtime
from miserver.services.adapter_service import get_adapter_state
from miserver.services.inference_service import InferenceService
from miserver.services.jlens_watch_runtime import JLensWatchState
from miserver.services.layer_readers import LayerReaders
from miserver.services.probe_result import reset_probe_results, shared_fields
from miserver.services.probe_runtime import ProbeRuntimeState
from miserver.services.weight_barrier import get_weight_barrier
from tests.support import jlens_mount_fixtures as mfx
from tests.unit.services.test_jlens_watch_arming import LENS_ID, world  # noqa: F401 - world is a fixture

ROWS = ["base", "commit", "save", "checkpoint_load", "adapter", "base_replacement"]
EXPECTED = {"base": None, "commit": "weights_committed", "save": "checkpoint_loaded",
            "checkpoint_load": "base_replaced", "adapter": "adapter_applied", "base_replacement": "base_replaced"}


@pytest.fixture(autouse=True)
def _hooks(monkeypatch):
    """046's three registries hold only what this test registers, the way the app registers it."""
    from miserver.services import jlens_gate as gate

    monkeypatch.setattr(jlens_stale, "_ON_STALE", [])
    monkeypatch.setattr(gate, "_ON_REVOKED", [])
    monkeypatch.setattr(jlens_mount, "_ON_UNMOUNT", [])
    jlens_watch_arming.register_runtime_hooks()
    get_weight_barrier().reset("test")
    adapter = get_adapter_state()
    before = adapter._current
    reset_probe_results()
    yield
    adapter._current = before
    get_weight_barrier().reset("test")
    JLensWatchState.reset_for_tests()
    reset_probe_results()


async def _armed(world, decision="go", **arm):
    await world.add_lens(decision)
    wl = await world.add_watchlist()
    await world.arm(wl.id, **arm)
    return wl.id


def _result(world, wid: str):
    """One real request over the resident model; the watchlist's `all` result."""
    context = ProbeRuntimeState().begin_request("req-life")
    try:
        context.set_prompt_length(3)
        with torch.inference_mode():
            world.model(input_ids=torch.tensor([[5, 9, 12, 3, 44]]), use_cache=False)
        results = runtime.build_results(context, shared_fields(context))
    finally:
        ProbeRuntimeState().end_request()
    return next(r for r in results if r.watchlist_id == wid and r.window == "all")


def _checkpoint_identity() -> resident_identity.ResidentIdentity:
    return resident_identity.ResidentIdentity(
        name="tiny-ckpt", base_model=mfx.REPO, origin="checkpoint", checkpoint_dir="/ckpt/a", manifest_sha256="c" * 64,
        expected_parent=None, commits_at_identity=0, dtype="float32", weights_sha256="e" * 64)


def _change(world, row: str) -> None:
    if row == "commit":
        barrier = get_weight_barrier()
        with barrier._lock:
            barrier._steps_since_load += 1
    elif row == "save":
        assert resident_identity.set_identity(world.loaded, _checkpoint_identity())
    elif row == "checkpoint_load":
        resident_identity.begin_base_replacement("weights_load_in_place")
        assert resident_identity.set_identity(world.loaded, _checkpoint_identity())
    elif row == "adapter":
        get_adapter_state()._current = SimpleNamespace(name=f"{mfx.REPO}:run-a:adapter-4", weights_sha256="d" * 64,
                                                       base_name=mfx.REPO, base_manifest_sha256=None)
    elif row == "base_replacement":
        LoadedModelState().set(world.loaded)  # the load chokepoint, as a reload of the model does


async def _status_entry(world, wid: str) -> dict:
    from miserver.api.routes.management.jlens import status_answer

    async with world.db() as session:
        status = await status_answer(session)
    return next(w for w in status.watchlists if w.watchlist_id == wid).model_dump()


# --- 8.1, 8.2: the stale table (FR-047.25) ---------------------------------------------------------------------------


@pytest.mark.parametrize("row", ROWS)
async def test_the_stale_table(world, monkeypatch, row):
    """M38: the builder ignores the stale read → every changed row red. M39: no `register_on_stale` → the status
    entry disagrees with the result → every changed row red."""
    monkeypatch.setattr(jlens_store_module(), "recheck", AsyncMock())
    wid = await _armed(world)
    _change(world, row)
    await InferenceService().run_model_work(lambda: None)  # the admission that evaluates 046's rule
    await jlens_mount.settle()
    result = _result(world, wid)
    entry = await _status_entry(world, wid)
    lens = jlens_mount.require(LENS_ID)
    reason = EXPECTED[row]
    assert (lens.stale, lens.stale_reason) == (reason is not None, reason)
    assert (result.stale, result.stale_reason) == (reason is not None, reason)
    assert (entry["stale"], entry["stale_reason"]) == (reason is not None, reason)
    assert result.provisional is (reason is not None)
    assert ("jlens_lens_stale" in result.provisional_reasons) is (reason is not None)
    assert JLensWatchState().get(wid) is not None, "a stale lens keeps its watchlists scoring (FR-047.25)"


def jlens_store_module():
    from miserver.services import jlens_store

    return jlens_store


async def test_a_new_arm_on_a_stale_lens_is_refused(world):
    from miserver.core.errors import JLensLensStaleError

    await world.add_lens("go")
    wl = await world.add_watchlist()
    _change(world, "commit")
    with pytest.raises(JLensLensStaleError):
        await world.arm(wl.id)
    assert JLensWatchState().armed() == []


# --- 8.3: unload ---------------------------------------------------------------------------------------------------


async def test_unload_marks_the_rows_and_nothing_rearms(world, monkeypatch):
    """M40 (the loader step) and M41 (the row step): each turns this red."""
    from miserver.ml.model_loader import ModelLoader
    from miserver.services import model_service as ms

    wid = await _armed(world)
    monkeypatch.setattr(db_base, "async_session_factory", world.db)
    loader = ModelLoader()
    assert loader.loaded_model_id == mfx.MODEL_ID
    repo = MagicMock()
    repo.get_by_id = AsyncMock(return_value=SimpleNamespace(id=mfx.MODEL_ID))
    repo.update = AsyncMock(return_value=SimpleNamespace(id=mfx.MODEL_ID))
    inference = MagicMock()
    inference.request_queue.pending_count = 0
    service = ms.ModelService(repository=repo, downloader=MagicMock(), loader=loader, inference_service=inference)
    service.get_model = AsyncMock(return_value=SimpleNamespace(id=mfx.MODEL_ID))
    with patch.object(ms.ModelService, "_release_dependents", AsyncMock()):
        await service.unload_model(mfx.MODEL_ID)
    assert JLensWatchState().armed() == [] and LayerReaders().handles() == {}
    row = await world.row(wid)
    assert (row.armed, row.disarmed_reason) == (False, "model_unloaded")
    # A load that follows re-arms nothing.
    mfx.install(world.model)
    assert JLensWatchState().armed() == [] and LayerReaders().handles() == {}


# --- the hang guard -------------------------------------------------------------------------------------------------


async def test_the_hang_guard_marks_the_rows_and_releases_the_layers(world, monkeypatch):
    import miserver.services.inference_service as inference_module
    from tests.unit.f25_fixtures import make_service
    from tests.unit.services.test_layer_readers import _chat, _HungThread

    wid = await _armed(world)
    assert jlens_mount.placed_count(LENS_ID) == 2
    monkeypatch.setattr(db_base, "async_session_factory", world.db)
    svc = make_service(world.model, world.loaded.tokenizer)
    monkeypatch.setattr(inference_module, "Thread", _HungThread)
    with patch("miserver.services.inference_service.torch.cuda.is_available", return_value=False):
        [chunk async for chunk in svc.stream_chat_completion(_chat(stream=True))]
    assert JLensWatchState().armed() == []
    row = await world.row(wid)
    assert (row.armed, row.disarmed_reason) == (False, "generation_thread_hung")
    assert jlens_mount.placed_count(LENS_ID) == 0


# --- 8.4: restart ---------------------------------------------------------------------------------------------------


async def test_the_lifespan_resets_armed_rows_and_registers_the_three_callbacks(world, monkeypatch):
    """M42 (the reset entry) and the lifespan's `register_runtime_hooks()` call: each turns this red. The live
    registries are read after the REAL lifespan ran (M39's registration half)."""
    import miserver.main as main
    from miserver.services import jlens_gate as gate

    wid = await _armed(world)
    JLensWatchState.reset_for_tests()  # the process ended: memory is gone, the row still says armed
    assert (await world.row(wid)).armed is True
    monkeypatch.setattr(jlens_stale, "_ON_STALE", [])
    monkeypatch.setattr(gate, "_ON_REVOKED", [])
    monkeypatch.setattr(jlens_mount, "_ON_UNMOUNT", [])
    monkeypatch.setattr(db_base, "async_session_factory", world.db)
    monkeypatch.setattr(main, "start_batch_api", AsyncMock())
    monkeypatch.setattr(main, "stop_batch_api", AsyncMock())
    monkeypatch.setattr(main, "disarm_probes_on_startup", AsyncMock(return_value=[]))
    monkeypatch.setattr(main.settings, "AUTO_LOAD_MODEL", None, raising=False)
    async with main.lifespan(MagicMock()):
        # Exactly once each (048's profile callbacks register beside them on the same registries).
        assert jlens_stale.stale_callbacks().count(jlens_watch_arming.on_stale) == 1
        assert gate.revoked_callbacks().count(jlens_watch_arming.on_revoked) == 1
        assert jlens_mount.unmount_callbacks().count(jlens_watch_arming.on_unmount) == 1
    row = await world.row(wid)
    assert (row.armed, row.disarmed_reason) == (False, "restart")


# --- 8.5: revocation and unmount ------------------------------------------------------------------------------------


async def test_a_revoked_watch_override_disarms_at_once_and_the_request_in_flight_skips(world):
    """M43: the revocation callback's disarm removed → red."""
    wid = await _armed(world, None, acknowledge_ungated=True, reason="pilot")
    context = ProbeRuntimeState().begin_request("req-revoke")
    context.set_prompt_length(3)
    with torch.inference_mode():
        world.model(input_ids=torch.tensor([[5, 9, 12, 3, 44]]), use_cache=False)
    async with world.db() as session:
        lens_row = await session.get(JLensLens, LENS_ID)
        report = await jlens_gate.revoke(session, lens_row, "watch", approval_id=None)
    await jlens_mount.settle()
    try:
        results = runtime.build_results(context, shared_fields(context))
    finally:
        ProbeRuntimeState().end_request()
    assert report.uses_stopped == [wid] and report.failures == []
    assert JLensWatchState().armed() == [] and LayerReaders().handles() == {}
    assert jlens_mount.placed_count(LENS_ID) == 0
    row = await world.row(wid)
    assert (row.armed, row.disarmed_reason) == (False, "jlens_override_revoked")
    assert {(r.outcome, r.reason) for r in results} == {("skipped", "jlens_override_revoked")}


async def test_revoking_an_override_leaves_an_open_lenss_watchlist_armed(world):
    wid = await _armed(world, "go")
    assert jlens_watch_arming.on_revoked(LENS_ID, "watch", None) == []
    assert jlens_watch_arming.on_revoked(LENS_ID, "intervene", None) == []
    assert JLensWatchState().get(wid) is not None


async def test_an_operator_unmount_disarms_at_once_and_the_request_in_flight_skips(world):
    """M44: the unmount callback's disarm removed → red."""
    wid = await _armed(world)
    context = ProbeRuntimeState().begin_request("req-unmount")
    context.set_prompt_length(3)
    with torch.inference_mode():
        world.model(input_ids=torch.tensor([[5, 9, 12, 3, 44]]), use_cache=False)
    stopped = jlens_mount.unmount_memory(LENS_ID, "operator")
    await jlens_mount.settle()
    try:
        results = runtime.build_results(context, shared_fields(context))
    finally:
        ProbeRuntimeState().end_request()
    assert stopped == [f"watch:{wid}"]
    assert JLensWatchState().armed() == [] and LayerReaders().handles() == {}
    row = await world.row(wid)
    assert (row.armed, row.disarmed_reason) == (False, "jlens_lens_unmounted")
    assert {(r.outcome, r.reason) for r in results} == {("skipped", "jlens_lens_unmounted")}


def test_every_disarm_reason_fits_the_column_and_its_check():
    from miserver.db.models.jlens_watchlist import WATCHLIST_DISARM_REASONS

    limit = JLensWatchlist.__table__.c.disarmed_reason.type.length
    for reason in (jlens_watch_arming.UNLOAD_REASON, jlens_watch_arming.HANG_REASON, jlens_watch_arming.RESTART_REASON,
                   jlens_watch_arming.REVOKED_REASON, jlens_watch_arming.UNMOUNTED_REASON):
        assert len(reason) <= limit and reason in WATCHLIST_DISARM_REASONS, reason


async def test_the_row_helper_marks_only_armed_rows_and_only_the_ids_named(world):
    wid = await _armed(world)
    assert await jlens_watch_arming.mark_armed_rows_disarmed(world.db, "operator", ids=["jw_000000000000"]) == []
    assert await jlens_watch_arming.mark_armed_rows_disarmed(world.db, "operator", ids=[]) == []
    assert (await world.row(wid)).armed is True
    assert await jlens_watch_arming.mark_armed_rows_disarmed(world.db, "operator") == [wid]
    async with world.db() as s:
        assert (await s.execute(select(JLensWatchlist.armed))).scalars().all() == [False]

"""The stale rule, the lens half (ENH-016 046 FR-046.23, FR-046.24; FTASKS 7.1 to 7.6; NCs M29 to M32).

A lens fitted on the tiny model is mounted through the real path; each row of the table then changes ONE fact of the
served weights the way the server changes it, and a request is admitted through the REAL ``InferenceService._admit``
(``run_model_work``). In every row these agree: the lens's in-memory state, its row, the status route
(``GET /api/jlens/status`` on the live app), the recording ``on_stale`` callback (called once with
``(lens_id, lens_sha256, stale_reason)``) and the ``jlens:changed`` emission (``{lens_id, mounted: true, stale:
true}``, once). A second request fires nothing more.

| row | what changed | how | stale_reason |
|---|---|---|---|
| base | nothing | | (not stale) |
| commit | one commit | the barrier's counter, as `commit_end` advances it | `weights_committed` |
| save | a save re-identified the set | `resident_identity.set_identity(origin="checkpoint")` | `checkpoint_loaded` |
| checkpoint load | an in-place checkpoint load | `begin_base_replacement("weights_load_in_place")`, then the checkpoint identity | `base_replaced` (the epoch moves inside the load; IC-046-7's precedence) |
| adapter | an adapter applied | the live adapter slot | `adapter_applied` |
| base replacement | a model load | `LoadedModelState.set` (the chokepoint) | `base_replaced` |

The two replacement rows are stale INSIDE the replacement, before any request (the registered ``on_base_replaced``;
M30). Controls: M29 (``evaluate()`` removed from ``_admit()``: the commit row's callback never fires), M30 (the
registration removed: the replacement rows are not stale before a request; the live-registry test), M31 (``compare``
answers not stale: every changed row), M32 (``evaluate()`` called for the barrier's holder task: the holder test).
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from miserver.api.dependencies import get_inference_service
from miserver.core.config import settings
from miserver.db.models.jlens_lens import JLensLens
from miserver.ml.model_loader import LoadedModelState
from miserver.services import jlens_mount, jlens_readout, jlens_stale, jlens_store, resident_identity
from miserver.services.adapter_service import get_adapter_state
from miserver.services.inference_service import InferenceService
from miserver.services.weight_barrier import get_weight_barrier
from tests.support import jlens_mount_fixtures as mf
from tests.unit.batch_fixtures import app_with_db, client_for

ROWS = ["base", "commit", "save", "checkpoint_load", "adapter", "base_replacement"]
EXPECTED = {"base": None, "commit": "weights_committed", "save": "checkpoint_loaded",
            "checkpoint_load": "base_replaced", "adapter": "adapter_applied", "base_replacement": "base_replaced"}


@pytest.fixture(autouse=True)
def jroot(tmp_path, monkeypatch):
    root = tmp_path / "jroot"
    monkeypatch.setattr(settings, "JLENS_ROOT", str(root))
    jlens_store.ensure_dirs()
    jlens_mount.reset_for_tests()
    get_weight_barrier().reset("test")
    adapter = get_adapter_state()
    before = adapter._current
    yield root
    adapter._current = before
    get_weight_barrier().reset("test")
    jlens_mount.reset_for_tests()
    mf.clear()


@pytest.fixture
async def h(app_db, jroot, tmp_path, monkeypatch):
    loaded = mf.install()
    p = mf.payload()
    row = await mf.import_lens(app_db, jroot, p=p)
    case = mf.find_semantic_case(loaded.model, loaded.tokenizer, mf.host_of(p))
    monkeypatch.setattr(jlens_readout, "READOUT_CASES", mf.write_cases(tmp_path / "cases.json", default=case))
    mf.arm_acceptance(monkeypatch, tmp_path / "eval-sets", loaded.model, loaded.tokenizer, mf.host_of(p))
    inference = InferenceService()
    async with app_db() as session:
        await jlens_mount.mount(session, inference, row.id)
    calls: list[tuple] = []
    emitted: list[tuple] = []
    monkeypatch.setattr(jlens_stale, "_ON_STALE", [])
    jlens_stale.register_on_stale(lambda *args: calls.append(args))
    from miserver.sockets import progress

    monkeypatch.setattr(progress, "emit_jlens_changed",
                        lambda lens_id, *, mounted, stale: emitted.append((lens_id, mounted, stale)))
    app = app_with_db(app_db, {get_inference_service: lambda: inference})
    return SimpleNamespace(app=app, db=app_db, row=row, loaded=loaded, inference=inference, calls=calls,
                           emitted=emitted, sha=row.lens_sha256)


async def _request(h) -> None:
    await h.inference.run_model_work(lambda: None)
    await jlens_mount.settle()


async def _status_lens(h) -> dict:
    async with client_for(h.app) as c:
        r = await c.get("/api/jlens/status")
    assert r.status_code == 200, r.text
    return next(x for x in r.json()["data"]["lenses"] if x["lens_id"] == h.row.id)


def _checkpoint_identity(loaded) -> resident_identity.ResidentIdentity:
    return resident_identity.ResidentIdentity(
        name="tiny-ckpt", base_model=mf.REPO, origin="checkpoint", checkpoint_dir="/ckpt/a", manifest_sha256="c" * 64,
        expected_parent=None, commits_at_identity=0, dtype="float32", weights_sha256="e" * 64)


def _change(h, row: str) -> None:
    if row == "commit":
        barrier = get_weight_barrier()
        with barrier._lock:
            barrier._steps_since_load += 1
    elif row == "save":
        assert resident_identity.set_identity(h.loaded, _checkpoint_identity(h.loaded))
    elif row == "checkpoint_load":
        resident_identity.begin_base_replacement("weights_load_in_place")
        assert resident_identity.set_identity(h.loaded, _checkpoint_identity(h.loaded))
    elif row == "adapter":
        get_adapter_state()._current = SimpleNamespace(name=f"{mf.REPO}:run-a:adapter-4", weights_sha256="d" * 64,
                                                       base_name=mf.REPO, base_manifest_sha256=None)
    elif row == "base_replacement":
        LoadedModelState().set(h.loaded)  # the load chokepoint, as a reload of the model does


@pytest.mark.parametrize("row", ROWS)
async def test_the_stale_table(h, row):
    await _request(h)
    assert h.calls == [] and h.emitted == []
    _change(h, row)
    if row in ("checkpoint_load", "base_replacement"):
        # Stale INSIDE the replacement, before any request (the registered `on_base_replaced`, M30).
        assert jlens_mount.require(h.row.id).stale and len(h.calls) == 1, h.calls
    await _request(h)
    reason = EXPECTED[row]
    lens = jlens_mount.require(h.row.id)
    status = await _status_lens(h)
    async with h.db() as session:
        stored = await session.get(JLensLens, h.row.id)
    if reason is None:
        assert (lens.stale, lens.stale_reason) == (False, None)
        assert (status["stale"], status["stale_reason"]) == (False, None)
        assert (stored.stale, stored.stale_reason, stored.stale_since) == (False, None, None)
        assert h.calls == [] and h.emitted == []
        return
    assert (lens.stale, lens.stale_reason) == (True, reason)
    assert (status["stale"], status["stale_reason"]) == (True, reason)
    assert (stored.stale, stored.stale_reason) == (True, reason) and stored.stale_since is not None
    assert h.calls == [(h.row.id, h.sha, reason)]
    assert h.emitted == [(h.row.id, True, True)]
    # A second request fires nothing more (sticky).
    await _request(h)
    assert h.calls == [(h.row.id, h.sha, reason)] and h.emitted == [(h.row.id, True, True)]


async def test_the_readout_and_the_detail_read_the_rule(h):
    """The readout's `stale` is the rule, not the row's flag (the row still reads false before a request)."""
    _change(h, "commit")
    async with client_for(h.app) as c:
        r = await c.post("/api/jlens/readout", json={"lens_id": h.row.id, "text": mf.PROMPT, "types": ["logit"]})
        detail = await c.get(f"/api/jlens/lenses/{h.row.id}")
    assert r.status_code == 200, r.text
    assert (r.json()["data"]["stale"], r.json()["data"]["stale_reason"]) == (True, "weights_committed")
    assert (detail.json()["data"]["stale"], detail.json()["data"]["stale_reason"]) == (True, "weights_committed")


async def test_the_status_and_the_detail_read_the_rule_before_any_admission(h):
    """Read without a transition: a commit no request has been admitted after reads stale on the status and the
    detail (the rule, `state_of`), while no callback has fired and nothing is sticky yet."""
    _change(h, "commit")
    status = await _status_lens(h)
    async with client_for(h.app) as c:
        detail = (await c.get(f"/api/jlens/lenses/{h.row.id}")).json()["data"]
    assert (status["stale"], status["stale_reason"]) == (True, "weights_committed")
    assert (detail["stale"], detail["stale_reason"]) == (True, "weights_committed")
    assert h.calls == [] and h.emitted == [] and not jlens_mount.require(h.row.id).stale


async def test_the_holder_task_fires_nothing_during_its_hold(h):
    """M32: the barrier's own holder task admits without the check (its hold pauses serving); the next admission
    of any other task checks."""
    barrier = get_weight_barrier()
    _change(h, "commit")
    barrier._holder_task = asyncio.current_task()
    try:
        await _request(h)
    finally:
        barrier._holder_task = None
    assert h.calls == [] and not jlens_mount.require(h.row.id).stale
    await _request(h)
    assert h.calls == [(h.row.id, h.sha, "weights_committed")]


async def test_an_unreadable_commit_counter_reads_stale(h, monkeypatch):
    """`ServedWeights`' rule: a counter that cannot be read is "differs", never 0."""
    monkeypatch.setattr(get_weight_barrier(), "snapshot", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    await _request(h)
    assert h.calls == [(h.row.id, h.sha, "weights_committed")]


async def test_a_raising_on_stale_callback_never_blocks_the_others_or_the_request(h):
    seen = []

    def boom(*args):
        raise RuntimeError("consumer failed")

    jlens_stale._ON_STALE.insert(0, boom)
    jlens_stale.register_on_stale(lambda *args: seen.append(args))
    _change(h, "commit")
    await _request(h)
    assert seen == [(h.row.id, h.sha, "weights_committed")] and len(h.calls) == 1


async def test_an_unmount_clears_stale_and_a_remount_on_the_new_weights_is_refused(h):
    """Sticky for the mount; mounting on the committed weights is refused (`JLENS_NOT_BASE_WEIGHTS`, D46)."""
    _change(h, "commit")
    await _request(h)
    async with h.db() as session:
        await jlens_mount.unmount(session, h.row.id, reason="operator")
        stored = await session.get(JLensLens, h.row.id)
        assert (stored.stale, stored.stale_reason, stored.mounted) == (False, None, False)
    async with client_for(h.app) as c:
        r = await c.post(f"/api/jlens/lenses/{h.row.id}/mount", json={})
    assert r.status_code == 409 and r.json()["error"]["code"] == "JLENS_NOT_BASE_WEIGHTS", r.text


def test_compare_precedence_and_the_counter_rule():
    """IC-046-7's order when several facts changed at once; an unreadable counter is stale."""
    fact = {"base_epoch": 3, "served": {"origin": "model", "commits_since_load": 0}, "adapter": None}
    assert jlens_stale.compare(fact, dict(fact)) == (False, None)
    every = {"base_epoch": 4, "served": {"origin": "checkpoint", "commits_since_load": 2}, "adapter": "a"}
    assert jlens_stale.compare(fact, every) == (True, "base_replaced")
    assert jlens_stale.compare(fact, {**every, "base_epoch": 3}) == (True, "checkpoint_loaded")
    assert jlens_stale.compare(fact, {**every, "base_epoch": 3, "served": {"origin": "model",
                                                                          "commits_since_load": 2}}) == (
        True, "adapter_applied")
    for counter in (1, None, True, "0"):
        now = {**fact, "served": {"origin": "model", "commits_since_load": counter}}
        assert jlens_stale.compare(fact, now) == (True, "weights_committed"), counter


def test_the_started_app_registers_on_base_replaced():
    """The live registry, in the app as `create_app()` builds it (M30)."""
    from miserver.main import create_app

    create_app()
    assert jlens_stale.on_base_replaced in resident_identity.base_replaced_callbacks()


async def test_r1_a_stale_write_skips_a_row_that_already_reads_unmounted(h):
    """The row half's guard (SL-persist-guard survived): when the row reads unmounted (an unmount wrote first), the
    late stale write leaves it as it is."""
    async with h.db() as session:
        row = await session.get(JLensLens, h.row.id)
        row.mounted = False
        await session.commit()
    lens = jlens_mount.require(h.row.id)
    await jlens_stale._persist_stale(lens, "weights_committed", __import__("datetime").datetime.now())
    async with h.db() as session:
        row = await session.get(JLensLens, h.row.id)
    assert (row.stale, row.stale_reason, row.stale_since) == (False, None, None)

"""056 (amendment 2026-12-28, the steer-parity sidecar): `barrier_steer_parity` checks miWorkbench's sidecar cases
through the steer rule AS SERVED.

The probe is a real v2 steerable barrier imported by `ProbeService` over a real `ProbeHeadStore` (files on disk, the
digest re-hashed at every load), its head and its sidecar built from miWorkbench 070's vendored
`barrier-steer-cases.json` (`tests/unit/steer_parity_fixtures.py`): the expected `h_new` numbers are miWorkbench's own,
so a pass is this server agreeing with miWorkbench, not with itself.

* every merge rule's cases reproduce within the goldens' tolerance; the record carries the case count, the steered
  count, the largest error, α/κ/δ/merge rule, the served QP sweeps and the device;
* one `h_new` number moved by 1e-3 fails, naming that case;
* the check runs the hook's own arithmetic (`barrier_steer_hooker.steer_rows`, the function the hook calls; a spy sees
  one call with the composition `barrier_steer_arming._composition` builds; that the hook itself calls `steer_rows` is
  `test_barrier_steer_hooker.test_the_hook_steers_through_steer_rows`);
* an awaited sidecar reads `awaiting_sidecar`; a changed file `sidecar_unverified`; a failure inside the run
  `steer_failed`. It never raises;
* no room on the layer's card: the check runs on the CPU and says so;
* `stamp` keeps the scoring details, adds the base epoch, and adds `steer_parity` only when a sidecar is named.
"""

from __future__ import annotations

import pytest
import torch

from miserver.core.config import settings
from miserver.db.repositories.probe_repository import ProbeRepository
from miserver.ml import barrier_steer_hooker
from miserver.services import barrier_steer_arming as arming
from miserver.services import barrier_steer_parity as parity
from miserver.services import probe_head_store as store_module
from miserver.services import resident_identity
from miserver.services.probe_head_store import ProbeHeadStore
from miserver.services.probe_service import ProbeService
from tests.unit.steer_parity_fixtures import STEER_CASES, case_names, steerable_document

pytestmark = pytest.mark.asyncio

RULES = ("lse", "top2", "qp")


async def run_inline(fn):  # noqa: ANN001, ANN201 - the executor seam, without a model slot
    return fn()


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = ProbeHeadStore(tmp_path / "heads_root")
    monkeypatch.setattr(store_module, "get_probe_head_store", lambda: s)
    monkeypatch.setattr(settings, "PROBE_HEADS_ROOT", str(tmp_path / "heads_root"))
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", None)
    return s


def _put(store: ProbeHeadStore, data: bytes) -> str:
    import hashlib

    sha = hashlib.sha256(data).hexdigest()
    path = store.path_for(sha)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return sha


async def _import(test_session, store, rule="lse", *, nudge=0.0, sidecar=True):  # noqa: ANN001, ANN202
    doc, weights, side = steerable_document(rule, nudge=nudge)
    _put(store, weights)
    if sidecar:
        _put(store, side)
    service = ProbeService(ProbeRepository(test_session))
    probe = await service.import_definition(doc)
    return probe, doc


@pytest.mark.parametrize("rule", RULES)
async def test_each_merge_rule_reproduces_miworkbench_cases(test_session, store, rule):
    probe, doc = await _import(test_session, store, rule)
    assert (probe.head_state, probe.steer_parity_state) == ("ready", "ready")
    record = await parity.check(probe, model=None, executor=run_inline)
    assert record is not None
    assert record["passed"] is True, record
    assert record["reason"] is None and record["mismatched"] == []
    assert record["cases"] == 2
    want_steered = sum(STEER_CASES[n]["expected"]["steered"] for n in case_names(rule))
    assert record["steered"] == want_steered
    assert record["max_abs_err"] is not None and record["max_abs_err"] <= 1e-5
    assert record["sha256"] == doc["steering"]["parity_file"]["sha256"]
    case = STEER_CASES[case_names(rule)[0]]
    assert (record["alpha"], record["kappa"], record["delta"], record["merge_rule"]) == (
        case["alpha"], case["kappa"], case["delta"], rule)
    assert record["qp_iters"] == int(settings.BARRIER_STEER_QP_ITERS)
    assert record["device"] == "cpu" and record["device_note"] is None
    assert (record["rtol"], record["atol"]) == (1e-5, 1e-6)


@pytest.mark.parametrize("rule", RULES)
async def test_a_moved_h_new_fails_and_names_the_case(test_session, store, rule):
    """One number of case 0's `h_new` moved by 1e-3 (100 × the absolute tolerance): the check fails on that case."""
    probe, _doc = await _import(test_session, store, rule, nudge=1e-3)
    record = await parity.check(probe, model=None, executor=run_inline)
    assert record["passed"] is False
    assert record["mismatched"] == [0] and record["worst_case"] == 0
    assert record["max_abs_err"] == pytest.approx(1e-3, rel=1e-2)
    assert parity.steer_passed(probe, {"steer_parity": record}) is False


async def test_the_check_runs_the_hooks_own_arithmetic(test_session, store, monkeypatch):
    """Wiring: the cases go through `steer_rows` (the hook's function) once, on the composition the arm itself builds
    (`_composition`: the probe's head, the definition's α, κ, δ, merge rule), with the sidecar's rows."""
    probe, doc = await _import(test_session, store, "qp")
    calls, comps = [], []
    real_rows, real_comp = barrier_steer_hooker.steer_rows, arming._composition

    def spy_rows(comp, h, prev):  # noqa: ANN001, ANN202
        calls.append((comp, tuple(h.shape), tuple(prev.shape)))
        return real_rows(comp, h, prev)

    def spy_comp(layer, entries):  # noqa: ANN001, ANN202
        comps.append((layer, [(e.probe_id, e.alpha, e.kappa, e.delta, e.merge_rule) for e in entries]))
        return real_comp(layer, entries)

    monkeypatch.setattr(barrier_steer_hooker, "steer_rows", spy_rows)
    monkeypatch.setattr(arming, "_composition", spy_comp)
    record = await parity.check(probe, model=None, executor=run_inline)
    assert record["passed"] is True
    assert len(calls) == 1 and calls[0][1] == (2, 8) and calls[0][2] == (2, 8)
    case = STEER_CASES[case_names("qp")[0]]
    assert comps == [(probe.layer, [(probe.id, case["alpha"], case["kappa"], case["delta"], "qp")])]
    assert calls[0][0].heads[0][0] == probe.id


async def test_an_awaited_sidecar_reads_awaiting(test_session, store):
    probe, _doc = await _import(test_session, store, sidecar=False)
    assert probe.steer_parity_state == "awaiting_sidecar"
    record = await parity.check(probe, model=None, executor=run_inline)
    assert record["passed"] is False and record["reason"] == "awaiting_sidecar" and record["cases"] == 0


async def test_a_changed_sidecar_on_disk_reads_unverified(test_session, store):
    probe, doc = await _import(test_session, store)
    path = store.path_for(doc["steering"]["parity_file"]["sha256"])
    data = bytearray(path.read_bytes())
    data[-1] ^= 0x01
    path.write_bytes(bytes(data))
    record = await parity.check(probe, model=None, executor=run_inline)
    assert record["passed"] is False and record["reason"] == "sidecar_unverified"
    assert record["error"] == "PROBE_HEAD_TENSOR_MISMATCH"


async def test_a_failure_inside_the_run_is_a_failed_record_never_a_raise(test_session, store, monkeypatch):
    probe, _doc = await _import(test_session, store)

    def boom(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        raise RuntimeError("forced")

    monkeypatch.setattr(barrier_steer_hooker, "steer_rows", boom)
    record = await parity.check(probe, model=None, executor=run_inline)
    assert record["passed"] is False and record["reason"] == "steer_failed" and record["error"] == "RuntimeError"


async def test_no_room_on_the_card_runs_on_the_cpu_and_says_so(test_session, store, monkeypatch):
    probe, _doc = await _import(test_session, store)
    monkeypatch.setattr(arming, "_layer_device", lambda model, layer: torch.device("meta"))
    monkeypatch.setattr(arming, "_free_bytes", lambda device: 0)
    record = await parity.check(probe, model=object(), executor=run_inline)
    assert record["passed"] is True and record["device"] == "cpu"
    assert "0 bytes free" in record["device_note"]


async def test_stamp_adds_the_epoch_and_the_steer_record_only_for_a_sidecar(test_session, store):
    probe, _doc = await _import(test_session, store)
    stamped = await parity.stamp(probe, {"passed": True, "vectors": 3}, model=None, executor=run_inline,
                                 epoch=resident_identity.base_epoch())
    assert stamped["passed"] is True and stamped["vectors"] == 3
    assert stamped["base_epoch"] == resident_identity.base_epoch()
    assert stamped["steer_parity"]["passed"] is True
    assert parity.steer_passed(probe, stamped) is True
    # A monitor (no steering block): the scoring details and the epoch, no steer record.
    from types import SimpleNamespace

    monitor = SimpleNamespace(id="pr_monitor", definition={"architecture": {"type": "mlp"}})
    plain = await parity.stamp(monitor, {"passed": True}, model=None, executor=run_inline,
                               epoch=resident_identity.base_epoch())
    assert "steer_parity" not in plain and plain["base_epoch"] == resident_identity.base_epoch()
    assert parity.steer_passed(monitor, plain) is True


async def test_a_record_for_another_sidecar_does_not_pass(test_session, store):
    probe, _doc = await _import(test_session, store)
    assert parity.steer_passed(probe, {"steer_parity": {"passed": True, "sha256": "d" * 64}}) is False
    assert parity.steer_passed(probe, {}) is False


# ── the writers: every parity record carries it (wiring) ────────────────────────


async def test_a_monitor_arm_stores_the_steer_parity(test_session, store):
    """The monitor arm (`ProbeArmingService.arm`) stores the stamped record: the base epoch gate 8 reads, and the
    steering cases run on the same arm. (Before this amendment it stored the bare report, so a barrier armed as a
    monitor could not then arm to steer.)"""
    from miserver.services.probe_arming import ProbeArmingService
    from miserver.services.probe_runtime import ProbeRuntimeState
    from tests.unit.services.test_probe_arming import TinyModel, forward_at, loaded
    from tests.unit.services.test_probe_arming import run_inline as arm_inline

    ProbeRuntimeState.reset_for_tests()
    try:
        probe, doc = await _import(test_session, store, "top2")
        repo = ProbeRepository(test_session)
        await ProbeArmingService(repo, ProbeRuntimeState()).arm(
            probe, executor=arm_inline, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
        stored = (await repo.get(probe.id)).parity
        assert stored["passed"] is True and stored["base_epoch"] == resident_identity.base_epoch()
        assert stored["steer_parity"]["passed"] is True
        assert stored["steer_parity"]["sha256"] == doc["steering"]["parity_file"]["sha256"]
        assert stored["steer_parity"]["cases"] == 2
    finally:
        ProbeRuntimeState.reset_for_tests()


async def _replaced_after_the_forward(fn):  # noqa: ANN001, ANN202
    """An executor whose base is replaced once the forward's slot is released (056 review r2, R2-3)."""
    out = fn()
    resident_identity.advance_base_epoch("test_replaced_after_the_forward")
    return out


async def test_a_monitor_arm_stores_the_epoch_its_forward_ran_at(test_session, store):
    """056 review r2 (R2-3): the monitor arm's record names the epoch read in the forward's slot; a base replaced
    after it leaves the record stale, and the steering arm's gate 8 refuses it (`part: scoring`)."""
    from miserver.core.errors import BarrierSteerParityRequiredError
    from miserver.services.probe_arming import ProbeArmingService
    from miserver.services.probe_runtime import ProbeRuntimeState
    from tests.unit.services.test_probe_arming import TinyModel, forward_at, loaded

    ProbeRuntimeState.reset_for_tests()
    try:
        probe, doc = await _import(test_session, store, "top2")
        repo = ProbeRepository(test_session)
        before = resident_identity.base_epoch()
        await ProbeArmingService(repo, ProbeRuntimeState()).arm(
            probe, executor=_replaced_after_the_forward, model=TinyModel(), loaded=loaded(), forward=forward_at(0.5))
        stored = (await repo.get(probe.id)).parity
        assert stored["passed"] is True and stored["base_epoch"] == before < resident_identity.base_epoch()
        probe.parity = stored
        with pytest.raises(BarrierSteerParityRequiredError) as refused:
            arming._check_parity(probe, doc["steering"])
        assert refused.value.details["part"] == "scoring"
    finally:
        ProbeRuntimeState.reset_for_tests()


async def test_the_restore_parity_stores_and_requires_the_steer_record(monkeypatch):
    """`barrier_steer_arming.run_parity` (the steering restore's parity runner) stores the stamped record and answers
    True only when the scoring report AND the steering cases passed."""
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, MagicMock

    from miserver.services import probe_arm_bridge, probe_arming, probe_parity
    from tests.unit.barrier_steer_fixtures import PARITY_SHA, definition

    async def none(*_a, **_k):  # noqa: ANN002, ANN003, ANN202
        return None

    report = SimpleNamespace(passed=True, as_details=lambda: {"passed": True, "max_abs_diff": 0.0})
    monkeypatch.setattr(probe_arming, "armed_probe_from_row", lambda *_a, **_k: MagicMock())
    monkeypatch.setattr(probe_arming, "verified_head_tensors", none)
    monkeypatch.setattr(probe_arm_bridge, "build_probe_encoder", none)
    monkeypatch.setattr(probe_arm_bridge, "build_parity_forward", lambda *_a: None)
    monkeypatch.setattr(probe_parity, "ProbeParityEngine", lambda _f: SimpleNamespace(run=lambda *_a, **_k: report))
    monkeypatch.setattr(probe_parity, "model_summary", lambda *_a, **_k: {})
    monkeypatch.setattr(arming, "_inference", lambda: SimpleNamespace(run_model_work=run_inline))
    calls = []
    for steer_ok in (True, False):
        async def check(probe, *, model, executor, _ok=steer_ok):  # noqa: ANN001, ANN202
            calls.append((probe.id, model, executor))
            return {"passed": _ok, "sha256": PARITY_SHA}

        monkeypatch.setattr(parity, "check", check)
        probe = SimpleNamespace(id="pr_restore", definition=definition(), layer=2, parity=None)
        session = SimpleNamespace(commit=AsyncMock())
        model = object()
        ok = await arming.run_parity(session, probe, SimpleNamespace(dtype="float32", quantization="FP32"), model,
                                     None)
        assert ok is steer_ok
        assert probe.parity == {"passed": True, "max_abs_diff": 0.0, "base_epoch": resident_identity.base_epoch(),
                                "steer_parity": {"passed": steer_ok, "sha256": PARITY_SHA}}
        assert calls[-1] == ("pr_restore", model, run_inline)
        session.commit.assert_awaited_once()
    assert len(calls) == 2
    # 056 review r2 (R2-3): the epoch is the one the scoring forward ran at, read in its slot.
    monkeypatch.setattr(arming, "_inference", lambda: SimpleNamespace(run_model_work=_replaced_after_the_forward))
    probe = SimpleNamespace(id="pr_restore", definition=definition(), layer=2, parity=None)
    before = resident_identity.base_epoch()
    await arming.run_parity(SimpleNamespace(commit=AsyncMock()), probe,
                            SimpleNamespace(dtype="float32", quantization="FP32"), object(), None)
    assert probe.parity["base_epoch"] == before < resident_identity.base_epoch()

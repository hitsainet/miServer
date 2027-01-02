"""056 FTASKS 4.2: `BarrierSteerRuntime` — install / rebuild / remove (handle count on the live module), the inert
flag, `any_armed`, `armed_snapshot`, and the breaker (3 in a row trips once; 2-1-2 does not)."""

from __future__ import annotations

import pytest

from miserver.ml.layer_resolution import get_layer
from miserver.services.barrier_steer_ledger import BarrierMember, BarrierRequestSnapshot
from miserver.services.barrier_steer_runtime import RUNTIME, BarrierSteerRuntime
from tests.unit.ml.barrier_steer_fixtures import LAYER, composition, fresh, head, install
from tests.unit.weights_fixtures import tiny_llama


@pytest.fixture
def model():
    return tiny_llama(seed=1)


def test_the_singleton():
    assert BarrierSteerRuntime.instance() is RUNTIME


def test_install_rebuild_remove_handle_count(model):
    _, runtime = fresh()
    module = get_layer(model, LAYER)
    before = len(module._forward_hooks)
    install(model, runtime, composition(("bp_a", head(-1.0), 0.5)))
    assert len(module._forward_hooks) == before + 1 and runtime.any_armed() and runtime.layers() == [LAYER]
    hid = runtime.handle_id(LAYER)
    runtime.rebuild(LAYER, composition(("bp_a", head(-1.0), 0.5), ("bp_b", head(-2.0, seed=4), 0.2)))
    assert len(module._forward_hooks) == before + 1 and runtime.handle_id(LAYER) == hid
    assert [a.probe_id for a in runtime.armed_snapshot()] == ["bp_a", "bp_b"]
    assert [a.alpha for a in runtime.armed_snapshot()] == [0.5, 0.2]
    install(model, runtime, composition(("bp_c", head(-1.0), 0.5)))       # re-install replaces, never stacks
    assert len(module._forward_hooks) == before + 1
    runtime.rebuild(LAYER, None)
    assert len(module._forward_hooks) == before and not runtime.any_armed() and runtime.composition(LAYER) is None


def test_remove_sets_inert_before_the_handle_goes(model):
    _, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-1.0), 0.5)))
    entry = runtime._layers[LAYER]
    assert runtime.remove(LAYER) is True and entry.inert is True
    assert runtime.remove(LAYER) is False and runtime.inert(LAYER)


def test_remove_all(model):
    _, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-1.0), 0.5), layer=0))
    install(model, runtime, composition(("bp_b", head(-1.0), 0.5), layer=1))
    assert runtime.remove_all("unload") == 2 and not runtime.any_armed()


def _snap(failed: bool, nonfinite: int = 0, evaluated: int = 1) -> BarrierRequestSnapshot:
    return BarrierRequestSnapshot(members=(BarrierMember(
        probe_ids=("bp_a",), layer=LAYER, alpha=0.5, merge_rule="lse", evaluated=evaluated, nonfinite=nonfinite,
        failed=failed, failure="not_last" if failed else None),), positions=evaluated, elapsed_ms=2.0 * evaluated)


def test_breaker_trips_at_the_compositions_count_once(model):
    _, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-1.0), 0.5), breaker_failures=3))
    calls = []
    runtime.set_breaker_callback(lambda layer, ids: calls.append((layer, ids)))
    assert runtime.after_request(_snap(True)) == []
    assert runtime.after_request(_snap(False, nonfinite=1)) == []
    assert runtime.after_request(_snap(True)) == [LAYER]
    assert calls == [(LAYER, ("bp_a",))]


def test_breaker_two_one_two_does_not_trip(model):
    _, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-1.0), 0.5), breaker_failures=3))
    calls = []
    runtime.set_breaker_callback(lambda layer, _ids: calls.append(layer))
    for failed in (True, True, False, True, True):
        runtime.after_request(_snap(failed))
    assert calls == []


def test_an_idle_request_neither_counts_nor_resets(model):
    _, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-1.0), 0.5), breaker_failures=2))
    calls = []
    runtime.set_breaker_callback(lambda layer, _ids: calls.append(layer))
    runtime.after_request(_snap(True))
    runtime.after_request(_snap(False, evaluated=0))
    runtime.after_request(_snap(True))
    assert calls == [LAYER]


def test_observed_ms_per_position(model):
    _, runtime = fresh()
    assert runtime.observed_ms_per_position() is None
    install(model, runtime, composition(("bp_a", head(-1.0), 0.5)))
    runtime.after_request(_snap(False, evaluated=4))
    assert runtime.observed_ms_per_position() == pytest.approx(2.0)

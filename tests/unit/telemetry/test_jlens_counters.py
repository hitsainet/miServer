"""J-Lens counters and their cardinality (ENH-016 047 P5: tasks 7.1, 7.4; FR-047.23, FR-047.24).

Every result here is minted by THE builder (`jlens_watch_runtime.build_results`) over a tiny real Llama, so the
counting call in the builder is what moves the store; the instruments are read from the LIVE meter provider through
the OTLP stub.

* Churn: with `TELEMETRY_SERIES_CAP=50`, 500 generated watchlists armed and disarmed in turn, one request each, leave
  every instrument with at most 51 attribute sets, a positive overflow count, and the health block's count equal to
  the exported one; no count is lost.
* No instrument's attribute keys include `concept_index` or any concept field after a scored request.
* An id the build did not evaluate folds into overflow (FR-047.24 "admitted only while armed").

Negative controls (`0xcc/reviews/047_controls_2026-12-10.md` §P5): M35 (the counting call), M36 (the series cap),
M37 (`concept_index` added to an instrument's keys).
"""

from __future__ import annotations

from datetime import datetime

import pytest
import torch

from miserver.ml.model_loader import LoadedModel, LoadedModelState
from miserver.services import jlens_watch_runtime as runtime
from miserver.services.jlens_watch_runtime import JLensWatchState
from miserver.services.probe_result import reset_probe_results, shared_fields
from miserver.services.probe_runtime import ProbeRuntimeState
from miserver.telemetry import counters, health
from miserver.telemetry.counters import JLENS_DIMS, JLENS_HIT_DIMS, JLENS_HITS, JLENS_RESULTS, CounterStore
from tests.support.jlens_watch_fixtures import GO_EXTRA, armed_watchlist, mount_fixture_lens, unmount_fixture_lens
from tests.unit.f25_fixtures import clear_loaded, word_model
from tests.unit.telemetry.conftest import flush

PROMPT_IDS = torch.tensor([[0, 2, 7, 9, 12, 3]])
CONCEPT_KEYS = {"concept_index", "concepts", "concept", "fired_concept_indices", "fired_concept_scores", "score",
                "threshold"}


@pytest.fixture(autouse=True)
def _clean():
    ProbeRuntimeState.reset_for_tests()
    JLensWatchState.reset_for_tests()
    reset_probe_results()
    yield
    ProbeRuntimeState.reset_for_tests()
    JLensWatchState.reset_for_tests()
    reset_probe_results()
    unmount_fixture_lens()
    clear_loaded()


def _load(model) -> None:
    LoadedModelState().set(LoadedModel(
        model_id=9, model_name="m", model=model, tokenizer=None, loaded_at=datetime(2026, 12, 10),
        memory_used_mb=1, num_parameters=1, device="cpu", dtype="float32",
    ))
    mount_fixture_lens()


def _one_request(model, wid: str, *, thresholds=(-1e9, -1e9, -1e9), extra=None) -> list:
    """Arm `wid`, run one real request, build its results, disarm. Returns the built results."""
    state = JLensWatchState()
    state.arm(armed_watchlist(model, watchlist_id=wid, windows=("all",), thresholds=thresholds,
                              extra={**GO_EXTRA, **(extra or {})}), model)
    context = ProbeRuntimeState().begin_request(f"req-{wid}")
    try:
        context.set_prompt_length(4)
        with torch.inference_mode():
            model(input_ids=PROMPT_IDS, use_cache=False)
        return runtime.build_results(context, shared_fields(context))
    finally:
        ProbeRuntimeState().end_request()
        state.disarm(wid)


def test_the_builder_counts_each_result_and_each_hit_once():
    """M35: delete the builder's counting call → nothing counted → red."""
    model = word_model()
    _load(model)
    hit = _one_request(model, "jw_00000000000a")
    miss = _one_request(model, "jw_00000000000b", thresholds=(1e9, 1e9, 1e9))
    assert [r.n_fired for r in hit] == [3] and [r.n_fired for r in miss] == [0]
    assert counters.STORE.total(JLENS_RESULTS) == 2
    assert counters.STORE.total(JLENS_RESULTS, watchlist_id="jw_00000000000a", profile_id="none", role="watch",
                                outcome="completed", reason="none", window="all", gate="go", stale=False) == 1
    assert counters.STORE.total(JLENS_HITS) == 1
    assert counters.STORE.total(JLENS_HITS, watchlist_id="jw_00000000000a") == 1
    assert counters.STORE.series_overflow == 0


@pytest.mark.parametrize(("extra", "gate"), [
    ({"lens_gate": "go_at_larger_scale"}, "go_at_larger_scale"),
    ({"lens_gate": "ungated", "ungated_override": True}, "ungated_override"),
    ({"lens_gate": "no_go", "ungated_override": True}, "no_go_override"),
])
def test_the_gate_dimension_folds_the_override(extra, gate):
    model = word_model()
    _load(model)
    _one_request(model, "jw_00000000000c", extra=extra)
    assert counters.STORE.total(JLENS_RESULTS, gate=gate) == 1
    assert counters.STORE.series_overflow == 0


def test_an_id_the_build_did_not_evaluate_folds_into_overflow():
    store = CounterStore()
    base = {"kind": "jlens", "role": "watch", "window": "all", "outcome": "completed", "lens_gate": "go",
            "stale": False, "n_fired": 1}
    store.observe([{**base, "watchlist_id": "jw_aaaaaaaaaaaa"}, {**base, "watchlist_id": "jw_bbbbbbbbbbbb"}],
                  admitted_ids={"jw_aaaaaaaaaaaa"})
    assert store.total(JLENS_RESULTS, watchlist_id="jw_aaaaaaaaaaaa") == 1
    assert store.total(JLENS_RESULTS, watchlist_id="jw_bbbbbbbbbbbb") == 0
    assert store.total(JLENS_RESULTS, **{"otel.metric.overflow": True}) == 1


def test_churn_with_the_cap_at_50_stays_bounded_on_the_live_meter(stub, telemetry_on):
    """FR-047.24 AC. M36: remove the series cap → 500 attribute sets → red."""
    telemetry_on(TELEMETRY_SERIES_CAP=50, TELEMETRY_TRACES_ENABLED=False, TELEMETRY_LOGS_ENABLED=False)
    assert counters.STORE.series_cap == 50
    model = word_model()
    _load(model)
    for i in range(500):
        _one_request(model, f"jw_{i:012x}")
    overflow = counters.STORE.series_overflow
    block = health.snapshot()
    flush()
    points = stub.metric_points
    for instrument in (JLENS_RESULTS, JLENS_HITS):
        sets = [p for p in points if p["name"] == instrument]
        assert 0 < len(sets) <= 51, (instrument, len(sets))
        assert sum(p["value"] for p in sets) == 500, instrument  # nothing lost to the cap
        assert any(p["attributes"] == {"otel.metric.overflow": True} for p in sets), instrument
    assert overflow > 0
    assert block["series_overflow"] == overflow
    exported = [p["value"] for p in points if p["name"] == counters.OVERFLOW_INSTRUMENT]
    assert exported == [overflow]


def test_no_instrument_on_the_live_meter_carries_a_concept_key(stub, telemetry_on):
    """FR-047.24 AC. M37: add `concept_index` to an instrument's keys → red (the keys differ from the contract)."""
    telemetry_on(TELEMETRY_TRACES_ENABLED=False, TELEMETRY_LOGS_ENABLED=False)
    model = word_model()
    _load(model)
    assert _one_request(model, "jw_00000000000d")[0].n_fired == 3
    flush()
    jlens = [p for p in stub.metric_points if p["name"].startswith("millm.probe.jlens.")]
    assert {p["name"] for p in jlens} == {JLENS_RESULTS, JLENS_HITS}
    for p in stub.metric_points:
        assert not (set(p["attributes"]) & CONCEPT_KEYS), p
    for p in jlens:
        expected = set(JLENS_DIMS if p["name"] == JLENS_RESULTS else JLENS_HIT_DIMS)
        assert set(p["attributes"]) == expected, p
    for _prom, _help, names in counters.INSTRUMENTS.values():
        assert not (set(names) & CONCEPT_KEYS), names

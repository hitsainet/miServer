"""The `jlens` result kind and its builder (ENH-016 047 P4: tasks 5.1, 5.3, 5.6, 5.7; FR-047.19, FR-047.20, FR-047.22).

Every result here is built by THE builder (`jlens_watch_runtime.build_results`) from a real request context over a
tiny real Llama (`tests/unit/f25_fixtures.py`), and every one is validated against the STRICT generated schema
(`probe_result.strict_schema()`), including its conditional rules.

Negative controls (`0xcc/reviews/047_controls_2026-12-10.md`, P4): M31 (judge warnings dropped), the builder's call in
`_probe_publish_results`, the skip/interrupt/unmount/revoke branches, the stale and provisional rules.
"""

from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace

import jsonschema
import pytest
import torch

from miserver.api.schemas.probe_result import JLensResult, strict_schema, wire
from miserver.ml.model_loader import LoadedModel, LoadedModelState
from miserver.services import jlens_watch_runtime as runtime
from miserver.services.jlens_watch_runtime import JLensWatchState
from miserver.services.probe_result import get_probe_results, reset_probe_results, shared_fields
from miserver.services.probe_runtime import ProbeRuntimeState
from tests.support.jlens_watch_fixtures import (
    GO_EXTRA,
    armed_watchlist,
    mount_fixture_lens,
    unmount_fixture_lens,
)
from tests.unit.f25_fixtures import clear_loaded, make_service, word_model, word_tokenizer

STRICT = jsonschema.Draft202012Validator(strict_schema())
PROMPT_IDS = torch.tensor([[0, 2, 7, 9, 12, 3]])
WID = "jw_0123456789ab"


@pytest.fixture(autouse=True)
def _clean():
    ProbeRuntimeState.reset_for_tests()
    reset_probe_results()
    yield
    ProbeRuntimeState.reset_for_tests()
    reset_probe_results()
    unmount_fixture_lens()
    clear_loaded()


def _load(model) -> None:
    LoadedModelState().set(LoadedModel(
        model_id=9, model_name="m", model=model, tokenizer=None, loaded_at=datetime(2026, 12, 10),
        memory_used_mb=1, num_parameters=1, device="cpu", dtype="float32",
    ))


def _arm(model, **kw):
    """Arm a watchlist over the fixture lens, mounting it (AFTER the model load: a load replaces the base and would
    mark an earlier mount stale) unless a test mounted it itself."""
    from miserver.services import jlens_mount

    if jlens_mount.get("jl_fixture") is None:
        mount_fixture_lens()
    extra = {**GO_EXTRA, **kw.pop("extra", {})}
    armed = armed_watchlist(model, extra=extra, **kw)
    JLensWatchState().arm(armed, model)
    return armed


def _request(model, ids=PROMPT_IDS):
    """Open a request, run one real forward pass; returns the open probe request context."""
    context = ProbeRuntimeState().begin_request("req-watch")
    context.set_prompt_length(4)
    with torch.inference_mode():
        model(input_ids=ids, use_cache=False)
    return context


def _build(context, **kw):
    try:
        return runtime.build_results(context, shared_fields(context), **kw)
    finally:
        ProbeRuntimeState().end_request()


def _valid(results):
    assert results, "the builder returned nothing: the checks below would prove nothing"
    for r in results:
        assert isinstance(r, JLensResult)
        STRICT.validate(wire(r))
    return [wire(r) for r in results]


# ── 5.7: every produced `jlens` result validates strictly ────────────────────────────────────────────────────────────


def test_a_completed_result_per_window_carries_the_finish_scores_and_validates():
    model = word_model()
    _load(model)
    armed = _arm(model)
    context = _request(model)
    outcomes = {o.window: o for o in context.watch.finish()[WID]}
    data = _valid(_build(context))
    assert [d["window"] for d in data] == list(armed.windows), "one result per armed window, in order"
    for d in data:
        o = outcomes[d["window"]]
        assert d["kind"] == "jlens" and d["role"] == "watch" and d["watchlist_id"] == WID
        assert d["outcome"] == "completed" and d["scored"] is True and d["reason"] is None
        assert [c["score"] for c in d["concepts"]] == o.scores
        assert [c["fires"] for c in d["concepts"]] == o.fires
        assert [c["threshold"] for c in d["concepts"]] == list(armed.thresholds)
        assert d["n_fired"] == sum(1 for f in o.fires if f)
        assert d["fires"] == any(o.fires)
        assert d["n_concepts"] == 3 and d["n_scored_tokens"] == o.n_scored_tokens > 0
        assert d["lens_id"] == "jl_fixture" and d["lens_sha256"] == "ab" * 32
        assert d["lens_gate"] == "go" and d["identity_check"] == "match"
        assert d["layers"] == [0, 1] and d["definition_id"] == armed.definition_id
        assert d["request_id"] == "req-watch"
        assert set(d) >= {"result_id", "event_time", "steering_ref", "served_model"}
    # PD-047-6: the thresholds were cut under `all`; the other windows are provisional.
    assert {d["window"]: d["provisional_reasons"] for d in data} == {
        "all": [], "prompt": ["window_uncalibrated"], "response": ["window_uncalibrated"]}


def test_no_result_carries_text():
    """PD-047-7: concept token text and the watchlist name never reach a result."""
    model = word_model()
    _load(model)
    _arm(model)
    data = _valid(_build(_request(model)))
    blob = repr(data)
    assert "watch-jw_" not in blob, "the watchlist's name reached the result"


@pytest.mark.parametrize("reason", ["continuous_batching", "engine_unsupported", "batched_request"])
def test_a_detached_path_gives_a_skipped_result_with_its_reason(reason):
    model = word_model()
    _load(model)
    svc = make_service(model, word_tokenizer())  # before the mount: making the service loads the model
    _arm(model, windows=("all", "prompt"))
    context = svc._probe_begin_detached("req-cbm", reason)
    data = _valid(runtime.build_results(context, shared_fields(context)))
    assert [(d["window"], d["outcome"], d["reason"], d["concepts"], d["fires"]) for d in data] == [
        ("all", "skipped", reason, [], None), ("prompt", "skipped", reason, [], None)]


def test_an_interrupted_request_scores_nothing_and_says_why():
    model = word_model()
    _load(model)
    _arm(model)
    data = _valid(_build(_request(model), interrupted="client_disconnected"))
    assert {(d["outcome"], d["status"], d["reason"]) for d in data} == {
        ("interrupted", "unavailable", "client_disconnected")}


def test_a_finish_defect_is_failed_with_its_own_code(monkeypatch):
    """The P2 open question (5.1): a scorer that raises is `jlens_scoring_failed`, never `non_finite_score`."""
    model = word_model()
    _load(model)
    _arm(model)
    context = _request(model)

    def boom(*_a, **_k):
        raise RuntimeError("scorer defect")

    monkeypatch.setattr(runtime.kernel, "position_scores", boom)
    data = _valid(_build(context))
    assert {(d["outcome"], d["reason"]) for d in data} == {("failed", "jlens_scoring_failed")}


def test_the_failed_code_is_published_as_failed():
    from miserver.services.probe_reasons import OUTCOME_OF

    assert OUTCOME_OF[runtime.FINISH_FAILED] == "failed"
    assert OUTCOME_OF["jlens_override_revoked"] == OUTCOME_OF["jlens_lens_unmounted"] == "skipped"


def test_an_unmounted_lens_skips_with_jlens_lens_unmounted():
    model = word_model()
    _load(model)
    _arm(model)
    context = _request(model)
    unmount_fixture_lens()
    data = _valid(_build(context))
    assert {(d["outcome"], d["reason"]) for d in data} == {("skipped", "jlens_lens_unmounted")}


def test_a_revoked_override_mid_request_skips_with_jlens_override_revoked():
    model = word_model()
    _load(model)
    _arm(model)
    context = _request(model)
    JLensWatchState().disarm(WID, "jlens_override_revoked")
    data = _valid(_build(context))
    assert {(d["outcome"], d["reason"]) for d in data} == {("skipped", "jlens_override_revoked")}


def test_an_operator_disarm_mid_request_still_reports_the_scores():
    """Only the two lifecycle reasons skip: an operator's disarm after the pass leaves what was observed."""
    model = word_model()
    _load(model)
    _arm(model)
    context = _request(model)
    JLensWatchState().disarm(WID, "operator")
    data = _valid(_build(context))
    assert {d["outcome"] for d in data} == {"completed"}


def test_a_stale_lens_marks_every_result_stale_and_provisional():
    model = word_model()
    _load(model)
    mount_fixture_lens(stale_reason="weights_committed")
    _arm(model)
    data = _valid(_build(_request(model)))
    for d in data:
        assert d["stale"] is True and d["stale_reason"] == "weights_committed"
        assert d["provisional"] is True and d["provisional_reasons"][0] == "jlens_lens_stale"


def test_judge_warnings_ride_every_result_as_codes():
    """FR-047.20 AC (D49): `judge_is_subject` on every result (M31); a non-code value is dropped, never sent."""
    model = word_model()
    _load(model)
    _arm(model, extra={"judge_warnings": ["judge_is_subject", "Free text: not a code"]})
    context = _request(model)
    svc_ctx = context
    data = _valid(_build(svc_ctx))
    assert [d["judge_warnings"] for d in data] == [["judge_is_subject"]] * 3


def test_the_override_is_carried():
    model = word_model()
    _load(model)
    _arm(model, extra={"lens_gate": "no_go", "ungated_override": True, "override_approval_id": "apr_42"})
    data = _valid(_build(_request(model)))
    assert {(d["lens_gate"], d["ungated_override"], d["override_approval_id"]) for d in data} == {
        ("no_go", True, "apr_42")}


def test_nothing_armed_builds_nothing():
    context = SimpleNamespace(watch=None)
    assert runtime.build_results(context, {}) == []


# ── 5.3: the call in `_probe_publish_results` ────────────────────────────────────────────────────────────────────────


def test_publish_adds_the_watch_results_to_the_one_published_list():
    """The call after the behaviour results: a watch-only request's published list IS its `jlens` results, in
    contract order, and the same objects every surface reads (`get_probe_results`)."""
    model = word_model()
    _load(model)
    svc = make_service(model, word_tokenizer())
    _arm(model, windows=("all", "prompt"))
    _arm(model, watchlist_id="jw_00000000000a", windows=("all",), seed=3)
    context = _request(model)
    try:
        verdicts = svc._probe_finish(context)
    finally:
        ProbeRuntimeState().end_request()
    assert verdicts == []
    published = get_probe_results()
    assert [(r.kind, r.watchlist_id, r.window) for r in published] == [
        ("jlens", "jw_00000000000a", "all"), ("jlens", WID, "all"), ("jlens", WID, "prompt")]
    assert context.results == published
    _valid(published)


def test_the_header_excludes_jlens_and_the_body_entry_is_the_contract_object():
    """5.6 (PD-047-T7, M30): the verdict header is unchanged by a watchlist; the body entry has no legacy keys."""
    from miserver.api.routes.openai.chat import build_probe_verdicts_header
    from miserver.services.probe_result import surface_entry

    model = word_model()
    _load(model)
    _arm(model, windows=("all",))
    (result,) = _build(_request(model))
    assert build_probe_verdicts_header([result]) == ""
    entry = surface_entry(result)
    assert entry == wire(result)
    assert "not_scored_reason" not in entry and "name" not in entry

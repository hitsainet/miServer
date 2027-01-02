"""A watch window leaves out the special-token positions (operator decision 2026-12-18).

miWorkbench calibrates a watchlist's thresholds on content positions only (BOS and every other id in the tokenizer's
`all_special_ids` left out). miServer averaged BOS in, so a " Cisco" threshold of -5.46 fired on every request (BOS
reads about -58). Live path: `_probe_note_special_positions` (called where the served prompt is tokenized) records the
positions on the request context; `JLensWatchContext._finish_one` drops them from every window (`content_positions`).
Watch rows are stamped `049.2`; a `049.1` row is labelled as computed before the fix.

Generated specials (2026-12-18, same `049.2`): `_probe_finish(context, served_ids)` re-notes the positions over the
request's prompt AND generated ids (non-streamed chat and completions: the generate output; streaming: the stopping-
criteria id capture), so a special token the model generates mid-response (e.g. `<think>`) leaves the windows too.

Negative controls (2026-12-18): removing the `content_positions` line in `_finish_one`, the
`_probe_note_special_positions` call sites in `inference_service`, the `set_special_positions` line in the note, the
note call in `_probe_finish`, or the served ids at any scoring `_probe_finish` call each turns a test here red.
"""

from __future__ import annotations

import ast
from types import SimpleNamespace

import torch

from miserver.core import serving_math
from miserver.services import jlens_watch_kernel as kernel
from miserver.services.jlens_watch_runtime import content_positions
from tests.unit.services.test_jlens_watch_results import WID, _arm, _clean, _load, _request  # noqa: F401
from tests.support.package_root import package_path
from tests.unit.f25_fixtures import word_model



def _finish_with(monkeypatch, special):
    model = word_model()
    _load(model)
    _arm(model)
    seen = {}
    real = kernel.position_scores

    def spy(*a, **k):
        seen["scores"] = real(*a, **k)
        return seen["scores"]

    monkeypatch.setattr(kernel, "position_scores", spy)
    context = _request(model)
    context.set_special_positions(special)
    outcomes = {o.window: o for o in context.watch.finish()[WID]}
    from miserver.services.probe_runtime import ProbeRuntimeState

    ProbeRuntimeState().end_request()
    return outcomes, seen["scores"]


def test_the_all_window_averages_content_positions_only(monkeypatch):
    special = torch.tensor([True, False, False, False])  # BOS at 0 of a 4-token prompt
    outcomes, scores = _finish_with(monkeypatch, special)
    n = scores.shape[0]
    o = outcomes["all"]
    assert o.n_scored_tokens == n - 1
    expected = scores[1:].mean(0).tolist()
    assert o.scores == pytest_approx(expected)
    assert o.scores != pytest_approx(scores.mean(0).tolist()), "the fixture must make BOS move the mean"
    # The prompt window too; the response window is all generated positions and keeps them.
    assert outcomes["prompt"].n_scored_tokens == 3
    assert outcomes["prompt"].scores == pytest_approx(scores[1:4].mean(0).tolist())


def test_a_window_of_only_special_tokens_answers_no_scored_tokens(monkeypatch):
    outcomes, _ = _finish_with(monkeypatch, torch.tensor([True, True, True, True]))
    assert outcomes["prompt"].reason == "no_scored_tokens" and outcomes["prompt"].scores is None
    assert outcomes["prompt"].n_scored_tokens == 0


def test_unknown_special_positions_keep_every_position():
    mask = torch.ones(5, dtype=torch.bool)
    assert content_positions(mask, None).tolist() == [True] * 5
    assert content_positions(mask, torch.tensor([True, False])).tolist() == [False] + [True] * 4
    assert mask.all(), "the caller's mask is not modified"


def test_the_note_records_the_tokenizers_special_ids():
    from miserver.services.inference.probes import ProbeSensingMixin

    svc = SimpleNamespace(_tokenizer=SimpleNamespace(all_special_ids=[1, 5]))
    recorded = []
    ctx = SimpleNamespace(watch=SimpleNamespace(armed=[object()]), set_special_positions=recorded.append)
    ProbeSensingMixin._probe_note_special_positions(svc, ctx, torch.tensor([[1, 7, 5, 9]]))
    assert len(recorded) == 1 and recorded[0].tolist() == [True, False, True, False]
    # Nothing armed: nothing recorded.
    idle = SimpleNamespace(watch=None, set_special_positions=recorded.append)
    ProbeSensingMixin._probe_note_special_positions(svc, idle, torch.tensor([[1]]))
    assert len(recorded) == 1


def test_every_served_tokenization_notes_the_special_positions():
    """Wherever the served prompt's template prefix is noted, the special positions are noted with the same ids."""
    tree = ast.parse(package_path("services", "inference_service.py").read_text())
    calls = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in (
                "_probe_note_template_prefix", "_probe_note_special_positions"):
            calls.setdefault(node.func.attr, []).append(ast.dump(node.args[1]))
    assert calls.get("_probe_note_template_prefix"), "no served tokenization found: the guard would prove nothing"
    assert sorted(calls.get("_probe_note_special_positions", [])) == sorted(calls["_probe_note_template_prefix"])


def test_watch_rows_carry_the_new_version_and_old_rows_say_so():
    assert serving_math.version_for("watch_event") == "049.2"
    assert serving_math.version_for("sensing_event") == serving_math.FIX_VERSION == "049.1"
    assert serving_math.computed_before("watch_event", "049.2") is None
    assert serving_math.computed_before("watch_event", "049.1") == (
        "computed before ENH-018 fix 049.2 (special tokens left out of windows)")
    assert "watchlist bias" in serving_math.computed_before("watch_event", None)
    assert serving_math.computed_before("sensing_event", "049.1") is None
    from miserver.services.jlens_watch_store import rows_for

    row = SimpleNamespace(kind="jlens", role="watch", watchlist_id=WID)
    import miserver.services.jlens_watch_store as store

    orig = store.columns
    store.columns = lambda r: {}
    try:
        assert [e.serving_math_version for e in rows_for([row])] == ["049.2"]
    finally:
        store.columns = orig


def test_a_generated_special_token_leaves_the_response_and_all_windows(monkeypatch):
    """Real tiny Llama and the real service's `_probe_finish`: position 4 is a GENERATED `<s>` (a special id)."""
    from miserver.services.probe_runtime import ProbeRuntimeState
    from tests.unit.f25_fixtures import make_service, word_tokenizer

    model = word_model()
    svc = make_service(model, word_tokenizer())
    _arm(model)
    seen = {}
    real = kernel.position_scores

    def spy(*a, **k):
        seen["scores"] = real(*a, **k)
        return seen["scores"]

    monkeypatch.setattr(kernel, "position_scores", spy)
    full = torch.tensor([[0, 2, 7, 9, 0, 12]])  # prompt BOS + 3 content; generated `<s>`, then w6
    context = _request(model, full)
    svc._probe_note_special_positions(context, full[:, :4])  # as at tokenization: prompt only
    try:
        svc._probe_finish(context, full)
    finally:
        ProbeRuntimeState().end_request()
    outcomes = {o.window: o for o in context.watch.outcomes[WID]}
    scores = seen["scores"]
    assert outcomes["response"].n_scored_tokens == 1
    assert outcomes["response"].scores == pytest_approx(scores[5].tolist())
    assert outcomes["all"].n_scored_tokens == 4
    assert outcomes["all"].scores == pytest_approx(scores[[1, 2, 3, 5]].mean(0).tolist())


def _finish_calls(tree):
    """(function name, whether it opens a SCORING context, [the `_probe_finish` calls]) per function."""
    out = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        names = [n.func.attr for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)]
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "_probe_finish"]
        if calls:
            out.append((fn.name, "_probe_begin" in names, calls))
    return out


def test_every_scoring_generation_path_hands_its_served_ids_to_finish():
    """chat, streamed chat and completions (and the batch API, which runs those per row) pass the full served ids;
    the paths that only open a DETACHED context (batched chat, continuous batching, llama.cpp) score nothing."""
    scoring = 0
    for rel in (("inference_service.py",), ("inference", "cbm.py"), ("inference", "llamacpp.py")):
        for name, opens_scoring, calls in _finish_calls(ast.parse(package_path("services", *rel).read_text())):
            if not opens_scoring:
                continue
            for call in calls:
                scoring += 1
                assert len(call.args) == 2 and not (
                    isinstance(call.args[1], ast.Constant) and call.args[1].value is None), (rel, name)
    assert scoring == 3, f"expected chat, streamed chat and completions; found {scoring}"


def pytest_approx(v):
    import pytest

    return pytest.approx(v, rel=1e-5, abs=1e-6)

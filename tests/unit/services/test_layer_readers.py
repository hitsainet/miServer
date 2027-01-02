"""The shared read hooks, the watch request context, routing and the guards (ENH-016 047 P2; FR-047.10 to FR-047.14).

Every test here runs a TINY REAL Llama (`tests/unit/f25_fixtures.py`), never a mocked model: a hook that is present
is not a hook that fires, and output invariance is a property of the real forward pass.

Negative controls (`0xcc/reviews/047_controls_2026-12-10.md`, P2): M5 (a copy of the kernel on the live path), M16
(one hook per subscriber), M17 (the loader clears probe readers only), M18 (the read mutates the residual), M20 (a
crossing per pass), M21 to M24 (each watch clause: routing, hang guard, capacity refusal, detached results), M25
(watch lines dropped from the projection).
"""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from datetime import datetime
from threading import Thread
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

import miserver.services.inference_service as inference_module
from miserver.api.schemas.openai import ChatCompletionRequest, ChatMessage
from miserver.ml.model_loader import LoadedModel, LoadedModelState, ModelLoader
from miserver.ml.probe_head import ProbeHead
from miserver.services import jlens_watch_kernel as kernel
from miserver.services import jlens_watch_runtime as runtime_mod
from miserver.services.jlens_watch_runtime import JLensWatchContext, JLensWatchState
from miserver.services.layer_readers import JLENS_WATCH, PROBE, LayerReaders
from miserver.services.probe_cost import ProbeCost
from miserver.services.probe_runtime import ArmedProbe, ProbeRuntimeState
from tests.support.jlens_watch_fixtures import armed_watchlist
from tests.unit.f25_fixtures import clear_loaded, make_service, word_model, word_tokenizer

PROMPT_IDS = torch.tensor([[0, 2, 7, 9, 12, 3]])


@pytest.fixture(autouse=True)
def _clean():
    ProbeRuntimeState.reset_for_tests()
    yield
    ProbeRuntimeState.reset_for_tests()
    clear_loaded()


def _probe(probe_id: str = "pr_0123456789ab", layer: int = 1, cost=None) -> ArmedProbe:
    return ArmedProbe(
        probe_id=probe_id, name=probe_id, head=ProbeHead(weight=torch.ones(16), bias=0.0, layer=layer),
        rule="mean", scope="all", layer=layer, rung=2, rung_language="detects on unseen tasks", threshold=0.0,
        windows=("all",), cost=cost,
    )


def _hooks(model, layer: int) -> int:
    return len(model.model.layers[layer]._forward_hooks)


def _load(model, model_id: int = 9) -> None:
    LoadedModelState().set(LoadedModel(
        model_id=model_id, model_name="m", model=model, tokenizer=None, loaded_at=datetime(2026, 12, 10),
        memory_used_mb=1, num_parameters=1, device="cpu", dtype="float32",
    ))


def _score_one_pass(model, ids=PROMPT_IDS):
    """Open a request, run one real forward pass, finish the watch side; returns its outcomes."""
    state = ProbeRuntimeState()
    context = state.begin_request("req-1")
    try:
        context.set_prompt_length(int(ids.shape[1]))
        with torch.inference_mode():
            model(input_ids=ids, use_cache=False)
        return context.watch.finish()
    finally:
        state.end_request()


# ── FR-047.10: one hook per layer, shared ─────────────────────────────────────────────────────────────────────────


class TestOneHookPerLayer:
    def test_a_probe_and_a_watchlist_on_one_layer_share_ONE_hook(self):
        """AC: handle count 1 with one probe and one watchlist; 0 after both disarm (M16)."""
        model = word_model()
        watch = armed_watchlist(model, layers=(1,))
        ProbeRuntimeState().arm(_probe(layer=1), model)
        JLensWatchState().arm(watch, model)
        assert set(LayerReaders().handles()) == {1}
        assert _hooks(model, 1) == 1
        assert LayerReaders().subscribers(1) == {(PROBE, "pr_0123456789ab"), (JLENS_WATCH, watch.watchlist_id)}

        ProbeRuntimeState().disarm("pr_0123456789ab")
        assert _hooks(model, 1) == 1, "disarming the probe removed the hook the watchlist still reads"
        JLensWatchState().disarm(watch.watchlist_id)
        assert _hooks(model, 1) == 0 and LayerReaders().handles() == {}

    def test_a_watchlist_alone_hooks_each_of_its_layers_once(self):
        model = word_model()
        JLensWatchState().arm(armed_watchlist(model, layers=(0, 1)), model)
        JLensWatchState().arm(armed_watchlist(model, watchlist_id="jw_bbbbbbbbbbbb", layers=(1,)), model)
        assert (_hooks(model, 0), _hooks(model, 1)) == (1, 1)
        assert JLensWatchState().disarm_all("test") == ["jw_0123456789ab", "jw_bbbbbbbbbbbb"]
        assert (_hooks(model, 0), _hooks(model, 1)) == (0, 0)

    def test_one_pass_reaches_both_readers(self):
        model = word_model()
        watch = armed_watchlist(model, layers=(1,))
        ProbeRuntimeState().arm(_probe(layer=1), model)
        JLensWatchState().arm(watch, model)
        state = ProbeRuntimeState()
        context = state.begin_request("req-both")
        try:
            with torch.inference_mode():
                model(input_ids=PROMPT_IDS, use_cache=False)
            assert len(context._scores["pr_0123456789ab"]) == 1
            assert len(context.watch._z[watch.watchlist_id][1]) == 1
        finally:
            state.end_request()

    def test_a_watch_failure_never_loses_the_probes_observation(self, monkeypatch):
        model = word_model()
        ProbeRuntimeState().arm(_probe(layer=1), model)
        JLensWatchState().arm(armed_watchlist(model, layers=(1,)), model)

        def boom(*_a, **_k):
            raise RuntimeError("watch defect")

        monkeypatch.setattr(JLensWatchContext, "observe", boom)
        state = ProbeRuntimeState()
        context = state.begin_request("req-guard")
        try:
            with torch.inference_mode():
                out = model(input_ids=PROMPT_IDS, use_cache=False)
            assert out.logits.shape[1] == PROMPT_IDS.shape[1]
            assert len(context._scores["pr_0123456789ab"]) == 1
        finally:
            state.end_request()


# ── FR-047.10: every unload removes every handle ──────────────────────────────────────────────────────────────────


@pytest.mark.usefixtures("app_db")
class TestUnloadThenReload:
    def test_a_watchlist_armed_after_a_reload_hooks_the_new_model_and_scores(self):
        """AC: after an unload and reload, arming a watchlist on the same layer installs a hook and scores (M17)."""
        first, second = word_model(seed=0), word_model(seed=1)
        _load(first)
        ProbeRuntimeState().arm(_probe(layer=1), first)
        JLensWatchState().arm(armed_watchlist(first, layers=(0, 1)), first)
        assert _hooks(first, 0) == 1 and _hooks(first, 1) == 1

        assert ModelLoader().unload() is True

        assert JLensWatchState().armed() == [], "the watch registry outlived the model"
        assert ProbeRuntimeState().armed() == []
        assert LayerReaders().handles() == {}
        assert (_hooks(first, 0), _hooks(first, 1)) == (0, 0)

        _load(second)
        JLensWatchState().arm(armed_watchlist(second, layers=(0, 1)), second)
        assert (_hooks(second, 0), _hooks(second, 1)) == (1, 1), "arming on the reloaded model installed nothing"
        outcomes = _score_one_pass(second)["jw_0123456789ab"]
        whole = next(o for o in outcomes if o.window == "all")
        assert whole.reason is None and len(whole.scores) == 3 and all(s is not None for s in whole.scores)

    def test_a_subscription_no_registry_holds_goes_with_the_model(self):
        """The loader's `LayerReaders().clear` is what removes a handle neither registry owns."""
        model = word_model()
        _load(model)
        LayerReaders().subscribe(model, 0, JLENS_WATCH, "jw_orphan00000")
        assert _hooks(model, 0) == 1
        ModelLoader().unload()
        assert LayerReaders().handles() == {} and _hooks(model, 0) == 0


# ── FR-047.11: output invariance and the pre-steering read ────────────────────────────────────────────────────────


@pytest.fixture
def no_db(monkeypatch):
    import miserver.db.base as db_base

    @asynccontextmanager
    async def refuse():
        raise RuntimeError("no database here")
        yield  # pragma: no cover

    monkeypatch.setattr(db_base, "async_session_factory", refuse)


def _chat(stream: bool = False) -> ChatCompletionRequest:
    return ChatCompletionRequest(model="tiny", messages=[ChatMessage(role="user", content="w1 w2 w3")],
                                 max_tokens=6, temperature=0.0, stream=stream)


async def _served(model, *, stream: bool, watched: bool):
    """Serve one greedy request; returns (every step's input ids, every step's logits, the reply)."""
    ProbeRuntimeState.reset_for_tests()
    svc = make_service(model, word_tokenizer())
    if watched:
        JLensWatchState().arm(armed_watchlist(model, layers=(0, 1)), model)
    ids, logits = [], []
    h1 = model.model.embed_tokens.register_forward_pre_hook(lambda _m, args: ids.append(args[0].clone()))
    h2 = model.lm_head.register_forward_hook(lambda _m, _i, out: logits.append(out.detach().clone()))
    try:
        with patch("miserver.services.inference_service.torch.cuda.is_available", return_value=False):
            if stream:
                reply = [chunk async for chunk in svc.stream_chat_completion(_chat(stream=True))]
                reply = [json.loads(c.removeprefix("data: "))["choices"][0]["delta"].get("content")
                         for c in reply if '"content"' in c]
            else:
                reply = (await svc.create_chat_completion(_chat())).choices[0].message.content
    finally:
        h1.remove()
        h2.remove()
    return ids, logits, reply


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", [False, True], ids=["non_streaming", "streaming"])
async def test_a_watchlist_changes_no_token_and_no_logit(stream, no_db, monkeypatch):
    """AC (D1): greedy, armed versus disarmed: the same ids at every step and bitwise-equal logits (M18)."""
    observed = {"n": 0}
    real = JLensWatchContext.observe

    def counting(self, layer, hidden, mask=None):
        observed["n"] += 1
        return real(self, layer, hidden, mask)

    monkeypatch.setattr(JLensWatchContext, "observe", counting)
    model = word_model()
    plain_ids, plain_logits, plain_reply = await _served(model, stream=stream, watched=False)
    watched_ids, watched_logits, watched_reply = await _served(model, stream=stream, watched=True)

    assert observed["n"] >= 2 * len(watched_logits), "the watchlist never read: the comparison proves nothing"
    assert len(plain_ids) == len(watched_ids) and all(torch.equal(a, b) for a, b in zip(plain_ids, watched_ids))
    assert len(plain_logits) == len(watched_logits) >= 2
    assert all(torch.equal(a, b) for a, b in zip(plain_logits, watched_logits))
    assert plain_reply == watched_reply


# ── FR-047.12: one host crossing per watchlist per request ────────────────────────────────────────────────────────


class TestOneCrossing:
    @pytest.mark.parametrize("new_tokens", [1, 50])
    def test_exactly_one_crossing_per_watchlist(self, new_tokens, monkeypatch):
        """AC: a counting seam on the crossing shows one per watchlist per request, for 1 and 50 tokens (M20)."""
        model = word_model()
        JLensWatchState().arm(armed_watchlist(model, layers=(0, 1)), model)
        JLensWatchState().arm(armed_watchlist(model, watchlist_id="jw_bbbbbbbbbbbb", layers=(1,)), model)
        crossings = []
        real = runtime_mod._to_host
        monkeypatch.setattr(runtime_mod, "_to_host", lambda t: (crossings.append(tuple(t.shape)), real(t))[1])
        state = ProbeRuntimeState()
        context = state.begin_request("req-cross")
        try:
            context.set_prompt_length(int(PROMPT_IDS.shape[1]))
            with torch.inference_mode():
                model.generate(PROMPT_IDS, max_new_tokens=new_tokens, min_new_tokens=new_tokens, do_sample=False,
                               pad_token_id=1)
            passes = len(context.watch._z["jw_0123456789ab"][0])
            assert passes == new_tokens, "the context did not see every pass"
            assert crossings == [], "a crossing happened before finish"
            outcomes = context.watch.finish()
        finally:
            state.end_request()
        assert len(crossings) == 2, crossings
        assert all(o.scores is not None for o in outcomes["jw_0123456789ab"] if o.window == "all")


# ── task 2.3: the live context calls THE kernel (M5) ──────────────────────────────────────────────────────────────


def test_the_live_context_calls_the_kernel_once_per_watched_layer_per_pass(monkeypatch):
    model = word_model()
    JLensWatchState().arm(armed_watchlist(model, layers=(0, 1)), model)
    calls = {"layer_logits": 0, "position_scores": 0, "window_score": 0}
    for name in calls:
        real = getattr(kernel, name)

        def spy(*a, _name=name, _real=real, **k):
            calls[_name] += 1
            return _real(*a, **k)

        monkeypatch.setattr(kernel, name, spy)
    state = ProbeRuntimeState()
    context = state.begin_request("req-spy")
    try:
        context.set_prompt_length(int(PROMPT_IDS.shape[1]))
        with torch.inference_mode():
            model.generate(PROMPT_IDS, max_new_tokens=3, min_new_tokens=3, do_sample=False, pad_token_id=1)
        assert calls["layer_logits"] == 2 * 3  # two watched layers, three passes
        context.watch.finish()
    finally:
        state.end_request()
    assert calls["position_scores"] == 1
    assert calls["window_score"] == 3  # all, prompt, response


# ── FR-047.13: routing, the hang guard, the capacity refusal, detached paths ──────────────────────────────────────


class _SpyLogger:
    def __init__(self):
        self.info_calls: list[tuple[str, dict]] = []

    def info(self, event, *args, **kwargs):
        self.info_calls.append((event, kwargs))

    def __getattr__(self, _name):
        return lambda *a, **k: None


class TestRoutingSeesWatchlists:
    def _with_cbm(self, svc, monkeypatch):
        import miserver.services.weight_attachment as attachment_module

        svc._cbm_backend = SimpleNamespace(is_running=True, sampling_params_match=lambda *_: True)
        svc._cbm_force_serial_monitoring = False
        monkeypatch.setattr(attachment_module, "get_weight_service",
                            lambda: SimpleNamespace(is_attached=lambda: False))

    def test_a_watchlist_alone_forces_serial_with_its_own_reason(self, monkeypatch):
        """AC: with a watchlist armed and no probe, routing is serial, logged `jlens_watchlists_armed` (M21)."""
        model = word_model()
        svc = make_service(model, word_tokenizer())
        self._with_cbm(svc, monkeypatch)
        assert svc._use_cbm_for_request() is True, "precondition: nothing armed routes to continuous batching"
        JLensWatchState().arm(armed_watchlist(model), model)
        spy = _SpyLogger()
        monkeypatch.setattr(inference_module, "logger", spy)
        assert svc._use_cbm_for_request() is False
        assert ("cbm_routing_fallback_to_serial", {"reason": "jlens_watchlists_armed"}) in spy.info_calls

    def test_a_probe_keeps_its_reason(self, monkeypatch):
        model = word_model()
        svc = make_service(model, word_tokenizer())
        self._with_cbm(svc, monkeypatch)
        ProbeRuntimeState().arm(_probe(), model)
        JLensWatchState().arm(armed_watchlist(model), model)
        spy = _SpyLogger()
        monkeypatch.setattr(inference_module, "logger", spy)
        assert svc._use_cbm_for_request() is False
        assert ("cbm_routing_fallback_to_serial", {"reason": "probes_armed"}) in spy.info_calls


class _HungThread(Thread):
    """Runs the real generation, then claims it is still alive after the join: the hung-thread guard's trigger."""

    def is_alive(self) -> bool:  # noqa: D401
        return True


@pytest.mark.asyncio
async def test_the_hang_guard_disarms_every_watchlist(no_db, monkeypatch):
    """AC: the hang test leaves no watchlist armed, with `generation_thread_hung` recorded (M22)."""
    model = word_model()
    svc = make_service(model, word_tokenizer())
    JLensWatchState().arm(armed_watchlist(model), model)
    reasons = []
    real = JLensWatchState.disarm_all

    def recording(self, reason):
        reasons.append(reason)
        return real(self, reason)

    monkeypatch.setattr(JLensWatchState, "disarm_all", recording)
    monkeypatch.setattr(inference_module, "Thread", _HungThread)
    with patch("miserver.services.inference_service.torch.cuda.is_available", return_value=False):
        [chunk async for chunk in svc.stream_chat_completion(_chat(stream=True))]
    assert JLensWatchState().armed() == []
    assert "generation_thread_hung" in reasons
    assert LayerReaders().handles() == {}
    assert ProbeRuntimeState().current_request() is None


def test_a_detached_path_gives_every_watchlist_a_skipped_outcome_with_its_reason():
    """AC: a continuous-batching request carries a skipped watch result with `continuous_batching` (M24).

    (The `jlens` result built from it, on the body and the stored row, is P4's: tasks 5.3 and 6.x.)
    """
    model = word_model()
    svc = make_service(model, word_tokenizer())
    JLensWatchState().arm(armed_watchlist(model, windows=("all", "prompt")), model)
    context = svc._probe_begin_detached("req-cbm", "continuous_batching")
    assert context is not None and context.probes == []
    assert ProbeRuntimeState().current_request() is None, "a detached context must never take the shared slot"
    assert context.watch is not None
    outcomes = context.watch.finish()["jw_0123456789ab"]
    assert [(o.window, o.reason, o.scores) for o in outcomes] == [
        ("all", "continuous_batching", None), ("prompt", "continuous_batching", None),
    ]


def test_a_watch_only_request_opens_a_context():
    model = word_model()
    svc = make_service(model, word_tokenizer())
    assert svc._probe_begin("req-none") is None
    JLensWatchState().arm(armed_watchlist(model), model)
    context = svc._probe_begin("req-watch")
    try:
        assert context is not None and context.probes == [] and context.watch is not None
    finally:
        ProbeRuntimeState().end_request()


# ── FR-047.14: the shared budget sees every reader ─────────────────────────────────────────────────────────────────


def _cost(layer: int, own: float, fixed: float) -> ProbeCost:
    return ProbeCost(decode_ms=own, prefill_ms_per_1k=own, layer_fixed_ms=fixed,
                     layer_fixed_prefill_ms_per_1k=fixed, layer=layer, device="cpu", k=3,
                     measured_at="2026-12-10T00:00:00+00:00")


def test_the_projection_includes_every_armed_watchlists_cost_lines():
    """Each (layer, device) fixed part is charged once across probes and watchlists (M25; 4.13 drives the refusal)."""
    model = word_model()
    ProbeRuntimeState().arm(_probe(layer=1, cost=_cost(1, own=0.1, fixed=0.5)), model)
    assert ProbeRuntimeState().projected_cost() == pytest.approx({"decode": 0.6, "prefill": 0.6})
    JLensWatchState().arm(armed_watchlist(model, layers=(0, 1),
                                          cost_lines=(_cost(0, 0.2, 0.4), _cost(1, 0.3, 0.5))), model)
    # probe 0.1 + layer-1 fixed 0.5 (once) + watch 0.2 + 0.3 + layer-0 fixed 0.4
    assert ProbeRuntimeState().projected_cost() == pytest.approx({"decode": 1.5, "prefill": 1.5})
    candidate = armed_watchlist(model, watchlist_id="jw_cccccccccccc", layers=(1,), cost_lines=(_cost(1, 1.0, 0.5),))
    assert ProbeRuntimeState().projected_cost([candidate]) == pytest.approx({"decode": 2.5, "prefill": 2.5})


# ── the watch context reads the request's windows ─────────────────────────────────────────────────────────────────


def test_windows_follow_the_requests_boundaries():
    model = word_model()
    JLensWatchState().arm(armed_watchlist(model, layers=(1,), windows=("all", "prompt", "response", "last_user")),
                          model)
    state = ProbeRuntimeState()
    context = state.begin_request("req-win")
    try:
        context.set_prompt_length(4)
        with torch.inference_mode():
            model(input_ids=PROMPT_IDS, use_cache=False)  # 6 positions: 4 prompt, 2 "response"
        by_window = {o.window: o for o in context.watch.finish()["jw_0123456789ab"]}
    finally:
        state.end_request()
    assert [by_window[w].n_scored_tokens for w in ("all", "prompt", "response")] == [6, 4, 2]
    assert by_window["last_user"].reason == "last_user_span_unknown" and by_window["last_user"].scores is None
    assert by_window["all"].scores != by_window["prompt"].scores
    # The fires follow the thresholds (0.0, 0.5, -0.5) exactly as `score >= threshold`.
    assert by_window["all"].fires == [s >= t for s, t in zip(by_window["all"].scores, (0.0, 0.5, -0.5))]


def test_the_outcome_is_the_kernels_score_of_the_same_activations():
    """The live context's window scores equal the kernel run by hand on the same hidden states."""
    model = word_model()
    watch = armed_watchlist(model, layers=(0, 1))
    hidden = {}
    def capture(_m, _i, out, _x):
        hidden.setdefault(_x, (out[0] if isinstance(out, tuple) else out)[0].clone())
        return None  # a forward hook that returns a value REPLACES the output

    hooks = [model.model.layers[x].register_forward_hook(lambda m, i, o, _x=x: capture(m, i, o, _x)) for x in (0, 1)]
    JLensWatchState().arm(watch, model)
    try:
        outcome = next(o for o in _score_one_pass(model)["jw_0123456789ab"] if o.window == "all")
    finally:
        for h in hooks:
            h.remove()
    z = [kernel.layer_logits(watch.lens_by_layer[x], hidden[x], None, watch.W_rows) for x in (0, 1)]
    expected = kernel.position_scores(z, 3).mean(0).tolist()
    assert outcome.scores == pytest.approx(expected, rel=0, abs=0)
    assert json.dumps(outcome.scores)  # plain floats


@pytest.mark.asyncio
async def test_a_watchlists_last_user_window_has_its_span_stated(no_db, monkeypatch):
    """The span is rendered only when a reader reads `last_user`: a watchlist alone must count (else every
    watch-only `last_user` result would say `last_user_span_unknown`)."""
    from miserver.services.probe_runtime import ProbeRequestContext

    spans = []
    real = ProbeRequestContext.set_last_user_span

    def recording(self, span, reason=None):
        spans.append((span, reason))
        return real(self, span, reason)

    monkeypatch.setattr(ProbeRequestContext, "set_last_user_span", recording)
    model = word_model()
    svc = make_service(model, word_tokenizer())
    JLensWatchState().arm(armed_watchlist(model, windows=("last_user",)), model)
    with patch("miserver.services.inference_service.torch.cuda.is_available", return_value=False):
        await svc.create_chat_completion(_chat())
    # The tiny word template has no user header the locator knows, so the stated outcome is a reason; what matters
    # is that the span was RESOLVED for a watch-only request (stated once), not skipped as "nobody reads it".
    assert len(spans) == 1, spans

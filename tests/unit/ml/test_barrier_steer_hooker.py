"""056 FTASKS 4.3, 4.4, 4.6–4.9b: the barrier steering hook on a real tiny Llama, under `torch.inference_mode()`.

NCs (FTDD §10): M5 (no clone) → `test_out_of_place`; M6 (every prompt position) → `test_prefill_steers_only_the_last_
prompt_position`; M6a (last prompt position skipped) → `test_the_first_reply_token_is_changed`; M11 (B_after on the
uncast value) → `test_b_after_is_on_the_cast_value`; M14 / M14a → `test_the_prev_chain`; M21 (α = max) →
`test_alpha_composed_is_the_minimum`; M22 (exception path returns the update) → `test_an_exception_is_identity_for_
the_rest_of_the_request`; M47 (a host read on the trigger) → `test_no_host_read_in_a_decode_step`; 4.9b NC (head on
the model's first device) → `test_split_model_heads_live_on_the_layers_device`.
"""

from __future__ import annotations

import logging

import pytest
import torch

from miserver.core.errors import BarrierSteerFailedError
from miserver.ml import barrier_steer_hooker as hk
from miserver.ml.layer_resolution import get_layer
from miserver.ml.sae_hooker import SAEHooker
from miserver.services.barrier_steer_runtime import build_composition
from tests.unit.ml.barrier_steer_fixtures import (
    LAYER,
    NextLayerInput,
    composition,
    fresh,
    generate,
    head,
    install,
)
from tests.unit.weights_fixtures import tiny_lfm2, tiny_llama

IDS = torch.tensor([[5, 17, 42, 9, 77, 3]])
T = IDS.shape[-1]
FORCED = [11, 12, 13, 14]


@pytest.fixture
def model():
    return tiny_llama(seed=1)


def armed(model, bias=-50.0, **kw):
    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(bias), 0.5), **kw))
    return ledger, runtime


def baseline(model, steps=3, ids=IDS):
    rec = NextLayerInput(model)
    logits = generate(model, ids, steps, forced=FORCED)
    rec.remove()
    return rec.seen, logits


# ── 4.3 ──────────────────────────────────────────────────────────────────────────────────────────

def test_out_of_place(model):
    """A read hook that ran first keeps the exact tensor it saw (M5)."""
    seen = []

    def reader(_m, _i, out):
        seen.append((out, out.detach().clone()))

    get_layer(model, LAYER).register_forward_hook(reader, prepend=True)
    ledger, runtime = armed(model)
    generate(model, IDS, 2, ledger=ledger, runtime=runtime, forced=FORCED)
    assert ledger.snapshot().members[0].steered >= 1
    for ref, copy in seen:
        assert torch.equal(ref, copy)


def test_prefill_steers_only_the_last_prompt_position(model):
    base, _ = baseline(model, steps=0)
    ledger, runtime = armed(model)
    rec = NextLayerInput(model)
    generate(model, IDS, 0, ledger=ledger, runtime=runtime)
    got = rec.seen[0]
    assert torch.equal(got[:, : T - 1], base[0][:, : T - 1]), "prompt positions 0 … T−2 bit-identical"
    assert not torch.equal(got[:, T - 1], base[0][:, T - 1]), "the last prompt position is steered"
    m = ledger.snapshot().members[0]
    assert (m.evaluated, m.violated, m.steered) == (1, 1, 1)
    assert m.violated_positions == (0,)


def test_the_first_reply_token_is_changed(model):
    _, base_logits = baseline(model, steps=0)
    ledger, runtime = armed(model)
    logits = generate(model, IDS, 0, ledger=ledger, runtime=runtime)
    assert not torch.equal(logits[0], base_logits[0])


def test_the_hook_steers_through_steer_rows(model, monkeypatch):
    """056 amendment 2026-12-28: the steer-parity check (`barrier_steer_parity.compare`) runs `steer_rows`, so the hook
    must too: a hook that computed its step any other way would leave the check proving a function nothing serves. One
    call per steered forward (the prompt's last position, then each generated one), each on that forward's rows."""
    seen = []
    real = hk.steer_rows

    def spy(comp, h, prev):  # noqa: ANN001, ANN202
        seen.append(tuple(h.shape))
        return real(comp, h, prev)

    monkeypatch.setattr(hk, "steer_rows", spy)
    ledger, runtime = armed(model)
    generate(model, IDS, 2, ledger=ledger, runtime=runtime, forced=FORCED)
    assert len(seen) == 3 and all(len(s) == 2 and s[0] == 1 for s in seen), seen
    assert ledger.snapshot().members[0].steered == 3


def test_generated_positions_are_steered_when_violated(model):
    ledger, runtime = armed(model)
    generate(model, IDS, 3, ledger=ledger, runtime=runtime, forced=FORCED)
    m = ledger.snapshot().members[0]
    assert (m.evaluated, m.violated, m.steered, m.failed) == (4, 4, 4, False)
    assert m.violated_positions == (0, 1, 2, 3)
    assert m.b_min_before < 0 and m.max_step_norm > 0


def test_a_safe_barrier_changes_nothing(model):
    """λ = 0 everywhere: every position bit-identical to the unarmed model (M2's observable)."""
    base, base_logits = baseline(model)
    ledger, runtime = armed(model, bias=+50.0)
    rec = NextLayerInput(model)
    logits = generate(model, IDS, 3, ledger=ledger, runtime=runtime, forced=FORCED)
    for a, b in zip(rec.seen, base, strict=True):
        assert torch.equal(a, b)
    for a, b in zip(logits, base_logits, strict=True):
        assert torch.equal(a, b)
    m = ledger.snapshot().members[0]
    assert (m.evaluated, m.violated, m.steered) == (4, 0, 0)


def test_a_two_chunk_prefill_touches_only_the_second_chunks_last_position(model):
    """The baseline is the UNARMED model prefilled in the same chunks: a 4-token and a 6-token forward need not agree
    bitwise on every CPU (PR #10 CI, 2026-12-28: ~1e-11 apart), so only a same-shape baseline can hold "untouched"
    exact."""
    rec = NextLayerInput(model)
    generate(model, IDS, 0, chunks=[4, 2])
    rec.remove()
    base = rec.seen
    assert [b.shape[-2] for b in base] == [4, 2]
    ledger, runtime = armed(model)
    rec = NextLayerInput(model)
    generate(model, IDS, 0, ledger=ledger, runtime=runtime, chunks=[4, 2])
    assert len(rec.seen) == 2
    assert torch.equal(rec.seen[0], base[0]), "the first chunk is untouched"
    assert torch.equal(rec.seen[1][:, 0], base[1][:, 0]), "the second chunk's first position is untouched"
    assert not torch.allclose(rec.seen[1][:, 1], base[1][:, 1], atol=1e-3), "the last prompt position is steered"
    m = ledger.snapshot().members[0]
    assert (m.evaluated, m.failed) == (1, False)


def test_a_multi_position_forward_past_the_prompt_fails(model):
    ledger, runtime = armed(model)
    ledger.open(in_scope=True, armed=runtime.armed_snapshot(), n_prompt=T)
    with torch.inference_mode():
        res = model(IDS, use_cache=True)
        model(torch.tensor([[1, 2, 3]]), past_key_values=res.past_key_values, use_cache=True)
    assert ledger.failure(LAYER) == "multi_position"


def test_a_changed_row_count_fails(model):
    ledger, runtime = armed(model)
    ids2 = torch.cat([IDS, IDS])
    ledger.open(in_scope=True, armed=runtime.armed_snapshot(), n_prompt=T)
    with torch.inference_mode():
        model(ids2, use_cache=True)
        model(torch.tensor([[1]]), use_cache=False)      # one row at a generated position
    assert ledger.failure(LAYER) == "row_count_changed"


def test_every_row_is_steered_independently(model):
    ledger, runtime = armed(model)
    generate(model, torch.cat([IDS, IDS.flip(-1)]), 2, ledger=ledger, runtime=runtime, forced=FORCED)
    m = ledger.snapshot().members[0]
    assert (m.evaluated, m.steered) == (6, 6)


def test_b_after_is_on_the_cast_value():
    """bfloat16: the reported B_after is B of the value the model sees, not of the float64 update (M11)."""
    model = tiny_llama(seed=1, dtype=torch.bfloat16)
    ledger, runtime = armed(model, bias=-0.3)
    rec = NextLayerInput(model)
    generate(model, IDS, 0, ledger=ledger, runtime=runtime)
    comp = runtime.composition(LAYER)
    out = rec.seen[0][:, T - 1].to(torch.float64)
    m = ledger.snapshot().members[0]
    assert m.steered == 1
    assert m.b_min_after == pytest.approx(float(comp.composed(out).min()), rel=0, abs=1e-12)


def test_identity_when_out_of_scope_suppressed_or_inert(model):
    base, _ = baseline(model, steps=1)
    ledger, runtime = armed(model)
    for setup in ("closed", "suppressed", "inert"):
        rec = NextLayerInput(model)
        if setup == "closed":
            ledger.close()
            generate(model, IDS, 1, forced=FORCED)
        elif setup == "suppressed":
            with hk.suppressed():
                generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=FORCED)
        else:
            runtime._layers[LAYER].inert = True
            generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=FORCED)
        rec.remove()
        for a, b in zip(rec.seen, base, strict=True):
            assert torch.equal(a, b), setup


# ── 4.4 the prev chain ───────────────────────────────────────────────────────────────────────────

def test_the_prev_chain(model, monkeypatch):
    calls = []
    real = hk.steer

    def spy(h, prev, b, G, **kw):
        calls.append((h.clone(), prev.clone()))
        return real(h, prev, b, G, **kw)

    monkeypatch.setattr(hk, "steer", spy)
    ledger, runtime = armed(model)
    rec = NextLayerInput(model)
    generate(model, IDS, 2, ledger=ledger, runtime=runtime, forced=FORCED)
    assert len(calls) == 3
    assert torch.equal(calls[0][1], calls[0][0]), "ḣ = 0 at the last prompt position (M14a)"
    emitted0 = rec.seen[0][:, T - 1].to(torch.float64)
    emitted1 = rec.seen[1][:, 0].to(torch.float64)
    assert torch.equal(calls[1][1], emitted0), "step 1's prev is the last prompt position's EMITTED value (M14)"
    assert torch.equal(calls[2][1], emitted1)
    assert not torch.equal(calls[1][1], calls[0][0]), "the emitted value differs from the unsteered one"


# ── 4.6 composition ──────────────────────────────────────────────────────────────────────────────

def test_two_barriers_compose_and_one_alone_gives_its_own_values(model):
    a, b = head(-1.0, K=2, seed=1), head(-2.0, K=1, seed=2)
    both = composition(("bp_a", a, 0.7), ("bp_b", b, 0.3))
    h = torch.randn(3, 64, dtype=torch.float64)
    bv, G = both.value_and_grad(h)
    assert bv.shape == (3, 3) and G.shape == (3, 3, 64)
    ba, Ga = composition(("bp_a", a, 0.7)).value_and_grad(h)
    assert torch.equal(bv[:, :2], ba) and torch.equal(G[:, :2], Ga)
    assert both.alpha == 0.3 and both.k == 3


def test_alpha_composed_is_the_minimum(model):
    comp = build_composition(model, LAYER, [("bp_a", head(-1.0), 0.7), ("bp_b", head(-1.0, seed=3), 0.3)],
                             merge_rule="lse", qp_iters=200, fail_mode="flag", breaker_failures=3)
    assert comp.alpha == 0.3 and comp.alphas == (0.7, 0.3)


def test_layers_act_independently():
    model = tiny_llama(seed=1)
    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5), layer=0))
    install(model, runtime, composition(("bp_b", head(+50.0), 0.5), layer=1))
    generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=FORCED)
    m0, m1 = ledger.snapshot().members
    assert (m0.layer, m0.steered, m1.layer, m1.steered) == (0, 2, 1, 0)


# ── 4.7 failure ──────────────────────────────────────────────────────────────────────────────────

def test_an_exception_is_identity_for_the_rest_of_the_request(caplog, monkeypatch):
    """Injected at step 2 of 4, after the update was computed: steps 2–4 equal a run whose barrier went inert after
    step 1 (M22); the failure code is recorded and logged once."""
    ref_model = tiny_llama(seed=1)
    ref_ledger, ref_runtime = fresh()
    install(ref_model, ref_runtime, composition(("bp_a", head(-50.0), 0.5)))
    ref = NextLayerInput(ref_model)
    get_layer(ref_model, LAYER + 1).register_forward_pre_hook(
        lambda _m, _a: setattr(ref_runtime._layers[LAYER], "inert", True))
    generate(ref_model, IDS, 3, ledger=ref_ledger, runtime=ref_runtime, forced=FORCED)

    model = tiny_llama(seed=1)
    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5)))
    n = [0]
    real = ledger.accumulate

    def boom(*a, **k):
        n[0] += 1
        if n[0] == 2:
            raise RuntimeError("injected")
        return real(*a, **k)

    monkeypatch.setattr(ledger, "accumulate", boom)
    rec = NextLayerInput(model)
    with caplog.at_level(logging.ERROR, logger=hk.logger.name):
        generate(model, IDS, 3, ledger=ledger, runtime=runtime, forced=FORCED)
    assert ledger.failure(LAYER) == "exception:RuntimeError"
    assert sum("barrier_steer_hook_failed" in r.getMessage() for r in caplog.records) == 1
    assert len(rec.seen) == len(ref.seen) == 4
    for got, want in zip(rec.seen, ref.seen, strict=True):
        assert torch.equal(got, want)
    m = ledger.snapshot().members[0]
    assert m.failed and m.failure == "exception:RuntimeError" and m.steered == 1


def test_an_exception_returns_the_input_not_the_update(model, monkeypatch):
    """The step that raised is identity at its position: compare with the hook removed for that one forward."""
    ledger, runtime = armed(model)
    monkeypatch.setattr(ledger, "accumulate", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("x")))
    base, _ = baseline(tiny_llama(seed=1), steps=0)
    rec = NextLayerInput(model)
    generate(model, IDS, 0, ledger=ledger, runtime=runtime)
    assert torch.equal(rec.seen[0], base[0])


def test_fail_mode_refuse_raises(model):
    ledger, runtime = armed(model, fail_mode="refuse")
    get_layer(model, LAYER).register_forward_hook(lambda _m, _i, _o: None)     # appended after: not last
    with pytest.raises(BarrierSteerFailedError) as err:
        generate(model, IDS, 0, ledger=ledger, runtime=runtime)
    assert err.value.details["code"] == "not_last"
    assert ledger.failure(LAYER) == "not_last"


# ── 4.8 no host read ─────────────────────────────────────────────────────────────────────────────

def test_no_host_read_in_a_decode_step(model, monkeypatch):
    ledger, runtime = armed(model)
    calls: list[str] = []
    active = [False]
    for name in ("__bool__", "item", "tolist", "cpu"):
        orig = getattr(torch.Tensor, name)

        def wrap(self, *a, _n=name, _o=orig, **k):
            if active[0]:
                calls.append(_n)
            return _o(self, *a, **k)

        monkeypatch.setattr(torch.Tensor, name, wrap)
    module = get_layer(model, LAYER)

    def on(_m, _i, _o):
        active[0] = True

    module.register_forward_hook(on, prepend=True)       # runs right before the barrier (the barrier is last)
    get_layer(model, LAYER + 1).register_forward_pre_hook(lambda _m, _a: active.__setitem__(0, False))
    generate(model, IDS, 2, ledger=ledger, runtime=runtime, forced=FORCED)
    assert ledger.snapshot().members[0].steered == 3
    assert calls == []


# ── 4.9a / 4.9b ──────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("make", [tiny_llama, tiny_lfm2], ids=["llama", "lfm2"])
def test_the_sae_and_the_barrier_resolve_the_same_module(make):
    m = make(seed=0)
    for layer in range(2):
        assert SAEHooker()._get_layer(m, layer) is get_layer(m, layer)


def test_split_model_heads_live_on_the_layers_device():
    """FR-056.19a: the head is built on layer ℓ's device. Here the embedding is on `meta` (the model's FIRST
    device) and layer ℓ on the CPU: the head must be on the CPU, and a violated position is steered there."""
    model = tiny_llama(seed=1)
    model.model.embed_tokens.to("meta")
    assert next(model.parameters()).device.type == "meta"
    comp = build_composition(model, LAYER, [("bp_a", head(-50.0), 0.5)], merge_rule="lse", qp_iters=200,
                             fail_mode="flag", breaker_failures=3)
    assert comp.device == torch.device("cpu")
    ledger, runtime = fresh()
    module = get_layer(model, LAYER)
    runtime.install(LAYER, comp, module)
    ledger.open(in_scope=True, armed=runtime.armed_snapshot(), n_prompt=4)
    hook = module._forward_hooks[runtime.handle_id(LAYER)]
    hidden = torch.randn(1, 4, 64)
    with torch.inference_mode():
        out = hook(module, (), hidden)
    assert out is not None and not torch.equal(out[:, 3], hidden[:, 3]) and torch.equal(out[:, :3], hidden[:, :3])
    assert ledger.snapshot().members[0].steered == 1

"""056 FTASKS 4.5 / 4.9: the barrier runs LAST at its module.

A writer attached after the barrier (an SAE attach or a J-Lens activation appends) makes the barrier not last.
`pin_last()` (called at every admission) moves it back: `installed_order` ends with the barrier and a recorder sees
the writer, then the barrier, and the barrier corrects the writer's sum. Without `pin_last` the request fails
`not_last`, loudly, instead of steering a residual that a later hook then changes.

NCs: M15 (the move in `pin_last` removed) → `test_pin_last_moves_the_barrier_after_a_later_writer`; M16 (the in-hook
check removed) → `test_without_pin_last_the_request_fails_not_last`.
"""

from __future__ import annotations

import pytest
import torch

from miserver.ml.layer_resolution import get_layer
from tests.unit.ml.barrier_steer_fixtures import (
    LAYER,
    NextLayerInput,
    composition,
    fresh,
    generate,
    head,
    install,
)
from tests.unit.weights_fixtures import tiny_llama

IDS = torch.tensor([[5, 17, 42, 9]])


@pytest.fixture
def model():
    return tiny_llama(seed=1)


def _writer(order: list[str], shift: float = 0.5):
    def hook(_m, _i, out):
        order.append("writer")
        return out + shift
    return hook


def _barrier_recorder(runtime, order):
    """Wrap the installed barrier hook so the call order is visible (same id, same position)."""
    module_hooks = runtime._layers[LAYER].module._forward_hooks
    hid = runtime.handle_id(LAYER)
    inner = module_hooks[hid]

    def recorded(m, i, o):
        order.append("barrier")
        return inner(m, i, o)

    module_hooks[hid] = recorded


def test_pin_last_moves_the_barrier_after_a_later_writer(model):
    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5)))
    order: list[str] = []
    _barrier_recorder(runtime, order)
    writer = get_layer(model, LAYER).register_forward_hook(_writer(order))
    assert runtime.installed_order(LAYER)[-1] == writer.id
    assert runtime.pin_last() is True
    assert runtime.installed_order(LAYER)[-1] == runtime.handle_id(LAYER)
    generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=[3])
    assert order == ["writer", "barrier"] * 2
    m = ledger.snapshot().members[0]
    assert (m.failed, m.steered) == (False, 2)
    assert runtime.pin_last() is False, "already last: nothing moves"


def test_without_pin_last_the_request_fails_not_last(model):
    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5)))
    get_layer(model, LAYER).register_forward_hook(_writer([]))
    rec = NextLayerInput(model)
    generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=[3])
    m = ledger.snapshot().members[0]
    assert (m.failed, m.failure, m.steered) == (True, "not_last", 0)
    # nothing was steered: the residual entering layer 1 is the block output plus the writer's shift only
    ref_model = tiny_llama(seed=1)
    get_layer(ref_model, LAYER).register_forward_hook(_writer([]))
    ref = NextLayerInput(ref_model)
    generate(ref_model, IDS, 1, forced=[3])
    for a, b in zip(rec.seen, ref.seen, strict=True):
        assert torch.equal(a, b)


def test_a_later_prepended_read_hook_does_not_move_the_barrier(model):
    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5)))
    get_layer(model, LAYER).register_forward_hook(lambda _m, _i, _o: None, prepend=True)
    assert runtime.installed_order(LAYER)[-1] == runtime.handle_id(LAYER)
    assert runtime.pin_last() is False
    generate(model, IDS, 0, ledger=ledger, runtime=runtime)
    assert ledger.snapshot().members[0].failed is False


def test_coexists_with_a_jlens_write_hook_at_the_same_layer(model):
    """4.9: a J-Lens block-scope write hook at the barrier's layer — both act, the barrier last, no refusal."""
    from miserver.ml.jlens_write_hooker import JLensWriteHooker
    from miserver.services.jlens_primitives import PrimitiveSpec
    from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime

    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5)))
    jrt = JLensRuntime()
    jrt.reset()
    try:
        class JLedger:
            n_prompt = IDS.shape[-1]
            offsets: dict[int, int] = {}
            records: list = []

            def suppressed(self):
                return False

            def offset(self, layer):
                return self.offsets.get(layer, 0)

            def advance(self, layer, n):
                self.offsets[layer] = self.offsets.get(layer, 0) + n

            def record(self, *args):
                self.records.append(args)

            def fail(self, *_args):
                return True

            def failed(self, _pid):
                return False

        jrt.install(InstalledProfile(profile_id="jp", name="t", layers=(LAYER,), primitive="additive",
                                     positions="all"))
        jl = JLedger()
        u = torch.nn.functional.normalize(torch.randn(64, generator=torch.Generator().manual_seed(0)), dim=0)
        JLensWriteHooker().install(model, LAYER, "jp", PrimitiveSpec("additive", u=u, strength=4.0),
                                   positions="all", ledger=jl, runtime=jrt)
        assert runtime.pin_last() is True
        generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=[3])
        m = ledger.snapshot().members[0]
        assert (m.failed, m.steered) == (False, 2)
        assert jl.records, "the J-Lens write acted too"
    finally:
        jrt.reset()


def test_coexists_with_a_jlens_write_scope_profile(model):
    """4.9 / FR-056.19: a `write`-scoped J-Lens profile hooks the block's two write matrices, INSIDE the layer. It never
    sits beside the barrier on the layer module; both act, and the barrier corrects the output the profile changed."""
    from miserver.ml.jlens_write_hooker import JLensWriteHooker
    from miserver.services.jlens_primitives import PrimitiveSpec
    from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime
    from tests.unit.ml.test_jlens_write_hooker import FakeLedger

    jrt = JLensRuntime()
    jrt.reset()
    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5)))
    before = list(runtime.installed_order(LAYER))
    inputs: list[torch.Tensor] = []   # what reaches the barrier: the block's output after everything before it
    probe = get_layer(model, LAYER).register_forward_hook(
        lambda _m, _i, o: inputs.append((o[0] if isinstance(o, tuple) else o).detach().clone()), prepend=True)
    try:
        generate(model, IDS, 0, ledger=ledger, runtime=runtime)
        ledger.close()
        jrt.install(InstalledProfile(profile_id="jp", name="t", layers=(LAYER,), primitive="additive", scope="write"))
        jl = FakeLedger()
        u = torch.nn.functional.normalize(torch.randn(64, generator=torch.Generator().manual_seed(0)), dim=0)
        JLensWriteHooker().install(model, LAYER, "jp", PrimitiveSpec("additive", u=u, strength=4.0),
                                   positions="all", ledger=jl, runtime=jrt, scope="write")
        assert [i for i in runtime.installed_order(LAYER) if i != probe.id] == before
        runtime.pin_last()
        generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=[3])
        m = ledger.snapshot().members[0]
        assert (m.failed, m.steered) == (False, 2)
        assert not torch.equal(inputs[0], inputs[1]), "the barrier's input does not carry the write-scope change"
    finally:
        probe.remove()
        jrt.reset()


def test_coexists_with_a_real_sae_steering_hook_attached_after_it(model):
    """4.9 with the REAL `SAEHooker`: an SAE attach after the barrier appends its steering hook at the same layer;
    `pin_last` puts the barrier back last; both act (the SAE's delta applied, the barrier steers), no refusal."""
    from miserver.ml.sae_config import SAEConfig
    from miserver.ml.sae_hooker import SAEHooker
    from miserver.ml.sae_wrapper import LoadedSAE

    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5)))
    torch.manual_seed(3)
    d, d_sae = model.config.hidden_size, 8
    sae = LoadedSAE(W_enc=torch.randn(d, d_sae), b_enc=torch.zeros(d_sae), W_dec=torch.randn(d_sae, d) * 0.5,
                    b_dec=torch.zeros(d), config=SAEConfig(d_in=d, d_sae=d_sae, model_name="t", hook_name="t",
                                                           hook_layer=LAYER))
    sae.set_steering(2, 4.0)
    sae.enable_steering(True)
    handle = SAEHooker().install(model, LAYER, sae)
    try:
        assert runtime.installed_order(LAYER)[-1] == handle.id  # the SAE attach appended after the barrier
        assert runtime.pin_last() is True
        assert runtime.installed_order(LAYER) == [handle.id, runtime.handle_id(LAYER)]
        generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=[3])
        m = ledger.snapshot().members[0]
        assert (m.failed, m.steered) == (False, 2)
        assert sae.steering_apply_count >= 2, "the SAE's steering acted too"
    finally:
        handle.remove()


def test_coexists_with_a_lora_adapter_on_its_layer(model):
    """4.9 adapter (2026-12-28): a served LoRA adapter (`adapter_hooks.LoraHookSet`, Feature 33) hooks the Linear
    modules INSIDE the barrier's layer, so it runs before the layer's output hook and never sits beside the barrier
    on the layer module: the barrier stays last with no reorder, both act, no refusal."""
    from miserver.ml.adapter_hooks import LoraHookSet, adapter_shapes, plan_targets

    ledger, runtime = fresh()
    install(model, runtime, composition(("bp_a", head(-50.0), 0.5)))
    before = list(runtime.installed_order(LAYER))
    paths = [f"model.layers.{LAYER}.self_attn.q_proj", f"model.layers.{LAYER}.mlp.down_proj"]
    gen = torch.Generator().manual_seed(5)
    tensors = {}
    for path in paths:
        mod = model.get_submodule(path)
        tensors[f"base_model.model.{path}.lora_A.weight"] = torch.randn(2, mod.in_features, generator=gen) * 0.2
        tensors[f"base_model.model.{path}.lora_B.weight"] = torch.randn(mod.out_features, 2, generator=gen) * 0.2
    targets = plan_targets(model, adapter_shapes(tensors), rank=2, target_modules=["q_proj", "down_proj"])
    prepared = LoraHookSet.build(model, targets, tensors, 1.0)
    moved: dict[str, float] = {}

    def recorder(path):
        # Registered after the adapter's hook on the same Linear: its output minus the base product is the LoRA delta.
        def hook(m, inp, out):
            base = torch.nn.functional.linear(inp[0], m.weight, m.bias)
            moved[path] = max(moved.get(path, 0.0), float((out - base).abs().max()))
        return hook

    handles = LoraHookSet.install(model, prepared)
    probes = [model.get_submodule(p).register_forward_hook(recorder(p)) for p in paths]
    try:
        assert runtime.installed_order(LAYER) == before  # nothing was added to the layer module itself
        runtime.pin_last()
        assert runtime.installed_order(LAYER)[-1] == runtime.handle_id(LAYER)
        generate(model, IDS, 1, ledger=ledger, runtime=runtime, forced=[3])
        m = ledger.snapshot().members[0]
        assert (m.failed, m.steered) == (False, 2)
        assert set(moved) == set(paths) and all(v > 0 for v in moved.values()), f"the adapter acted too: {moved}"
    finally:
        for h in [*handles, *probes]:
            h.remove()

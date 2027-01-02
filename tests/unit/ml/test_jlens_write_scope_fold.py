"""The write-level J-Lens profile scope (2026-12-19, operator decision for miForge 026 folds).

The acceptance test: a `write`-scoped profile's SERVED output equals what folding the same linear primitive into the
block's write matrices (`W <- M W`, `b <- M b`) gives, on a tiny model on CPU. `M` is read off the primitive itself
(`apply` on the identity), so the test holds for projective ablation and the pseudoinverse swap alike. And the
wiring: with the hooks removed, or installed at the block output instead, the served output is NOT the fold's.
"""

from __future__ import annotations

import copy

import pytest
import torch

from miserver.core.errors import JLensWriteScopeUnsupportedError
from miserver.ml.jlens_write_hooker import JLensWriteHooker
from miserver.ml.jlens_write_points import refuse_write_scope, write_modules
from miserver.services import jlens_primitives
from miserver.services.jlens_primitives import PrimitiveSpec
from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime
from tests.unit.ml.test_jlens_write_hooker import FakeLedger
from tests.unit.weights_fixtures import tiny_llama

D = 64
LAYERS = (0, 1)
#: The suite's float32 comparison tolerance for served-versus-recomputed numbers.
ATOL = 1e-5


@pytest.fixture(autouse=True)
def runtime():
    rt = JLensRuntime()
    rt.reset()
    yield rt
    rt.reset()


def _unit(seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.nn.functional.normalize(torch.randn(D, generator=g), dim=0)


def _specs():
    return {
        "projective_ablation": PrimitiveSpec("projective_ablation", u=_unit(3)),
        "coordinate_swap": PrimitiveSpec("coordinate_swap", a=_unit(4), b=_unit(5)),
    }


def _matrix(spec: PrimitiveSpec) -> torch.Tensor:
    """`M` with `apply(spec, x) == x @ M.T` for every row `x` (the primitive is linear)."""
    return jlens_primitives.apply(spec, torch.eye(D, dtype=torch.float32)).T.double()


def _fold(model, spec: PrimitiveSpec):
    folded = copy.deepcopy(model)
    M = _matrix(spec)
    with torch.no_grad():
        for layer in LAYERS:
            for _, lin in write_modules(folded, layer):
                lin.weight.copy_((M @ lin.weight.double()).float())
                if lin.bias is not None:
                    lin.bias.copy_((M @ lin.bias.double()).float())
    return folded


def _serve(model, runtime, spec, *, scope: str):
    runtime.install(InstalledProfile(profile_id="jp_w", name="w", layers=LAYERS, primitive=spec.primitive,
                                     scope=scope))
    ledger = FakeLedger()
    for layer in LAYERS:
        JLensWriteHooker().install(model, layer, "jp_w", spec, positions="all", ledger=ledger, runtime=runtime,
                                   scope=scope)
    return ledger


IDS = torch.tensor([[1, 5, 9, 17, 33, 2, 7]])


def _logits(model):
    with torch.no_grad():
        return model(IDS).logits


@pytest.mark.parametrize("primitive", ["projective_ablation", "coordinate_swap"])
def test_a_write_scoped_profile_serves_what_the_fold_of_its_matrices_gives(runtime, primitive):
    spec = _specs()[primitive]
    model = tiny_llama(seed=1)
    base = _logits(model)
    folded = _logits(_fold(model, spec))
    ledger = _serve(model, runtime, spec, scope="write")
    served = _logits(model)
    assert not torch.allclose(base, folded, atol=1e-3), "the fold is a no-op: the test proves nothing"
    torch.testing.assert_close(served, folded, atol=ATOL, rtol=0)
    # One record per layer per forward (the two writes share one position count), every position changed.
    assert ledger.records == [("jp_w", 0, IDS.shape[1]), ("jp_w", 1, IDS.shape[1])]
    assert ledger.offsets == {0: IDS.shape[1], 1: IDS.shape[1]}


def test_the_block_output_scope_does_not_serve_the_fold(runtime):
    """The default scope is unchanged and is not the fold: the scope reaches the hook placement."""
    spec = _specs()["projective_ablation"]
    model = tiny_llama(seed=1)
    folded = _logits(_fold(model, spec))
    _serve(model, runtime, spec, scope="block_output")
    assert not torch.allclose(_logits(model), folded, atol=1e-3)


def test_write_scope_hooks_the_two_write_matrices_and_removal_takes_both(runtime):
    model = tiny_llama(seed=1)
    _serve(model, runtime, _specs()["projective_ablation"], scope="write")
    for layer in LAYERS:
        paths = [p for p, _ in write_modules(model, layer)]
        assert paths == ["self_attn.o_proj", "mlp.down_proj"]
        assert all(len(m._forward_hooks) == 1 for _, m in write_modules(model, layer))
    from miserver.services.jlens_runtime import remove_handles

    assert remove_handles(runtime.get("jp_w")) == len(LAYERS)
    assert all(len(m._forward_hooks) == 0 for layer in LAYERS for _, m in write_modules(model, layer))


def test_write_points_come_from_the_module_tree_not_a_name(runtime):
    """Renaming the modules changes nothing: the derivation reads widths and order, never names."""
    model = tiny_llama(seed=1)
    block = model.model.layers[0]
    block.add_module("attention_x", block._modules.pop("self_attn"))
    block.add_module("ffn_x", block._modules.pop("mlp"))
    assert [p for p, _ in write_modules(model, 0)] == ["attention_x.o_proj", "ffn_x.down_proj"]


def test_an_expert_list_is_refused():
    model = tiny_llama(seed=1)
    model.model.layers[0].mlp.experts = torch.nn.ModuleList([torch.nn.Linear(D, D)])
    with pytest.raises(JLensWriteScopeUnsupportedError) as err:
        write_modules(model, 0)
    assert err.value.details["reason"] == "write_points_unresolved"


@pytest.mark.parametrize("primitive", ["additive", "clamp"])
def test_a_non_linear_primitive_has_no_write_scope(primitive):
    with pytest.raises(JLensWriteScopeUnsupportedError) as err:
        refuse_write_scope(primitive, "write")
    assert err.value.details["reason"] == "primitive"
    refuse_write_scope(primitive, "block_output")  # the default scope stays open to every primitive

"""048 task 2.3: the four primitives, exhaustive dispatch, float32 and the served 16-bit dtype (FR-048.2, FTID §3.4).

The expected values are written out BY HAND from miWorkbench's formulas (`jlens_intervention.py:115-195`), never
computed by importing the code under test or the other app. NCs: M1 (swap dispatched to additive), M2 (default arm
returns additive).
"""

from __future__ import annotations

import math

import pytest
import torch

from miserver.core.errors import JLensPrimitiveUnsupportedError
from miserver.services.jlens_primitives import SERVED, PrimitiveSpec, apply, refuse_unsupported

E1 = torch.tensor([1.0, 0.0, 0.0])
E2 = torch.tensor([0.0, 1.0, 0.0])
H = torch.tensor([[2.0, 3.0, 5.0], [-1.0, 4.0, 0.5]])  # two positions


def test_additive_adds_strength_times_u():
    out = apply(PrimitiveSpec("additive", u=E1, strength=1.5), H)
    assert torch.equal(out, torch.tensor([[3.5, 3.0, 5.0], [0.5, 4.0, 0.5]]))


def test_projective_ablation_zeroes_the_component():
    out = apply(PrimitiveSpec("projective_ablation", u=E2), H)
    assert torch.equal(out, torch.tensor([[2.0, 0.0, 5.0], [-1.0, 0.0, 0.5]]))


def test_clamp_sets_the_component_to_the_authored_value():
    out = apply(PrimitiveSpec("clamp", u=E1, value=7.0), H)
    assert torch.equal(out, torch.tensor([[7.0, 3.0, 5.0], [7.0, 4.0, 0.5]]))


def test_orthogonal_swap_exchanges_the_two_coordinates():
    out = apply(PrimitiveSpec("coordinate_swap", a=E1, b=E2), H)
    assert torch.equal(out, torch.tensor([[3.0, 2.0, 5.0], [4.0, -1.0, 0.5]]))


def test_non_orthogonal_swap_carries_the_cross_talk_of_the_formula():
    # a = e1, b = (e1 + e2)/sqrt2. h = (2, 3, 5): ca = 2, cb = 5/sqrt2.
    s = 1.0 / math.sqrt(2.0)
    a = E1
    b = torch.tensor([s, s, 0.0])
    h = torch.tensor([2.0, 3.0, 5.0])
    ca, cb = 2.0, 5.0 * s
    # h + (cb-ca)·a + (ca-cb)·b, by hand:
    expected = torch.tensor([2.0 + (cb - ca) + (ca - cb) * s, 3.0 + (ca - cb) * s, 5.0])
    out = apply(PrimitiveSpec("coordinate_swap", a=a, b=b), h)
    assert torch.allclose(out, expected, atol=1e-6)
    # The cross-talk is real: after the swap the a-coordinate is NOT the old b-coordinate (it would be on orthogonal
    # directions), and the additive formula gives something else entirely.
    assert not math.isclose(float(out @ a), cb, abs_tol=1e-3)


@pytest.mark.parametrize("primitive", list(SERVED))
def test_each_primitive_differs_from_the_others_on_the_same_input(primitive):
    """A dispatch that routes one primitive to another's arm (M1) changes this answer."""
    specs = {
        "additive": PrimitiveSpec("additive", u=E1, a=E1, b=E2, strength=1.0, value=1.0),
        "projective_ablation": PrimitiveSpec("projective_ablation", u=E1, a=E1, b=E2, strength=1.0, value=1.0),
        "clamp": PrimitiveSpec("clamp", u=E1, a=E1, b=E2, strength=1.0, value=1.0),
        "coordinate_swap": PrimitiveSpec("coordinate_swap", u=E1, a=E1, b=E2, strength=1.0, value=1.0),
    }
    mine = apply(specs[primitive], H)
    for other, spec in specs.items():
        if other != primitive:
            assert not torch.equal(mine, apply(spec, H)), (primitive, other)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_served_16bit_dtype_gets_the_float32_answer_rounded_once(dtype):
    torch.manual_seed(3)
    h = torch.randn(4, 64).to(dtype)
    u = torch.nn.functional.normalize(torch.randn(64), dim=0)
    out = apply(PrimitiveSpec("projective_ablation", u=u), h)
    assert out.dtype == dtype
    ref32 = h.float() - (h.float() @ u)[..., None] * u
    assert torch.equal(out, ref32.to(dtype))
    # and the component left is at the dtype's rounding, not the 16-bit arithmetic's accumulated error
    assert float((out.float() @ u).abs().max()) < 0.1


def test_float32_input_is_returned_as_float32_and_never_written_in_place():
    h = H.clone()
    before = h.clone()
    out = apply(PrimitiveSpec("additive", u=E1, strength=2.0), h)
    assert out.dtype == torch.float32
    assert torch.equal(h, before)
    assert out.data_ptr() != h.data_ptr()


@pytest.mark.parametrize("name", ["dynamic_topk_ablation", "scale", ""])
def test_an_unknown_primitive_raises_and_never_falls_through(name):
    with pytest.raises(JLensPrimitiveUnsupportedError) as ei:
        apply(PrimitiveSpec(name, u=E1, a=E1, b=E2, strength=1.0, value=1.0), H)
    assert ei.value.details["primitive"] == name


def test_refuse_unsupported_names_the_out_of_scope_primitive():
    with pytest.raises(JLensPrimitiveUnsupportedError) as ei:
        refuse_unsupported("dynamic_topk_ablation")
    assert ei.value.details["out_of_scope"] == ["dynamic_topk_ablation"]
    for p in SERVED:
        refuse_unsupported(p)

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


def test_non_orthogonal_swap_is_the_pseudoinverse_exchange_by_hand():
    """ENH-016 B2: V = [a b], c = V⁺h, h' = h + V(σ(c) − c). Written out by hand for a = e1, b = (e1 + e2)/√2.

    h = (2, 3, 5): h·a = 2, h·b = 5s. Gram G = [[1, s], [s, 1]], det = 1/2. c_a = (p − s·q)/det = (2 − 5/2)·2 = −1,
    c_b = (q − s·p)/det = (5s − 2s)·2 = 6s = 3√2. So h = −1·a + 3√2·b + (0, 0, 5) and the swap gives
    h' = 3√2·a − 1·b + (0, 0, 5) = (3√2 − s, −s, 5).
    """
    s = 1.0 / math.sqrt(2.0)
    a = E1
    b = torch.tensor([s, s, 0.0])
    h = torch.tensor([2.0, 3.0, 5.0])
    expected = torch.tensor([3.0 * math.sqrt(2.0) - s, -s, 5.0])
    out = apply(PrimitiveSpec("coordinate_swap", a=a, b=b), h)
    assert torch.allclose(out, expected, atol=1e-5)


def _pinv_coords(x, a, b):
    V = torch.stack([a, b], dim=1).double()
    return (torch.linalg.pinv(V) @ x.double().T).T


def test_pseudoinverse_exchange_is_exact_on_random_non_orthogonal_pairs_per_row():
    """After the swap the V⁺ coordinates are exactly exchanged, every row; the complement of span(V) is untouched."""
    g = torch.Generator().manual_seed(7)
    d = 48
    a = torch.nn.functional.normalize(torch.randn(d, generator=g), dim=0)
    b = torch.nn.functional.normalize(a + 0.6 * torch.randn(d, generator=g) / math.sqrt(d), dim=0)
    assert 0.5 < float(a @ b) < 0.99  # genuinely non-orthogonal, and under the import refusal
    h = torch.randn(3, 5, d, generator=g) * 4.0  # batch rows × positions
    out = apply(PrimitiveSpec("coordinate_swap", a=a, b=b), h)
    flat_in, flat_out = h.reshape(-1, d), out.reshape(-1, d)
    c_in, c_out = _pinv_coords(flat_in, a, b), _pinv_coords(flat_out, a, b)
    assert torch.allclose(c_out[:, 0], c_in[:, 1], atol=1e-4)
    assert torch.allclose(c_out[:, 1], c_in[:, 0], atol=1e-4)
    V = torch.stack([a, b], dim=1).double()
    P = V @ torch.linalg.pinv(V)  # projector onto span(V)
    comp = torch.eye(d, dtype=torch.float64) - P
    assert torch.allclose(flat_out.double() @ comp.T, flat_in.double() @ comp.T, atol=1e-4)


def test_the_served_swap_is_not_the_unit_projection_formula():
    """The wiring control: a revert to h + (cb−ca)a + (ca−cb)b fails here (it is not exact on a non-orthogonal pair)."""
    s = 1.0 / math.sqrt(2.0)
    a, b = E1, torch.tensor([s, s, 0.0])
    h = torch.tensor([2.0, 3.0, 5.0])
    ca, cb = float(h @ a), float(h @ b)
    unit_projection = h + (cb - ca) * a + (ca - cb) * b
    out = apply(PrimitiveSpec("coordinate_swap", a=a, b=b), h)
    assert not torch.allclose(out, unit_projection, atol=1e-3)


def test_a_degenerate_pair_raises_rather_than_divide_by_zero():
    with pytest.raises(JLensPrimitiveUnsupportedError):
        apply(PrimitiveSpec("coordinate_swap", a=E1, b=E1.clone()), H)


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

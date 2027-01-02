"""055 P0 spike, closed 2026-12-28: under bitsandbytes, the served-model ceiling counts the STORED (packed) bytes.

`LoadedModel.parameter_bytes` (the probe-head ceiling's `served_model` source) is `checkpoint_store.tensor_bytes`,
the sum over `weights_io.canonical_state`. The spike's question was whether that sum, for a bitsandbytes 4-bit or
8-bit model, is the packed storage or a dequantized width. Answered on the pinned bitsandbytes (CPU backend, which
quantizes on `.to("cpu")`): the packed weight (4-bit: half a byte per element, 8-bit: one) plus the small
quantization state the checkpoint also stores (absmax, quant map, SCB). These pin it, so a change to either the helper
or the library's state layout is a red here, not a ceiling silently four times too large or small.

The GPU half (a real 4-bit model through `transformers_loader`, `parameter_bytes` against the checkpoint's stored
bytes) is a ready-to-run step that waits on an operator-approved model load: 056 FTASKS, TD list.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch import nn

from miserver.services.checkpoint_store import tensor_bytes

bnb = pytest.importorskip("bitsandbytes")  # a pinned runtime dependency (pyproject); absent only off the image

D = 256


def _reference() -> nn.Linear:
    torch.manual_seed(0)
    return nn.Linear(D, D, bias=False)


@pytest.mark.parametrize("quant_type", ["nf4", "fp4"])
def test_a_4bit_linear_counts_its_packed_bytes(quant_type):
    ref = _reference()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = bnb.nn.Linear4bit(D, D, bias=False, quant_type=quant_type, compute_dtype=torch.float32)
        q.weight = bnb.nn.Params4bit(ref.weight.data.clone(), requires_grad=False, quant_type=quant_type)
        q = q.to("cpu")
    assert getattr(q.weight, "bnb_quantized", False), "the CPU backend did not quantize: the spike's premise is gone"
    model = nn.Sequential(q)
    state = model.state_dict()
    packed = D * D // 2
    assert state["0.weight"].dtype == torch.uint8 and state["0.weight"].numel() == packed
    measured = tensor_bytes(model)
    # Exactly the stored tensors: the packed weight and its quantization state, nothing dequantized.
    assert measured == sum(t.numel() * t.element_size() for t in state.values())
    assert packed <= measured < packed + packed // 8
    assert measured < D * D * 2 // 3  # far below the float16 width a guessed dtype would give


def test_an_8bit_linear_counts_its_int8_bytes():
    ref = _reference()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = bnb.nn.Linear8bitLt(D, D, bias=False, has_fp16_weights=False)
        q.weight = bnb.nn.Int8Params(ref.weight.data.clone(), requires_grad=False, has_fp16_weights=False)
        q = q.to("cpu")
    model = nn.Sequential(q)
    state = model.state_dict()
    assert state["0.weight"].dtype == torch.int8
    measured = tensor_bytes(model)
    assert measured == sum(t.numel() * t.element_size() for t in state.values())
    assert D * D <= measured < D * D + D * D // 8

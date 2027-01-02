"""055 FTASKS 3.2 (FR-055.5, IC-055-15): the weights layout an architecture block implies, and its size window.

Every worked row of miWorkbench 069's vendored `probe-architecture-cases.json` is reproduced (names in file order,
shapes, parameter count, data bytes, header bound, window), then the FTDD §4.2a figures for the paper's barrier head.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from miserver.ml.probe_weights_layout import compare_declared, declared_window, expected

CASES = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas"
                    / "probe-architecture-cases.json").read_text())


@pytest.mark.parametrize("row", CASES["layouts"], ids=lambda r: f"{r['type']}-{r['d_model']}")
def test_every_published_layout_is_reproduced(row):
    layout = expected({"type": row["type"], "params": row["params"]}, row["d_model"])
    assert [t.as_dict() for t in layout.tensors] == row["tensors"]
    assert layout.parameter_count == row["parameter_count"]
    assert layout.data_bytes == row["data_bytes"]
    assert layout.header_bound == row["header_bound"]
    lo, hi = declared_window(layout)
    assert lo == row["bytes_window"]["greater_than"] + 1
    assert hi == row["bytes_window"]["at_most"]


PAPER = {"hidden_widths": [2048, 1024, 512, 256], "activation": "gelu", "norm": "layernorm", "norm_eps": 1e-5}


@pytest.mark.parametrize("d_model,k,tensors,params,data_bytes", [
    (1536, 1, 20, 5_910_017, 23_652_356),
    (1536, 4, 74, 23_640_068, 94_572_560),
    (4096, 1, 20, 11_152_897, 44_644_356),
    (4096, 4, 74, 44_611_588, 178_479_120),
    (4096, 14, 254, 156_140_558, 624_595_000),
    (16384, 1, 20, 36_318_721, 145_405_956),
    (16384, 16, 290, 581_099_536, 2_324_529_216),
])
def test_the_paper_barrier_head_figures(d_model, k, tensors, params, data_bytes):
    layout = expected({"type": "barrier_mlp", "params": {"per_barrier": PAPER, "k": k}}, d_model)
    assert (len(layout.tensors), layout.parameter_count, layout.data_bytes) == (tensors, params, data_bytes)


def test_the_k1_window_at_4096():
    lo, hi = declared_window(expected({"type": "barrier_mlp", "params": {"per_barrier": PAPER, "k": 1}}, 4096))
    assert (lo, hi) == (44_644_365, 44_658_700)


def test_a_declared_list_is_compared_by_names_shape_and_dtype():
    layout = expected({"type": "mlp", "params": {"hidden_widths": [3], "norm": "none"}}, 4)
    good = [t.as_dict() for t in layout.tensors]
    assert compare_declared(layout, good) is None
    assert compare_declared(layout, good[:-1])["reason"] == "names"
    bad_shape = [dict(t) for t in good]
    bad_shape[2] = {**bad_shape[2], "shape": [4, 3]}
    assert compare_declared(layout, bad_shape)["reason"] == "shape"
    bad_dtype = [dict(t) for t in good]
    bad_dtype[0] = {**bad_dtype[0], "dtype": "F16"}
    assert compare_declared(layout, bad_dtype)["reason"] == "dtype"


# ── 056 amendment 2026-12-28: the steer-parity sidecar's layout ────────────────────────────────────────────────────


def _parity_names(n, d=8, dtype="F32"):
    return [{"name": f"case.{i}.{p}", "dtype": dtype, "shape": [d]} for i in range(n) for p in ("h_prev", "h_t", "h_new")]


def test_the_sidecar_layout_is_the_cases_in_order_and_070s_bound():
    """`case.{i}.h_prev|h_t|h_new`, float32 `[d]`; the window's top is miWorkbench 070's bound
    (`steer_parity_bytes_bound`: 8 + (4096 + 512·3n) + 3n·d·4), so a file 070 writes always fits."""
    from safetensors.torch import save
    import torch

    from miserver.ml.probe_weights_layout import steer_parity_layout

    layout = steer_parity_layout(list(reversed(_parity_names(8, 4096))), 4096)
    assert [t.name for t in layout.tensors][:3] == ["case.0.h_prev", "case.0.h_t", "case.0.h_new"]
    assert len(layout.tensors) == 24 and all(t.shape == (4096,) for t in layout.tensors)
    assert layout.parameter_count == 0 and layout.data_bytes == 24 * 4096 * 4
    assert declared_window(layout)[1] == 8 + (4096 + 512 * 24) + 24 * 4096 * 4
    small = steer_parity_layout(_parity_names(2), 8)
    data = save({t.name: torch.zeros(8) for t in small.tensors})
    lo, hi = declared_window(small)
    assert lo <= len(data) <= hi


@pytest.mark.parametrize("declared", [
    _parity_names(2)[:-1],                                                   # a case missing its h_new
    [*_parity_names(1), {"name": "case.2.h_prev", "dtype": "F32", "shape": [8]},
     {"name": "case.2.h_t", "dtype": "F32", "shape": [8]}, {"name": "case.2.h_new", "dtype": "F32", "shape": [8]}],
    [{**t, "name": t["name"].replace("h_new", "h_nex")} for t in _parity_names(1)],
    _parity_names(1, dtype="F16"),
    _parity_names(1, d=4),
    [],
], ids=["incomplete", "gap", "misnamed", "dtype", "shape", "empty"])
def test_a_sidecar_list_that_is_not_the_cases_is_refused(declared):
    from miserver.ml.probe_weights_layout import steer_parity_layout

    with pytest.raises(ValueError):
        steer_parity_layout(declared, 8)

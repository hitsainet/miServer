"""The weights file an architecture block implies (055 FR-055.5, IC-055-15, FTDD §4.2a; names D069-15).

A pure function of the declared block and ``d_model``: the tensor list in file order, the float32 data bytes, the
header bound and the file-size window. The import compares the DECLARED tensor list and byte count with it before
any row is written, the store checks a received file's header against it, and the heads read their tensors by its
names. The worked rows of the vendored ``docs/schemas/probe-architecture-cases.json`` (miWorkbench 069) pin it.

- ``linear`` / ``mlp``: ``mean [d]``, ``std [d]``, then per linear layer ``layers.{i}.weight [out, in]`` and
  ``layers.{i}.bias [out]``, and with ``norm: "layernorm"`` ``layers.{i}.norm.weight`` / ``.norm.bias [out]`` after
  every hidden layer (never the last). Output width 1.
- ``barrier_mlp`` (070: ``k`` barriers, each shaped by ``params.per_barrier``): the shared
  ``mean``/``std``, then per head ``k`` the mlp names under ``barrier.{k}.``.
- ``data_bytes = 4 × Σ numel``; ``header_bound = 4096 + 512 × tensor count``;
  window ``8 + data_bytes < bytes ≤ 8 + header_bound + data_bytes``.

Python integers throughout: nothing is allocated, whatever the declared widths.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

DTYPE = "F32"
DTYPE_BYTES = 4
HEADER_BOUND_BASE = 4096
HEADER_BOUND_PER_TENSOR = 512


@dataclass(frozen=True)
class TensorSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str = DTYPE

    @property
    def numel(self) -> int:
        n = 1
        for s in self.shape:
            n *= int(s)
        return n

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "dtype": self.dtype, "shape": list(self.shape)}


@dataclass(frozen=True)
class Layout:
    tensors: tuple[TensorSpec, ...]
    data_bytes: int
    header_bound: int
    parameter_count: int

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(t.name for t in self.tensors)


def _mlp_tensors(prefix: str, d_model: int, hidden: list[int], layernorm: bool) -> list[TensorSpec]:
    out: list[TensorSpec] = []
    widths = [int(w) for w in hidden] + [1]
    fan_in = int(d_model)
    for i, width in enumerate(widths):
        out.append(TensorSpec(f"{prefix}layers.{i}.weight", (width, fan_in)))
        out.append(TensorSpec(f"{prefix}layers.{i}.bias", (width,)))
        if layernorm and i < len(widths) - 1:
            out.append(TensorSpec(f"{prefix}layers.{i}.norm.weight", (width,)))
            out.append(TensorSpec(f"{prefix}layers.{i}.norm.bias", (width,)))
        fan_in = width
    return out


def expected(architecture: Mapping[str, Any] | None, d_model: int) -> Layout:
    """The layout of `architecture` (`{type, params}`; None = linear) at `d_model`. Raises ValueError otherwise."""
    arch_type = (architecture or {}).get("type") or "linear"
    params = dict((architecture or {}).get("params") or {})
    d = int(d_model)
    if d <= 0:
        raise ValueError("d_model must be positive")
    standardise = [TensorSpec("mean", (d,)), TensorSpec("std", (d,))]
    layernorm = params.get("norm") == "layernorm"
    if arch_type == "linear":
        body = _mlp_tensors("", d, [], False)
    elif arch_type == "mlp":
        body = _mlp_tensors("", d, list(params.get("hidden_widths") or []), layernorm)
    elif arch_type == "barrier_mlp":
        k = int(params.get("k") or 0)
        if k < 1:
            raise ValueError("a barrier_mlp block needs k >= 1")
        # 070's block nests each barrier's shape under `per_barrier` (the shared fields stay flat beside it).
        per = dict(params.get("per_barrier") or {})
        widths = list(per.get("hidden_widths") or [])
        per_layernorm = per.get("norm") == "layernorm"
        body = []
        for head in range(k):
            body += _mlp_tensors(f"barrier.{head}.", d, widths, per_layernorm)
    else:
        raise ValueError(f"no weights layout for architecture {arch_type!r}")
    tensors = tuple(standardise + body)
    numel = sum(t.numel for t in tensors)
    return Layout(
        tensors=tensors,
        data_bytes=DTYPE_BYTES * numel,
        header_bound=HEADER_BOUND_BASE + HEADER_BOUND_PER_TENSOR * len(tensors),
        parameter_count=numel - 2 * d,
    )


def declared_window(layout: Layout) -> tuple[int, int]:
    """`(lo, hi)`, both inclusive: the file sizes a weights file of `layout` may have."""
    return 8 + layout.data_bytes + 1, 8 + layout.header_bound + layout.data_bytes


def compare_declared(layout: Layout, declared: list[Mapping[str, Any]]) -> dict[str, Any] | None:
    """None when the declared tensor list is the layout's, else the refusal's details (`reason` names|shape|dtype)."""
    want = [t.as_dict() for t in layout.tensors]
    got_names = [str(t.get("name")) for t in declared]
    if got_names != [w["name"] for w in want]:
        return {"reason": "names", "expected": [w["name"] for w in want], "declared": got_names[:len(want) + 8]}
    for w, g in zip(want, declared, strict=True):
        if g.get("dtype") != w["dtype"]:
            return {"reason": "dtype", "tensor": w["name"], "expected": w["dtype"], "declared": g.get("dtype")}
        if list(g.get("shape") or []) != w["shape"]:
            return {"reason": "shape", "tensor": w["name"], "expected": w["shape"], "declared": list(g.get("shape") or [])}
    return None


#: 070 (D070-14): the parts of one steer-parity case, in the order miWorkbench writes them.
PARITY_PARTS = ("h_prev", "h_t", "h_new")


def steer_parity_layout(declared: list[Mapping[str, Any]], d_model: int) -> Layout:
    """The steer-parity sidecar's layout (056, amendment 2026-12-28): `case.{i}.h_prev|h_t|h_new`, each float32
    `[d_model]`, for the n cases `steering.parity_file.tensors` declares (the v2 mirror has already held the names to
    exactly that set). The header bound and window follow the weights file's rule, so a received sidecar is held to
    its names, dtype, shapes and contiguous offsets by the same `check_header`. Raises ValueError on an incomplete
    or misshapen list."""
    d = int(d_model)
    if d <= 0:
        raise ValueError("d_model must be positive")
    names = [str(t.get("name")) for t in declared]
    if not names or len(names) % len(PARITY_PARTS):
        raise ValueError("a steer-parity file declares 3 tensors per case")
    n = len(names) // len(PARITY_PARTS)
    tensors = tuple(TensorSpec(f"case.{i}.{part}", (d,)) for i in range(n) for part in PARITY_PARTS)
    if sorted(names) != sorted(t.name for t in tensors):
        raise ValueError("steering.parity_file.tensors must be case.{i}.h_prev|h_t|h_new for i = 0..n-1")
    for t in declared:
        if t.get("dtype") != DTYPE or list(t.get("shape") or []) != [d]:
            raise ValueError(f"{t.get('name')} must be {DTYPE} [{d}]")
    numel = sum(t.numel for t in tensors)
    return Layout(tensors=tensors, data_bytes=DTYPE_BYTES * numel,
                  header_bound=HEADER_BOUND_BASE + HEADER_BOUND_PER_TENSOR * len(tensors), parameter_count=0)

"""Where a write-scoped J-Lens profile acts: each decoder block's two WRITE matrices (2026-12-19, operator decision).

A block-output profile (the default scope, `block_output`) changes the residual stream after the block; a weight edit
cannot reproduce that exactly at an interior layer (miForge 026 FTDD §6.1, PD-026-1). A `write` profile instead
changes the OUTPUT of the matrix each sub-block writes into the residual with (the attention output projection and the
MLP output projection, before any post-norm and before the residual add). Applying a linear map `M` to a Linear's
output is exactly `W ← M W` (and `b ← M b` for a bias) on that Linear, so the served profile and miForge's fold of the
same edit agree by construction (`tests/unit/ml/test_jlens_write_scope_fold.py`).

The two writes are derived from the loaded module tree, never from a model name or a hard-coded module name:

- the block's direct children that contain a Linear-like module are its sub-blocks; norms hold none;
- each sub-block's write is the LAST Linear-like module (registration order) whose output width is the model's hidden
  size; HF registers the output projection after the input projections in every decoder family it ships (q/k/v then
  o; gate/up then down; c_attn then c_proj; fc1 then fc2);
- a sub-block holding a `ModuleList` (a mixture of experts) has no single write matrix, so it is refused;
- anything other than exactly two writes is refused (`JLENS_WRITE_SCOPE_UNSUPPORTED`), naming what was found.
"""

from __future__ import annotations

from typing import Any

from torch import nn

from miserver.ml.layer_resolution import get_layer, text_hidden_size

SCOPES: tuple[str, ...] = ("block_output", "write")
DEFAULT_SCOPE = "block_output"
#: The primitives a write scope serves: the linear ones, which fold exactly into a matrix (PD-026-1).
WRITE_SCOPE_PRIMITIVES: tuple[str, ...] = ("projective_ablation", "coordinate_swap")


def _out_width(module: nn.Module) -> int | None:
    """The output width of a Linear-like module: `nn.Linear` or GPT-2's `Conv1D` (weight `[in, out]`)."""
    if isinstance(module, nn.Linear):
        return int(module.out_features)
    if type(module).__name__ == "Conv1D" and hasattr(module, "nf"):
        return int(module.nf)
    return None


def _hidden_size(model: nn.Module) -> int | None:
    return text_hidden_size(getattr(model, "config", None))


def write_modules(model: nn.Module, layer: int) -> list[tuple[str, nn.Module]]:
    """The block's write matrices as `[(path within the block, module)]`, attention first in registration order.
    Raises `JLensWriteScopeUnsupportedError` when the block does not have exactly two single-matrix writes."""
    from miserver.core.errors import JLensWriteScopeUnsupportedError

    block = get_layer(model, layer)
    d_model = _hidden_size(model)
    if d_model is None:
        raise JLensWriteScopeUnsupportedError(
            "The model states no hidden size, so its write matrices cannot be found.",
            details={"reason": "no_hidden_size", "layer": int(layer)})
    found: list[tuple[str, nn.Module]] = []
    refused: list[str] = []
    for child_name, child in block.named_children():
        linears = [(n, m) for n, m in child.named_modules() if _out_width(m) is not None]
        if not linears:
            continue  # a norm, a dropout, a rotary table
        if any(isinstance(m, nn.ModuleList) for m in child.modules()):
            refused.append(child_name)
            continue
        writes = [(n, m) for n, m in linears if _out_width(m) == d_model]
        if not writes:
            continue
        name, module = writes[-1]
        found.append((f"{child_name}.{name}" if name else child_name, module))
    if refused or len(found) != 2:
        raise JLensWriteScopeUnsupportedError(
            f"Block {layer} does not have exactly two single-matrix writes (found {[p for p, _ in found]}"
            + (f"; expert lists in {refused}" if refused else "") + ").",
            details={"reason": "write_points_unresolved", "layer": int(layer), "found": [p for p, _ in found],
                     "expert_lists": refused})
    return found


def refuse_write_scope(primitive: str, scope: str) -> None:
    """The service's check at set time and at activation: an unknown scope, or `write` with a non-linear primitive."""
    from miserver.core.errors import JLensWriteScopeUnsupportedError

    if scope not in SCOPES:
        raise JLensWriteScopeUnsupportedError(
            f"Unknown scope {scope!r}; miServer serves {list(SCOPES)}.",
            details={"reason": "unknown_scope", "scope": scope, "scopes": list(SCOPES)})
    if scope == "write" and primitive not in WRITE_SCOPE_PRIMITIVES:
        raise JLensWriteScopeUnsupportedError(
            f"Primitive '{primitive}' is not linear, so it has no write scope; "
            f"write scope serves {list(WRITE_SCOPE_PRIMITIVES)}.",
            details={"reason": "primitive", "primitive": primitive, "write_primitives": list(WRITE_SCOPE_PRIMITIVES)})


def describe(model: Any, layers: list[int]) -> dict[int, list[str]]:
    """{layer: [write paths]} for the answers and the log."""
    return {int(layer): [p for p, _ in write_modules(model, layer)] for layer in layers}

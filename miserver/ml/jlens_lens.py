"""The J-Lens readout math (ENH-016 046 FR-046.19, FR-046.22; FTDD §6.6, FTID §3.9).

Per layer ``L`` and position: ``t = J_L @ h`` in the lens file's dtype (``jacobian``) or ``t = h`` (``logit``); then
the model's OWN final norm, ``n = final_norm(t)`` (miWorkbench ``_normalize``: cast to the norm's dtype and device
first); then ``softmax(W_U @ n)`` and its top-n, computed in float32 by row chunks of ``W_U`` on the unembedding's
own device, with a running top-n and a running log-sum-exp per position. No full float32 copy of the unembedding is
ever made and no ``n_vocab x positions`` array is held (IC-046-11).

**No fallback norm.** A model whose final norm is not found is refused ``JLENS_FINAL_NORM_UNRESOLVED``: a plain RMS
divide leaves the ranking identical to no norm at all, which is how miWorkbench read rare cuneiform tokens for a
whole fit in 2026-09 (``jlens_readout_service.py``). Dropping the norm moves the rankings (M28).

Nothing here logs: a prompt, a token string or a readout never reaches a log record (FR-046.20).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Optional

import torch
from torch import nn

from miserver.core.errors import JLensFinalNormUnresolvedError

#: Rows of ``W_U`` per float32 chunk (IC-046-11).
CHUNK_ROWS = 8192
#: The final-norm attribute names miWorkbench searches (``_FINAL_NORM_NAMES``), in its order.
FINAL_NORM_NAMES: tuple[str, ...] = ("norm", "ln_f", "final_layernorm", "final_layer_norm", "embedding_norm")
TYPES: tuple[str, ...] = ("jacobian", "logit")


def _decoder_layers(model: nn.Module) -> nn.Module | None:
    from miserver.ml.layer_resolution import text_layers, transformer_stacks

    try:
        found = text_layers(model)
        if found is not None:
            return found[1]
        stacks = transformer_stacks(model)
        return stacks[0][1] if stacks else None
    except Exception:  # noqa: BLE001 - an unresolvable stack leaves the fixed owners below
        return None


def final_norm(model: nn.Module) -> nn.Module:
    """The model's final norm: searched on the decoder-layer list's PARENT first, then ``model.model``, then
    ``model`` (miWorkbench's order). Only an ``nn.Module`` counts (a bound method named ``norm`` does not)."""
    owners: list[Any] = []
    layers = _decoder_layers(model)
    if layers is not None:
        for module in model.modules():
            if any(child is layers for child in module.children()):
                owners.append(module)
                break
    owners.extend([getattr(model, "model", None), model])
    for owner in owners:
        if owner is None:
            continue
        for name in FINAL_NORM_NAMES:
            candidate = getattr(owner, name, None)
            if isinstance(candidate, nn.Module):
                return candidate
    raise JLensFinalNormUnresolvedError(
        "The served model exposes no final norm the readout can apply; there is no fallback.",
        details={"searched": list(FINAL_NORM_NAMES)},
    )


def unembedding(model: nn.Module) -> torch.Tensor:
    """``W_U``, ``[n_vocab, d_model]``, where the model keeps it."""
    head = model.get_output_embeddings()
    if head is None or getattr(head, "weight", None) is None:
        raise JLensFinalNormUnresolvedError("The served model exposes no output embedding to read through.",
                                            details={"missing": "output_embeddings"})
    return head.weight


def _module_place(module: nn.Module, fallback: torch.Tensor) -> tuple[torch.device, torch.dtype]:
    for t in module.parameters():
        return t.device, t.dtype
    for t in module.buffers():
        return t.device, t.dtype
    return fallback.device, fallback.dtype


def apply_norm(norm: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """The norm on ``x`` at the norm's own dtype and device (mixed precision and placement are ordinary)."""
    device, dtype = _module_place(norm, x)
    with torch.no_grad():
        return norm(x.to(device=device, dtype=dtype))


def top_n_softmax(n: torch.Tensor, W_U: torch.Tensor, top_n: int,
                  chunk_rows: int = CHUNK_ROWS) -> tuple[torch.Tensor, torch.Tensor]:
    """``topk(softmax(n @ W_U.T))`` per row of ``n`` ``[P, d]``, chunked over ``W_U``'s rows in float32.

    Returns ``(ids [P, k], probs [P, k])`` on the CPU, ``k = min(top_n, n_vocab)``.
    """
    device = W_U.device
    x = n.to(device=device, dtype=torch.float32)
    positions = x.shape[0]
    k = min(int(top_n), int(W_U.shape[0]))
    best_vals = torch.full((positions, 0), float("-inf"), device=device)
    best_ids = torch.zeros((positions, 0), dtype=torch.long, device=device)
    lse = torch.full((positions,), float("-inf"), device=device)
    with torch.no_grad():
        for start in range(0, int(W_U.shape[0]), int(chunk_rows)):
            chunk = W_U[start:start + int(chunk_rows)].to(torch.float32)
            logits = x @ chunk.T  # [P, C]
            lse = torch.logaddexp(lse, torch.logsumexp(logits, dim=-1))
            kk = min(k, logits.shape[1])
            vals, idx = torch.topk(logits, kk, dim=-1)
            cat_vals = torch.cat([best_vals, vals], dim=-1)
            cat_ids = torch.cat([best_ids, idx + start], dim=-1)
            keep = min(k, cat_vals.shape[1])
            best_vals, order = torch.topk(cat_vals, keep, dim=-1)
            best_ids = torch.gather(cat_ids, -1, order)
    probs = torch.exp(best_vals - lse.unsqueeze(-1))
    return best_ids.cpu(), probs.cpu()


def transport(kind: str, hidden: torch.Tensor, J: torch.Tensor | None) -> torch.Tensor:
    """``J @ h`` per position in the file's dtype on J's device (``jacobian``), or ``h`` (``logit``)."""
    if kind == "logit":
        return hidden
    assert J is not None
    h = hidden.to(device=J.device, dtype=J.dtype)
    with torch.no_grad():
        return h @ J.T  # [P, d] = (J @ h_p) for each row p


def readout_math(
    matrices: Callable[[int], torch.Tensor],
    hidden: dict[int, torch.Tensor],
    norm: nn.Module,
    W_U: torch.Tensor,
    top_n: int,
    layers_by_type: dict[str, Sequence[int]],
    *,
    chunk_rows: int = CHUNK_ROWS,
) -> dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]]:
    """``{type: {layer: (ids [P, k], probs [P, k])}}``. ``matrices(layer)`` gives ``J_L`` on its device (a placed
    tensor for a readout); ``hidden[layer]`` is ``[P, d_model]``."""
    out: dict[str, dict[int, tuple[torch.Tensor, torch.Tensor]]] = {}
    for kind, layers in layers_by_type.items():
        per: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        for layer in layers:
            J = matrices(layer) if kind == "jacobian" else None
            t = transport(kind, hidden[layer], J)
            n = apply_norm(norm, t)
            per[int(layer)] = top_n_softmax(n, W_U, top_n, chunk_rows)
        out[kind] = per
    return out

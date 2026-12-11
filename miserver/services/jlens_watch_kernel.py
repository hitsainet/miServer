"""The one watchlist scoring kernel (ENH-016 047, FR-047.4; FTDD §6.3, FTID §3.2).

Pure functions, no module state, CPU or CUDA. The live request context calls ``layer_logits`` once per watched layer
per forward pass (on the activations' device, no host copy) and ``position_scores`` and ``window_score`` once at
finish; the CPU golden path (``score_case``) calls the same three on a case's golden activations, so miForge's scorer
can be pinned to this arithmetic (D44, MIFORGE-JSPACE-001 BR-064).

Precision (PD-047-T6): ``J_L · h`` in the lens dtype; the final norm only for a definition that applies one, in the
norm module's own dtype (``/1`` applies none, R8); the unembedding-row product and everything after it in float32.

No ``n_vocab × d_model`` product is ever formed: ``unembedding_rows`` gathers only the first piece of each concept and
control token (the definition's token rule) once per arm, and every product is against those rows.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Optional, Sequence

import torch

#: A window's score from its positions' per-concept scores (PD-047-2). Applied as the entry carries it, never
#: hard-wired (R8-final). The empty mask is handled before either runs.
AGGREGATIONS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "mean": lambda s: s.mean(0),
    "max": lambda s: s.amax(0),
}


def _norm_dtype(final_norm: Any) -> torch.dtype:
    """The norm module's own parameter dtype (as miWorkbench's ``_module_dtype``), float32 when it has none."""
    for p in getattr(final_norm, "parameters", lambda: ())():
        return p.dtype
    return torch.float32


def resolve_norm(definition: Any, model_norm: Any) -> Any:
    """The norm the kernel applies for ``definition``: the model's final norm only when the definition says so."""
    return model_norm if definition.final_norm else None


def unembedding_rows(W_U: torch.Tensor, concept_token_ids: Sequence[Sequence[int]],
                     control_token_ids: Sequence[Sequence[int]] = ()) -> torch.Tensor:
    """``[n_concepts + n_controls, d_model]`` float32: the FIRST piece of each concept token, then of each control
    token (token rule ``first_piece``). Gathered by index, so no ``n_vocab``-row tensor is made beyond ``W_U``."""
    ids = [int(t[0]) for t in concept_token_ids] + [int(t[0]) for t in control_token_ids]
    index = torch.tensor(ids, dtype=torch.long, device=W_U.device)
    return W_U.index_select(0, index).float()


def layer_logits(J: torch.Tensor, h: torch.Tensor, final_norm: Any, W_rows: torch.Tensor,
                 b_rows: Optional[torch.Tensor] = None) -> torch.Tensor:
    """``[T, n_rows]`` float32 lens logits at one layer: ``W_rows · norm?(J · h)`` for each of ``T`` positions.

    ``h`` is ``[T, d_model]``; ``J`` is the layer's ``[d_model, d_model]`` lens matrix; ``W_rows`` the gathered
    unembedding rows (float32); ``final_norm`` a module or None (``/1``: None).
    """
    y = h.to(J.dtype) @ J.T
    if final_norm is None:
        n = y.float()
    else:
        n = final_norm(y.to(_norm_dtype(final_norm))).float()
    z = n @ W_rows.T
    return z if b_rows is None else z + b_rows


def position_scores(z_by_layer: Sequence[torch.Tensor], n_concepts: int, uses_controls: bool = True) -> torch.Tensor:
    """``[T, n_concepts]``: per layer each concept's logit minus the mean control logit, then the mean over layers."""
    per = []
    for z in z_by_layer:
        concepts = z[:, :n_concepts]
        per.append(concepts - z[:, n_concepts:].mean(-1, keepdim=True) if uses_controls else concepts)
    return torch.stack(per).mean(0)


def window_score(scores: torch.Tensor, mask: torch.Tensor, aggregation: str) -> Optional[torch.Tensor]:
    """``[n_concepts]``: the carried aggregation over the window's positions; None when the window selects none
    (``no_scored_tokens``). An aggregation the kernel does not know raises: the registry admits only these.

    The positions are chosen on the HOST from ``mask`` (a request's window masks are host tensors,
    ``ProbeRequestContext.window_mask``) and gathered on the scores' device with ``index_select``, so the live path
    never waits on the card here: a device-side ``mask.any()`` or boolean index would each be a synchronising
    device-to-host read per window. Same positions, same order, as a boolean index.
    """
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"unknown window aggregation {aggregation!r}")
    index = torch.as_tensor(mask, dtype=torch.bool).cpu().nonzero(as_tuple=True)[0]
    if index.numel() == 0:
        return None
    return AGGREGATIONS[aggregation](scores.index_select(0, index.to(scores.device)))


def score_case(case: Mapping[str, Any], definition: Any, model_norm: Any = None) -> dict[str, Any]:
    """Score one golden-activation case on CPU, float32 (FR-047.4; the cases file of miWorkbench 051 FR-051.4 a).

    ``model_norm`` is the norm a model would offer; it is applied only when the definition applies one
    (``resolve_norm``), so ``/1`` scores raw lens logits whatever is offered.

    Returns ``{"per_position": [T, n_concepts] tensor, "windows": {name: [n_concepts] tensor or None}}``.
    """
    layers = [int(layer) for layer in case["layers"]]
    # The case carries the unembedding row of EVERY piece id it names (a multi-piece token included), keyed by id;
    # the token rule picks the piece, here as on the live path.
    piece_ids = sorted(int(t) for t in case["unembedding_rows"])
    compact = torch.tensor([case["unembedding_rows"][str(t)] for t in piece_ids], dtype=torch.float32)
    where = {t: i for i, t in enumerate(piece_ids)}
    concepts = [[where[int(t)] for t in ids] for ids in case["concept_token_ids"]]
    controls = [[where[int(t)] for t in ids] for ids in (case.get("control_token_ids") or [])]
    W_rows = unembedding_rows(compact, concepts, controls if definition.uses_controls else ())
    n_concepts = len(concepts)
    norm = resolve_norm(definition, model_norm)
    z_by_layer = []
    for layer in layers:
        h = torch.tensor(case["residuals"][str(layer)], dtype=torch.float32)
        J = torch.tensor(case["lens"][str(layer)], dtype=torch.float32)
        z_by_layer.append(layer_logits(J, h, norm, W_rows))
    scores = position_scores(z_by_layer, n_concepts, uses_controls=definition.uses_controls)
    windows = {
        name: window_score(scores, torch.tensor(mask, dtype=torch.bool), case["window_aggregation"])
        for name, mask in case["window_masks"].items()
    }
    return {"per_position": scores, "windows": windows}

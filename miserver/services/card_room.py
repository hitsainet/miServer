"""Room on one card: the arithmetic SAE attachment and J-Lens placement share (ENH-016 046, PD-046-T4; FTID §3.1).

Extracted unchanged from ``SAEService`` (``_card_room_mb``, ``_working_reserve_mb``, ``_kv_reserve_mb``,
``_refuse_without_room``), which keeps thin private wrappers so its call sites and tests stay as they were (M34).
One rule for every tenant of a card: what is added there plus the KV cache the load was admitted with plus a
request's working memory must fit in what torch can still allocate. Nothing here names a card size, count or
model (D11): the room is read from the card at the time of the call.

The loaded-model record is a PARAMETER (``current``), not read here, so a caller that patches its own module's
``LoadedModelState`` (the SAE tests do) keeps working; ``None`` reads the record here.
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch

from miserver.core.errors import InsufficientMemoryError

_MIB = 1024 * 1024
_UNSET: Any = object()


def card_room_mb(device: Any) -> int:
    """What torch can still allocate on `device`, in MiB: free memory plus blocks it has cached and not handed out.

    A finished generation's KV cache goes back to torch's caching allocator, not
    to the card, so the driver's free memory (mem_get_info, nvidia-smi) counts it
    as used while torch allocates from it first.
    """
    free_bytes = torch.cuda.mem_get_info(device)[0]
    try:
        cached = int(torch.cuda.memory_reserved(device)) - int(torch.cuda.memory_allocated(device))
    except Exception:  # noqa: BLE001 - an allocator that cannot say: free memory alone
        cached = 0
    return int((free_bytes + max(cached, 0)) / _MIB)


def _current(current: Any) -> Any:
    if current is not _UNSET:
        return current
    from miserver.ml.model_loader import LoadedModelState

    return LoadedModelState().current


def working_reserve_mb(model: Any, device: Any, current: Any = _UNSET) -> int:
    """The working memory the load's fit kept for a request on `device`, in MiB; 0 when it sized none.

    The per-card fit admits each card with room, beside the KV cache, for a request's
    prefill activations and the caching allocator's share (miserver/ml/working_memory.py).
    That room reads as free between requests, so anything placed there takes it and the
    next long request runs the card out of memory (hardware acceptance, 2026-09-14). The
    figures travel with the loaded model's placement (Placement.working_mb_by_device).
    """
    current = _current(current)
    if current is None or getattr(current, "model", None) is not model:
        return 0
    by_device = dict((getattr(current, "placement", None) or {}).get("working_mb_by_device") or {})
    label = f"cuda:{device}" if isinstance(device, int) and not isinstance(device, bool) else str(device)
    return int(by_device.get(label, 0))


def kv_reserve_mb(
    model: Any, device: Any, layer_device_fn: Callable[[Any, int], Any], current: Any = _UNSET
) -> tuple[int, Optional[int]]:
    """(MiB, tokens): the KV cache the model was admitted with, over its layers on `device`.

    The per-card fit accepted the load only with room on each card for its
    layers' cache at the admitted context (model_loader.admitted_context:
    TRANSFORMERS_MIN_CONTEXT, or the model's own limit if shorter). The cache
    is not allocated until generation, so that room still reads as free when
    something else is placed. (0, None) for a model whose cache cannot be sized —
    it was admitted by the 20% slack instead.
    """
    from miserver.core.config import settings
    from miserver.ml.model_loader import admitted_context, kv_bytes_for, kv_cache_spec

    config = getattr(model, "config", None)
    spec = None
    if config is not None:
        try:
            # At the precision the model was LOADED at: the fit admitted an FP32 model with a
            # 4-byte cache, and a 2-byte reserve here would let a tenant take half of that room.
            # Only the RECORD of this same model: the reserve belongs to the model it was
            # planned for (as `working_reserve_mb` already guards).
            record = _current(current)
            loaded_dtype = (
                record.dtype
                if record is not None and getattr(record, "model", None) is model
                else "bfloat16"
            )
            spec, _ = kv_cache_spec(config, kv_bytes=kv_bytes_for(loaded_dtype))
        except Exception:  # noqa: BLE001 - an odd config: no reserve, as for the slack
            spec = None
    if spec is None:
        return 0, None
    tokens = admitted_context(spec, int(settings.TRANSFORMERS_MIN_CONTEXT))
    target = str(device)
    on_card = []
    for index in range(spec.num_layers):
        try:
            here = str(layer_device_fn(model, index)) == target
        except Exception:  # noqa: BLE001 - a layer that cannot be placed is counted here
            here = True
        if here:
            on_card.append(index)
    return spec.mb(on_card, tokens), tokens


def gpu_uuid_of(device: Any) -> Optional[str]:
    """The normalised UUID of the card `device` names; None for the CPU or a card torch cannot describe (the
    placement module answers: no device choice is made outside it)."""
    from miserver.ml.gpu_placement import gpu_uuid_of_device

    return gpu_uuid_of_device(device)


def refuse_without_room(
    model: Any,
    device: Any,
    projected_mb: int,
    what: str,
    *,
    layer_device_fn: Optional[Callable[[Any, int], Any]] = None,
    current: Any = _UNSET,
    next_step: str = (
        "Detach an SAE or unmount a J-Lens lens on that card, lower TRANSFORMERS_MIN_CONTEXT and reload "
        "the model, or free memory on the card."
    ),
) -> None:
    """Refuse a placement whose bytes and the model's KV cache and working memory on that card do not all fit.

    Review round 5, 2026-09-14 (SAEs). Comparing a tenant with the card's free memory alone let it
    take the room the per-card fit had kept for the KV cache, and generation then ran out of memory at a
    context the load had accepted.

    Raises:
        InsufficientMemoryError: naming the card (and its UUID, `gpu_uuid`, None on the CPU), the projected
            MB, the KV reserve and its context, and what torch can still allocate there.
    """
    if layer_device_fn is None:
        from miserver.ml.layer_resolution import layer_device as layer_device_fn  # type: ignore[no-redef]
    room = card_room_mb(device)
    reserve, tokens = kv_reserve_mb(model, device, layer_device_fn, current)
    working = working_reserve_mb(model, device, current)
    if projected_mb + reserve + working <= room:
        return
    cache = (
        f" and the model's KV cache for {tokens} tokens over its layers there needs "
        f"{reserve} MB" if tokens else ""
    )
    activations = f", and a request's working memory there {working} MB" if working else ""
    raise InsufficientMemoryError(
        f"{what} needs ~{projected_mb} MB on {device}{cache}{activations}, but only {room} MB "
        f"is free there. {next_step}",
        details={
            "device": str(device),
            "gpu_uuid": gpu_uuid_of(device),
            "projected_mb": projected_mb,
            "kv_reserve_mb": reserve,
            "kv_context_tokens": tokens,
            "working_reserve_mb": working,
            "available_mb": room,
            "free_mb": room,
        },
    )

"""The stateless J-Lens readout, and SEMANTIC and ROUND_TRIP at mount (ENH-016 046 FR-046.19 to FR-046.21; FTDD §6.6,
FTID §3.3, §3.9).

``readout`` runs through ``InferenceService.run_model_work``: one admission slot, every SAE suppressed, in a worker
thread. Inside it the needed layers are placed under ``Owner("readout", <request id>)`` and released in ``finally``,
success or failure (M40); the residuals are captured by ``probe_arm_bridge.build_probe_forward`` (the probes' own
forward); the math is ``ml/jlens_lens.readout_math``. It never loads or swaps a model and stores nothing.

The answer is the upstream lens stream's wire format as miWorkbench's ``stream`` yields it (one ``meta`` and one
entry per position, ``results: [{type, top_tokens: [[...] per layer], top_probs}]``) plus the lens fields.

**Nothing leaves in a log.** The prompt, the token strings and the readout go only to the caller (FR-046.20): log
events carry the lens id, the SHA-256's first 12 characters, counts and a duration (IC-046-20).

**SEMANTIC and ROUND_TRIP** (``mount_checks``) read the semantic case for the resident model from the vendored
``docs/schemas/jlens-readout-cases.json`` (``semantic.per_model`` by repository id, else ``semantic.default``, never
the first case found; R9, R8-final). No case → both ``not_run``, which refuses the mount (M6). They run in ONE
``run_model_work`` call, on the verified host copy moved to each layer's card one matrix at a time (the lens is not
mounted yet, so nothing is placed).
"""

from __future__ import annotations

import json
import secrets
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch

from miserver.core.errors import (
    JLensLayerNotFittedError,
    JLensNotMountedError,
    JLensReadoutInputError,
)
from miserver.core.logging import get_logger
from miserver.ml import jlens_lens
from miserver.services import jlens_validation as jv

logger = get_logger("miserver.jlens")

#: The vendored readout cases (miWorkbench 051, `8a2101472`). Absent → no semantic case → `not_run`.
READOUT_CASES = Path(__file__).resolve().parents[2] / "docs" / "schemas" / "jlens-readout-cases.json"
_MIB = 1024 * 1024


def new_request_id() -> str:
    return "jr_" + secrets.token_hex(6)


def readout_cases(path: Path | None = None) -> dict[str, Any] | None:
    """The vendored cases file, read now; None when it is absent or unreadable (the mount then refuses `not_run`)."""
    target = READOUT_CASES if path is None else path
    try:
        return json.loads(Path(target).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


# --- the synchronous core (runs in the worker thread) ----------------------------------------------------------


class _Capture:
    """`context.observe(layer, hidden)` for `build_probe_forward`: keeps batch row 0 per layer, on its device."""

    def __init__(self) -> None:
        self.hidden: dict[int, torch.Tensor] = {}

    def observe(self, layer: int, hidden: torch.Tensor) -> None:
        h = hidden[0] if hidden.dim() == 3 else hidden
        self.hidden[int(layer)] = h.detach()


def capture(model: Any, ids: Sequence[int], layers: Sequence[int]) -> dict[int, torch.Tensor]:
    from miserver.services.probe_arm_bridge import build_probe_forward

    ctx = _Capture()
    build_probe_forward(model, layers)(torch.tensor([list(ids)], dtype=torch.long), ctx)
    return ctx.hidden


def _decoder(tokenizer: Any) -> Callable[[int], str]:
    cache: dict[int, str] = {}

    def decode(i: int) -> str:
        if i not in cache:
            cache[i] = tokenizer.decode([i])
        return cache[i]

    return decode


def compute(
    model: Any,
    tokenizer: Any,
    ids: Sequence[int],
    layers_by_type: dict[str, list[int]],
    top_n: int,
    matrices: Callable[[int], torch.Tensor],
) -> list[dict[str, Any]]:
    """The per-position entries of the wire format for `ids`."""
    norm = jlens_lens.final_norm(model)
    W_U = jlens_lens.unembedding(model)
    needed = sorted({x for layers in layers_by_type.values() for x in layers})
    hidden = capture(model, ids, needed)
    math = jlens_lens.readout_math(matrices, hidden, norm, W_U, top_n, layers_by_type)
    decode = _decoder(tokenizer)
    positions: list[dict[str, Any]] = []
    for p, token_id in enumerate(ids):
        results = []
        for kind, layers in layers_by_type.items():
            tokens, probs = [], []
            for layer in layers:
                top_ids, top_probs = math[kind][layer]
                tokens.append([decode(int(i)) for i in top_ids[p]])
                probs.append([float(x) for x in top_probs[p]])
            results.append({"type": kind, "top_tokens": tokens, "top_probs": probs})
        positions.append({"position": p, "token": decode(int(token_id)), "id": int(token_id),
                          "is_generated": False, "results": results})
    return positions


def encode(tokenizer: Any, text: str, add_special_tokens: bool) -> list[int]:
    """Raw text through THE encoding entry point (`prompt_encoding.encode_prompt`), the request's own
    `add_special_tokens`."""
    from miserver.services.prompt_encoding import encode_prompt

    out = encode_prompt(tokenizer, text, rendered_chat=False, add_special_tokens=add_special_tokens)
    return [int(i) for i in out["input_ids"]]


# --- the room check (IC-046-11) ---------------------------------------------------------------------------------


def working_projection(model: Any, positions: int, layers: Sequence[int], d_model: int,
                       extra_by_layer: Callable[[int], int] | None = None) -> dict[str, tuple[Any, int]]:
    """Bytes per card: `positions × layers_on_device × d_model × 4` (plus `extra_by_layer`), and on the unembedding's
    card one float32 row chunk of `W_U` with its `positions × rows` logits. No cell cap (D11)."""
    from miserver.ml.layer_resolution import layer_device

    by_device: dict[str, tuple[Any, int]] = {}

    def add(device: Any, nbytes: int) -> None:
        prev = by_device.get(str(device), (device, 0))
        by_device[str(device)] = (device, prev[1] + int(nbytes))

    for layer in layers:
        add(layer_device(model, layer), positions * d_model * 4 + (extra_by_layer(layer) if extra_by_layer else 0))
    W_U = jlens_lens.unembedding(model)
    rows = min(jlens_lens.CHUNK_ROWS, int(W_U.shape[0]))
    # One float32 row chunk of `W_U`, and the `[positions, rows]` float32 logits `top_n_softmax` holds for it with the
    # log-sum-exp's temporary of the same size (review 046 R1-4: the logits were not counted, so a long prompt passed
    # the check and then ran the card out of memory); plus the running top-n.
    add(W_U.device, rows * int(W_U.shape[1]) * 4 + 2 * positions * rows * 4 + positions * 4 * 64)
    return by_device


def refuse_without_working_room(model: Any, projection: dict[str, tuple[Any, int]], what: str) -> None:
    from miserver.services import card_room

    for device, nbytes in projection.values():
        if getattr(device, "type", str(device)) == "cpu" or str(device) == "cpu":
            continue
        card_room.refuse_without_room(model, device, int(nbytes / _MIB) + 1, what)


# --- the stateless readout (FR-046.19) --------------------------------------------------------------------------


def _layers_by_type(types: Sequence[str], layers: Sequence[int] | None, fitted: Sequence[int],
                    n_layers: int) -> dict[str, list[int]]:
    wanted = sorted({int(x) for x in layers}) if layers else sorted(int(x) for x in fitted)
    out_of_range = [x for x in wanted if x < 0 or x >= n_layers]
    if out_of_range:
        raise JLensReadoutInputError("A requested layer is outside the served model.",
                                     details={"layers": out_of_range, "n_layers": n_layers})
    out: dict[str, list[int]] = {}
    for kind in dict.fromkeys(types):
        if kind == "jacobian":
            unfitted = [x for x in wanted if x not in set(fitted)]
            if unfitted:
                raise JLensLayerNotFittedError("The lens has no matrix for these layers.",
                                               details={"layers": unfitted, "fitted": sorted(fitted)})
        out[kind] = list(wanted)
    return out


async def readout(session: Any, inference: Any, request: Any) -> dict[str, Any]:
    """FR-046.19. `request` carries `lens_id`, `text` or `token_ids`, `layers`, `top_n`, `types`,
    `add_special_tokens`."""
    from miserver.ml.layer_resolution import get_layer_count, text_hidden_size
    from miserver.services import jlens_mount, jlens_store

    row = await jlens_store.get_row(session, request.lens_id)
    lens = jlens_mount.require(row.id)
    loaded = jlens_mount.require_resident_for(row)
    model, tokenizer = loaded.model, loaded.tokenizer
    if (request.text is None) == (request.token_ids is None):
        raise JLensReadoutInputError("Give exactly one of text or token_ids.",
                                     details={"text": request.text is not None,
                                              "token_ids": request.token_ids is not None})
    if request.text is not None:
        ids = encode(tokenizer, request.text, request.add_special_tokens)
    else:
        ids = [int(i) for i in request.token_ids]
        vocab = int(jlens_lens.unembedding(model).shape[0])
        bad = [i for i in ids if i < 0 or i >= vocab]
        if bad:
            raise JLensReadoutInputError("A token id is outside the model's vocabulary.",
                                         details={"count": len(bad), "vocab_size": vocab})
    if not ids:
        raise JLensReadoutInputError("The input tokenizes to nothing.", details={"positions": 0})
    by_type = _layers_by_type(request.types, request.layers, lens.fitted, get_layer_count(model))
    if not await jlens_store.recheck(session, row):
        raise JLensNotMountedError("The lens file changed on disk; the lens was unmounted.",
                                   details={"lens_id": row.id, "reason": "lens_changed"})
    jlens_lens.final_norm(model)  # refused before a slot is taken
    d_model = int(text_hidden_size(getattr(model, "config", None)) or row.d_model or 0)
    needed = sorted({x for layers in by_type.values() for x in layers})
    refuse_without_working_room(model, working_projection(model, len(ids), needed, d_model),
                                "the J-Lens readout's working memory")
    request_id = new_request_id()
    owner = jlens_mount.Owner("readout", request_id)
    jac = by_type.get("jacobian", [])

    def work() -> list[dict[str, Any]]:
        try:
            placed = jlens_mount.place_layers(row.id, jac, owner) if jac else {}
            return compute(model, tokenizer, ids, by_type, request.top_n, lambda layer: placed[layer])
        finally:
            jlens_mount.release_layers(row.id, owner)

    started = time.monotonic()
    positions = await inference.run_model_work(work)
    logger.info("jlens_readout", lens_id=row.id, sha=(row.lens_sha256 or "")[:12], layers=len(needed),
                positions=len(ids), duration_ms=int((time.monotonic() - started) * 1000))
    return {
        "request_id": request_id,
        "meta": {"model": loaded.model_name, "types": list(by_type), "layers_by_type": by_type,
                 "top_n": int(request.top_n), "prompt_len": len(ids)},
        "positions": positions,
        "add_special_tokens": bool(request.add_special_tokens) if request.text is not None else None,
        **await lens_fields(session, row),
    }


async def lens_fields(session: Any, row: Any) -> dict[str, Any]:
    """The lens fields every readout answer carries (FR-046.19). `stale` is the stale rule read now
    (`jlens_stale.state_of`), not the row's flag: a readout is served on a stale lens, marked stale (PD-046-5)."""
    from miserver.services import jlens_gate, jlens_mount, jlens_stale

    mounted = jlens_mount.get(row.id)
    overrides = {}
    for use_class in ("watch", "intervene"):
        standing = await jlens_gate.standing_override(session, row.lens_sha256, use_class)
        overrides[use_class] = standing.id if standing is not None else None
    fact = (mounted.fact if mounted is not None else row.mount_fact) or {}
    stale, reason = jlens_stale.state_of(mounted) if mounted is not None else (bool(row.stale), row.stale_reason)
    return {
        "lens_id": row.id,
        "lens_sha256": row.lens_sha256,
        "lens_gate": (gate := jlens_gate.state(row)),
        "lens_gate_note": jlens_gate.note(gate),
        "ungated_override": overrides,
        "identity_check": (fact.get("identity_check") or {}).get("result"),
        "stale": bool(stale),
        "stale_reason": reason,
    }


# --- SEMANTIC and ROUND_TRIP at mount (FR-046.21) ---------------------------------------------------------------


def round_trip_prompt(acceptance: dict[str, Any] | None) -> tuple[str | None, str | None]:
    """ROUND_TRIP's own prompt (ENH-016 Phase 3): the first item of the acceptance rule's evaluation set, which is
    vendored and digest-checked; never the informational semantic case."""
    from miserver.services import jlens_acceptance

    name = str((acceptance or {}).get("set") or "multihop")
    items, _ = jlens_acceptance.load_set(name)
    if not items or not isinstance(items[0].get("prompt"), str):
        return None, None
    return items[0]["prompt"], f"eval:{name}:{items[0].get('name', 0)}"


def mount_checks(model: Any, tokenizer: Any, host: dict[int, torch.Tensor], case: dict[str, Any] | None,
                 *, model_name: str | None,
                 acceptance: dict[str, Any] | None = None) -> tuple[jv.Check, jv.Check, jv.Check]:
    """The three mount-time classes (ACCEPTANCE, SEMANTIC, ROUND_TRIP), in the caller's one `run_model_work` call.
    ACCEPTANCE and ROUND_TRIP decide; SEMANTIC is recorded only. Nothing is placed."""
    from miserver.services import jlens_acceptance
    from miserver.ml.layer_resolution import layer_device

    fitted = sorted(host)

    def matrices(layer: int) -> torch.Tensor:
        return host[layer].to(layer_device(model, layer))

    def read(text: str, layers: Sequence[int], top_n: int) -> dict[int, list[str]]:
        ids = encode(tokenizer, text, True)
        positions = compute(model, tokenizer, ids, {"jacobian": list(layers)}, top_n, matrices)
        last = positions[-1]["results"][0]
        return {int(layer): list(tokens) for layer, tokens in zip(layers, last["top_tokens"])}

    accepted = jlens_acceptance.check_acceptance(model, tokenizer, acceptance, fitted, matrices,
                                                 lambda text: encode(tokenizer, text, True), model_name=model_name)
    semantic = jv.check_semantic(read, case, fitted, model=model_name)
    semantic.detail = {**semantic.detail, "informational": True}
    prompt, label = round_trip_prompt(acceptance)
    if prompt is None:
        return accepted, semantic, jv.Check("ROUND_TRIP", "not_run", {"reason": "no_round_trip_prompt"},
                                            model=model_name)
    ids = encode(tokenizer, prompt, True)
    positions = round_trip_readout(model, tokenizer, ids, fitted, 8, matrices)
    rows = [tokens for entry in positions for result in entry["results"] for tokens in result["top_tokens"]]
    trip = jv.check_round_trip(rows, model=model_name)
    trip.case = label
    return accepted, semantic, trip


def round_trip_readout(model: Any, tokenizer: Any, ids: Sequence[int], fitted: Sequence[int], top_n: int,
                       matrices: Callable[[int], torch.Tensor]) -> list[dict[str, Any]]:
    """ROUND_TRIP's read of the lens through the readout path (a seam the empty-readout test replaces)."""
    return compute(model, tokenizer, ids, {"jacobian": list(fitted)}, top_n, matrices)

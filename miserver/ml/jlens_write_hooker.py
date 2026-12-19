"""The write hook a J-Lens intervention profile changes the served residual through (ENH-016 048, FTDD §6.5, FTID §3.6).

Invariants kept here, each held by a test in `tests/unit/ml/test_jlens_write_hooker.py`:

- **Out of place.** The hook clones the layer's output and writes into the clone. A read hook that ran first (probe
  hooks are prepended, `probe_hooker.py`) keeps the exact tensor it saw (FR-048.8, M3).
- **Every batch row.** The primitive runs on `hidden[..., sel, :]`, so every row of a batched pass is changed alike.
- **Positions.** `all | prompt | generated`, counted per layer per request through the ledger: `offset(layer)` is how
  many positions this layer has already seen in the request (the prefill, then one per decode step), `n_prompt` the
  prompt length set at dispatch.
- **Identity when it must not act.** Inert (the runtime's flag, set at deactivation), `SUPPRESS` (entered by
  `InferenceService._unsteered()` in the forward's own thread), the request's ledger suppressed (the explicit-unsteered
  branch), or this profile already failed in this request: the hook returns `None` and allocates nothing.
- **A failure is never a silent steer** (task 3.10, FTID §12). An exception inside the hook is caught, reported to the
  ledger (logged once per request with the profile id), and the hook returns its input untouched for the rest of the
  request. The ledger's snapshot then omits the profile and the result carries the failure.
- **Directions live on the layer's device** from install time (`layer_device`), float32; nothing is moved per call.
- Registered with `register_forward_hook(hook)` and **no** `prepend`, so read hooks see the pre-write residual.

Seam with the activation lane: the ledger is the activation lane's `JLensRequestLedger`
(`miserver/services/jlens_write_ledger.py`, FTID §11). This module needs only the `RequestLedger` protocol below; the
runtime is `miserver.services.jlens_runtime.JLensRuntime`.
"""

from __future__ import annotations

import contextlib
import dataclasses
import logging
import threading
from collections.abc import Iterator
from typing import Any, Protocol

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle

from miserver.ml.jlens_write_points import DEFAULT_SCOPE, SCOPES, write_modules
from miserver.ml.layer_resolution import get_layer, layer_device, reset_dynamo_for_hook_change
from miserver.services import jlens_primitives

logger = logging.getLogger(__name__)

POSITIONS: tuple[str, ...] = ("all", "prompt", "generated")


# ── SUPPRESS: per-thread, entered by InferenceService._unsteered() ─────────────────────────────────
class _Suppress(threading.local):
    depth: int = 0


_SUPPRESS = _Suppress()


@contextlib.contextmanager
def suppressed() -> Iterator[None]:
    """Every J-Lens write hook is identity for forwards run IN THIS THREAD while open (scoring, embeddings,
    `run_model_work`). Per thread, like `LoadedSAE.suppressed()`: enter it in the thread that runs the forward."""
    _SUPPRESS.depth += 1
    try:
        yield
    finally:
        _SUPPRESS.depth -= 1


def is_suppressed() -> bool:
    return _SUPPRESS.depth > 0


# ── the per-request ledger the hook reads and writes (owned by the activation lane) ────────────────
class RequestLedger(Protocol):
    n_prompt: int | None

    def suppressed(self) -> bool: ...

    def offset(self, layer: int) -> int: ...

    def advance(self, layer: int, n: int) -> None: ...

    def record(self, profile_id: str, layer: int, positions_changed: int) -> None: ...

    def fail(self, profile_id: str, layer: int, error: str) -> bool:
        """Record a hook failure; True the first time this profile fails in this request (log then)."""
        ...

    def failed(self, profile_id: str) -> bool: ...


def select_positions(scope: str, offset: int, length: int, n_prompt: int | None) -> slice:
    """The slice of this call's `length` positions the scope covers; `offset` positions came before in the request."""
    match scope:
        case "all":
            return slice(0, length)
        case "prompt" | "generated":
            if n_prompt is None:
                raise ValueError(f"positions={scope!r} needs the request's prompt length; none was set")
            cut = min(length, max(0, int(n_prompt) - offset))  # positions [0, cut) of this call are prompt
            return slice(0, cut) if scope == "prompt" else slice(cut, length)
        case _:
            raise ValueError(f"unknown positions scope {scope!r}")


def _hidden_of(output: Any) -> tuple[Tensor | None, bool]:
    if isinstance(output, Tensor):
        return output, False
    if isinstance(output, tuple) and output and isinstance(output[0], Tensor):
        return output[0], True
    return None, False


def _on_device(spec: jlens_primitives.PrimitiveSpec, device: torch.device) -> jlens_primitives.PrimitiveSpec:
    def mv(t: Tensor | None) -> Tensor | None:
        return None if t is None else t.detach().to(device=device, dtype=torch.float32)

    return dataclasses.replace(spec, u=mv(spec.u), a=mv(spec.a), b=mv(spec.b))


class _HandleGroup:
    """The write scope's two hook handles under one layer key: `.remove()` removes both."""

    def __init__(self, handles: list[RemovableHandle]) -> None:
        self.handles = handles

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


class JLensWriteHooker:
    """Installs and removes a profile's per-layer write hooks."""

    def install(
        self,
        model: nn.Module,
        layer: int,
        profile_id: str,
        spec: jlens_primitives.PrimitiveSpec,
        *,
        positions: str,
        ledger: RequestLedger,
        runtime: Any,
        scope: str = DEFAULT_SCOPE,
    ) -> Any:
        """Register the write hook(s) on `layer` and record the handle in the runtime under (profile_id, layer).

        `scope` `block_output` (the default): one hook on the block's output. `write`: one hook on each of the block's
        two write matrices (`jlens_write_points.write_modules`), sharing one position count, so a fold of the same
        primitive into those matrices serves the same output (2026-12-19)."""
        if positions not in POSITIONS:
            raise ValueError(f"unknown positions scope {positions!r}")
        if scope not in SCOPES:
            raise ValueError(f"unknown profile scope {scope!r}")
        placed = _on_device(spec, layer_device(model, layer))
        if scope == "write":
            targets = [m for _, m in write_modules(model, layer)]
        else:
            targets = [get_layer(model, layer)]
        # One forward of the block fires every target once. The position count advances (and the change is
        # recorded) when the LAST of them has fired, so each sees the same offset whatever order they run in.
        fired = [0]
        changed = [0]
        seen = [0]

        def finish(length: int, n: int) -> None:
            fired[0] += 1
            changed[0] = max(changed[0], n)
            seen[0] = max(seen[0], length)
            if fired[0] < len(targets):
                return
            if changed[0] > 0:
                ledger.record(profile_id, layer, changed[0])
            ledger.advance(layer, seen[0])
            fired[0] = changed[0] = seen[0] = 0

        def hook(_module: nn.Module, _inputs: Any, output: Any) -> Any:
            installed = runtime.get(profile_id)
            if installed is None or installed.inert or is_suppressed() or ledger.suppressed():
                return None
            hidden, is_tuple = _hidden_of(output)
            if hidden is None:
                if ledger.fail(profile_id, layer, "unrecognised_output"):
                    logger.error("jlens_hook_failed profile_id=%s layer=%s error=unrecognised_output", profile_id, layer)
                if len(targets) > 1:
                    finish(0, 0)
                return None
            length = int(hidden.shape[-2])
            if ledger.failed(profile_id):
                finish(length, 0)
                return None
            try:
                sel = select_positions(positions, ledger.offset(layer), length, ledger.n_prompt)
                n = sel.stop - sel.start
                if n <= 0:
                    finish(length, 0)
                    return None
                new = hidden.clone()
                new[..., sel, :] = jlens_primitives.apply(placed, hidden[..., sel, :])
            except Exception as exc:  # noqa: BLE001 - a hook must never break generation nor steer silently
                if ledger.fail(profile_id, layer, type(exc).__name__):
                    logger.error(
                        "jlens_hook_failed profile_id=%s layer=%s error=%s", profile_id, layer, type(exc).__name__
                    )
                finish(length, 0)
                return None
            finish(length, n)
            return (new, *output[1:]) if is_tuple else new

        handles = [t.register_forward_hook(hook) for t in targets]
        handle = handles[0] if len(handles) == 1 else _HandleGroup(handles)
        reset_dynamo_for_hook_change()
        installed = runtime.get(profile_id)
        if installed is not None:
            installed.handles[int(layer)] = handle
        logger.info("jlens_write_hook_installed profile_id=%s layer=%s positions=%s scope=%s hooks=%s",
                    profile_id, layer, positions, scope, len(handles))
        return handle

    def remove(self, profile_id: str, runtime: Any) -> int:
        """Remove every handle the runtime holds for `profile_id`; asserts none remain. Returns how many were removed."""
        installed = runtime.get(profile_id)
        if installed is None:
            return 0
        removed = 0
        for layer in list(installed.handles):
            installed.handles.pop(layer).remove()
            removed += 1
        assert not installed.handles, f"J-Lens handles remain for {profile_id}"
        if removed:
            reset_dynamo_for_hook_change()
        logger.info("jlens_write_hooks_removed profile_id=%s count=%s", profile_id, removed)
        return removed

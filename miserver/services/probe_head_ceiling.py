"""The probe-head ceiling, derived from the model (055 D-055-SIZE; suite D20, D36; FTDD §6.5a; IC-055-19, IC-055-20).

A v2 probe's definition bytes plus its weights file bytes may not exceed the ceiling. First that applies:

1. ``settings.PROBE_HEAD_MAX_BYTES`` is set → ``override``.
2. A downloaded model row with the definition's ``model.hf_id`` (the repo id) whose checkpoint stores weights → their
   exact bytes (``checkpoint_inspect.checkpoint_weights_bytes``: the safetensors headers' tensor data bytes, else the
   weight files' sizes; the LARGEST across that repo's rows, i.e. its quantization rows) → ``checkpoint``.
3. Only when no checkpoint bytes are known: the served model, when its row has that repo id and it recorded
   ``parameter_bytes > 0`` → ``served_model``.
4. Otherwise ``None`` (``PROBE_HEAD_CEILING_UNKNOWN`` at upload; the import answers ``ceiling: null``).

Never ``params_count`` times a guessed dtype width. The order is pinned by the vendored
``docs/schemas/probe-head-ceiling-cases.json`` (miWorkbench 069 owns it) through the pure ``resolve_ceiling``.
The resolver reads, never caches: a load, an unload or an override change is seen at the next call.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from miserver.core.config import settings

logger = logging.getLogger(__name__)

Source = Literal["override", "checkpoint", "served_model"]


@dataclass(frozen=True)
class Ceiling:
    """The resolved ceiling in bytes and where it came from (``source`` is what refusals and answers name)."""

    bytes: int
    source: Source

    def as_dict(self) -> dict[str, Any]:
        return {"bytes": self.bytes, "source": self.source}


def resolve_ceiling(override: int | None, checkpoint_bytes: int | None,
                    served_bytes: int | None) -> Ceiling | None:
    """The rule over three numbers (the shared case file's columns): override, else checkpoint, else served, else None.

    A zero or negative number counts as unknown (a loader that could not measure records 0)."""
    if override is not None:
        return Ceiling(int(override), "override")
    if checkpoint_bytes is not None and checkpoint_bytes > 0:
        return Ceiling(int(checkpoint_bytes), "checkpoint")
    if served_bytes is not None and served_bytes > 0:
        return Ceiling(int(served_bytes), "served_model")
    return None


# ── the facts, read live ──────────────────────────────────────────────────────


def _row_checkpoint_bytes(row: Any) -> int | None:
    """One model row's stored weight bytes, or None (no cache path, no weight file)."""
    from miserver.ml.checkpoint_inspect import checkpoint_weights_bytes
    from miserver.services.model_service import resolve_cache_path

    cache_path = getattr(row, "cache_path", None)
    if not cache_path:
        return None
    root = resolve_cache_path(cache_path)
    gguf_files = getattr(row, "gguf_files", None)
    if gguf_files:
        # A GGUF repo holds several quantizations side by side; this row stores only its own files.
        try:
            return sum((Path(root) / str(name)).stat().st_size for name in gguf_files) or None
        except OSError:
            return None
    return checkpoint_weights_bytes(root)


async def _downloaded_rows(session: Any, repo_id: str | None) -> list[Any]:
    """Downloaded model rows (every row with a cache path), narrowed to `repo_id` when given."""
    from sqlalchemy import select

    from miserver.db.models.model import Model

    stmt = select(Model).where(Model.cache_path.is_not(None))
    if repo_id is not None:
        stmt = stmt.where(Model.repo_id == repo_id)
    return list((await session.execute(stmt)).scalars().all())


async def checkpoint_bytes_for(session: Any, repo_id: str | None) -> int | None:
    """The largest stored weight bytes across `repo_id`'s downloaded rows, or None."""
    if not repo_id:
        return None
    rows = await _downloaded_rows(session, repo_id)
    sizes = [b for b in await asyncio.to_thread(lambda: [_row_checkpoint_bytes(r) for r in rows]) if b]
    return max(sizes) if sizes else None


def _served() -> Any:
    """The served `LoadedModel`, or None."""
    try:
        from miserver.api.dependencies import get_model_loader

        loader = get_model_loader()
        state = getattr(loader, "state", None)
        return getattr(state, "current", None) if getattr(loader, "is_loaded", False) else None
    except Exception:  # noqa: BLE001 — no loader means no served model
        return None


async def served_bytes_for(session: Any, repo_id: str | None) -> int | None:
    """The served model's `parameter_bytes` when its row's repo id is `repo_id` (None: any repo), else None."""
    current = _served()
    if current is None:
        return None
    measured = int(getattr(current, "parameter_bytes", 0) or 0)
    if measured <= 0:
        return None
    if repo_id is None:
        return measured
    from miserver.db.models.model import Model

    row = await session.get(Model, getattr(current, "model_id", None))
    served_repo = getattr(row, "repo_id", None) or getattr(current, "model_name", None)
    return measured if served_repo == repo_id else None


async def resolve(model_block: dict[str, Any] | None, session: Any) -> Ceiling | None:
    """The ceiling for a probe whose definition's `model` block is `model_block` (rule in the module docstring)."""
    override = settings.PROBE_HEAD_MAX_BYTES
    if override is not None:
        return resolve_ceiling(override, None, None)
    repo_id = (model_block or {}).get("hf_id") if isinstance(model_block, dict) else None
    checkpoint = await checkpoint_bytes_for(session, repo_id)
    served = None if checkpoint else await served_bytes_for(session, repo_id)
    return resolve_ceiling(None, checkpoint, served)


def definition_bound() -> int:
    """The most bytes a definition body may have before its kind is known (DEBT-055-a; 055 review F2).

    `PROBE_DEFINITION_MAX_BYTES`, never below `PROBE_MAX_IMPORT_BYTES`. Deliberately NOT the head ceiling: that is
    derived from a model's weights (gigabytes) and bounds the weights file only; a definition carries its weights by
    reference, so the only thing a model-sized bound would admit is a huge JSON body held in memory and parsed."""
    return max(int(settings.PROBE_DEFINITION_MAX_BYTES), int(settings.PROBE_MAX_IMPORT_BYTES))


async def for_served_model(session: Any) -> Ceiling | None:
    """The ceiling a probe on the SERVED model would get (the status answer's `head_ceiling`): the override when set,
    else `resolve` for the served model's repo id; None with no override and no model served."""
    if settings.PROBE_HEAD_MAX_BYTES is not None:
        return resolve_ceiling(settings.PROBE_HEAD_MAX_BYTES, None, None)
    current = _served()
    if current is None:
        return None
    from miserver.db.models.model import Model

    row = await session.get(Model, getattr(current, "model_id", None)) if session is not None else None
    repo_id = getattr(row, "repo_id", None) or getattr(current, "model_name", None)
    return await resolve({"hf_id": repo_id}, session)

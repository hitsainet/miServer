"""Probe weights files, content-addressed (055 FR-055.6, FR-055.7; FTID §3.8; FTDD §6.5).

Layout under ``settings.PROBE_HEADS_ROOT``: ``heads/<sha256>.safetensors`` (one file per digest, shared by every probe
that declares it) and ``.staging-<uuid>/`` while a file is being received. A file reaches ``heads/`` only after:
the byte count is exactly the declared one (stopped at once past it, or past the ceiling: never more than one chunk
beyond either is read), the SHA-256 is the declared one, and the header is the layout's (``check_header``, which
reads ``8 + header_len`` bytes and never the data). The staging directory is removed on every path, refusal or not.

``load_verified`` re-hashes before ``safetensors`` opens the file, so a file changed on disk is a refusal at arm time,
not a different detector under the same id. ``release`` deletes a file no ready probe references; ``startup`` sweeps
staging leftovers and unreferenced files. All writes run under one lock; disk I/O and hashing run in worker threads.

056 (amendment 2026-12-28): a steerable barrier's steer-parity sidecar (miWorkbench 070 D070-14) is stored here too,
beside the heads under its own digest, by the same ``receive`` (``file="steer_parity"`` names it in every refusal), and
is counted by ``probes.steer_parity_sha256`` wherever a head is counted by ``probes.head_sha256``: the same release on
delete and the same startup sweep.
"""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import logging
import os
import shutil
import struct
import uuid
from collections.abc import AsyncIterator
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from miserver.core import next_tools
from miserver.core.config import settings
from miserver.core.errors import (
    InsufficientStorageError,
    ProbeHeadShaMismatchError,
    ProbeHeadSizeMismatchError,
    ProbeHeadTensorMismatchError,
    ProbeHeadTooLargeError,
)
from miserver.ml.probe_weights_layout import Layout

logger = logging.getLogger(__name__)

HEADS_DIR = "heads"
STAGING_PREFIX = ".staging-"
_SHA_HEX = frozenset("0123456789abcdef")


@dataclass(frozen=True)
class Received:
    sha256: str
    bytes: int


def _declared(declared: Any) -> tuple[str, int]:
    """`(sha256, bytes)` of a `WeightsRef` or a mapping."""
    if isinstance(declared, dict):
        return str(declared["sha256"]), int(declared["bytes"])
    return str(declared.sha256), int(declared.bytes)


def _fsync(handle: Any) -> None:
    handle.flush()
    os.fsync(handle.fileno())


def _tensor_refusal(reason: str, message: str, *, next_tool: str | None = None, fix: str | None = None,
                    **details: Any) -> ProbeHeadTensorMismatchError:
    """`PROBE_HEAD_TENSOR_MISMATCH`; the class's hint (`export_probe_definition`) unless `next_tool` names the fix."""
    exc = ProbeHeadTensorMismatchError(
        message, details={"reason": reason, **details,
                          "fix": fix or "Re-export the weights file: its header must be the layout the definition "
                                        "declares."})
    if next_tool is not None:  # the caller's `next_tools` constant (both hint walkers read it at the call)
        exc.next_tool = next_tool
    return exc


def check_header(path: str | os.PathLike[str], layout: Layout) -> None:
    """Refuse (`PROBE_HEAD_TENSOR_MISMATCH`) a file whose safetensors header is not `layout` (IC-055-17).

    Reads the 8-byte length and the header only. Reasons: `header_length`, `names`, `dtype`, `shape`, `offsets`."""
    with open(path, "rb") as handle:
        head = handle.read(8)
        if len(head) != 8:
            raise _tensor_refusal("header_length", "the weights file is shorter than a safetensors header")
        (length,) = struct.unpack("<Q", head)
        if length > layout.header_bound:
            raise _tensor_refusal("header_length", f"the header is {length} bytes; at most {layout.header_bound}",
                                  header_length=length, header_bound=layout.header_bound)
        raw = handle.read(length)
    if len(raw) != length:
        raise _tensor_refusal("header_length", "the header is cut short", header_length=length)
    try:
        header = json.loads(raw)
    except ValueError:
        raise _tensor_refusal("header_length", "the header is not JSON") from None
    if not isinstance(header, dict):
        raise _tensor_refusal("header_length", "the header is not a JSON object")
    header.pop("__metadata__", None)
    want = {t.name: t for t in layout.tensors}
    if set(header) != set(want):
        raise _tensor_refusal("names", "the file's tensors are not the declared ones",
                              missing=sorted(set(want) - set(header))[:20],
                              unexpected=sorted(set(header) - set(want))[:20])
    spans: list[tuple[int, int, str]] = []
    for name, spec in want.items():
        entry = header[name]
        if not isinstance(entry, dict) or entry.get("dtype") != spec.dtype:
            raise _tensor_refusal("dtype", f"{name} is not {spec.dtype}", tensor=name,
                                  declared=entry.get("dtype") if isinstance(entry, dict) else None)
        if list(entry.get("shape") or []) != list(spec.shape):
            raise _tensor_refusal("shape", f"{name} has shape {entry.get('shape')}, expected {list(spec.shape)}",
                                  tensor=name, expected=list(spec.shape), found=entry.get("shape"))
        offsets = entry.get("data_offsets")
        if (not isinstance(offsets, list) or len(offsets) != 2
                or not all(isinstance(o, int) and not isinstance(o, bool) for o in offsets)
                or offsets[1] - offsets[0] != 4 * spec.numel):
            raise _tensor_refusal("offsets", f"{name}'s data offsets do not match its shape", tensor=name)
        spans.append((offsets[0], offsets[1], name))
    spans.sort()
    cursor = 0
    for start, end, name in spans:
        if start != cursor:
            raise _tensor_refusal("offsets", f"{name} does not start where the previous tensor ends", tensor=name)
        cursor = end
    if cursor != layout.data_bytes:
        raise _tensor_refusal("offsets", f"the tensors end at {cursor}, expected {layout.data_bytes}")


class ProbeHeadStore:
    """The content-addressed store under `root` (default `settings.PROBE_HEADS_ROOT`)."""

    def __init__(self, root: str | os.PathLike[str] | None = None) -> None:
        self._root = Path(root if root is not None else settings.PROBE_HEADS_ROOT)
        self._lock = asyncio.Lock()

    @property
    def root(self) -> Path:
        return self._root

    def path_for(self, sha256: str) -> Path:
        if len(sha256) != 64 or not set(sha256) <= _SHA_HEX:
            raise ValueError("not a SHA-256 hex digest")
        return self._root / HEADS_DIR / f"{sha256}.safetensors"

    def has(self, sha256: str | None) -> bool:
        try:
            return bool(sha256) and self.path_for(str(sha256)).is_file()
        except (ValueError, OSError):
            return False

    async def receive(self, chunks: AsyncIterator[bytes], *, declared: Any, layout: Layout,
                      ceiling: int, file: str = "weights") -> Received:
        """Stream `chunks` into the store (FTID §3.8). Raises the refusal; the staging copy never survives one.

        `file` names which of the probe's files this is (`weights`, or 056's `steer_parity`); a refusal of any file
        but the weights carries it as `details.file`."""
        sha, size = _declared(declared)
        async with self._lock:
            staging = self._root / f"{STAGING_PREFIX}{uuid.uuid4().hex}"
            await asyncio.to_thread(staging.mkdir, parents=True, exist_ok=False)
            target = staging / "weights.safetensors"
            digest = hashlib.sha256()
            count = 0
            try:
                out = await asyncio.to_thread(open, target, "wb")
                try:
                    async for chunk in chunks:
                        if not chunk:
                            continue
                        count += len(chunk)
                        if count > ceiling:
                            raise ProbeHeadTooLargeError(
                                f"the upload passed the ceiling of {ceiling} bytes",
                                details={"declared": size, "ceiling": ceiling, "measured_at_least": count,
                                         "setting": "PROBE_HEAD_MAX_BYTES"})
                        if count > size:
                            raise ProbeHeadSizeMismatchError(
                                f"the upload is longer than the declared {size} bytes",
                                details={"reason": "longer_than_declared", "declared": size,
                                         "measured_at_least": count})
                        digest.update(chunk)
                        try:
                            await asyncio.to_thread(out.write, chunk)
                        except OSError as exc:
                            if exc.errno == errno.ENOSPC:
                                free = shutil.disk_usage(self._root).free
                                raise InsufficientStorageError(
                                    "the probe store filled while receiving the weights",
                                    details={"need_bytes": size, "free_bytes": free,
                                             "written_bytes": count - len(chunk)},
                                    next_tool=next_tools.DELETE_PROBE) from exc
                            raise
                    await asyncio.to_thread(_fsync, out)
                finally:
                    await asyncio.to_thread(out.close)
                if count != size:
                    raise ProbeHeadSizeMismatchError(
                        f"the upload ended at {count} bytes; {size} were declared",
                        details={"reason": "shorter_than_declared", "declared": size, "measured": count})
                measured = digest.hexdigest()
                if measured != sha:
                    raise ProbeHeadShaMismatchError(
                        "the upload's SHA-256 is not the declared one",
                        details={"declared": sha, "measured": measured,
                                 "fix": "Upload the file the definition was exported with."})
                await asyncio.to_thread(check_header, target, layout)
                final = self.path_for(sha)
                await asyncio.to_thread(final.parent.mkdir, parents=True, exist_ok=True)
                if not final.exists():
                    await asyncio.to_thread(os.replace, target, final)
                logger.info("probe_head_stored file=%s sha=%s bytes=%s tensors=%s", file, sha, count,
                            len(layout.tensors))
                return Received(sha, count)
            except Exception as exc:
                logger.info("probe_head_refused file=%s reason=%s measured=%s", file,
                            getattr(exc, "code", type(exc).__name__), count)
                if file != "weights" and isinstance(getattr(exc, "details", None), dict):
                    exc.details.setdefault("file", file)
                raise
            finally:
                await asyncio.to_thread(shutil.rmtree, staging, True)

    async def receive_file(self, path: str | os.PathLike[str], *, declared: Any, layout: Layout,
                           ceiling: int, file: str = "weights") -> Received:
        """`receive` over a file on disk (the Hub download), read in `PROBE_HEAD_UPLOAD_CHUNK` pieces."""
        chunk_size = int(settings.PROBE_HEAD_UPLOAD_CHUNK)

        async def chunks() -> AsyncIterator[bytes]:
            handle = await asyncio.to_thread(open, path, "rb")
            try:
                while True:
                    block = await asyncio.to_thread(handle.read, chunk_size)
                    if not block:
                        return
                    yield block
            finally:
                handle.close()

        return await self.receive(chunks(), declared=declared, layout=layout, ceiling=ceiling, file=file)

    def _rehash(self, path: Path) -> str:
        digest = hashlib.sha256()
        chunk_size = int(settings.PROBE_HEAD_UPLOAD_CHUNK)
        with open(path, "rb") as handle:
            while block := handle.read(chunk_size):
                digest.update(block)
        return digest.hexdigest()

    def load_verified_sync(self, sha256: str, *, label: str = "weights file") -> dict[str, Any]:
        """The file's tensors (float32, CPU), after re-hashing it (FR-055.7). Refuses `missing` and `sha256`.
        Blocking: async callers use `load_verified`. `label` names the file in the refusal (056: the steer-parity
        sidecar)."""
        path = self.path_for(sha256)
        if not path.is_file():
            raise _tensor_refusal("missing", f"the probe's {label} is not in the store", sha256=sha256,
                                  next_tool=next_tools.UPLOAD_PROBE_WEIGHTS,
                                  fix="Upload the file again (miWorkbench streams the one it built).")
        measured = self._rehash(path)
        if measured != sha256:
            # 055 11.1: the bytes at a content address that is not theirs serve no probe, and while they stay `has()`
            # answers True, so the upload this refusal names would answer "ready" without reading a byte. Removed,
            # the next upload stores the declared file again.
            path.unlink(missing_ok=True)
            logger.warning("probe_head_corrupt_removed file=%s sha=%s measured=%s", label, sha256, measured)
            raise _tensor_refusal("sha256", f"the stored {label} no longer hashes to its digest",
                                  declared=sha256, measured=measured, removed=True,
                                  next_tool=next_tools.UPLOAD_PROBE_WEIGHTS,
                                  fix="Upload the file again (miWorkbench streams the one it built).")
        from safetensors.torch import load_file

        return load_file(str(path))

    async def load_verified(self, sha256: str, *, label: str = "weights file") -> dict[str, Any]:
        """`load_verified_sync` off the event loop."""
        return await asyncio.to_thread(lambda: self.load_verified_sync(sha256, label=label))

    async def _referenced(self, sha256: str, session: Any = None) -> int:
        """Ready probes naming `sha256` as their head OR as their steer-parity sidecar (056)."""
        from sqlalchemy import and_, func, or_, select

        from miserver.db.models.probe import Probe

        stmt = (select(func.count()).select_from(Probe)
                .where(or_(and_(Probe.head_sha256 == sha256, Probe.head_state == "ready"),
                           and_(Probe.steer_parity_sha256 == sha256, Probe.steer_parity_state == "ready"))))
        if session is not None:
            return int((await session.execute(stmt)).scalar_one())
        from miserver.db import base as db_base

        async with db_base.async_session_factory() as own:
            return int((await own.execute(stmt)).scalar_one())

    async def release(self, sha256: str | None, session: Any = None) -> bool:
        """Delete `sha256`'s file when no ready probe references it. True when a file was removed."""
        if not sha256 or not self.has(sha256):
            return False
        async with self._lock:
            if await self._referenced(sha256, session):
                return False
            await asyncio.to_thread(self.path_for(sha256).unlink, True)
            logger.info("probe_head_released sha=%s", sha256)
            return True

    async def referenced_digests(self) -> set[str]:
        from sqlalchemy import select

        from miserver.db import base as db_base
        from miserver.db.models.probe import Probe

        async with db_base.async_session_factory() as session:
            rows = await session.execute(select(Probe.head_sha256).where(Probe.head_sha256.is_not(None)))
            heads = {r for (r,) in rows if r}
            # 056: a steer-parity sidecar is kept on the same rule as the head it travels with.
            rows = await session.execute(
                select(Probe.steer_parity_sha256).where(Probe.steer_parity_sha256.is_not(None)))
            return heads | {r for (r,) in rows if r}

    async def startup(self) -> dict[str, int]:
        """Sweep staging leftovers and files no probe references (any state: an awaiting row keeps nothing, but a
        file whose row still names it is kept). Logs and returns the counts."""
        staging = removed = 0
        try:
            referenced = await self.referenced_digests()
        except Exception:  # noqa: BLE001 — no database: sweep staging only, keep every head
            logger.warning("probe_head_startup_no_database", exc_info=True)
            referenced = None
        async with self._lock:
            if self._root.is_dir():
                for entry in self._root.iterdir():
                    if entry.name.startswith(STAGING_PREFIX):
                        await asyncio.to_thread(shutil.rmtree, entry, True)
                        staging += 1
            heads = self._root / HEADS_DIR
            if referenced is not None and heads.is_dir():
                for entry in heads.iterdir():
                    if entry.suffix == ".safetensors" and entry.stem not in referenced:
                        await asyncio.to_thread(entry.unlink, True)
                        removed += 1
        logger.info("probe_head_startup staging_removed=%s unreferenced_removed=%s", staging, removed)
        return {"staging_removed": staging, "unreferenced_removed": removed}


@lru_cache(maxsize=1)
def get_probe_head_store() -> ProbeHeadStore:
    """The process's store (one root, one lock)."""
    return ProbeHeadStore()


async def probe_head_startup() -> dict[str, int]:
    """`main.lifespan`'s call (beside `jlens_startup`)."""
    return await get_probe_head_store().startup()

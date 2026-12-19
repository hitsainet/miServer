"""The J-Lens store: import, managed files, safe loading, re-checks (ENH-016 046 FR-046.3 to FR-046.7; FTID §3.2).

**Untrusted bytes.** A lens is a ``torch.save`` file from outside miServer. It is read ONCE into a buffer; the SHA-256
is taken of that buffer and the load is from that buffer (the bytes checked are the bytes loaded; M2); the archive's
declared uncompressed size is bounded by the model's own dimensions before any member is read (M3); a non-zip
legacy pickle is refused; the load is ``weights_only=True`` (M1). This module holds the only ``torch.load`` in
``miserver/`` (``tests/unit/test_torch_load_is_weights_only.py``).

**Managed root** (PD-046-T3). Every lens lives at ``<JLENS_ROOT>/lenses/<sha256>/`` with its ``config.yaml``; a local
import is read only from under the root (symlinks resolved); an import is staged in ``lenses/.staging-<uuid>/`` and
renamed into place after every check passed; a failure leaves nothing in ``lenses/``.

**Sources.** ``hub`` (repo, revision, path in repo: the commit is resolved FIRST and the download names it, IC-046-14),
``local`` (a path under the root) and ``handoff`` (a miWorkbench handoff: its publication drives a Hub import whose
file must equal ``lens.publication.shipped_lens_sha256``, FR-046.5; R1). Hub and handoff imports run as a background
task; ``wait_for_import`` lets a caller (or a test) await one.

**Re-checks** (FR-046.7, PD-046-1). ``recheck_file`` compares the file's stat with the row; a change hashes the file
again; a different digest is a CHANGED LENS: the validation is voided (``no_verdict``), both standing overrides end
(``lens_changed``), the lens-changed callbacks fire, then the lens is unmounted.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import os
import pickle
import secrets
import shutil
import uuid
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import torch
import yaml
from sqlalchemy import select, update

from miserver.core.config import settings
from miserver.core.errors import (
    JLensImportSourceError,
    JLensNotFoundError,
    JLensPathOutsideRootError,
    JLensSha256MismatchError,
    JLensUnsafeFileError,
    JLensValidationFailedError,
)
from miserver.core.logging import get_logger
from miserver.db.models.jlens_lens import JLensLens, JLensOverride
from miserver.services import jlens_validation as jv

logger = get_logger("miserver.jlens")

LENSES = "lenses"
HUB_CACHE = "hub_cache"
INCOMING = "incoming"
STAGING_PREFIX = ".staging-"


#: miWorkbench's band report beside a lens (`jlens_band_service.BAND_REPORT_FILENAME`).
BAND_REPORT_FILENAME = "band-report.json"


def root() -> Path:
    return Path(settings.JLENS_ROOT)


def ensure_dirs() -> None:
    """Create `lenses/`, `hub_cache/` and `incoming/` under the root (IC-046-19). Startup calls it."""
    for name in (LENSES, HUB_CACHE, INCOMING):
        (root() / name).mkdir(parents=True, exist_ok=True)


def new_lens_id() -> str:
    return "jl_" + secrets.token_hex(6)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def lens_dir(sha256: str) -> Path:
    return root() / LENSES / sha256


def lens_file(row: Any) -> Path:
    return lens_dir(row.lens_sha256) / f"{row.slug}_jacobian_lens.pt"


# --- safe loading ---------------------------------------------------------------------------------------------


@dataclass
class Loaded:
    payload: Any
    sha256: str
    size: int


def load_verified(
    path: Path, expected_sha256: Optional[str] = None, *, bound: int
) -> Loaded:
    """Read once, hash the buffer, bound the declared size, load weights-only FROM THE BUFFER (FTID §3.2)."""
    buf = Path(path).read_bytes()
    sha = hashlib.sha256(buf).hexdigest()
    if expected_sha256 is not None and sha != expected_sha256:
        raise JLensSha256MismatchError(
            "The lens file's SHA-256 is not the one named; nothing was loaded.",
            details={"expected": expected_sha256, "actual": sha},
        )
    try:
        zf = zipfile.ZipFile(io.BytesIO(buf))
    except zipfile.BadZipFile:
        raise JLensUnsafeFileError(
            "The lens file is a legacy pickle, not a weights-only archive; it was not loaded.",
            details={"reason": "legacy_pickle_format"},
        ) from None
    declared = sum(info.file_size for info in zf.infolist())
    # Two bounds, both before any member is read (review 046 R1-2): the model's dimensions, and the archive's own
    # length. `bound` comes from the sender's `config.yaml`, which can claim any model; `torch.save` STORES its
    # members, so a lens never declares more bytes than the archive carries, whatever its config says.
    if declared > bound or declared > len(buf):
        raise JLensUnsafeFileError(
            "The lens archive declares more bytes than a lens of this model can hold; nothing was decompressed.",
            details={"reason": "expansion", "declared": declared, "bound": bound, "archive_bytes": len(buf)},
        )
    try:
        payload = torch.load(io.BytesIO(buf), weights_only=True, map_location="cpu")
    except (pickle.UnpicklingError, RuntimeError, AttributeError, ValueError) as exc:
        raise JLensUnsafeFileError(
            "The lens file needs more than tensors and plain values to load; it was refused, nothing in it ran.",
            details={"reason": "weights_only_refused", "error_type": type(exc).__name__},
        ) from None
    return Loaded(payload=payload, sha256=sha, size=len(buf))


def read_config(directory: Path) -> dict[str, Any]:
    try:
        data = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8")) or {}
    except Exception:  # noqa: BLE001 - an unreadable config is a STRUCTURAL failure below
        data = {}
    return data if isinstance(data, dict) else {}


def _int(value: Any) -> Optional[int]:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _resident_dims() -> tuple[Optional[int], Optional[int]]:
    """(d_model, n_layers) of the resident model, when one is loaded (a hint when config.yaml lacks them)."""
    try:
        from miserver.ml.layer_resolution import text_depth, text_hidden_size
        from miserver.ml.model_loader import LoadedModelState

        current = LoadedModelState().current
        config = getattr(getattr(current, "model", None), "config", None)
        if config is None:
            return None, None
        return text_hidden_size(config), text_depth(config)
    except Exception:  # noqa: BLE001
        return None, None


def _fail(check: jv.Check) -> JLensValidationFailedError:
    return JLensValidationFailedError(
        f"The lens failed {check.name} validation: {check.detail.get('reason', 'see details')}.",
        details={"class": check.name, "detail": check.detail},
    )


@dataclass
class Ingested:
    sha256: str
    slug: str
    config: dict[str, Any]
    d_model: int
    n_layers: Optional[int]
    n_vocab: Optional[int]
    fitted: list[int]
    file_dtype: str
    size: int
    mtime_ns: int
    validation: dict[str, Any]


def ingest_directory(src: Path, expected_sha256: Optional[str] = None) -> Ingested:
    """Stage `src`'s lens and config, run the import checks on the staged bytes, rename into the managed store.

    Raises the refusal on any failure; the staging directory is removed in `finally` either way.
    """
    naming, slug, src_file = jv.check_naming(src)
    if naming.status != "pass":
        raise _fail(naming)
    assert slug is not None and src_file is not None
    lenses = root() / LENSES
    lenses.mkdir(parents=True, exist_ok=True)
    staging = lenses / f"{STAGING_PREFIX}{uuid.uuid4().hex}"
    try:
        staging.mkdir()
        shutil.copyfile(src_file, staging / src_file.name)
        shutil.copyfile(src / "config.yaml", staging / "config.yaml")
        # ENH-016 B2: miWorkbench's band report travels beside the artifact; kept with the lens so the intervention
        # budget and default swap layers come from the lens's own workspace band (jlens_profile_service.workspace_band).
        band_src = src / BAND_REPORT_FILENAME
        if band_src.is_file():
            shutil.copyfile(band_src, staging / BAND_REPORT_FILENAME)
        config = read_config(staging)
        # ENH-018 049 (FR-049.19): the same aggregation check as the mount step, at import.
        from miserver.services.jlens_mount import recipe_aggregation

        recipe_aggregation(config)
        res_d, res_n = _resident_dims()
        d_model = _int(config.get("d_model")) or res_d
        n_layers = _int(config.get("n_layers")) or res_n
        if not d_model:
            raise _fail(jv.Check("STRUCTURAL", "fail", {"reason": "d_model_unknown"}))
        elem = jv.element_bytes(config.get("dtype"))
        # Before the load: the bound over the MODEL's layers (the most any lens of it may hold).
        loaded = load_verified(
            staging / src_file.name, expected_sha256,
            bound=jv.envelope_bound(d_model, n_layers or 1, elem),
        )
        structural, layers = jv.check_structural(loaded.payload, d_model, n_layers)
        if structural.status != "pass":
            raise _fail(structural)
        # After the load: the bound over the FITTED layers.
        envelope = jv.check_envelope(loaded.size, d_model, len(layers), elem)
        if envelope.status != "pass":
            raise _fail(envelope)
        first = next(iter(layers.values()))
        validation = jv.empty_report()
        for check in (structural, naming, envelope):
            validation[check.name] = check.to_json()
        final = lens_dir(loaded.sha256)
        if not final.exists():
            os.replace(staging, final)
        elif (staging / BAND_REPORT_FILENAME).is_file():
            # the same lens bytes re-imported with a band report beside them: the newer report replaces the old
            shutil.copyfile(staging / BAND_REPORT_FILENAME, final / BAND_REPORT_FILENAME)
        stat = (final / src_file.name).stat()
        return Ingested(
            sha256=loaded.sha256, slug=slug, config=config, d_model=d_model, n_layers=n_layers,
            n_vocab=_int(config.get("n_vocab")), fitted=sorted(layers),
            file_dtype=str(getattr(first, "dtype", "")).replace("torch.", ""), size=loaded.size,
            mtime_ns=stat.st_mtime_ns, validation=validation,
        )
    finally:
        shutil.rmtree(staging, ignore_errors=True)


# --- import ---------------------------------------------------------------------------------------------------

_TASKS: dict[str, asyncio.Task] = {}


def _apply(row: JLensLens, ing: Ingested) -> None:
    row.lens_sha256 = ing.sha256
    row.slug = ing.slug
    row.model_id = str(ing.config.get("model")) if ing.config.get("model") is not None else None
    row.d_model, row.n_layers, row.n_vocab = ing.d_model, ing.n_layers, ing.n_vocab
    row.fitted_layers = ing.fitted
    row.file_dtype = ing.file_dtype
    row.size_bytes, row.file_mtime_ns = ing.size, ing.mtime_ns
    row.validation = ing.validation
    row.import_status = "imported"
    row.import_error = None
    row.file_changed = False
    if row.identity is None and isinstance(ing.config.get("weights_identity"), dict):
        row.identity = ing.config["weights_identity"]


async def _existing_by_sha(session: Any, sha: str) -> Optional[JLensLens]:
    return (await session.execute(select(JLensLens).where(JLensLens.lens_sha256 == sha))).scalar_one_or_none()


async def import_lens(session: Any, *, hub: Optional[dict[str, Any]] = None, local_path: Optional[str] = None,
                      handoff: Optional[dict[str, Any]] = None) -> JLensLens:
    """Import from exactly one source (FR-046.3). Local: synchronous. Hub and handoff: a row `importing` now and a
    background task (`wait_for_import`). One import per SHA-256 (IC-046-9)."""
    given = [name for name, v in (("hub", hub), ("local_path", local_path), ("handoff", handoff)) if v]
    if len(given) != 1:
        raise JLensImportSourceError(
            "An import names exactly one source: hub, local_path or handoff.", details={"given": given}
        )
    if local_path:
        return await _import_local(session, local_path)
    if handoff:
        return await _start_handoff_import(session, handoff)
    return await _start_hub_import(session, hub or {})


async def _import_local(session: Any, local_path: str) -> JLensLens:
    base = root().resolve()
    try:
        resolved = Path(local_path).resolve(strict=True)
    except (OSError, RuntimeError):
        raise JLensPathOutsideRootError(
            "The local path does not exist under JLENS_ROOT.", details={"local_path": local_path}
        ) from None
    if not resolved.is_relative_to(base):
        raise JLensPathOutsideRootError(
            "A local import is read only from under JLENS_ROOT (symlinks resolved).",
            details={"local_path": local_path},
        )
    src = resolved if resolved.is_dir() else resolved.parent
    ing = await asyncio.to_thread(ingest_directory, src, None)
    existing = await _existing_by_sha(session, ing.sha256)
    if existing is not None:
        return existing
    row = JLensLens(id=new_lens_id(), source="local", import_status="importing")
    _apply(row, ing)
    session.add(row)
    await session.commit()
    logger.info("jlens_imported", lens_id=row.id, sha=ing.sha256[:12], source="local", layers=len(ing.fitted))
    return row


async def _start_hub_import(session: Any, hub: dict[str, Any]) -> JLensLens:
    repo_id, path_in_repo = hub.get("repo_id"), hub.get("path_in_repo")
    revision = hub.get("revision") or "main"
    if not repo_id or not path_in_repo:
        raise JLensImportSourceError("A Hub import names repo_id and path_in_repo.", details={"hub": sorted(hub)})
    inflight = (await session.execute(select(JLensLens).where(
        JLensLens.import_status == "importing", JLensLens.repo_id == repo_id,
        JLensLens.requested_revision == revision, JLensLens.path_in_repo == path_in_repo,
    ))).scalars().first()
    if inflight is not None:
        return inflight
    row = JLensLens(id=new_lens_id(), source="hub", import_status="importing", repo_id=repo_id,
                    requested_revision=revision, path_in_repo=path_in_repo)
    session.add(row)
    await session.commit()
    _spawn_import(row.id, repo_id, revision, path_in_repo, None, None)
    return row


async def _start_handoff_import(session: Any, document: dict[str, Any]) -> JLensLens:
    from pydantic import ValidationError

    from miserver.api.schemas.jlens_handoff import JLensHandoff

    try:
        handoff = JLensHandoff.model_validate(document)
    except ValidationError as exc:
        raise JLensValidationFailedError(
            "The handoff document is not a valid miworkbench.jlens-handoff/v1.",
            details={"class": "HANDOFF", "errors": [e.get("msg") for e in exc.errors()][:10]},
        ) from None
    pub = handoff.lens.publication
    existing = await _existing_by_sha(session, pub.shipped_lens_sha256)
    if existing is not None:
        # THE FILE IS ALREADY HERE (a Hub or local import of the same bytes, or an earlier handoff): the handoff's facts
        # go onto that row, never dropped. Before 2026-12-18 the row was answered unchanged, so a lens imported from
        # the Hub and then handed off kept no gate, override, local digest or slug, and its uses read it as ungated.
        if carry_handoff_facts(existing, handoff_facts(handoff)):
            await session.commit()
            logger.info("jlens_handoff_facts_attached", lens_id=existing.id, source=existing.source)
        return existing
    row = JLensLens(
        id=new_lens_id(), source="handoff", import_status="importing", repo_id=pub.repo,
        requested_revision=pub.revision, path_in_repo=pub.path_in_repo, **handoff_facts(handoff),
    )
    session.add(row)
    await session.commit()
    # FR-046.5 (R1): the received file must be the SHIPPED bytes, never compared with the local digest (M41).
    _spawn_import(row.id, pub.repo, pub.revision, pub.path_in_repo, pub.shipped_lens_sha256, None)
    return row


#: The facts a handoff carries about a lens beyond its bytes (the row's columns), all from miWorkbench.
HANDOFF_FACT_COLUMNS = ("workbench_lens_sha256", "identity", "gate", "workbench_override", "slug")


def handoff_facts(handoff: Any) -> dict[str, Any]:
    """A handoff's facts as row columns: the local digest the gate binds, the weights identity, the gate record, the
    miWorkbench override and the slug."""
    return {"workbench_lens_sha256": handoff.lens.lens_sha256, "identity": handoff.weights_identity,
            "gate": handoff.gate, "workbench_override": handoff.override, "slug": handoff.lens.slug}


def _identity_digest(value: Any) -> str:
    """A short digest of a weights identity for logs: two identities can be told apart without printing either."""
    import json

    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()[:16]


def carry_handoff_facts(row: JLensLens, facts: dict[str, Any]) -> bool:
    """Put a handoff's facts on the row that holds its bytes; True when anything changed. The latest handoff of a
    file is miWorkbench's current word on it (a newer gate replaces an older one); a fact the handoff does not carry
    (null identity or override) leaves the row's own.

    The weights identity is never overwritten (review F5, 2026-12-18): it says which weights the FILE was fitted on,
    so a handoff naming another one disagrees with the file, not with an older handoff. The row keeps its identity,
    the import answer carries `identity_conflict` {kept, offered}, and the log names both by digest only."""
    changed = False
    for column in HANDOFF_FACT_COLUMNS:
        value = facts.get(column)
        if value is None and column in ("identity", "workbench_override"):
            continue
        current = getattr(row, column)
        if column == "identity" and current is not None and current != value:
            row.identity_conflict = {"kept": current, "offered": value}  # transient: the answer only, not a column
            logger.warning("jlens_handoff_identity_conflict", lens_id=row.id, kept=_identity_digest(current),
                           offered=_identity_digest(value))
            continue
        if current != value:
            setattr(row, column, value)
            changed = True
    return changed


def _spawn_import(lens_id: str, repo_id: str, revision: str, path_in_repo: str, expected: Optional[str],
                  token: Optional[str]) -> None:
    task = asyncio.get_running_loop().create_task(
        _run_hub_import(lens_id, repo_id, revision, path_in_repo, expected)
    )
    _TASKS[lens_id] = task
    task.add_done_callback(lambda _t: _TASKS.pop(lens_id, None))


async def wait_for_import(lens_id: str) -> None:
    task = _TASKS.get(lens_id)
    if task is not None:
        await asyncio.shield(task)


def hub_fetch(repo_id: str, revision: str, path_in_repo: str) -> tuple[Path, str]:
    """Resolve the commit first, then download that commit's `path_in_repo` (IC-046-14). Returns (dir, commit)."""
    from huggingface_hub import HfApi, snapshot_download

    from miserver.core.hf_credentials import hub_token

    # `hub_token`, never a bare resolve: None would let huggingface_hub fall back to an ambient login token
    # (review 046 R1-14); False sends none.
    token = hub_token(None)
    commit = HfApi().model_info(repo_id, revision=revision, token=token).sha
    snap = snapshot_download(
        repo_id=repo_id, revision=commit, cache_dir=str(root() / HUB_CACHE),
        allow_patterns=[f"{path_in_repo.rstrip('/')}/*"], token=token,
    )
    return Path(snap) / path_in_repo, str(commit)


async def _run_hub_import(lens_id: str, repo_id: str, revision: str, path_in_repo: str,
                          expected: Optional[str]) -> None:
    from miserver.db import base

    try:
        src, commit = await asyncio.to_thread(hub_fetch, repo_id, revision, path_in_repo)
        ing = await asyncio.to_thread(ingest_directory, src, expected)
        async with base.async_session_factory() as session:
            row = await session.get(JLensLens, lens_id)
            if row is None:
                return
            other = await _existing_by_sha(session, ing.sha256)
            if other is not None and other.id != lens_id:
                # A HANDOFF THAT LOST THE RACE to an import of the same bytes still delivers its facts to the row
                # that won (2026-12-18), as `_start_handoff_import` does when the bytes were there first.
                if row.source == "handoff":
                    carry_handoff_facts(other, {c: getattr(row, c) for c in HANDOFF_FACT_COLUMNS})
                row.import_status = "failed"
                row.import_error = {"code": "JLENS_DUPLICATE", "message": "This file is already imported.",
                                    "details": {"lens_id": other.id}}
            else:
                _apply(row, ing)
                row.resolved_revision, row.revision_source = commit, "hub_model_info"
            await session.commit()
        logger.info("jlens_imported", lens_id=lens_id, sha=ing.sha256[:12], source="hub", layers=len(ing.fitted))
    except Exception as exc:  # noqa: BLE001 - recorded on the row, never lost
        code = getattr(exc, "code", "JLENS_IMPORT_FAILED")
        logger.warning("jlens_import_failed", lens_id=lens_id, code=code)
        try:
            async with base.async_session_factory() as session:
                row = await session.get(JLensLens, lens_id)
                if row is not None:
                    row.import_status = "failed"
                    row.import_error = {
                        "code": code,
                        "message": getattr(exc, "message", "The import failed.") if hasattr(exc, "code")
                        else "The import failed.",
                        "details": getattr(exc, "details", {}),
                    }
                    await session.commit()
        except Exception:  # noqa: BLE001
            logger.error("jlens_import_failure_unrecorded", lens_id=lens_id, exc_info=True)


async def get_row(session: Any, lens_id: str) -> JLensLens:
    row = await session.get(JLensLens, lens_id)
    if row is None:
        raise JLensNotFoundError("No J-Lens lens has this id.", details={"lens_id": lens_id})
    return row


# --- re-checks ------------------------------------------------------------------------------------------------


def file_unchanged(sha256: str, slug: str, size: int, mtime_ns: int) -> tuple[bool, Optional[tuple[int, int]]]:
    """(unchanged, new stat when the bytes are the same but the stat moved). Stat first; a full hash only on change."""
    path = lens_dir(sha256) / f"{slug}_jacobian_lens.pt"
    try:
        st = path.stat()
    except OSError:
        return False, None
    if (st.st_size, st.st_mtime_ns) == (size, mtime_ns):
        return True, None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest == sha256:
        return True, (st.st_size, st.st_mtime_ns)
    return False, None


async def recheck(session: Any, row: JLensLens) -> bool:
    """True when the file is the imported bytes. A changed file runs `on_file_changed` and answers False."""
    if row.import_status != "imported" or not row.lens_sha256:
        return True
    if row.file_changed:
        return False
    same, moved = await asyncio.to_thread(
        file_unchanged, row.lens_sha256, row.slug, int(row.size_bytes or 0), int(row.file_mtime_ns or 0)
    )
    if same:
        if moved is not None:
            row.size_bytes, row.file_mtime_ns = moved
            await session.commit()
        return True
    await on_file_changed(session, row)
    return False


async def on_file_changed(session: Any, row: JLensLens) -> None:
    """FR-046.7: void every verdict, end both standing overrides (`lens_changed`), commit; then the lens-changed
    callbacks and the operator-path unmount (`jlens_mount.lens_changed`)."""
    await persist_file_changed(session, row.id, row.lens_sha256)
    logger.warning("jlens_file_changed", lens_id=row.id, sha=(row.lens_sha256 or "")[:12])
    from miserver.services import jlens_mount

    await jlens_mount.lens_changed(row.id)


async def persist_file_changed(session: Any, lens_id: str, sha256: Optional[str]) -> None:
    row = await session.get(JLensLens, lens_id)
    if row is None:
        return
    row.file_changed = True
    row.validation = {
        name: {**(entry or {}), "status": "no_verdict"}
        for name, entry in (row.validation or jv.empty_report()).items()
    }
    await session.execute(
        update(JLensOverride)
        .where(JLensOverride.lens_sha256 == sha256, JLensOverride.ended_at.is_(None))
        .values(ended_at=_now(), ended_reason="lens_changed")
    )
    await session.commit()


async def delete_files(sha256: str) -> None:
    await asyncio.to_thread(shutil.rmtree, lens_dir(sha256), True)


def jlens_startup() -> None:
    """Startup (IC-046-19): create the root's three directories, give the mount registry the event loop worker
    threads hand row writes to, and import the J-Lens services whose module bodies register their callbacks (the
    stale rule's base-replaced registration, FTID §3.7). Never raises: an unwritable root is logged and every J-Lens
    route then refuses on its own."""
    import asyncio

    from miserver.services import jlens_mount, jlens_stale  # noqa: F401 - jlens_stale registers at import

    try:
        ensure_dirs()
    except OSError:
        logger.error("jlens_root_unavailable", root=str(root()), exc_info=True)
    try:
        jlens_mount.bind_loop(asyncio.get_running_loop())
    except RuntimeError:
        pass

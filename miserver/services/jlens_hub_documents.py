"""Profiles and watchlists from the Hugging Face Hub (2026-12-18, Hub profiles; miWorkbench publishes them).

miWorkbench uploads a handoff's intervention profiles and watchlist entries next to the lens it published:

    <path_in_repo>/documents-index.json        miworkbench.jlens-hub-documents/v1
    <path_in_repo>/profiles/<profile_id>.json  one miworkbench.jlens-intervention-profile/v1 document
    <path_in_repo>/watchlists/<name>.json      one handoff watchlist entry, {document, scoring}

The index lists each file with its SHA-256 and the shipped lens digest it binds to. An import here:

1. resolves the revision to a commit FIRST and reads index and file at that commit (as a lens import does);
2. refuses a file the index does not list (`JLENS_HUB_INDEX_INVALID`) and bytes that are not the listed digest
   (`JLENS_SHA256_MISMATCH`);
3. refuses a document whose lens is not one miServer holds, imported and finished (`JLENS_HUB_LENS_NOT_HELD`);
4. hands the document to the ordinary import (`jlens_profile_service.import_`, `jlens_watch_registry.import_entry`),
   which keeps every one of its own refusals. Nothing is activated or armed.

The Hub credential is `hub_token(None)` (the stored token, then `HF_TOKEN`, else anonymous), as for a lens import.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from pathlib import Path
from typing import Any, Optional

from sqlalchemy import select

from miserver.core.errors import (
    JLensHubIndexInvalidError,
    JLensHubLensNotHeldError,
    JLensImportSourceError,
    JLensSha256MismatchError,
)

INDEX_FILE = "documents-index.json"
INDEX_KIND = "miworkbench.jlens-hub-documents/v1"
#: A listed file: one folder (`profiles` or `watchlists`) and a plain JSON file name; never `..` or a deeper path.
FILE_RE = re.compile(r"^(profiles|watchlists)/[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.json$")
KIND_OF_FOLDER = {"profiles": "profile", "watchlists": "watchlist"}
SHA_RE = re.compile(r"^[0-9a-f]{64}$")
#: A profile carries one d_model vector per direction; 64 MiB bounds any model this suite serves many times over.
MAX_DOCUMENT_BYTES = 64 * 1024 * 1024


def _clean_path(path_in_repo: str) -> str:
    path = (path_in_repo or "").strip().strip("/")
    if not path or ".." in path.split("/"):
        raise JLensImportSourceError("A Hub document import names repo_id and the lens's path_in_repo.",
                                     details={"path_in_repo": path_in_repo})
    return path


def resolve_commit(repo_id: str, revision: Optional[str]) -> str:
    from huggingface_hub import HfApi

    from miserver.core.hf_credentials import hub_token

    return str(HfApi().model_info(repo_id, revision=revision or "main", token=hub_token(None)).sha)


def download(repo_id: str, commit: str, filename: str) -> bytes:
    """The bytes of one file at a pinned commit, bounded before they are read."""
    from huggingface_hub import hf_hub_download

    from miserver.core.hf_credentials import hub_token
    from miserver.services.jlens_store import HUB_CACHE, root

    from huggingface_hub import HfApi

    infos = HfApi().get_paths_info(repo_id, [filename], revision=commit, token=hub_token(None))
    size = next((getattr(i, "size", None) for i in infos), None)
    if size is None:
        raise JLensHubIndexInvalidError("The Hub file is not there.", details={"reason": "missing", "file": filename})
    if size > MAX_DOCUMENT_BYTES:
        # Refused BEFORE a byte is fetched: the routes are not gated, so a listed multi-GB file must not fill the disk.
        raise JLensHubIndexInvalidError("The Hub file is larger than a profile or watchlist can be.",
                                        details={"reason": "too_large", "file": filename, "bytes": size})
    local = Path(hf_hub_download(repo_id=repo_id, filename=filename, revision=commit,
                                 cache_dir=str(root() / HUB_CACHE), token=hub_token(None)))
    return local.read_bytes()


def _hub_call(fn: Any, *args: Any, file: Optional[str] = None) -> Any:
    """One Hub call; a Hub or network failure becomes `JLENS_HUB_INDEX_INVALID` naming the class only (its text can
    carry URLs and response bodies)."""
    try:
        return fn(*args)
    except JLensHubIndexInvalidError:
        raise
    except Exception as exc:  # noqa: BLE001 - every Hub miss is one refusal; the class name says which
        raise JLensHubIndexInvalidError("The Hub could not be read at this repository, path or revision.",
                                        details={"reason": "hub_unreachable", "file": file,
                                                 "error": type(exc).__name__}) from None


def parse_index(raw: bytes) -> dict[str, Any]:
    """The index, checked: its kind, its lens digest and every entry's file, kind and digests."""
    try:
        index = json.loads(raw)
    except ValueError:
        raise JLensHubIndexInvalidError("The Hub index is not JSON.", details={"reason": "not_json"}) from None
    if not isinstance(index, dict) or index.get("kind") != INDEX_KIND:
        raise JLensHubIndexInvalidError(f"The Hub index is not a {INDEX_KIND} document.",
                                        details={"reason": "kind", "kind": (index or {}).get("kind")
                                                 if isinstance(index, dict) else None})
    lens = index.get("lens")
    lens_sha = lens.get("shipped_lens_sha256") if isinstance(lens, dict) else None
    if not isinstance(lens_sha, str) or not SHA_RE.match(lens_sha):
        raise JLensHubIndexInvalidError("The Hub index names no shipped lens digest.",
                                        details={"reason": "lens_sha256"})
    documents = index.get("documents")
    if not isinstance(documents, list):
        raise JLensHubIndexInvalidError("The Hub index lists no documents.", details={"reason": "documents"})
    for i, entry in enumerate(documents):
        ok = (isinstance(entry, dict) and isinstance(entry.get("file"), str) and FILE_RE.match(entry["file"])
              and entry.get("kind") == KIND_OF_FOLDER[entry["file"].split("/", 1)[0]]
              and isinstance(entry.get("sha256"), str) and SHA_RE.match(entry["sha256"])
              and entry.get("lens_sha256") == lens_sha)
        if not ok:
            raise JLensHubIndexInvalidError("A Hub index entry is malformed or binds another lens.",
                                            details={"reason": "entry", "index": i})
    return index


async def held_lens(session: Any, lens_sha256: str) -> Any:
    from miserver.db.models.jlens_lens import JLensLens

    return (await session.execute(select(JLensLens).where(
        JLensLens.lens_sha256 == lens_sha256, JLensLens.import_status == "imported"))).scalars().first()


async def read_index(session: Any, repo_id: str, path_in_repo: str, revision: Optional[str] = None
                     ) -> dict[str, Any]:
    """The index at a pinned commit, each entry marked `lens_held` (whether an import would pass step 3)."""
    path = _clean_path(path_in_repo)
    commit = await asyncio.to_thread(_hub_call, resolve_commit, repo_id, revision)
    try:
        raw = await asyncio.to_thread(download, repo_id, commit, f"{path}/{INDEX_FILE}")
    except JLensHubIndexInvalidError:
        raise
    except Exception as exc:  # noqa: BLE001 - every Hub miss is one refusal; the class name says which
        raise JLensHubIndexInvalidError("The path holds no readable documents index.",
                                        details={"reason": "missing", "file": f"{path}/{INDEX_FILE}",
                                                 "error": type(exc).__name__}) from None
    index = parse_index(raw)
    lens_sha = index["lens"]["shipped_lens_sha256"]
    held = await held_lens(session, lens_sha)
    return {"repo_id": repo_id, "path_in_repo": path, "revision": commit, "lens_sha256": lens_sha,
            "lens_held": held is not None, "lens_id": held.id if held is not None else None,
            "documents": [{k: e.get(k) for k in ("file", "kind", "id", "name", "sha256", "lens_sha256",
                                                    "handoff_id")} for e in index["documents"]]}


def _document_lens_sha(kind: str, document: Any) -> Optional[str]:
    if not isinstance(document, dict):
        return None
    lens = document.get("lens") if kind == "profile" else ((document.get("scoring") or {}).get("lens"))
    return (lens or {}).get("shipped_lens_sha256") if isinstance(lens, dict) else None


async def import_document(session: Any, *, repo_id: str, path_in_repo: str, file: str,
                          revision: Optional[str] = None, on_conflict: str = "rename") -> dict[str, Any]:
    """Import one listed file. Answers `{kind, file, sha256, revision, lens_id, profile_row | watchlist_row}`."""
    if not isinstance(file, str) or not FILE_RE.match(file):
        raise JLensHubIndexInvalidError("Name a listed file: profiles/<name>.json or watchlists/<name>.json.",
                                        details={"reason": "file", "file": file})
    listing = await read_index(session, repo_id, path_in_repo, revision)
    entry = next((e for e in listing["documents"] if e["file"] == file), None)
    if entry is None:
        raise JLensHubIndexInvalidError("The index does not list this file.",
                                        details={"reason": "not_listed", "file": file})
    raw = await asyncio.to_thread(_hub_call, download, repo_id, listing["revision"],
                                  f"{listing['path_in_repo']}/{file}", file=file)
    actual = hashlib.sha256(raw).hexdigest()
    if actual != entry["sha256"]:
        raise JLensSha256MismatchError("The Hub file is not the bytes its index lists.",
                                       details={"expected": entry["sha256"], "actual": actual, "file": file})
    try:
        document = json.loads(raw)
    except ValueError:
        raise JLensHubIndexInvalidError("The listed file is not JSON.", details={"reason": "not_json",
                                                                                "file": file}) from None
    lens_sha = listing["lens_sha256"]
    if _document_lens_sha(entry["kind"], document) != lens_sha:
        raise JLensHubIndexInvalidError("The document binds another lens than its index.",
                                        details={"reason": "lens_disagrees", "file": file})
    if not listing["lens_held"]:
        raise JLensHubLensNotHeldError(
            "The document binds a lens miServer does not hold; import the lens first.",
            details={"lens_sha256": lens_sha, "repo_id": repo_id, "path_in_repo": listing["path_in_repo"]})
    answer: dict[str, Any] = {"kind": entry["kind"], "file": file, "sha256": actual,
                              "revision": listing["revision"], "lens_id": listing["lens_id"]}
    if entry["kind"] == "profile":
        from miserver.services import jlens_profile_service

        answer["row"] = await jlens_profile_service.import_(session, document)
    else:
        from miserver.services import jlens_watch_registry

        answer["row"] = await jlens_watch_registry.import_entry(session, document, raw_bytes=len(raw),
                                                                on_conflict=on_conflict)
    return answer

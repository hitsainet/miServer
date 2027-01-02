"""
Hugging Face cluster-pack consumption (Feature 8, consume-only).

Browses repos tagged with the community convention
(`mistudio-cluster-definition`), lists their definitions (manifest.jsonl
preferred, loose *.cluster.json fallback), and fetches single definition
files with the server's Hub credential (`hub_token()`, Feature 34: the saved
token, else HF_TOKEN, else anonymous). All Hub calls run in a thread, behind a DEDICATED
cluster-hub circuit breaker (user-typed repo ids must never block model/SAE
downloads), with a bounded short-TTL listing cache.
"""

import asyncio
import json
import os
import time
from typing import Any

import structlog
from huggingface_hub import HfApi, hf_hub_download
from huggingface_hub.utils import (
    EntryNotFoundError,
    GatedRepoError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from miserver.api.schemas.cluster import (
    MAX_IMPORT_BYTES,
    ClusterDefinitionV1,
    HubDefinitionRef,
    HubRepoInfo,
)
from miserver.core.config import settings
from miserver.core.errors import MiServerError, ValidationError
from miserver.core.hf_credentials import credential_tag, hub_token
from miserver.core.resilience import (
    CircuitBreaker,
    CircuitBreakerConfig,
    CircuitOpenError,
)

_NOT_FOUND_ERRORS = (
    RepositoryNotFoundError,
    EntryNotFoundError,
    RevisionNotFoundError,
    GatedRepoError,
)


def hub_not_found_message(what: str, repo_id: str, error: Exception) -> str:
    """What a not-found answer means. The Hub answers the same for a repo that does not exist and for a private or
    gated one the token cannot read, so a refusal at the REPO names the token too (2026-12-30: a rejected token
    read as "Definition not found")."""
    if isinstance(error, RepositoryNotFoundError):
        return (f"{what}: the repo {repo_id} does not exist, or it is private or gated and miServer's Hugging Face "
                f"token cannot read it. Check the token on miServer's Settings page")
    return what


# Dedicated breaker: hub BROWSE failures must never open the shared
# huggingface circuit and block model/SAE downloads (review find). Not-found
# errors are EXCLUDED from failure counting at the breaker itself (round-2
# find: converting them in the caller was too late — the breaker had already
# recorded the failure), so typos genuinely don't count as service failures.
cluster_hub_circuit = CircuitBreaker(
    name="cluster_hub",
    config=CircuitBreakerConfig(
        failure_threshold=3,
        recovery_timeout=60.0,
        success_threshold=1,
        excluded_exceptions=_NOT_FOUND_ERRORS,
    ),
)

logger = structlog.get_logger()


class HubUnavailableError(MiServerError):
    """Hub temporarily unreachable (circuit open or network failure)."""

    code = "HUB_UNAVAILABLE"
    status_code = 503


MAX_SEARCH_LIMIT = 50
MAX_LISTED_DEFINITIONS = 200
DEFINITION_SUFFIX = ".cluster.json"
MANIFEST_NAME = "manifest.jsonl"


# Every Hub call here carries `hub_token()` (Feature 34): the token saved in Settings, else
# HF_TOKEN, else `False` (anonymous). These used to pass nothing or `token=None` ("anonymous —
# public packs only"), but `None` is not anonymous to huggingface_hub: it looks a token up itself
# from HF_TOKEN unfiltered. Now one rule decides, and a private pack repo the server's token can
# read is browsable.


#: The frozen discovery tags (DR-06) and the twin miWorkbench adds beside each from its P6.
_HUB_TAG_TWINS: dict[str, str] = {
    "mistudio-probe-definition": "miworkbench-probe-definition",
    "mistudio-cluster-definition": "miworkbench-cluster-definition",
    "mistudio-circuit-definition": "miworkbench-circuit-definition",
}
_HUB_TAG_TWINS.update({new: old for old, new in list(_HUB_TAG_TWINS.items())})


def hub_tag_twin(tag: str) -> str | None:
    """The other spelling of a discovery tag (040 FR-040.42): the frozen tag of a kind (DR-06) and
    its `miworkbench-<kind>-definition` twin name the same kind of pack. Published packs carry the
    first; miWorkbench adds the second from its P6. Any other tag (an operator's own) has no twin."""
    return _HUB_TAG_TWINS.get(tag)


@cluster_hub_circuit
def _list_models_sync(tag: str, query: str | None, base_model: str | None, limit: int):
    api = HfApi()
    filters = [tag]
    if base_model:
        filters.append(f"base_model:{base_model}")
    return list(api.list_models(filter=filters, search=query, limit=limit, token=hub_token()))


@cluster_hub_circuit
def _list_repo_files_sync(repo_id: str, revision: str | None) -> list[str]:
    api = HfApi()
    return list(api.list_repo_files(repo_id, revision=revision, token=hub_token()))


@cluster_hub_circuit
def _download_file_sync(repo_id: str, filename: str, revision: str | None,
                        cache_dir: str) -> str:
    return hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        revision=revision,
        cache_dir=cache_dir,
        token=hub_token(),
    )


@cluster_hub_circuit
def _paths_info_sync(repo_id: str, paths: list[str], revision: str | None) -> list[Any]:
    """055 FTASKS 3.7: each path's size and LFS SHA-256 from the Hub, before any download."""
    api = HfApi()
    return list(api.get_paths_info(repo_id, paths, revision=revision, token=hub_token()))


class ClusterHubService:
    """Read-only Hub access for cluster packs, with the server credential (`hub_token()`).

    ⚠ PARAMETERISED BY SUBCLASS SINCE 2026-09-27 (Feature 024 task 3.2). The browse, TTL cache,
    circuit breaker and manifest-first listing are identical for every miWorkbench artifact kind;
    only the tag, the filename suffix, the cache directory and the contract model differ. Those
    four are class attributes so `ProbeHubService` can reuse the rest rather than copy it — a
    second copy of the breaker and cache logic is a second thing to fix when either is wrong.

    The defaults below preserve the cluster behaviour exactly.
    """

    #: The `settings` attribute holding this kind's Hub tag.
    HUB_TAG_SETTING: str = "CLUSTER_HUB_TAG"
    #: The `settings` attribute holding this kind's listing-cache TTL, read at every freshness
    #: check (Feature 35: changeable while the server runs).
    TTL_SETTING: str = "CLUSTER_HUB_CACHE_TTL_S"
    #: Only files with this suffix may be imported.
    DEFINITION_SUFFIX: str = ".cluster.json"
    #: Sub-directory of SAE_CACHE_DIR for downloaded definitions.
    CACHE_SUBDIR: str = "clusters"
    #: The pydantic contract this kind validates against.
    DEFINITION_MODEL: Any = ClusterDefinitionV1
    #: Human name for error messages.
    ARTIFACT_NAME: str = "cluster"
    #: ENH-018 049: a steering document kind is read or refused by version before the v1 mirror; None skips it.
    VERSIONED_KIND: str | None = "mistudio.cluster-definition"

    def __init__(self, cache_ttl_s: int | None = None) -> None:
        # An explicit TTL (tests) is fixed; otherwise the setting is read at each check, never
        # captured here: this service is a process-wide singleton (`api/dependencies.py`), so a
        # value captured once ignored every later change until a restart.
        self._explicit_ttl = cache_ttl_s
        self._cache: dict[str, tuple[float, Any]] = {}
        self._cache_dir = os.path.join(settings.SAE_CACHE_DIR, self.CACHE_SUBDIR)

    @property
    def _ttl(self) -> float:
        if self._explicit_ttl is not None:
            return self._explicit_ttl
        return getattr(settings, self.TTL_SETTING)

    @property
    def hub_tag(self) -> str:
        return getattr(settings, self.HUB_TAG_SETTING)

    @property
    def hub_tags(self) -> tuple[str, ...]:
        """The tags one search asks for: the configured tag, then its twin (040 FR-040.42)."""
        twin = hub_tag_twin(self.hub_tag)
        return (self.hub_tag,) + ((twin,) if twin else ())

    # ── Browse ───────────────────────────────────────────────────────────

    async def search(
        self,
        query: str | None = None,
        base_model: str | None = None,
        limit: int = 30,
    ) -> list[HubRepoInfo]:
        """List repos carrying this kind's tag or its twin (040 FR-040.42): one Hub call per tag,
        merged by repo id in first-seen order (the configured tag first), each repo once, cut at
        `limit`. The old tag is always asked for."""
        limit = max(1, min(int(limit), MAX_SEARCH_LIMIT))
        tags = self.hub_tags
        key = f"search:{tags}:{query}:{base_model}:{limit}"
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        merged: dict[str, Any] = {}
        try:
            for tag in tags:
                for model in await asyncio.to_thread(
                        _list_models_sync, tag, query, base_model, limit):
                    merged.setdefault(model.id, model)
        except CircuitOpenError as e:
            raise HubUnavailableError(
                "Hugging Face is temporarily unreachable — retry shortly",
                details={"circuit": "cluster_hub"},
            ) from e
        models = list(merged.values())[:limit]
        result = [
            HubRepoInfo(
                repo_id=m.id,
                likes=getattr(m, "likes", 0) or 0,
                downloads=getattr(m, "downloads", 0) or 0,
                last_modified=getattr(m, "last_modified", None),
                tags=list(getattr(m, "tags", []) or []),
            )
            for m in models
        ]
        self._cache_put(key, result)
        return result

    async def list_definitions(
        self, repo_id: str, revision: str | None = None
    ) -> list[HubDefinitionRef]:
        """
        List a repo's definitions. Prefers manifest.jsonl (one JSON object per
        line: {file, name, member_count, base_model}); falls back to listing
        loose *.cluster.json files (capped).
        """
        key = f"defs:{repo_id}:{revision}"
        cached = self._cache_get(key)
        if cached is not None:
            return cached

        try:
            files = await asyncio.to_thread(_list_repo_files_sync, repo_id, revision)
        except CircuitOpenError as e:
            raise HubUnavailableError(
                "Hugging Face is temporarily unreachable — retry shortly",
                details={"circuit": "cluster_hub"},
            ) from e
        except _NOT_FOUND_ERRORS as e:
            raise ValidationError(
                hub_not_found_message(f"Hub repo not found or not accessible: {repo_id}", repo_id, e),
                details={"repo_id": repo_id, "reason": type(e).__name__},
            ) from e

        refs: list[HubDefinitionRef]
        if MANIFEST_NAME in files:
            refs = await self._parse_manifest(repo_id, revision)
        else:
            refs = [
                HubDefinitionRef(file=f)
                for f in files
                if f.endswith(self.DEFINITION_SUFFIX)
            ][:MAX_LISTED_DEFINITIONS]

        self._cache_put(key, refs)
        return refs

    def max_definition_bytes(self) -> int:
        """The largest definition file this kind imports from the Hub (055 FTASKS 3.7: a hook; clusters keep 1 MB)."""
        return MAX_IMPORT_BYTES

    async def fetch_definition(
        self, repo_id: str, filename: str, revision: str | None = None, *, max_bytes: int | None = None
    ) -> tuple[ClusterDefinitionV1, dict[str, Any], dict[str, Any]]:
        """
        Download and validate ONE definition file.

        Returns (definition, raw_payload, hub_ref). The raw payload travels to
        storage so unknown additive fields survive re-export (lossless
        contract), exactly like file imports.
        """
        if not filename.endswith(self.DEFINITION_SUFFIX):
            raise ValidationError(
                f"Only {self.DEFINITION_SUFFIX} files can be imported from the Hub",
                details={"filename": filename},
            )
        if ".." in filename or filename.startswith("/"):
            raise ValidationError(
                "Invalid filename", details={"filename": filename}
            )

        try:
            path = await asyncio.to_thread(
                _download_file_sync, repo_id, filename, revision, self._cache_dir
            )
        except CircuitOpenError as e:
            raise HubUnavailableError(
                "Hugging Face is temporarily unreachable — retry shortly",
                details={"circuit": "cluster_hub"},
            ) from e
        except _NOT_FOUND_ERRORS as e:
            raise ValidationError(
                hub_not_found_message(f"Definition not found on the Hub: {repo_id}/{filename}", repo_id, e),
                details={"repo_id": repo_id, "filename": filename,
                         "reason": type(e).__name__},
            ) from e
        size = os.path.getsize(path)
        limit = self.max_definition_bytes() if max_bytes is None else int(max_bytes)
        if size > limit:
            raise ValidationError(
                f"Definition file exceeds {limit} bytes",
                details={"filename": filename, "size": size},
            )
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if self.VERSIONED_KIND is not None:
            from miserver.core.document_versions import check_document, v1_view

            check_document(payload, expect_kind=self.VERSIONED_KIND)
            definition = self.DEFINITION_MODEL.model_validate(v1_view(payload))
        else:
            definition = self.definition_model(payload).model_validate(payload)
        hub_ref = {"repo_id": repo_id, "revision": revision or "main",
                   "path": filename}
        logger.info("cluster_hub_fetched", repo_id=repo_id, filename=filename)
        return definition, payload, hub_ref

    def definition_model(self, payload: Any) -> Any:
        """The mirror that reads `payload` (055 2.4: a subclass may choose per kind; default `DEFINITION_MODEL`)."""
        return self.DEFINITION_MODEL

    # ── Internals ────────────────────────────────────────────────────────

    async def _parse_manifest(
        self, repo_id: str, revision: str | None
    ) -> list[HubDefinitionRef]:
        path = await asyncio.to_thread(
            _download_file_sync, repo_id, MANIFEST_NAME, revision, self._cache_dir
        )
        refs: list[HubDefinitionRef] = []
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                    if (isinstance(row, dict)
                            and isinstance(row.get("file"), str)
                            and row["file"].endswith(self.DEFINITION_SUFFIX)):
                        refs.append(HubDefinitionRef(
                            file=row["file"],
                            name=row.get("name"),
                            member_count=row.get("member_count"),
                            base_model=row.get("base_model"),
                        ))
                except (json.JSONDecodeError, TypeError):
                    continue  # skip malformed manifest lines, keep the rest
                if len(refs) >= MAX_LISTED_DEFINITIONS:
                    break
        return refs

    @staticmethod
    def _scoped(key: str) -> str:
        """``key`` scoped to the credential in force: a listing made with one token (which may
        include private repos) is never served after the token changes or is cleared."""
        return f"{credential_tag(hub_token())}:{key}"

    def _cache_get(self, key: str) -> Any | None:
        key = self._scoped(key)
        hit = self._cache.get(key)
        if hit and (time.monotonic() - hit[0]) < self._ttl:
            return hit[1]
        return None

    MAX_CACHE_ENTRIES = 64

    def _cache_put(self, key: str, value: Any) -> None:
        key = self._scoped(key)
        now = time.monotonic()
        # Evict expired entries; the cache must not grow for the process
        # lifetime under varied search strings (review find).
        expired = [k for k, (ts, _) in self._cache.items() if now - ts >= self._ttl]
        for k in expired:
            del self._cache[k]
        if len(self._cache) >= self.MAX_CACHE_ENTRIES:
            oldest = min(self._cache, key=lambda k: self._cache[k][0])
            del self._cache[oldest]
        self._cache[key] = (now, value)

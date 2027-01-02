"""Browsing and fetching probe definitions from HuggingFace (Feature 24, FR-24.2).

Everything interesting is inherited. `ClusterHubService` already carries the read-only
Hub access, the TTL cache, the circuit breaker that turns a flapping Hub into `HUB_UNAVAILABLE`
rather than a stalled request, the manifest-first listing with a glob fallback, and the traversal
guards on filenames. None of that is cluster-specific — only the tag, the suffix, the cache
directory and the contract model are, and those are the four knobs this subclass sets.

Copying the breaker and cache instead would have been a second implementation of the part most
likely to be subtly wrong, and the two would drift the first time either was fixed.
"""

from __future__ import annotations

import asyncio
import logging
import posixpath
import shutil
import uuid
from pathlib import Path
from typing import Any

from miserver.api.schemas.probe import ProbeDefinitionV1
from miserver.api.schemas.probe_v2 import KIND_V2, ProbeDefinitionV2
from miserver.core import next_tools
from miserver.core.config import settings
from miserver.services.cluster_hub_service import ClusterHubService

logger = logging.getLogger(__name__)


class ProbeHubService(ClusterHubService):
    """Read-only Hub access (server credential, `hub_token()`) for probe definitions."""

    HUB_TAG_SETTING = "PROBE_HUB_TAG"
    TTL_SETTING = "PROBE_HUB_CACHE_TTL_S"
    DEFINITION_SUFFIX = ".probe.json"
    CACHE_SUBDIR = "probes"
    DEFINITION_MODEL: Any = ProbeDefinitionV1
    VERSIONED_KIND: str | None = None
    ARTIFACT_NAME = "probe"

    def definition_model(self, payload: Any) -> Any:
        """055 2.4: a `mistudio.probe-definition/v2` document is read by the v2 mirror; anything else by v1's."""
        if isinstance(payload, dict) and payload.get("kind") == KIND_V2:
            return ProbeDefinitionV2
        return ProbeDefinitionV1


    def max_definition_bytes(self) -> int:
        """055 FTASKS 3.7 (FR-055.7a), review F2: the probe definition bound (`PROBE_DEFINITION_MAX_BYTES`), the same
        one the paste route counts against; not the cluster 1 MB and never the model-derived head ceiling. The import
        then holds v1 to its cap."""
        from miserver.services.probe_head_ceiling import definition_bound

        return definition_bound()

    @staticmethod
    def weights_path(definition_filename: str, ref_path: str) -> str:
        """The weights file's repo path: beside the definition file."""
        return posixpath.join(posixpath.dirname(definition_filename), ref_path)

    async def fetch_weights(self, repo_id: str, definition_filename: str, *, revision: str | None,
                            definition: dict[str, Any], d_model: int, ceiling_bytes: int,
                            definition_bytes: int) -> Any:
        """Fetch a v2 probe's weights file into the store (FTDD §6.7 Hub import; IC-055-18).

        Before any download: the Hub's size and LFS SHA-256 for the path must be the declared ones (else
        `PROBE_HEAD_SIZE_MISMATCH` / `PROBE_HEAD_SHA_MISMATCH`), declared + definition within the ceiling
        (`PROBE_HEAD_TOO_LARGE`; 056: with a steer-parity sidecar's declared bytes), and the store's volume must have
        room (`INSUFFICIENT_STORAGE`). Then the file is downloaded to disk and `store.receive_file` applies the
        upload's checks to it."""
        from miserver.ml.probe_weights_layout import expected

        ref = definition["head"]["weights_file"]
        sidecar = int((((definition.get("steering") or {}).get("parity_file")) or {}).get("bytes") or 0)
        return await self._fetch_file(
            repo_id, definition_filename, revision=revision, ref=ref,
            layout=expected(definition.get("architecture"), d_model), ceiling_bytes=ceiling_bytes,
            other_bytes=definition_bytes + sidecar,
            other_details={"definition_bytes": definition_bytes, **({"steer_parity_bytes": sidecar} if sidecar else {})},
            file="weights")

    async def fetch_steer_parity(self, repo_id: str, definition_filename: str, *, revision: str | None,
                                 definition: dict[str, Any], d_model: int, ceiling_bytes: int,
                                 other_bytes: int) -> Any:
        """056 (amendment 2026-12-28): a steerable barrier's steer-parity sidecar (`steering.parity_file`, beside the
        definition, as miWorkbench 070 publishes it), under the weights file's checks; `other_bytes` is the weights
        file plus the definition, counted with it against the ceiling."""
        from miserver.ml.probe_weights_layout import steer_parity_layout

        ref = definition["steering"]["parity_file"]
        return await self._fetch_file(
            repo_id, definition_filename, revision=revision, ref=ref,
            layout=steer_parity_layout(ref.get("tensors") or [], d_model), ceiling_bytes=ceiling_bytes,
            other_bytes=other_bytes, other_details={"other_bytes": other_bytes}, file="steer_parity")

    async def _fetch_file(self, repo_id: str, definition_filename: str, *, revision: str | None,
                          ref: dict[str, Any], layout: Any, ceiling_bytes: int, other_bytes: int,
                          other_details: dict[str, Any], file: str) -> Any:
        from miserver.core.errors import (
            MiServerError,
            ProbeHeadShaMismatchError,
            ProbeHeadSizeMismatchError,
            ProbeHeadTooLargeError,
            ValidationError,
        )
        from miserver.services import cluster_hub_service as hub
        from miserver.services.checkpoint_store import check_free_space
        from miserver.services.probe_head_store import STAGING_PREFIX, get_probe_head_store

        label = "Weights file" if file == "weights" else "Steer-parity file"
        tag = {} if file == "weights" else {"file": file}
        path = self.weights_path(definition_filename, str(ref["path"]))
        if ".." in path.split("/") or path.startswith("/"):
            raise ValidationError(f"Invalid {label.lower()} path", details={"path": path, **tag})
        def unreachable(e: Exception) -> MiServerError:
            # 056 review r3 (F4): a network or Hub library error is a refusal the caller records on the row
            # (`head_refusal` / `steer_parity_refusal`), never a 500 after the probe was already imported.
            return hub.HubUnavailableError(
                f"The Hub did not serve the {label.lower()} {repo_id}/{path} ({type(e).__name__})",
                details={"error": type(e).__name__, "repo_id": repo_id, "path": path, **tag,
                         "fix": "Retry the import, or upload the file: PUT /api/probes/<id>/weights (the sidecar with "
                                "?file=steer_parity)"})

        try:
            infos = await asyncio.to_thread(hub._paths_info_sync, repo_id, [path], revision)
        except hub.CircuitOpenError as e:
            raise hub.HubUnavailableError("Hugging Face is temporarily unreachable — retry shortly",
                                      details={"circuit": "cluster_hub"}) from e
        except MiServerError:
            raise
        except Exception as e:  # noqa: BLE001 - every other failure is answered as a recorded refusal
            raise unreachable(e) from e
        info = next((i for i in infos if getattr(i, "path", None) == path), None)
        if info is None:
            raise ValidationError(f"{label} not found on the Hub: {repo_id}/{path}",
                                  details={"repo_id": repo_id, "path": path, **tag})
        size = getattr(info, "size", None)
        lfs = getattr(info, "lfs", None)
        lfs_sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if size != ref["bytes"]:
            raise ProbeHeadSizeMismatchError(
                f"The Hub's file is {size} bytes; the definition declares {ref['bytes']}",
                details={"reason": "hub_size", "declared": ref["bytes"], "measured": size, **tag})
        if lfs_sha != ref["sha256"]:
            raise ProbeHeadShaMismatchError(
                "The Hub's LFS SHA-256 is not the declared one",
                details={"declared": ref["sha256"], "measured": lfs_sha, **tag})
        if ref["bytes"] + other_bytes > ceiling_bytes:
            raise ProbeHeadTooLargeError(
                f"the probe needs {ref['bytes'] + other_bytes} bytes; the ceiling is {ceiling_bytes}",
                details={"declared": ref["bytes"], **other_details,
                         "ceiling": ceiling_bytes, "setting": "PROBE_HEAD_MAX_BYTES", **tag})
        # The download and the store's staging copy sit on the store's volume together until the store keeps one.
        check_free_space(settings.PROBE_HEADS_ROOT, int(ref["bytes"]), factor=2.0,
                         next_tool=next_tools.DELETE_PROBE)
        # 055 debt (2026-12-28): downloaded into a private folder on the store's volume and removed once the store
        # holds its copy, so no second copy stays in the Hub cache. A `.staging-` name: a crash mid-download leaves
        # a folder the store's startup sweep removes.
        download_dir = Path(settings.PROBE_HEADS_ROOT) / f"{STAGING_PREFIX}hub-{uuid.uuid4().hex}"
        try:
            try:
                local = await asyncio.to_thread(hub._download_file_sync, repo_id, path, revision, str(download_dir))
            except hub.CircuitOpenError as e:
                raise hub.HubUnavailableError("Hugging Face is temporarily unreachable — retry shortly",
                                              details={"circuit": "cluster_hub"}) from e
            except MiServerError:
                raise
            except Exception as e:  # noqa: BLE001 - every other failure is answered as a recorded refusal
                raise unreachable(e) from e
            return await get_probe_head_store().receive_file(
                local, declared=ref, layout=layout, ceiling=ceiling_bytes - other_bytes, file=file)
        finally:
            await asyncio.to_thread(shutil.rmtree, download_dir, True)

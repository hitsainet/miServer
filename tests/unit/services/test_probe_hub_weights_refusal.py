"""055 debt (2026-12-28): a Hub weights fetch keeps its refusal on the row, and keeps no second copy.

Two items from the 055 debt list, closed together because they share the fetch:

* **The refusal was only logged.** A Hub import whose weights fetch is refused (a digest or size disagreement, too
  little disk, no ceiling) leaves the probe `awaiting_weights`; the reason is now kept on the row (`head_refusal`
  `{code, message, details}`), answered by the import and by every later read, and cleared once the file is stored.
* **The download kept a second copy in the Hub cache.** The file is now downloaded into a private `.staging-hub-*`
  folder on the store's own volume (so a crash leaves a folder the store's startup sweep removes) and that folder is
  removed once the store holds its copy, or the fetch is refused. The free-space check therefore asks for twice the
  declared size: the download and the store's staging copy sit on the volume together.

The Hub is stubbed at the module's sync functions (`_download_file_sync`, `_paths_info_sync`), as in
`test_probe_hub_weights.py`. The download stub writes its file INSIDE the cache folder it is handed, as
`hf_hub_download` does, so the removal is tested against a real folder.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from miserver.core.config import settings
from miserver.core.errors import ProbeHeadShaMismatchError
from miserver.services import checkpoint_store
from miserver.services import cluster_hub_service as hub_module
from miserver.services import probe_head_ceiling
from miserver.services.probe_head_store import STAGING_PREFIX
from tests.support.probe_weights import v2_document
from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.services.test_probe_hub_weights import _fetch, _info, hub  # noqa: F401 - fixture


def _writer(data: bytes, seen: list[str]):
    """A `_download_file_sync` stand-in that writes `data` inside the cache folder it is given (as the Hub client
    does: blobs under the cache folder) and records that folder."""

    def download(repo_id, filename, revision, cache_dir):
        seen.append(cache_dir)
        blob = Path(cache_dir) / "blobs" / "weights"
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(data)
        return str(blob)

    return download


# ── the service: the download folder ────────────────────────────────────────────


@pytest.mark.asyncio
async def test_the_download_goes_to_a_staging_folder_on_the_store_volume_and_is_removed(hub):  # noqa: F811
    service, store, _ = hub
    doc, data = v2_document()
    ref = doc["head"]["weights_file"]
    path = service.weights_path("probes/x.probe.json", ref["path"])
    seen: list[str] = []
    with patch.object(hub_module, "_paths_info_sync", return_value=_info(path, ref["bytes"], ref["sha256"])), \
            patch.object(hub_module, "_download_file_sync", side_effect=_writer(data, seen)):
        received = await _fetch(service, doc)
    assert received.sha256 == ref["sha256"] and store.has(ref["sha256"])
    assert len(seen) == 1
    folder = Path(seen[0])
    assert folder.parent == Path(settings.PROBE_HEADS_ROOT)
    assert folder.name.startswith(f"{STAGING_PREFIX}hub-")
    assert not folder.exists(), "the download folder outlived the store's copy"
    # Nothing was written to the Hub cache the definitions use.
    cache = Path(service._cache_dir)
    assert not cache.exists() or not any(cache.rglob("*"))
    # Only the store's own copy is left on the volume.
    left = [p for p in Path(settings.PROBE_HEADS_ROOT).rglob("*") if p.is_file()]
    assert left == [store.path_for(ref["sha256"])]


@pytest.mark.asyncio
async def test_a_refused_download_folder_is_removed_too(hub):  # noqa: F811
    service, store, _ = hub
    doc, data = v2_document()
    ref = doc["head"]["weights_file"]
    path = service.weights_path("probes/x.probe.json", ref["path"])
    flipped = bytearray(data)
    flipped[-1] ^= 0xFF
    seen: list[str] = []
    with patch.object(hub_module, "_paths_info_sync", return_value=_info(path, ref["bytes"], ref["sha256"])), \
            patch.object(hub_module, "_download_file_sync", side_effect=_writer(bytes(flipped), seen)), \
            pytest.raises(ProbeHeadShaMismatchError):
        await _fetch(service, doc)
    assert len(seen) == 1 and not Path(seen[0]).exists()
    assert not store.has(ref["sha256"])
    assert [p for p in Path(settings.PROBE_HEADS_ROOT).rglob("*") if p.is_file()] == []


@pytest.mark.asyncio
async def test_the_free_space_check_asks_for_the_download_and_the_staging_copy(hub, monkeypatch):  # noqa: F811
    service, _, _ = hub
    doc, data = v2_document()
    ref = doc["head"]["weights_file"]
    path = service.weights_path("probes/x.probe.json", ref["path"])
    calls = []
    real = checkpoint_store.check_free_space

    def spy(root, need_bytes, *, factor=None, next_tool=None):
        calls.append((str(root), need_bytes, factor, next_tool))
        return real(root, need_bytes, factor=factor, next_tool=next_tool)

    monkeypatch.setattr(checkpoint_store, "check_free_space", spy)
    with patch.object(hub_module, "_paths_info_sync", return_value=_info(path, ref["bytes"], ref["sha256"])), \
            patch.object(hub_module, "_download_file_sync", side_effect=_writer(data, [])):
        await _fetch(service, doc)
    # 055 11.1: a store short of room names the tool that frees it
    assert calls == [(settings.PROBE_HEADS_ROOT, ref["bytes"], 2.0, "miserver_delete_probe")]


# ── the route: the refusal is kept, answered and cleared ────────────────────────


def _hub_import(client, tmp_path, doc, data, *, lfs_sha):  # noqa: F811
    definition = tmp_path / "x.probe.json"
    definition.write_text(json.dumps(doc))
    ref = doc["head"]["weights_file"]

    def download(repo_id, filename, revision, cache_dir):
        if filename.endswith(".probe.json"):
            return str(definition)
        return _writer(data, [])(repo_id, filename, revision, cache_dir)

    with patch.object(hub_module, "_download_file_sync", side_effect=download), \
            patch.object(hub_module, "_paths_info_sync", return_value=_info(ref["path"], ref["bytes"], lfs_sha)):
        return client.post("/api/probes/hub/import", json={"repo_id": "org/repo", "filename": "x.probe.json"})


def _serve(monkeypatch):
    monkeypatch.setattr(probe_head_ceiling, "_served", lambda: SimpleNamespace(
        model_id=1, model_name="example-org/example-model", parameter_bytes=64 * 1024 * 1024))


def test_a_refused_hub_fetch_is_kept_on_the_row_and_cleared_by_the_upload(client, hub, monkeypatch):  # noqa: F811
    from miserver.api.dependencies import get_probe_hub_service

    service, store, tmp_path = hub
    client.app.dependency_overrides[get_probe_hub_service] = lambda: service
    _serve(monkeypatch)
    doc, data = v2_document()
    ref = doc["head"]["weights_file"]
    r = _hub_import(client, tmp_path, doc, data, lfs_sha="f" * 64)
    assert r.status_code == 200, r.text
    answer = r.json()["data"]
    assert answer["head_state"] == "awaiting_weights"
    refusal = answer["head_refusal"]
    assert refusal["code"] == "PROBE_HEAD_SHA_MISMATCH"
    assert refusal["message"] and isinstance(refusal["details"], dict)
    assert answer["next"] == {"route": f"PUT /api/probes/{answer['id']}/weights",
                              "tool": "miserver_upload_probe_weights", "bytes": ref["bytes"], "file": "weights"}
    # Every later read says why: the detail and the list.
    detail = client.get(f"/api/probes/{answer['id']}").json()["data"]
    listed = next(p for p in client.get("/api/probes").json()["data"] if p["id"] == answer["id"])
    assert detail["head_refusal"] == listed["head_refusal"] == refusal
    # The operator uploads the file: the probe is ready and the refusal is gone.
    put = client.put(f"/api/probes/{answer['id']}/weights", content=data,
                     headers={"content-type": "application/octet-stream"})
    assert put.status_code == 200, put.text
    assert put.json()["data"]["head_state"] == "ready" and put.json()["data"]["head_refusal"] is None
    assert client.get(f"/api/probes/{answer['id']}").json()["data"]["head_refusal"] is None


@pytest.mark.parametrize("step", ["paths_info", "download"])
def test_a_hub_error_that_is_not_ours_is_a_recorded_refusal_not_a_500(client, hub, monkeypatch, step):  # noqa: F811
    """056 review r3 (F4): the callers record a `MiServerError` on the row; a network or Hub library error raised
    straight through, so the import answered 500 AFTER the probe row was created, with no `head_refusal` to say why.
    It is now `HUB_UNAVAILABLE`, kept on the row like any other refusal."""
    from miserver.api.dependencies import get_probe_hub_service

    service, _store, tmp_path = hub
    client.app.dependency_overrides[get_probe_hub_service] = lambda: service
    _serve(monkeypatch)
    doc, data = v2_document()
    ref = doc["head"]["weights_file"]
    definition = tmp_path / "x.probe.json"
    definition.write_text(json.dumps(doc))

    def download(repo_id, filename, revision, cache_dir):
        if filename.endswith(".probe.json"):
            return str(definition)
        raise ConnectionError("connection reset by peer")

    info = _info(ref["path"], ref["bytes"], ref["sha256"])
    paths = {"side_effect": ConnectionError("connection reset by peer")} if step == "paths_info" else {"return_value": info}
    with patch.object(hub_module, "_download_file_sync", side_effect=download), \
            patch.object(hub_module, "_paths_info_sync", **paths):
        r = client.post("/api/probes/hub/import", json={"repo_id": "org/repo", "filename": "x.probe.json"})
    assert r.status_code == 200, r.text
    answer = r.json()["data"]
    assert answer["head_state"] == "awaiting_weights"
    assert answer["head_refusal"]["code"] == "HUB_UNAVAILABLE"
    assert answer["head_refusal"]["details"]["error"] == "ConnectionError"


def test_a_hub_import_with_no_ceiling_keeps_why_and_downloads_nothing(client, hub, monkeypatch):  # noqa: F811
    from miserver.api.dependencies import get_probe_hub_service

    service, _, tmp_path = hub
    client.app.dependency_overrides[get_probe_hub_service] = lambda: service
    monkeypatch.setattr(probe_head_ceiling, "_served", lambda: None)
    doc, data = v2_document()
    with patch.object(hub_module, "_paths_info_sync") as info:
        r = _hub_import(client, tmp_path, doc, data, lfs_sha=doc["head"]["weights_file"]["sha256"])
    assert r.status_code == 200, r.text
    answer = r.json()["data"]
    assert answer["head_state"] == "awaiting_weights"
    assert answer["head_refusal"]["code"] == "PROBE_HEAD_CEILING_UNKNOWN"
    assert answer["head_refusal"]["details"]["setting"] == "PROBE_HEAD_MAX_BYTES"
    assert "next" in answer
    assert info.call_count == 0


def test_a_ready_hub_import_answers_no_refusal_and_no_next(client, hub, monkeypatch):  # noqa: F811
    from miserver.api.dependencies import get_probe_hub_service

    service, store, tmp_path = hub
    client.app.dependency_overrides[get_probe_hub_service] = lambda: service
    _serve(monkeypatch)
    doc, data = v2_document()
    r = _hub_import(client, tmp_path, doc, data, lfs_sha=doc["head"]["weights_file"]["sha256"])
    answer = r.json()["data"]
    assert answer["head_state"] == "ready" and answer["head_refusal"] is None and "next" not in answer


def test_a_refusal_is_recorded_only_on_an_awaiting_row(client):  # noqa: F811
    from miserver.db import base
    from miserver.db.repositories.probe_repository import ProbeRepository
    from tests.unit.probe_fixtures import probe_definition

    ready = client.post("/api/probes/import", json=probe_definition(name="v1-ready")).json()["data"]
    assert ready["head_state"] == "ready"

    async def record_and_read():
        async with base.async_session_factory() as s:
            repo = ProbeRepository(s)
            await repo.record_head_refusal(ready["id"], {"code": "X", "message": "m", "details": {}})
        async with base.async_session_factory() as s:
            return (await ProbeRepository(s).get(ready["id"])).head_refusal

    assert asyncio.run(record_and_read()) is None

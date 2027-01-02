"""055 FTASKS 3.7 (FR-055.7a, IC-055-18): Hub probe definitions use the probe rule, and weights come separately.

The Hub is stubbed at the module's sync functions (`_download_file_sync`, `_paths_info_sync`). M15 (a 1.5 MB v2
definition imports, past the cluster 1 MB), M27 (a size or LFS mismatch is refused with zero downloads).
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from miserver.core.config import settings
from miserver.core.errors import ProbeHeadShaMismatchError, ProbeHeadSizeMismatchError, ValidationError
from miserver.services import cluster_hub_service as hub_module
from miserver.services import probe_head_store as store_module
from miserver.services.cluster_hub_service import ClusterHubService
from miserver.services.probe_head_store import ProbeHeadStore
from miserver.services.probe_hub_service import ProbeHubService
from tests.support.probe_weights import v2_document


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "SAE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(settings, "PROBE_HEADS_ROOT", str(tmp_path / "heads_root"))
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", None)
    store = ProbeHeadStore(tmp_path / "heads_root")
    monkeypatch.setattr(store_module, "get_probe_head_store", lambda: store)
    return ProbeHubService(cache_ttl_s=300), store, tmp_path


def _big_v2(tmp_path, size: int):
    doc, data = v2_document()
    doc["description"] = "d" * size
    path = tmp_path / "big.probe.json"
    path.write_text(json.dumps(doc))
    return path, doc, data


@pytest.mark.asyncio
async def test_a_15mb_v2_definition_imports_from_the_hub(hub):  # M15
    service, _, tmp_path = hub
    path, doc, _ = _big_v2(tmp_path, 1_500_000)
    assert path.stat().st_size > 1_048_576
    with patch.object(hub_module, "_download_file_sync", return_value=str(path)):
        _, payload, _ = await service.fetch_definition("org/repo", "big.probe.json")
    assert payload["kind"] == doc["kind"]


@pytest.mark.asyncio
async def test_a_hub_definition_over_the_definition_bound_is_refused_unparsed(hub, monkeypatch):
    """Review F2: the Hub import's file bound is PROBE_DEFINITION_MAX_BYTES, whatever the head override admits; the file
    is refused by its size before it is parsed."""
    service, _, tmp_path = hub
    monkeypatch.setattr(settings, "PROBE_DEFINITION_MAX_BYTES", settings.PROBE_MAX_IMPORT_BYTES)
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 1024 ** 3)
    assert service.max_definition_bytes() == settings.PROBE_MAX_IMPORT_BYTES
    path, _, _ = _big_v2(tmp_path, 3_000_000)
    parsed = []
    monkeypatch.setattr(hub_module.json, "load", lambda *_a, **_k: parsed.append(1))
    with patch.object(hub_module, "_download_file_sync", return_value=str(path)), \
            pytest.raises(ValidationError, match="exceeds"):
        await service.fetch_definition("org/repo", "big.probe.json")
    assert parsed == []


@pytest.mark.asyncio
async def test_clusters_keep_their_1mb(hub):
    service, _, tmp_path = hub
    path, _, _ = _big_v2(tmp_path, 1_500_000)
    clusters = ClusterHubService(cache_ttl_s=300)
    assert clusters.max_definition_bytes() == 1_048_576
    with patch.object(hub_module, "_download_file_sync", return_value=str(path.rename(path.with_suffix("")
                                                                                     .with_suffix(".cluster.json")))):
        with pytest.raises(ValidationError, match="exceeds 1048576"):
            await clusters.fetch_definition("org/repo", "big.cluster.json")


def _info(path, size, sha):
    return [SimpleNamespace(path=path, size=size, lfs=SimpleNamespace(sha256=sha))]


async def _fetch(service, doc, **kw):
    return await service.fetch_weights("org/repo", "probes/x.probe.json", revision=None, definition=doc,
                                       d_model=doc["model"]["d_model"], ceiling_bytes=kw.get("ceiling", 10**9),
                                       definition_bytes=100)


@pytest.mark.asyncio
@pytest.mark.parametrize("which", ["size", "sha"])
async def test_a_hub_mismatch_downloads_nothing(hub, which):  # M27
    service, store, _ = hub
    doc, _ = v2_document()
    ref = doc["head"]["weights_file"]
    path = service.weights_path("probes/x.probe.json", ref["path"])
    size = ref["bytes"] + (1 if which == "size" else 0)
    sha = ref["sha256"] if which == "size" else "f" * 64
    with patch.object(hub_module, "_paths_info_sync", return_value=_info(path, size, sha)), \
            patch.object(hub_module, "_download_file_sync") as download:
        with pytest.raises(ProbeHeadSizeMismatchError if which == "size" else ProbeHeadShaMismatchError):
            await _fetch(service, doc)
    assert download.call_count == 0
    assert not store.has(ref["sha256"])


@pytest.mark.asyncio
async def test_a_matching_hub_file_lands_in_the_store(hub):
    service, store, tmp_path = hub
    doc, data = v2_document()
    ref = doc["head"]["weights_file"]
    local = tmp_path / "downloaded.safetensors"
    local.write_bytes(data)
    path = service.weights_path("probes/x.probe.json", ref["path"])
    assert path == f"probes/{ref['path']}"
    with patch.object(hub_module, "_paths_info_sync", return_value=_info(path, ref["bytes"], ref["sha256"])), \
            patch.object(hub_module, "_download_file_sync", return_value=str(local)) as download:
        received = await _fetch(service, doc)
    assert download.call_count == 1 and download.call_args.args[:2] == ("org/repo", path)
    assert received.sha256 == ref["sha256"] and store.has(ref["sha256"])


# ── the route: a weights failure leaves the probe awaiting ─────────────────────


from tests.unit.api.test_probe_event_filters import client  # noqa: E402, F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: E402, F401 - fixture


def test_the_hub_route_fetches_weights_and_a_failure_leaves_it_awaiting(client, hub, monkeypatch):  # noqa: F811
    from miserver.api.dependencies import get_probe_hub_service
    from miserver.services import probe_head_ceiling

    service, store, tmp_path = hub
    client.app.dependency_overrides[get_probe_hub_service] = lambda: service
    monkeypatch.setattr(probe_head_ceiling, "_served", lambda: SimpleNamespace(
        model_id=1, model_name="example-org/example-model", parameter_bytes=64 * 1024 * 1024))
    doc, data = v2_document()
    ref = doc["head"]["weights_file"]
    definition = tmp_path / "x.probe.json"
    definition.write_text(json.dumps(doc))
    local = tmp_path / "w.safetensors"
    local.write_bytes(data)

    def download(repo_id, filename, revision, cache_dir):
        return str(definition if filename.endswith(".probe.json") else local)

    # 1. the Hub's LFS digest disagrees: imported, awaiting, nothing stored
    with patch.object(hub_module, "_download_file_sync", side_effect=download), \
            patch.object(hub_module, "_paths_info_sync", return_value=_info(ref["path"], ref["bytes"], "f" * 64)):
        r = client.post("/api/probes/hub/import", json={"repo_id": "org/repo", "filename": "x.probe.json"})
    assert r.status_code == 200, r.text
    first = r.json()["data"]["id"]
    assert not store.has(ref["sha256"])
    # 2. it agrees: imported and ready
    doc2 = dict(doc, name="second")
    definition.write_text(json.dumps(doc2))
    with patch.object(hub_module, "_download_file_sync", side_effect=download), \
            patch.object(hub_module, "_paths_info_sync", return_value=_info(ref["path"], ref["bytes"], ref["sha256"])):
        r = client.post("/api/probes/hub/import", json={"repo_id": "org/repo", "filename": "x.probe.json"})
    assert r.status_code == 200, r.text
    assert store.has(ref["sha256"])
    import asyncio

    from miserver.db.repositories.probe_repository import ProbeRepository

    async def states():
        from miserver.db import base

        async with base.async_session_factory() as s:
            repo = ProbeRepository(s)
            return (await repo.get(first)).head_state, (await repo.get(r.json()["data"]["id"])).head_state

    assert asyncio.run(states()) == ("awaiting_weights", "ready")

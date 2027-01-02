"""056 (amendment 2026-12-28): the steer-parity sidecar arrives through the weights route, through the LIVE app.

`PUT /api/probes/{id}/weights?file=steer_parity` takes a steerable barrier's `<stem>.steer-parity.safetensors` under
the weights file's rules: declared by the definition (`steering.parity_file`), `Content-Length` the declared size,
counted with the weights file and the definition against the ceiling, streamed, hashed and held to its
`case.{i}.h_prev|h_t|h_new` layout before it is kept. The probe reads `awaiting_sidecar` until then and the import's
`next` points at it once the weights file is stored. The Hub import fetches it beside the weights file. Deleting the
probe releases it; the store's startup sweep keeps it while a probe names it.

The sidecar and the head are real files from miWorkbench 070's vendored steer cases (`steer_parity_fixtures`).
"""

from __future__ import annotations

import hashlib
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi.routing import APIRoute, iter_route_contexts
from safetensors.torch import save as st_save

from miserver.core.config import settings
from miserver.services import cluster_hub_service as hub_module
from miserver.services import probe_head_ceiling as ceiling_module
from miserver.services import probe_head_store as store_module
from miserver.services.probe_head_store import ProbeHeadStore
from tests.support.probe_weights import v2_document
from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.steer_parity_fixtures import parity_ref, sidecar_tensors, steerable_document

MIB = 1024 * 1024


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = ProbeHeadStore(tmp_path / "heads_root")
    monkeypatch.setattr(store_module, "get_probe_head_store", lambda: s)
    monkeypatch.setattr(settings, "PROBE_HEADS_ROOT", str(tmp_path / "heads_root"))
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 64 * MIB)
    monkeypatch.setattr(ceiling_module, "_served", lambda: None)
    return s


class Gen:
    def __init__(self, data: bytes, chunk: int = 64):
        self.data, self.chunk, self.pulled = data, chunk, 0

    def __iter__(self):
        for i in range(0, len(self.data), self.chunk):
            self.pulled += 1
            yield self.data[i:i + self.chunk]


def _put(client, probe_id, body, *, file=None, headers=None):  # noqa: F811
    query = f"?file={file}" if file else ""
    return client.put(f"/api/probes/{probe_id}/weights{query}", content=body,
                      headers={"content-type": "application/octet-stream", **(headers or {})})


def _import(client, doc):  # noqa: F811
    return client.post("/api/probes/import", json=doc)


# ── wiring ─────────────────────────────────────────────────────────────────────


def test_the_live_route_takes_the_file_query():
    """The sidecar's way in is the weights route's `file` query, in the live app's own route table."""
    from typing import get_args

    from miserver.main import create_app

    route = next(r.original_route for r in iter_route_contexts(create_app().routes)
                 if isinstance(r.original_route, APIRoute)
                 and r.original_route.path == "/api/probes/{probe_id}/weights")
    params = {p.name: p for p in route.dependant.query_params}
    assert "file" in params
    assert set(get_args(params["file"].field_info.annotation)) == {"weights", "steer_parity"}
    assert params["file"].default == "weights"


def test_an_upload_reaches_the_store_once_with_the_sidecar_reference(client, store, monkeypatch):  # noqa: F811
    doc, weights, sidecar = steerable_document("lse")
    ref = doc["steering"]["parity_file"]
    answer = _import(client, doc).json()["data"]
    assert (answer["head_state"], answer["steer_parity_state"]) == ("awaiting_weights", "awaiting_sidecar")
    assert (answer["steer_parity_sha256"], answer["steer_parity_bytes"]) == (ref["sha256"], ref["bytes"])
    assert answer["next"]["file"] == "weights"
    # The weights file first (miWorkbench's order): the answer's `next` is then the sidecar.
    after_weights = _put(client, answer["id"], weights)
    assert after_weights.status_code == 200, after_weights.text
    data = after_weights.json()["data"]
    assert data["head_state"] == "ready" and data["steer_parity_state"] == "awaiting_sidecar"
    assert data["next"] == {"route": f"PUT /api/probes/{answer['id']}/weights?file=steer_parity",
                            "tool": "miserver_upload_probe_weights", "bytes": ref["bytes"], "file": "steer_parity"}
    calls = []
    real = store.receive

    async def spy(chunks, *, declared, layout, ceiling, **kw):
        calls.append({"declared": dict(declared), "names": [t.name for t in layout.tensors], **kw})
        return await real(chunks, declared=declared, layout=layout, ceiling=ceiling, **kw)

    monkeypatch.setattr(store, "receive", spy)
    response = _put(client, answer["id"], Gen(sidecar), file="steer_parity",
                    headers={"content-length": str(len(sidecar))})
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert data["steer_parity_state"] == "ready" and data["steer_parity_refusal"] is None
    assert "next" not in data
    assert len(calls) == 1
    assert calls[0]["declared"] == {"sha256": ref["sha256"], "bytes": ref["bytes"]}
    assert calls[0]["file"] == "steer_parity"
    assert calls[0]["names"] == [t["name"] for t in ref["tensors"]]
    assert store.path_for(ref["sha256"]).read_bytes() == sidecar
    # The detail and the list say the same.
    detail = client.get(f"/api/probes/{answer['id']}").json()["data"]
    assert detail["steer_parity_state"] == "ready"


def test_either_order_is_accepted(client, store):  # noqa: F811
    doc, weights, sidecar = steerable_document("qp", name="other-order")
    probe = _import(client, doc).json()["data"]
    first = _put(client, probe["id"], sidecar, file="steer_parity").json()["data"]
    assert first["steer_parity_state"] == "ready" and first["head_state"] == "awaiting_weights"
    assert first["next"]["file"] == "weights"
    second = _put(client, probe["id"], weights).json()["data"]
    assert second["head_state"] == "ready" and "next" not in second


def test_a_flipped_byte_is_refused_and_the_probe_still_awaits(client, store):  # noqa: F811
    doc, _weights, sidecar = steerable_document("lse", name="flipped")
    probe = _import(client, doc).json()["data"]
    bad = bytearray(sidecar)
    bad[-1] ^= 0x01
    response = _put(client, probe["id"], bytes(bad), file="steer_parity")
    assert response.json()["error"]["code"] == "PROBE_HEAD_SHA_MISMATCH", response.text
    assert response.json()["error"]["details"]["file"] == "steer_parity"
    assert client.get(f"/api/probes/{probe['id']}").json()["data"]["steer_parity_state"] == "awaiting_sidecar"
    assert not store.has(doc["steering"]["parity_file"]["sha256"])


def test_a_file_whose_tensor_names_differ_is_refused(client, store):  # noqa: F811
    """The declared digest and size are the file's own, but one tensor is misnamed (same length, so the same size):
    the header check refuses it, so a file 070 did not write never reaches the parity check."""
    doc, _weights, _sidecar = steerable_document("lse", name="misnamed")
    tensors = sidecar_tensors("lse")
    tensors["case.1.h_nex"] = tensors.pop("case.1.h_new")
    wrong = st_save(tensors)
    ref = parity_ref(wrong, 2, stem="misnamed")  # the declared names stay the canonical six
    doc["steering"]["parity_file"] = ref
    probe = _import(client, doc).json()["data"]
    response = _put(client, probe["id"], wrong, file="steer_parity")
    error = response.json()["error"]
    assert error["code"] == "PROBE_HEAD_TENSOR_MISMATCH", response.text
    assert error["details"]["file"] == "steer_parity"
    assert not store.has(ref["sha256"])


def test_a_wrong_content_length_refuses_before_reading(client, store):  # noqa: F811
    doc, _weights, sidecar = steerable_document("lse", name="cl")
    probe = _import(client, doc).json()["data"]
    body = Gen(sidecar)
    response = _put(client, probe["id"], body, file="steer_parity", headers={"content-length": str(len(sidecar) + 1)})
    error = response.json()["error"]
    assert (error["code"], error["details"]["reason"], error["details"]["file"]) == (
        "PROBE_HEAD_SIZE_MISMATCH", "content_length", "steer_parity")
    assert body.pulled == 0


def test_a_probe_naming_no_sidecar_expects_none(client, store):  # noqa: F811
    doc, data = v2_document(hf_id="LiquidAI/LFM2.5-1.2B-Instruct")
    probe = _import(client, doc).json()["data"]
    assert probe["steer_parity_state"] is None and probe["steer_parity_sha256"] is None
    body = Gen(data)
    response = _put(client, probe["id"], body, file="steer_parity")
    error = response.json()["error"]
    assert (error["code"], error["details"]["file"]) == ("PROBE_HEAD_NOT_EXPECTED", "steer_parity"), response.text
    assert body.pulled == 0


def test_a_stored_sidecar_answers_at_once(client, store):  # noqa: F811
    doc, _weights, sidecar = steerable_document("lse", name="twice")
    probe = _import(client, doc).json()["data"]
    assert _put(client, probe["id"], sidecar, file="steer_parity").status_code == 200
    body = Gen(sidecar)
    again = _put(client, probe["id"], body, file="steer_parity")
    assert again.status_code == 200 and again.json()["data"]["steer_parity_state"] == "ready"
    assert body.pulled == 0


def test_a_ready_row_whose_file_is_gone_reads_the_body_again(client, store):  # noqa: F811
    """056 review r2 (S-idem-has survived): the at-once answer needs the FILE, not only a row reading `ready`. A
    sidecar lost from the store is written again by the next upload."""
    doc, _weights, sidecar = steerable_document("lse", name="lost")
    sha = doc["steering"]["parity_file"]["sha256"]
    probe = _import(client, doc).json()["data"]
    assert _put(client, probe["id"], sidecar, file="steer_parity").status_code == 200
    store.path_for(sha).unlink()
    body = Gen(sidecar)
    again = _put(client, probe["id"], body, file="steer_parity", headers={"content-length": str(len(sidecar))})
    assert again.status_code == 200, again.text
    assert again.json()["data"]["steer_parity_state"] == "ready"
    assert body.pulled > 0
    assert store.path_for(sha).read_bytes() == sidecar


def test_a_second_import_of_a_stored_sidecar_is_ready_at_once(client, store):  # noqa: F811
    doc, _weights, sidecar = steerable_document("lse", name="shared")
    first = _import(client, doc).json()["data"]
    _put(client, first["id"], sidecar, file="steer_parity")
    doc["name"] = "shared-2"
    second = _import(client, doc).json()["data"]
    assert second["steer_parity_state"] == "ready"


# ── the ceiling counts the sidecar ──────────────────────────────────────────────


def test_the_import_counts_the_sidecar_against_the_ceiling(client, store, monkeypatch):  # noqa: F811
    """A ceiling the weights file and the definition fit, but not with the sidecar: refused, naming its bytes."""
    doc, weights, sidecar = steerable_document("lse", name="ceiling")
    # The client sends compact JSON; the ceiling has room for that, the weights file and only half the sidecar.
    definition_bytes = len(json.dumps(doc, separators=(",", ":")).encode("utf-8"))
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", len(weights) + definition_bytes + len(sidecar) // 2)
    response = _import(client, doc)
    assert response.status_code == 413, response.text
    assert response.json()["error"]["details"]["steer_parity_bytes"] == len(sidecar)
    # Room for the sidecar too: imported.
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", len(weights) + definition_bytes + len(sidecar))
    assert _import(client, doc).status_code == 200


def test_each_upload_counts_the_other_file(client, store, monkeypatch):  # noqa: F811
    """The ceiling lowered after import: the weights upload counts the sidecar, the sidecar upload the weights file;
    both refuse before reading a byte."""
    doc, weights, sidecar = steerable_document("lse", name="ceiling-late")
    probe = _import(client, doc).json()["data"]
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", len(weights) + len(sidecar))  # no room for the definition
    body = Gen(weights)
    response = _put(client, probe["id"], body)
    details = response.json()["error"]["details"]
    assert response.json()["error"]["code"] == "PROBE_HEAD_TOO_LARGE"
    assert details["steer_parity_bytes"] == len(sidecar) and body.pulled == 0
    body = Gen(sidecar)
    response = _put(client, probe["id"], body, file="steer_parity")
    details = response.json()["error"]["details"]
    assert response.json()["error"]["code"] == "PROBE_HEAD_TOO_LARGE"
    assert (details["weights_bytes"], details["file"]) == (len(weights), "steer_parity") and body.pulled == 0


# ── retention: delete and the startup sweep ─────────────────────────────────────


def test_deleting_the_probe_releases_the_sidecar(client, store):  # noqa: F811
    doc, weights, sidecar = steerable_document("lse", name="deleted")
    probe = _import(client, doc).json()["data"]
    _put(client, probe["id"], weights)
    _put(client, probe["id"], sidecar, file="steer_parity")
    sha = doc["steering"]["parity_file"]["sha256"]
    assert store.has(sha)
    assert client.delete(f"/api/probes/{probe['id']}").status_code in (200, 204)
    assert not store.has(sha)


def test_a_sidecar_another_probe_names_is_kept_on_delete(client, store):  # noqa: F811
    doc, _weights, sidecar = steerable_document("lse", name="kept")
    first = _import(client, doc).json()["data"]
    _put(client, first["id"], sidecar, file="steer_parity")
    doc["name"] = "kept-2"
    second = _import(client, doc).json()["data"]
    assert second["steer_parity_state"] == "ready"
    client.delete(f"/api/probes/{first['id']}")
    assert store.has(doc["steering"]["parity_file"]["sha256"])


@pytest.mark.asyncio
async def test_the_startup_sweep_keeps_a_named_sidecar(client, store):  # noqa: F811
    doc, _weights, sidecar = steerable_document("lse", name="swept")
    probe = _import(client, doc).json()["data"]
    _put(client, probe["id"], sidecar, file="steer_parity")
    orphan = b"not named by any probe"
    path = store.path_for(hashlib.sha256(orphan).hexdigest())
    path.write_bytes(orphan)
    counts = await store.startup()
    assert counts["unreferenced_removed"] == 1 and not path.exists()
    assert store.has(doc["steering"]["parity_file"]["sha256"])


# ── the Hub import fetches it beside the weights file ───────────────────────────


def _hub_import(client, tmp_path, doc, files):  # noqa: F811
    """`files`: repo path → (bytes, lfs sha) as the Hub would answer, beside `probes/x.probe.json`."""
    definition = tmp_path / "x.probe.json"
    definition.write_text(json.dumps(doc))

    def download(repo_id, filename, revision, cache_dir):
        if filename.endswith(".probe.json"):
            return str(definition)
        from pathlib import Path

        blob = Path(cache_dir) / "blobs" / filename.replace("/", "_")
        blob.parent.mkdir(parents=True, exist_ok=True)
        blob.write_bytes(files[filename][0])
        return str(blob)

    def info(repo_id, paths, revision):
        return [SimpleNamespace(path=p, size=len(files[p][0]), lfs=SimpleNamespace(sha256=files[p][1]))
                for p in paths if p in files]

    with patch.object(hub_module, "_download_file_sync", side_effect=download), \
            patch.object(hub_module, "_paths_info_sync", side_effect=info):
        return client.post("/api/probes/hub/import", json={"repo_id": "org/repo", "filename": "x.probe.json"})


def test_the_hub_import_fetches_the_sidecar_too(client, store, tmp_path):  # noqa: F811
    doc, weights, sidecar = steerable_document("lse", name="from-hub")
    w, p = doc["head"]["weights_file"], doc["steering"]["parity_file"]
    response = _hub_import(client, tmp_path, doc, {w["path"]: (weights, w["sha256"]),
                                                   p["path"]: (sidecar, p["sha256"])})
    assert response.status_code == 200, response.text
    data = response.json()["data"]
    assert (data["head_state"], data["steer_parity_state"]) == ("ready", "ready")
    assert "next" not in data and store.has(p["sha256"])


def test_a_refused_hub_sidecar_is_kept_on_the_row_and_answered(client, store, tmp_path):  # noqa: F811
    doc, weights, sidecar = steerable_document("lse", name="hub-refused")
    w, p = doc["head"]["weights_file"], doc["steering"]["parity_file"]
    response = _hub_import(client, tmp_path, doc, {w["path"]: (weights, w["sha256"]),
                                                   p["path"]: (sidecar, "f" * 64)})
    data = response.json()["data"]
    assert (data["head_state"], data["steer_parity_state"]) == ("ready", "awaiting_sidecar")
    refusal = data["steer_parity_refusal"]
    assert refusal["code"] == "PROBE_HEAD_SHA_MISMATCH" and refusal["details"]["file"] == "steer_parity"
    assert data["next"]["file"] == "steer_parity"
    # The operator uploads it: ready, and the refusal is gone.
    put = _put(client, data["id"], sidecar, file="steer_parity").json()["data"]
    assert put["steer_parity_state"] == "ready" and put["steer_parity_refusal"] is None


def test_too_little_disk_for_the_sidecar_names_the_tool_that_frees_it(client, store, monkeypatch):  # noqa: F811
    """055 11.1: the sidecar's free-space refusal is the probe store's, so it names `miserver_delete_probe`."""
    import shutil

    doc, _weights, sidecar = steerable_document("lse", name="no-room")
    probe = _import(client, doc).json()["data"]
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda p: SimpleNamespace(total=10**12, used=0, free=len(sidecar) - 1)
                        if str(p).startswith(settings.PROBE_HEADS_ROOT[:20]) else real(p))
    body = Gen(sidecar)
    response = _put(client, probe["id"], body, file="steer_parity")
    assert response.status_code == 507, response.text
    error = response.json()["error"]
    assert (error["code"], error["next"]) == ("INSUFFICIENT_STORAGE", "miserver_delete_probe"), error
    assert body.pulled == 0

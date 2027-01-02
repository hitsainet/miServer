"""055 FTASKS 3.2 (import size gates) and 3.3 (the streamed upload route), through the LIVE app.

The route is found in `create_app()`'s own route table; a store spy records the call count and the payload the route
hands it. Ceilings come from the override or a fake served model; nothing gigabyte-sized is ever allocated.
M4, M20, M24, M25, M30, M32 (FTDD §10).
"""

from __future__ import annotations

import shutil
from types import SimpleNamespace

import pytest
from fastapi.routing import APIRoute, iter_route_contexts

from miserver.core.config import settings
from miserver.services import probe_head_ceiling as ceiling_module
from miserver.services import probe_head_store as store_module
from miserver.services.probe_head_store import ProbeHeadStore
from tests.support.probe_weights import v2_document
from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

MIB = 1024 * 1024


@pytest.fixture
def store(tmp_path, monkeypatch):
    s = ProbeHeadStore(tmp_path / "heads_root")
    monkeypatch.setattr(store_module, "get_probe_head_store", lambda: s)
    monkeypatch.setattr(settings, "PROBE_HEADS_ROOT", str(tmp_path / "heads_root"))
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", None)
    monkeypatch.setattr(ceiling_module, "_served", lambda: None)
    return s


def _served(monkeypatch, parameter_bytes: int, repo_id: str = "example-org/example-model"):
    """A served model of `repo_id` (its row's repo id is read through the model name: no row has that id)."""
    current = SimpleNamespace(model_id=999_999, model_name=repo_id, parameter_bytes=parameter_bytes)
    monkeypatch.setattr(ceiling_module, "_served", lambda: current)


def _import(client, doc):  # noqa: F811
    return client.post("/api/probes/import", json=doc)


class Gen:
    """A request body generator that counts the chunks the server pulled."""

    def __init__(self, data: bytes, chunk: int = 64):
        self.data, self.chunk, self.pulled = data, chunk, 0

    def __iter__(self):
        for i in range(0, len(self.data), self.chunk):
            self.pulled += 1
            yield self.data[i:i + self.chunk]


def _put(client, probe_id, body, headers=None):  # noqa: F811
    return client.put(f"/api/probes/{probe_id}/weights", content=body,
                      headers={"content-type": "application/octet-stream", **(headers or {})})


# ── wiring (M24) ───────────────────────────────────────────────────────────────


def test_the_route_is_in_the_live_app():
    from miserver.main import create_app

    routes = [(r.original_route.path, sorted(r.original_route.methods or ()))
              for r in iter_route_contexts(create_app().routes) if isinstance(r.original_route, APIRoute)]
    assert ("/api/probes/{probe_id}/weights", ["PUT"]) in routes


def test_an_upload_reaches_the_store_once_with_the_declared_reference(client, store, monkeypatch):  # noqa: F811
    _served(monkeypatch, 64 * MIB)
    doc, data = v2_document()
    probe = _import(client, doc).json()["data"]
    calls = []
    real = store.receive

    async def spy(chunks, *, declared, layout, ceiling, **kw):
        calls.append({"declared": dict(declared), "tensors": len(layout.tensors), "ceiling": ceiling,
                      "file": kw.get("file", "weights")})
        return await real(chunks, declared=declared, layout=layout, ceiling=ceiling, **kw)

    monkeypatch.setattr(store, "receive", spy)
    response = _put(client, probe["id"], Gen(data))
    assert response.status_code == 200, response.text
    ref = doc["head"]["weights_file"]
    assert len(calls) == 1
    assert calls[0]["declared"] == {"sha256": ref["sha256"], "bytes": ref["bytes"]}
    assert calls[0]["tensors"] == len(ref["tensors"])
    # Review 2026-12-27 (survivor r_defb): the store's running ceiling is the ceiling LESS the stored definition.
    import json as _json

    stored = client.get(f"/api/probes/{probe['id']}").json()["data"]
    definition_bytes = len(_json.dumps(stored["definition"], separators=(",", ":")).encode("utf-8"))
    assert calls[0]["ceiling"] == 64 * MIB - definition_bytes
    assert store.has(ref["sha256"])
    # idempotent: a repeat answers without reading the body or calling the store
    again = Gen(data)
    assert _put(client, probe["id"], again).status_code == 200
    assert len(calls) == 1 and again.pulled == 0


def test_a_v1_probe_expects_no_weights(client, store):  # noqa: F811
    from tests.unit.probe_fixtures import probe_definition

    probe = _import(client, probe_definition(name="v1-no-file")).json()["data"]
    response = _put(client, probe["id"], b"x")
    assert response.status_code == 409 and response.json()["error"]["code"] == "PROBE_HEAD_NOT_EXPECTED"
    assert "next" not in response.json()["error"]  # 055 11.1: no tool changes a v1 definition's inline head


# ── refused before a body byte (M30, M32) ──────────────────────────────────────


def test_no_ceiling_refuses_before_reading(client, store):  # noqa: F811, M32
    doc, data = v2_document()
    probe = _import(client, doc).json()["data"]
    body = Gen(data)
    response = _put(client, probe["id"], body)
    assert response.status_code == 409, response.text
    assert response.json()["error"]["code"] == "PROBE_HEAD_CEILING_UNKNOWN"
    assert response.json()["error"]["next"] == "miserver_download_model"  # 055 11.1
    assert body.pulled == 0


def test_too_little_disk_refuses_before_reading(client, store, monkeypatch):  # noqa: F811, M30
    _served(monkeypatch, 64 * MIB)
    doc, data = v2_document()
    probe = _import(client, doc).json()["data"]
    declared = doc["head"]["weights_file"]["bytes"]
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage",
                        lambda p: SimpleNamespace(total=10**12, used=0, free=declared - 1)
                        if str(p).startswith(settings.PROBE_HEADS_ROOT[:20]) else real(p))
    body = Gen(data)
    response = _put(client, probe["id"], body)
    assert response.status_code == 507, response.text
    details = response.json()["error"]["details"]
    assert (details["need_bytes"], details["free_bytes"]) == (declared, declared - 1)
    assert response.json()["error"]["next"] == "miserver_delete_probe"  # 055 11.1: the probe store's own fix
    assert body.pulled == 0


def test_a_wrong_content_length_refuses_before_reading(client, store, monkeypatch):  # noqa: F811
    _served(monkeypatch, 64 * MIB)
    doc, data = v2_document()
    probe = _import(client, doc).json()["data"]
    response = _put(client, probe["id"], data + b"\0")
    assert response.status_code == 422
    assert response.json()["error"]["details"]["reason"] == "content_length"
    assert response.json()["error"]["next"] == "export_probe_definition"  # 055 11.1
    assert not store.has(doc["head"]["weights_file"]["sha256"])


def test_a_flipped_byte_is_refused_and_the_probe_still_awaits(client, store, monkeypatch):  # noqa: F811
    _served(monkeypatch, 64 * MIB)
    doc, data = v2_document()
    probe = _import(client, doc).json()["data"]
    bad = bytearray(data)
    bad[-1] ^= 1
    response = _put(client, probe["id"], Gen(bytes(bad)))
    assert response.json()["error"]["code"] == "PROBE_HEAD_SHA_MISMATCH"
    assert response.json()["error"]["next"] == "export_probe_definition"  # 055 11.1
    good = _put(client, probe["id"], Gen(data))
    assert good.status_code == 200


class Endless:
    """An async chunked body that would yield `total` bytes; counts what the server pulled.

    Sent through httpx's ASGI transport, which hands the app one chunk per `receive()` (the TestClient reads a
    whole body before calling the app, so it cannot show where the server stopped)."""

    def __init__(self, prefix: bytes, total: int, chunk: int = 64 * 1024):
        self.prefix, self.total, self.chunk, self.pulled = prefix, total, chunk, 0

    async def __aiter__(self):
        self.pulled += len(self.prefix)
        yield self.prefix
        while self.pulled < self.total:
            self.pulled += self.chunk
            yield b"\0" * self.chunk


@pytest.mark.asyncio
async def test_an_endless_body_stops_one_chunk_past_the_declared_size(client, store, monkeypatch):  # noqa: F811, M20
    import httpx

    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 8 * MIB)
    doc, data = v2_document()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://t") as ac:
        probe = (await ac.post("/api/probes/import", json=doc)).json()["data"]
        body = Endless(data, 64 * MIB)
        response = await ac.put(f"/api/probes/{probe['id']}/weights", content=body,
                                headers={"content-type": "application/octet-stream"})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["details"]["reason"] == "longer_than_declared"
    assert body.pulled <= len(data) + 2 * body.chunk
    assert not list(store.root.glob(".staging-*"))


# ── 3.2 the import's size gates (M4, M25) ──────────────────────────────────────


def test_window_edges_one_under_and_one_over_are_refused(client, store):  # noqa: F811
    from miserver.ml.probe_weights_layout import declared_window
    from tests.support.probe_weights import layout_of

    for name, delta in (("under", -1), ("over", +1)):
        doc, _ = v2_document()
        doc["name"] = f"edge-{name}"
        lo, hi = declared_window(layout_of(doc))
        doc["head"]["weights_file"]["bytes"] = lo + delta if delta < 0 else hi + delta
        before = len(client.get("/api/probes").json()["data"])
        response = _import(client, doc)
        assert response.status_code == 422, response.text
        error = response.json()["error"]
        assert (error["code"], error["details"]["reason"]) == ("PROBE_HEAD_SIZE_MISMATCH", "declared_size")
        assert error["next"] == "export_probe_definition"  # 055 11.1
        assert len(client.get("/api/probes").json()["data"]) == before


def test_a_head_over_the_served_model_ceiling_is_refused(client, store, monkeypatch):  # noqa: F811
    """A small served model: declared + definition over its parameter bytes is refused naming both numbers."""
    doc, _ = v2_document()
    served = doc["head"]["weights_file"]["bytes"] + 100  # the definition's own bytes push it over
    _served(monkeypatch, served)
    response = _import(client, doc)
    assert response.status_code == 413, response.text
    details = response.json()["error"]["details"]
    assert details["ceiling_source"] == "served_model"
    assert response.json()["error"]["next"] == "miserver_set_environment"  # 055 11.1: PROBE_HEAD_MAX_BYTES
    assert (details["declared"], details["ceiling"]) == (doc["head"]["weights_file"]["bytes"], served)
    _served(monkeypatch, 64 * MIB)
    assert _import(client, doc).status_code == 200


def test_an_unresolved_ceiling_imports_awaiting(client, store):  # noqa: F811
    doc, _ = v2_document(hf_id="nobody/has-this")
    response = _import(client, doc)
    assert response.status_code == 200, response.text
    assert response.json()["data"]["id"]


def test_declared_plus_definition_over_the_ceiling_refuses_before_reading(client, store, monkeypatch):  # noqa: F811
    """Review 2026-12-27 (survivor r_toolarge): the ceiling set AFTER import, between the declared bytes and the declared
    bytes plus the definition, refuses at the route with no body byte read."""
    doc, data = v2_document()
    probe = _import(client, doc).json()["data"]
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", len(data) + 1)
    body = Gen(data)
    response = _put(client, probe["id"], body)
    assert response.json()["error"]["code"] == "PROBE_HEAD_TOO_LARGE", response.text
    assert response.json()["error"]["details"]["definition_bytes"] > 1
    assert response.json()["error"]["next"] == "miserver_set_environment"  # 055 11.1
    assert body.pulled == 0


# ── 055 11.1: the arm-time hint resolves the refusal ─────────────────────────────────────────────────────────────


def test_a_stored_file_changed_on_disk_is_refused_then_fixed_by_the_upload_it_names(client, store, monkeypatch):  # noqa: F811
    """The store's `sha256` refusal names `miserver_upload_probe_weights`; that upload must store the file again, not
    answer "ready" over the changed bytes (the route's idempotent answer reads `has()`)."""
    import asyncio

    from miserver.core.errors import ProbeHeadTensorMismatchError

    _served(monkeypatch, 64 * MIB)
    doc, data = v2_document()
    probe = _import(client, doc).json()["data"]
    assert _put(client, probe["id"], Gen(data)).status_code == 200
    sha = doc["head"]["weights_file"]["sha256"]
    path = store.path_for(sha)
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 1
    path.write_bytes(bytes(raw))
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        asyncio.run(store.load_verified(sha))
    assert (err.value.details["reason"], err.value.next_tool) == ("sha256", "miserver_upload_probe_weights")
    body = Gen(data)
    response = _put(client, probe["id"], body)
    assert response.status_code == 200, response.text
    assert body.pulled > 0, "the upload answered without reading: the hint would loop"
    assert set(asyncio.run(store.load_verified(sha))) == {t["name"] for t in doc["head"]["weights_file"]["tensors"]}


# ── two probes, one head file (FR-055.6 retention, M19) ─────────────────────────


def test_a_head_file_two_probes_share_outlives_the_first_delete(client, store, monkeypatch):  # noqa: F811
    """Import, upload, a second import of the same head (ready without an upload), delete one, delete the other: the
    real `_referenced` count decides. The file stays, and still loads, until its last probe is deleted."""
    _served(monkeypatch, 64 * MIB)
    doc, data = v2_document()
    sha = doc["head"]["weights_file"]["sha256"]
    first = _import(client, doc).json()["data"]
    assert _put(client, first["id"], data).status_code == 200
    second = _import(client, {**doc, "name": "shares-the-head"}).json()["data"]
    assert second["id"] != first["id"] and second["head_state"] == "ready"
    assert client.delete(f"/api/probes/{first['id']}").status_code == 200
    assert store.has(sha), "deleting one probe removed the file another ready probe names"
    assert store.load_verified_sync(sha)
    assert client.delete(f"/api/probes/{second['id']}").status_code == 200
    assert not store.has(sha)

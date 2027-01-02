"""055 FTASKS 3.3 (store half), 3.4, 3.5, 3.6: the content-addressed probe weights store.

Bodies are async generators that count what was pulled from them, so "stopped at once" is a measured number, never
an assumption; nothing allocates the sizes it refuses. M5, M6, M19, M20, M21, M22, M23, M26, M31 (FTDD §10).
"""

from __future__ import annotations

import errno
import hashlib
import json
import struct
import tracemalloc
from pathlib import Path

import pytest
import torch

from miserver.core.errors import (
    InsufficientStorageError,
    ProbeHeadNotReadyError,
    ProbeHeadShaMismatchError,
    ProbeHeadSizeMismatchError,
    ProbeHeadTensorMismatchError,
    ProbeHeadTooLargeError,
)
from miserver.ml.probe_weights_layout import expected
from miserver.services import probe_head_store as store_module
from miserver.services.probe_head_store import ProbeHeadStore, check_header
from tests.support.probe_weights import SCHEMAS, layout_of, v2_document

pytestmark = pytest.mark.asyncio

CHUNK = 64 * 1024


class Body:
    """An async body of `total` bytes in `chunk` pieces (lazily made), counting how many were pulled."""

    def __init__(self, data: bytes | None = None, *, total: int | None = None, chunk: int = CHUNK) -> None:
        self.data, self.total, self.chunk = data, total if data is None else len(data), chunk
        self.pulled = 0
        self.chunks = 0

    async def __aiter__(self):
        sent = 0
        while sent < self.total:
            n = min(self.chunk, self.total - sent)
            block = self.data[sent:sent + n] if self.data is not None else b"\0" * n
            sent += n
            self.pulled += n
            self.chunks += 1
            yield block


def _staging_left(root: Path) -> list[Path]:
    return [p for p in root.glob(".staging-*")] if root.exists() else []


@pytest.fixture
def setup(tmp_path):
    doc, data = v2_document()
    ref = doc["head"]["weights_file"]
    return ProbeHeadStore(tmp_path), {"sha256": ref["sha256"], "bytes": ref["bytes"]}, layout_of(doc), data, tmp_path


async def test_a_good_file_lands_under_its_digest(setup):
    store, declared, layout, data, root = setup
    body = Body(data, chunk=100)
    received = await store.receive(body.__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    assert (received.sha256, received.bytes) == (declared["sha256"], len(data))
    assert (root / "heads" / f"{declared['sha256']}.safetensors").read_bytes() == data
    assert store.has(declared["sha256"]) and not _staging_left(root)


async def test_one_flipped_byte_is_a_sha_mismatch_and_nothing_is_stored(setup):  # M5
    store, declared, layout, data, root = setup
    bad = bytearray(data)
    bad[-1] ^= 0x01
    with pytest.raises(ProbeHeadShaMismatchError):
        await store.receive(Body(bytes(bad)).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    assert not (root / "heads").exists() or not any((root / "heads").iterdir())
    assert not _staging_left(root)


async def test_one_byte_longer_stops_at_declared_plus_one_chunk(setup):  # M21
    store, declared, layout, data, root = setup
    body = Body(data + b"\0" * (10 * 100), chunk=100)
    with pytest.raises(ProbeHeadSizeMismatchError) as err:
        await store.receive(body.__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    assert err.value.details["reason"] == "longer_than_declared"
    assert body.pulled <= declared["bytes"] + 100
    assert not _staging_left(root)


async def test_one_byte_shorter_is_refused(setup):  # M22
    store, declared, layout, data, root = setup
    with pytest.raises(ProbeHeadSizeMismatchError) as err:
        await store.receive(Body(data[:-1]).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    assert err.value.details["reason"] == "shorter_than_declared"
    assert not _staging_left(root)


async def test_oversize_while_streaming_is_memory_bounded(tmp_path):  # M20
    ceiling = 8 * 1024 * 1024
    declared = {"sha256": "0" * 64, "bytes": 1024 ** 3}
    body = Body(total=1024 ** 3, chunk=CHUNK)
    store = ProbeHeadStore(tmp_path)
    tracemalloc.start()
    try:
        with pytest.raises(ProbeHeadTooLargeError) as err:
            await store.receive(body.__aiter__(), declared=declared,
                                layout=expected(None, 4), ceiling=ceiling)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert err.value.details["ceiling"] == ceiling
    assert body.pulled <= ceiling + CHUNK
    assert peak < 4 * CHUNK + 512 * 1024
    assert not _staging_left(tmp_path)


async def test_enospc_from_the_staging_write_is_insufficient_storage(setup, monkeypatch):  # M31
    store, declared, layout, data, root = setup
    real_open = open
    calls = {"n": 0}

    class Full:
        def __init__(self, handle):
            self.h = handle

        def write(self, chunk):
            calls["n"] += 1
            if calls["n"] == 2:
                raise OSError(errno.ENOSPC, "No space left on device")
            return self.h.write(chunk)

        def __getattr__(self, name):
            return getattr(self.h, name)

    def fake_open(path, mode="r", *a, **k):
        handle = real_open(path, mode, *a, **k)
        return Full(handle) if "w" in mode and str(path).endswith("weights.safetensors") else handle

    monkeypatch.setattr("builtins.open", fake_open)
    with pytest.raises(InsufficientStorageError) as err:
        await store.receive(Body(data, chunk=100).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    assert err.value.details["need_bytes"] == declared["bytes"]
    assert "free_bytes" in err.value.details and err.value.details["written_bytes"] == 100
    assert err.value.next_tool == "miserver_delete_probe"  # 055 11.1
    assert not _staging_left(root)


# ── 3.4 the header check (M23) ────────────────────────────────────────────────


def _file(tmp_path: Path, header: dict, data_bytes: int, *, pad: int = 0) -> Path:
    raw = json.dumps(header, separators=(",", ":")).encode() + b" " * pad
    path = tmp_path / "w.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * data_bytes)
    return path


def _header(layout) -> dict:
    out, off = {"__metadata__": {"format": "pt"}}, 0
    for t in layout.tensors:
        n = 4 * t.numel
        out[t.name] = {"dtype": "F32", "shape": list(t.shape), "data_offsets": [off, off + n]}
        off += n
    return out


LAYOUT = expected({"type": "mlp", "params": {"hidden_widths": [3], "norm": "none"}}, 4)


async def test_a_right_header_passes(tmp_path):
    check_header(_file(tmp_path, _header(LAYOUT), LAYOUT.data_bytes), LAYOUT)


@pytest.mark.parametrize("mutate,reason", [
    (lambda h: h.update({"extra": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}), "names"),
    (lambda h: h.pop("layers.1.bias"), "names"),
    (lambda h: h["mean"].update({"dtype": "F16"}), "dtype"),
    (lambda h: h["layers.0.weight"].update({"shape": [4, 3]}), "shape"),
    (lambda h: [h[k].update({"data_offsets": [h[k]["data_offsets"][0] + 4, h[k]["data_offsets"][1] + 4]})
                for k in ("layers.1.weight", "layers.1.bias")], "offsets"),
    # Review 2026-12-27 (survivor s_cursor): an overlap followed by an equal gap ends at the right byte, so only the
    # contiguity check refuses it.
    (lambda h: h["layers.0.bias"].update({"data_offsets": [h["layers.0.bias"]["data_offsets"][0] - 4,
                                                           h["layers.0.bias"]["data_offsets"][1] - 4]}), "offsets"),
])
async def test_each_header_reason(tmp_path, mutate, reason):
    header = _header(LAYOUT)
    mutate(header)
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        check_header(_file(tmp_path, header, LAYOUT.data_bytes + 4), LAYOUT)
    assert err.value.details["reason"] == reason


async def test_a_broken_shape_chain_is_refused_as_shape(tmp_path):
    """FR-055.6 (2026-12-30): layers that do not chain are refused under `shape`, in the header and in the definition's
    own tensor list; each entry is consistent with its offsets, so nothing but the exact shape can refuse it."""
    from miserver.ml.probe_weights_layout import compare_declared

    header, off = _header(LAYOUT), 0
    header["layers.1.weight"]["shape"] = [1, 5]      # layer 0 puts out 3
    for t in LAYOUT.tensors:
        n = 4 * torch.Size(header[t.name]["shape"]).numel()
        header[t.name]["data_offsets"] = [off, off + n]
        off += n
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        check_header(_file(tmp_path, header, off), LAYOUT)
    assert (err.value.details["reason"], err.value.details["tensor"]) == ("shape", "layers.1.weight")
    declared = [{**t.as_dict(), "shape": header[t.name]["shape"]} for t in LAYOUT.tensors]
    refused = compare_declared(LAYOUT, declared)
    assert (refused["reason"], refused["tensor"]) == ("shape", "layers.1.weight")


async def test_an_oversized_header_is_refused_before_it_is_read(tmp_path):
    path = _file(tmp_path, _header(LAYOUT), LAYOUT.data_bytes, pad=LAYOUT.header_bound)
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        check_header(path, LAYOUT)
    assert err.value.details["reason"] == "header_length"


HEADER_CASES = json.loads((SCHEMAS / "probe-weights-header-cases.json").read_text())


@pytest.mark.parametrize("entry", HEADER_CASES["entries"], ids=lambda e: f"{e['architecture']}-{e['d_model']}")
async def test_the_exporters_real_headers_pass(tmp_path, entry):
    """miWorkbench's streaming writer's own headers (vendored), with the data region they declare."""
    layout = expected({"type": entry["architecture"], "params": entry["params"]}, entry["d_model"])
    assert (layout.header_bound, layout.data_bytes) == (entry["header_bound"], entry["data_bytes"])
    raw = entry["header"].encode()
    assert len(raw) == entry["header_length"]
    path = tmp_path / "w.safetensors"
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * entry["data_bytes"])
    assert path.stat().st_size == entry["bytes"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == entry["file_sha256"]
    check_header(path, layout)


# ── 3.6 load_verified ──────────────────────────────────────────────────────────


async def test_load_verified_reads_a_stored_file_and_refuses_a_changed_one(setup):
    store, declared, layout, data, root = setup
    await store.receive(Body(data).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    tensors = await store.load_verified(declared["sha256"])
    assert set(tensors) == set(layout.names)
    path = root / "heads" / f"{declared['sha256']}.safetensors"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0x01
    path.write_bytes(bytes(raw))
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        await store.load_verified(declared["sha256"])
    assert err.value.details["reason"] == "sha256"
    # 055 11.1: both name the upload, and the changed bytes are gone so that upload stores the file again
    assert (err.value.next_tool, err.value.details["removed"]) == ("miserver_upload_probe_weights", True)
    assert not path.exists() and not store.has(declared["sha256"])
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        await store.load_verified(declared["sha256"])
    assert err.value.details["reason"] == "missing"
    assert err.value.next_tool == "miserver_upload_probe_weights"


class _Row:
    def __init__(self, **kw):
        self.__dict__.update(kw)


async def test_an_awaiting_probe_is_refused_before_any_file_read(monkeypatch):  # M26
    from miserver.services import probe_arming

    called = []
    monkeypatch.setattr(store_module.ProbeHeadStore, "load_verified",
                        lambda self, sha: called.append(sha))
    with pytest.raises(ProbeHeadNotReadyError) as err:
        await probe_arming.verified_head_tensors(_Row(id="pr_x", head_state="awaiting_weights",
                                                      head_sha256="a" * 64))
    assert err.value.next_tool == err.value.details["next"]["tool"] == "miserver_upload_probe_weights"  # 055 11.1
    assert called == []
    assert await probe_arming.verified_head_tensors(_Row(id="pr_v1", head_state="ready",
                                                         head_sha256=None)) is None


async def _arm_check_with(monkeypatch, probe):
    """`ProbeArmingService.check` up to the head gate, the gates before it passed; spies the build after it."""
    from miserver.services import probe_arming

    built = []
    monkeypatch.setattr(probe_arming, "identity_refusal", lambda p, loaded: None)
    monkeypatch.setattr(probe_arming.layer_meaning, "refuse_if_changed", lambda *a, **k: None)
    monkeypatch.setattr(probe_arming, "scope_refusal", lambda p: None)
    monkeypatch.setattr(probe_arming, "armed_probe_from_row", lambda *a, **k: built.append(a) or 1 / 0)
    service = probe_arming.ProbeArmingService.__new__(probe_arming.ProbeArmingService)
    try:
        await service.check(probe, model=None, loaded=None, forward=None, executor=None,
                            acknowledge_below_rung2=True)
    finally:
        pass
    return built


async def test_the_arm_check_refuses_an_awaiting_head_and_builds_nothing(monkeypatch):  # M26 wiring
    probe = _Row(id="pr_a", head_state="awaiting_weights", head_sha256="a" * 64, rung=2, layer=0,
                 scope="all", definition={})
    built = []
    with pytest.raises(ProbeHeadNotReadyError):
        built = await _arm_check_with(monkeypatch, probe)
    assert built == []


async def test_the_arm_check_refuses_a_changed_file_and_builds_nothing(setup, monkeypatch):  # M6
    store, declared, layout, data, root = setup
    await store.receive(Body(data).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    path = root / "heads" / f"{declared['sha256']}.safetensors"
    raw = bytearray(path.read_bytes())
    raw[-1] ^= 0x01
    path.write_bytes(bytes(raw))
    monkeypatch.setattr(store_module, "get_probe_head_store", lambda: store)
    probe = _Row(id="pr_b", head_state="ready", head_sha256=declared["sha256"], rung=2, layer=0,
                 scope="all", definition={})
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        await _arm_check_with(monkeypatch, probe)
    assert err.value.details["reason"] == "sha256"
    assert err.value.next_tool == "miserver_upload_probe_weights"  # 055 11.1


# ── 3.5 release and startup (M19) ──────────────────────────────────────────────


async def test_release_keeps_a_shared_file_until_no_ready_probe_names_it(setup, monkeypatch):
    store, declared, layout, data, root = setup
    await store.receive(Body(data).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    refs = {"n": 1}

    async def referenced(self, sha, session=None):
        return refs["n"]

    monkeypatch.setattr(ProbeHeadStore, "_referenced", referenced)
    assert await store.release(declared["sha256"]) is False and store.has(declared["sha256"])
    refs["n"] = 0
    assert await store.release(declared["sha256"]) is True and not store.has(declared["sha256"])


async def test_startup_sweeps_staging_and_unreferenced_files(setup, monkeypatch):
    store, declared, layout, data, root = setup
    await store.receive(Body(data).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    (root / ".staging-dead").mkdir()
    (root / ".staging-dead" / "weights.safetensors").write_bytes(b"x")
    orphan = root / "heads" / f"{'c' * 64}.safetensors"
    orphan.write_bytes(b"y")

    async def referenced(self):
        return {declared["sha256"]}

    monkeypatch.setattr(ProbeHeadStore, "referenced_digests", referenced)
    counts = await store.startup()
    assert counts == {"staging_removed": 1, "unreferenced_removed": 1}
    assert store.has(declared["sha256"]) and not orphan.exists() and not _staging_left(root)


def test_lifespan_calls_probe_head_startup_once():
    """`main.lifespan` runs the sweep (the precedent of `test_lifespan_calls_jlens_startup_once`)."""
    import ast
    import inspect

    import miserver.main as main

    tree = ast.parse(inspect.getsource(main.lifespan))
    calls = [n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
    assert calls.count("probe_head_startup") == 1


# ── the import and the delete use the store (FTDD §6.7 step 7; 3.5) ─────────────


async def test_an_import_whose_file_is_stored_is_ready_and_delete_releases(setup, monkeypatch, test_session):
    from miserver.db.repositories.probe_repository import ProbeRepository
    from miserver.services.probe_service import ProbeService

    store, declared, layout, data, root = setup
    monkeypatch.setattr(store_module, "get_probe_head_store", lambda: store)
    doc, _ = v2_document()
    service = ProbeService(ProbeRepository(test_session))
    awaiting = await service.import_definition(doc)
    assert awaiting.head_state == "awaiting_weights"
    await store.receive(Body(data).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    doc["name"] = "second"
    ready = await service.import_definition(doc)
    assert ready.head_state == "ready"
    released = []

    async def spy(self, sha, session=None):
        released.append(sha)
        return False

    monkeypatch.setattr(ProbeHeadStore, "release", spy)
    await service.delete(ready.id)
    assert released == [declared["sha256"]]


async def test_a_file_with_the_declared_digest_but_another_layout_is_refused(setup):
    """The digest only proves the bytes are the declared ones; the header check proves they are this head (NC13)."""
    from tests.support.probe_weights import weights_bytes

    store, _, layout, _, root = setup
    other = weights_bytes(expected({"type": "mlp", "params": {"hidden_widths": [5], "norm": "none"}}, 4))
    declared = {"sha256": hashlib.sha256(other).hexdigest(), "bytes": len(other)}
    with pytest.raises(ProbeHeadTensorMismatchError) as err:
        await store.receive(Body(other).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    assert err.value.details["reason"] == "names"
    assert not store.has(declared["sha256"]) and not _staging_left(root)


async def test_the_arming_seam_reads_the_real_store(setup, monkeypatch):
    """`probe_arming._StoreSource` (production `head_source`) is the store's verified load, by digest."""
    from miserver.services import probe_arming

    store, declared, layout, data, root = setup
    await store.receive(Body(data).__aiter__(), declared=declared, layout=layout, ceiling=10**9)
    monkeypatch.setattr(store_module, "get_probe_head_store", lambda: store)
    assert isinstance(probe_arming.head_source, probe_arming._StoreSource)
    tensors = probe_arming._StoreSource().load_verified(declared["sha256"])
    assert set(tensors) == set(layout.names)

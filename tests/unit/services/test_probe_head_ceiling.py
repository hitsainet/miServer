"""055 FTASKS 3.2a (FTDD §6.5a, IC-055-19/20; suite D20): the probe-head ceiling, derived from the model.

Every row of miWorkbench 069's vendored `probe-head-ceiling-cases.json` through the pure rule; the checkpoint bytes
read from REAL files (safetensors headers; a stray `.bin` beside them not added; `.bin`-only by file size; a damaged
header by file size); the live resolver against database rows and a fake served model whose bytes come from a tiny
real `nn.Module` through the loader's own helper. M28 (override branch), M29 (`parameter_bytes` assignment).
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from miserver.core.config import settings
from miserver.ml.checkpoint_inspect import checkpoint_weights_bytes
from miserver.services import probe_head_ceiling as ceiling_module
from miserver.services.checkpoint_store import tensor_bytes
from miserver.services.probe_head_ceiling import Ceiling, resolve, resolve_ceiling

CASES = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas"
                    / "probe-head-ceiling-cases.json").read_text())
SOURCE = {"override": "override", "checkpoint_headers": "checkpoint", "weight_files": "checkpoint",
          "served_model": "served_model"}


def _checkpoint_bytes(row) -> int | None:
    """What this server reads from a row's checkpoint: header bytes, else file bytes; the largest quantization row."""
    rows = row["quantization_rows"] or ([row["checkpoint"]] if row["checkpoint"] else [])
    sizes = [r["header_tensor_bytes"] if r["header_tensor_bytes"] is not None else r["weight_file_bytes"]
             for r in rows]
    sizes = [s for s in sizes if s is not None]
    return max(sizes) if sizes else None


@pytest.mark.parametrize("row", CASES["rows"], ids=lambda r: r["name"])
def test_every_shared_case_row(row):
    got = resolve_ceiling(row["override_bytes"], _checkpoint_bytes(row), row["served_parameter_bytes"])
    want = row["expected"]
    if want["bytes"] is None:
        assert got is None and want["basis"] == "unknown"
    else:
        assert got == Ceiling(want["bytes"], SOURCE[want["basis"]])


# ── the checkpoint's stored bytes, from real files ─────────────────────────────


def _safetensors(path: Path, numel: int) -> int:
    save_file({"w": torch.zeros(numel, dtype=torch.float32)}, str(path))
    return 4 * numel


def test_safetensors_headers_count_and_a_stray_bin_is_not_added(tmp_path):
    data = _safetensors(tmp_path / "model.safetensors", 1000)
    (tmp_path / "pytorch_model.bin").write_bytes(b"\0" * 5000)
    (tmp_path / "training_args.pt").write_bytes(b"\0" * 7000)
    assert checkpoint_weights_bytes(str(tmp_path)) == data


def test_sharded_safetensors_sum_their_headers(tmp_path):
    a = _safetensors(tmp_path / "model-00001-of-00002.safetensors", 300)
    b = _safetensors(tmp_path / "model-00002-of-00002.safetensors", 200)
    assert checkpoint_weights_bytes(str(tmp_path)) == a + b


def test_a_bin_only_checkpoint_counts_file_sizes(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"\0" * 10240)
    assert checkpoint_weights_bytes(str(tmp_path)) == 10240


def test_a_damaged_header_counts_the_safetensors_file_size(tmp_path):
    (tmp_path / "model.safetensors").write_bytes(b"\xff" * 40)
    assert checkpoint_weights_bytes(str(tmp_path)) == 40


def test_no_weight_file_is_unknown(tmp_path):
    (tmp_path / "config.json").write_text("{}")
    assert checkpoint_weights_bytes(str(tmp_path)) is None
    assert checkpoint_weights_bytes(None) is None


# ── the served model's bytes: the loader's helper on a real module ────────────


class Tiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = torch.nn.Embedding(16, 8)
        self.head = torch.nn.Linear(8, 16, bias=False)
        self.head.weight = self.embed.weight  # tied: counted once


def test_tensor_bytes_counts_a_tied_tensor_once():
    assert tensor_bytes(Tiny()) == 16 * 8 * 4


def test_the_loader_records_parameter_bytes(monkeypatch):  # M29
    """`TransformersLoader`'s LoadedModel carries `tensor_bytes(model)`: read off the source, the assignment the
    load builds (`parameter_bytes=parameter_bytes`) and the measurement it assigns."""
    import ast
    import inspect

    from miserver.ml import transformers_loader

    tree = ast.parse(inspect.getsource(transformers_loader))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and getattr(n.func, "id", None) == "LoadedModel"]
    assert calls and all(any(k.arg == "parameter_bytes" for k in c.keywords) for c in calls)
    assigns = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
               and any(getattr(t, "id", None) == "parameter_bytes" for t in n.targets)
               and isinstance(n.value, ast.Call) and getattr(n.value.func, "id", None) == "tensor_bytes"]
    assert len(assigns) == 1


# ── the live resolver ──────────────────────────────────────────────────────────


MIB = 1024 * 1024
REPO = "example-org/example-model"


@pytest.fixture
def no_override(monkeypatch):
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", None)


def _served(monkeypatch, *, model_id: int, parameter_bytes: int):
    current = SimpleNamespace(model_id=model_id, model_name="x", parameter_bytes=parameter_bytes)
    monkeypatch.setattr(ceiling_module, "_served", lambda: current)


async def _row(session, *, repo_id: str, cache_path: str):
    from miserver.db.models.model import Model, ModelSource, ModelStatus, QuantizationType

    row = Model(name=repo_id, source=ModelSource.HUGGINGFACE, repo_id=repo_id, quantization=QuantizationType.FP16,
                cache_path=cache_path, status=ModelStatus.READY)
    session.add(row)
    await session.commit()
    return row


@pytest.mark.asyncio
async def test_unknown_with_nothing(test_session, no_override):
    assert await resolve({"hf_id": REPO}, test_session) is None


@pytest.mark.asyncio
async def test_the_served_model_when_no_checkpoint_bytes(test_session, no_override, monkeypatch):
    row = await _row(test_session, repo_id=REPO, cache_path="/nonexistent-055-empty")
    _served(monkeypatch, model_id=row.id, parameter_bytes=64 * MIB)
    assert await resolve({"hf_id": REPO}, test_session) == Ceiling(64 * MIB, "served_model")
    # another repo's served model is not this probe's
    assert await resolve({"hf_id": "other/repo"}, test_session) is None


@pytest.mark.asyncio
async def test_the_checkpoint_wins_over_the_served_model(test_session, no_override, monkeypatch, tmp_path):
    data = _safetensors(tmp_path / "model.safetensors", 1000)
    row = await _row(test_session, repo_id=REPO, cache_path=str(tmp_path))
    _served(monkeypatch, model_id=row.id, parameter_bytes=64 * MIB)
    assert await resolve({"hf_id": REPO}, test_session) == Ceiling(data, "checkpoint")


@pytest.mark.asyncio
async def test_the_override_wins_both_ways(test_session, monkeypatch):  # M28
    row = await _row(test_session, repo_id=REPO, cache_path="/nonexistent-055-empty")
    _served(monkeypatch, model_id=row.id, parameter_bytes=64 * MIB)
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 16 * MIB)
    assert await resolve({"hf_id": REPO}, test_session) == Ceiling(16 * MIB, "override")
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 256 * MIB)
    assert await resolve({"hf_id": REPO}, test_session) == Ceiling(256 * MIB, "override")


@pytest.mark.asyncio
async def test_the_definition_bound_is_its_own_setting_never_the_model(test_session, no_override, monkeypatch):
    """Review F2: the definition body bound is PROBE_DEFINITION_MAX_BYTES (default 64 MiB), never the head ceiling
    derived from a model (gigabytes) nor the head override; never below the v1 cap."""
    from miserver.core.config import Settings

    assert Settings().PROBE_DEFINITION_MAX_BYTES == 64 * MIB
    row = await _row(test_session, repo_id=REPO, cache_path="/nonexistent-055-empty")
    _served(monkeypatch, model_id=row.id, parameter_bytes=16 * 1024 * MIB)
    monkeypatch.setattr(settings, "PROBE_DEFINITION_MAX_BYTES", 4 * MIB)
    assert ceiling_module.definition_bound() == 4 * MIB
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 256 * MIB)
    assert ceiling_module.definition_bound() == 4 * MIB
    monkeypatch.setattr(settings, "PROBE_DEFINITION_MAX_BYTES", 1024)
    assert ceiling_module.definition_bound() == settings.PROBE_MAX_IMPORT_BYTES
    with pytest.raises(ValueError):
        Settings(PROBE_DEFINITION_MAX_BYTES=1024)


def test_check_free_space_takes_a_factor(monkeypatch, tmp_path):
    import shutil

    from miserver.core.errors import InsufficientStorageError
    from miserver.services.checkpoint_store import check_free_space

    monkeypatch.setattr(shutil, "disk_usage", lambda p: SimpleNamespace(free=1000))
    check_free_space(tmp_path, 1000, factor=1.0)
    with pytest.raises(InsufficientStorageError):
        check_free_space(tmp_path, 1000)  # the default checkpoint factor (1.10)


def test_the_override_minimum_is_the_v1_cap():
    from pydantic import ValidationError

    from miserver.core.config import Settings

    with pytest.raises(ValidationError):
        Settings(PROBE_HEAD_MAX_BYTES=settings.PROBE_MAX_IMPORT_BYTES - 1)
    assert Settings().PROBE_HEAD_MAX_BYTES is None


# ── review 2026-12-27: two survivors pinned ───────────────────────────────────


def test_consolidated_beside_model_shards_is_not_counted_twice(tmp_path):
    """Survivor c_named: `consolidated.safetensors` is a second copy of `model*.safetensors`; only the model files count."""
    data = _safetensors(tmp_path / "model.safetensors", 1000)
    _safetensors(tmp_path / "consolidated.safetensors", 1000)
    assert checkpoint_weights_bytes(str(tmp_path)) == data


@pytest.mark.asyncio
async def test_the_largest_quantization_row_of_a_repo_is_the_ceiling(test_session, no_override, tmp_path):
    """Survivor c_max: a repo downloaded at two quantizations takes the LARGER stored bytes (D20, FTDD §6.5a)."""
    small_dir, big_dir = tmp_path / "q4", tmp_path / "fp16"
    small_dir.mkdir()
    big_dir.mkdir()
    small = _safetensors(small_dir / "model.safetensors", 100)
    big = _safetensors(big_dir / "model.safetensors", 1000)
    from miserver.db.models.model import Model, ModelSource, ModelStatus, QuantizationType

    for name, path, quant in (("q4", small_dir, QuantizationType.Q4), ("fp16", big_dir, QuantizationType.FP16)):
        test_session.add(Model(name=f"{REPO}-{name}", source=ModelSource.HUGGINGFACE, repo_id=REPO,
                               quantization=quant, cache_path=str(path), status=ModelStatus.READY))
    await test_session.commit()
    assert small < big
    assert await resolve({"hf_id": REPO}, test_session) == Ceiling(big, "checkpoint")


@pytest.mark.asyncio
async def test_a_gguf_row_counts_only_its_own_quantization_files(test_session, no_override, monkeypatch, tmp_path):
    """055 P0 spike, GGUF half (closed 2026-12-28): a GGUF repo holds several quantizations side by side; the row
    records the files it needs (`gguf_files`, several when split into parts), and its checkpoint bytes are theirs
    alone, read from disk. The llama.cpp loader leaves `parameter_bytes` 0, so the served model is no source."""
    from miserver.db.models.model import Model, ModelSource, ModelStatus, QuantizationType

    (tmp_path / "m-Q4_K_M-00001-of-00002.gguf").write_bytes(b"\0" * 700)
    (tmp_path / "m-Q4_K_M-00002-of-00002.gguf").write_bytes(b"\0" * 300)
    (tmp_path / "m-Q8_0.gguf").write_bytes(b"\0" * 5000)  # another quantization in the same folder: not this row's
    row = Model(name=f"{REPO}-q4km", source=ModelSource.HUGGINGFACE, repo_id=REPO, quantization=QuantizationType.Q4,
                cache_path=str(tmp_path), status=ModelStatus.READY,
                gguf_files=["m-Q4_K_M-00001-of-00002.gguf", "m-Q4_K_M-00002-of-00002.gguf"])
    test_session.add(row)
    await test_session.commit()
    _served(monkeypatch, model_id=row.id, parameter_bytes=0)
    assert await resolve({"hf_id": REPO}, test_session) == Ceiling(1000, "checkpoint")
    # A part gone from disk: the row's bytes are unknown, not a partial sum, and nothing else resolves.
    (tmp_path / "m-Q4_K_M-00002-of-00002.gguf").unlink()
    assert await resolve({"hf_id": REPO}, test_session) is None

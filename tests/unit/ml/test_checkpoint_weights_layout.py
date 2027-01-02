"""DEBT-055-c (closed 2026-12-28): a checkpoint's stored weight bytes are read at ONE revision, each real file once, and
nothing under a hidden folder, for both readers (`checkpoint_weights_bytes`, the probe head ceiling; and
`checkpoint_weights_mb`, GPU placement).

The reader walked the cache path recursively, so an HF hub cache repository (`snapshots/<revision>/` per revision it
ever fetched) counted every revision, a blob reached through two snapshot symlinks counted twice, and a file under
`.cache/huggingface/` (a `local_dir` download's bookkeeping) counted too. miServer's own downloader writes flat
`local_dir` folders (`ModelDownloader._get_local_dir`), verified in the code; a model added by path can be a hub cache.
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from miserver.ml.checkpoint_inspect import checkpoint_weights_bytes, checkpoint_weights_mb

MIB = 1024 * 1024


def _st(path: Path, numel: int) -> int:
    """A real safetensors file of `numel` float32 values; its tensor data bytes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({"w": torch.zeros(numel, dtype=torch.float32)}, str(path))
    return 4 * numel


def _hub_repo(root: Path, revisions: dict[str, int], main: str | None) -> Path:
    """`models--org--name/`: one blob per revision, each snapshot's `model.safetensors` a symlink into `blobs/`."""
    repo = root / "models--org--name"
    for i, (revision, numel) in enumerate(revisions.items()):
        blob = repo / "blobs" / f"blob{i}"
        _st(blob, numel)
        snapshot = repo / "snapshots" / revision
        snapshot.mkdir(parents=True)
        (snapshot / "model.safetensors").symlink_to(os.path.relpath(blob, snapshot))
        stamp = time.time() - 100 + i  # later revisions newer
        os.utime(snapshot, (stamp, stamp))
    if main is not None:
        (repo / "refs").mkdir(parents=True)
        (repo / "refs" / "main").write_text(main)
    return repo


def test_a_hub_cache_with_two_revisions_counts_the_one_refs_main_names(tmp_path):
    repo = _hub_repo(tmp_path, {"aaa": 1000, "bbb": 3000}, main="aaa")
    assert checkpoint_weights_bytes(str(repo)) == 4000


def test_without_refs_the_newest_snapshot_is_read(tmp_path):
    repo = _hub_repo(tmp_path, {"aaa": 1000, "bbb": 3000}, main=None)
    assert checkpoint_weights_bytes(str(repo)) == 12000


def test_one_blob_reached_through_two_paths_counts_once(tmp_path):
    data = _st(tmp_path / "model.safetensors", 500)
    (tmp_path / "copy").mkdir()
    (tmp_path / "copy" / "model.safetensors").symlink_to(tmp_path / "model.safetensors")
    assert checkpoint_weights_bytes(str(tmp_path)) == data


def test_a_file_under_a_hidden_folder_is_not_weights(tmp_path):
    data = _st(tmp_path / "model.safetensors", 500)
    _st(tmp_path / ".cache" / "huggingface" / "download" / "model.safetensors", 9000)
    (tmp_path / ".cache" / "huggingface" / "download" / "pytorch_model.bin").write_bytes(b"\0" * 7000)
    assert checkpoint_weights_bytes(str(tmp_path)) == data


def test_a_bin_only_checkpoint_skips_a_hidden_copy_too(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"\0" * 1000)
    (tmp_path / ".cache").mkdir()
    (tmp_path / ".cache" / "pytorch_model.bin").write_bytes(b"\0" * 5000)
    assert checkpoint_weights_bytes(str(tmp_path)) == 1000


def test_placement_reads_the_same_revision_and_the_header_bytes(tmp_path):
    """`checkpoint_weights_mb` (GPU placement) reads one revision too, by its headers' tensor data bytes."""
    repo = _hub_repo(tmp_path, {"aaa": 2 * MIB // 4 * 3, "bbb": 9 * MIB // 4}, main="aaa")
    assert checkpoint_weights_mb(str(repo)) == 6


def test_placement_never_counts_a_training_file(tmp_path):
    (tmp_path / "pytorch_model.bin").write_bytes(b"\0" * (2 * MIB))
    (tmp_path / "optimizer.pt").write_bytes(b"\0" * (4 * MIB))
    assert checkpoint_weights_mb(str(tmp_path)) == 2


def test_placement_counts_tensor_bytes_not_a_large_header(tmp_path):
    """The header rule, not file sizes: a 1 MiB header (`__metadata__`) beside 3 MiB of tensors is 3 MB of weights."""
    save_file({"w": torch.zeros(3 * MIB // 4, dtype=torch.float32)}, str(tmp_path / "model.safetensors"),
              metadata={"pad": "x" * MIB})
    assert (tmp_path / "model.safetensors").stat().st_size > 4 * MIB
    assert checkpoint_weights_mb(str(tmp_path)) == 3

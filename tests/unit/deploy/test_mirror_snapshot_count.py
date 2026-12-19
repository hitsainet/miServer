"""The mirror verifier's snapshot count, run against real git repositories (2026-12-19).

`Verify the published mirror` (sync-to-clean.yml) counted commits reachable from EVERY ref, so the release tag
release.yml leaves on the previous snapshot made every sync after a release fail ("2 commits, should be 1").
The count now leaves release tags (refs/tags/v*) out, requires each to be one parentless snapshot, and still
counts every other ref. This test runs the workflow's own block (between its `>>> snapshot-count` and
`<<< snapshot-count` markers) in a clone of a fixture mirror.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[3]
pytestmark = pytest.mark.skipif(shutil.which("git") is None or shutil.which("bash") is None, reason="needs git and bash")


def _block() -> str:
    steps = yaml.safe_load((ROOT / ".github/workflows/sync-to-clean.yml").read_text())["jobs"]["sync"]["steps"]
    (verify,) = [s for s in steps if s.get("name") == "Verify the published mirror"]
    lines = verify["run"].splitlines()
    start = next(i for i, line in enumerate(lines) if ">>> snapshot-count" in line)
    end = next(i for i, line in enumerate(lines) if "<<< snapshot-count" in line)
    return "\n".join(lines[start:end + 1])


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
           "GIT_COMMITTER_EMAIL": "t@t", "GIT_CONFIG_GLOBAL": os.devnull, "GIT_CONFIG_NOSYSTEM": "1"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _orphan(repo: Path, branch: str, name: str) -> str:
    _git(repo, "checkout", "-q", "--orphan", branch)
    _git(repo, "rm", "-rqf", "--ignore-unmatch", ".")
    (repo / name).write_text(name)
    _git(repo, "add", name)
    _git(repo, "commit", "-qm", name)
    return _git(repo, "rev-parse", "HEAD")


def _verdict(tmp_path: Path, build) -> tuple[int, str]:
    src = tmp_path / "src"
    src.mkdir()
    _git(src, "init", "-q", "-b", "main")
    build(src)
    _orphan(src, "snap", "current")          # the snapshot main publishes
    _git(src, "branch", "-qf", "main", "snap")
    _git(src, "checkout", "-q", "main")
    _git(src, "branch", "-qD", "snap")
    clone = tmp_path / "verify"
    _git(tmp_path, "clone", "-q", str(src), str(clone))
    script = "set -euo pipefail\nFAILED=0\n" + _block() + "\necho FAILED=$FAILED\n"
    out = subprocess.run(["bash", "-c", script], cwd=clone, capture_output=True, text=True, check=True).stdout
    return int(out.strip().rsplit("FAILED=", 1)[1]), out


def test_a_release_tag_on_the_previous_snapshot_passes(tmp_path):
    def build(repo):
        _orphan(repo, "old", "previous")
        _git(repo, "tag", "v0.5.0")
        _git(repo, "checkout", "-q", "--detach")
        _git(repo, "branch", "-qD", "old")
    failed, out = _verdict(tmp_path, build)
    assert failed == 0, out


def test_a_branch_on_old_history_still_fails(tmp_path):
    def build(repo):
        _orphan(repo, "old", "previous")
    failed, out = _verdict(tmp_path, build)
    assert failed == 1, out


def test_a_non_release_tag_on_old_history_still_fails(tmp_path):
    def build(repo):
        _orphan(repo, "old", "previous")
        _git(repo, "tag", "anchor")
        _git(repo, "checkout", "-q", "--detach")
        _git(repo, "branch", "-qD", "old")
    failed, out = _verdict(tmp_path, build)
    assert failed == 1, out


def test_a_release_tag_carrying_history_fails(tmp_path):
    def build(repo):
        _orphan(repo, "old", "first")
        (repo / "second").write_text("second")
        _git(repo, "add", "second")
        _git(repo, "commit", "-qm", "second")
        _git(repo, "tag", "v0.4.0")
        _git(repo, "checkout", "-q", "--detach")
        _git(repo, "branch", "-qD", "old")
    failed, out = _verdict(tmp_path, build)
    assert failed == 1, out


def test_the_leak_scan_still_reads_every_ref():
    steps = yaml.safe_load((ROOT / ".github/workflows/sync-to-clean.yml").read_text())["jobs"]["sync"]["steps"]
    (verify,) = [s for s in steps if s.get("name") == "Verify the published mirror"]
    assert 'git log --all --oneline -- "$p"' in verify["run"]

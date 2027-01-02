"""055 FTASKS 1.1: the six contract files miWorkbench 069 publishes for nonlinear probes, vendored byte-identically.

miWorkbench is the producer. Each copy is pinned three ways (the J-Lens vendoring's pattern,
`tests/unit/test_jlens_vendored_contracts.py`):

1. its SHA-256 is recorded below, so an edit to the copy goes red even where no sibling is checked out (the mirror);
2. its bytes equal the file at ``SOURCE_COMMIT`` in miWorkbench, and ``SOURCE_COMMIT`` is an ancestor of ``PIN_REF``
   (a pin to a rebased-away commit would pass on a local clone and fail in CI; memory `pin-the-producers-main-commit`);
3. a missing miWorkbench skips loudly, and fails under ``MISERVER_REQUIRE_CROSS_REPO_CHECKS=1``.

``PIN_REF`` is miWorkbench main: 069-A merged there (519d846fa, 2026-12-27); all six files are byte-identical on main
and ``SOURCE_COMMIT`` is its ancestor, so nothing was re-vendored.
"""

from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from tests.support.sibling_repos import REPO_ROOT, cross_repo_checks_required, workbench_repo

#: The miWorkbench commit the copies were taken from (070 feat/070 at 7ee76a6a1, 2026-12-28, bytes unchanged since bb8dcc807; 069-A before).
#: 070 is on miWorkbench main since 2026-12-28 (cafe610f0): 7ee76a6a1 is its ancestor and the eight files are
#: byte-identical there, so `test_the_source_commit_is_on_the_pinned_ref` passes (056 FTASKS 0.3; PR #9 CI fold-in).
SOURCE_COMMIT = "7ee76a6a1203f47bb0aa9b5933de1dad8f27fac6"
#: The miWorkbench ref ``SOURCE_COMMIT`` must be an ancestor of: main, since 069-A merged (519d846fa, 2026-12-27; the
#: six files are byte-identical there).
PIN_REF = "origin/main"

VENDORED = {
    "probe-definition-v2.json": "c57b7ef261be5311a67877cb08078b24658544afc9bab44b502fff2fc0ca1454",
    "probe-identity-cases.json": "7a60da944c0f4ade1f35e9d27bd3086ef4bfd61a095bc49e3d13fd91ec3d65e5",
    "probe-architecture-cases.json": "3ddf499bdbb705b11cee096b11c6bb3fee5f90b5c70fc113b4b08b44fd160a90",
    "mlp-probe-cases.json": "202ee71bc9c6ea1ce82d3ec4a00cb3ac8e7ae1ce59bbe7f94960d2f4eaa23287",
    "probe-weights-header-cases.json": "66c1c35c040b9fe8bc3cac1c015a2d05aac7d8058a456bc289b937177234cfc2",
    "probe-head-ceiling-cases.json": "66058bc66272f550bb738fc7d0bd006e8fdf5beca1194cd47c8bf219f428f404",
    # 056 FTASKS 0.3: miWorkbench 070's barrier heads and the steering rule mi.barrier-steer/1.
    "barrier-probe-cases.json": "e03076653d7197ae8eb2d0b2384d5805cc9a10e78bed417e205de3a84aed2625",
    "barrier-steer-cases.json": "ba8b1ca4a0e42927e6ab0985cde36433aa90141b5abeae478dfaba8f7ce3f825",
}

SCHEMAS = REPO_ROOT / "docs" / "schemas"
WORKBENCH = workbench_repo()


def _need_workbench() -> None:
    if not (WORKBENCH / ".git").exists():
        if cross_repo_checks_required():
            pytest.fail(f"cross-repo checks are required but miWorkbench is not checked out at {WORKBENCH}")
        pytest.skip(f"miWorkbench not checked out at {WORKBENCH}")


def _git(*args: str) -> subprocess.CompletedProcess[bytes]:
    return subprocess.run(["git", "-C", str(WORKBENCH), *args], capture_output=True, check=False)


@pytest.mark.parametrize("name", sorted(VENDORED))
def test_the_vendored_copy_has_its_recorded_digest(name):
    assert hashlib.sha256((SCHEMAS / name).read_bytes()).hexdigest() == VENDORED[name], (
        f"docs/schemas/{name} changed. Re-vendor it from miWorkbench (never edit the copy) and move SOURCE_COMMIT.")


def test_every_nonlinear_probe_contract_is_pinned():
    """FR-055.1's NC (2026-12-30): a name dropped from VENDORED silently dropped its own two byte tests. The files
    themselves say which names must be here."""
    families = ("barrier-*", "mlp-probe-*", "probe-architecture-*", "probe-weights-*", "probe-head-*",
                "probe-identity-*", "probe-definition-v2*")
    assert {p.name for pattern in families for p in SCHEMAS.glob(f"{pattern}.json")} == set(VENDORED)


def test_the_source_commit_is_on_the_pinned_ref():
    _need_workbench()
    candidates = (PIN_REF, PIN_REF.removeprefix("origin/"))
    ref = next((r for r in candidates if _git("rev-parse", "--verify", "--quiet", r).returncode == 0), None)
    assert ref is not None, f"miWorkbench has no {' or '.join(candidates)}: fetch it, or flip PIN_REF to main"
    assert _git("merge-base", "--is-ancestor", SOURCE_COMMIT, ref).returncode == 0, (
        f"source commit {SOURCE_COMMIT} is not an ancestor of miWorkbench {ref}: pin a commit that is on it.")


@pytest.mark.parametrize("name", sorted(VENDORED))
def test_the_vendored_copy_is_the_source_commits_bytes(name):
    _need_workbench()
    shown = _git("show", f"{SOURCE_COMMIT}:docs/schemas/{name}")
    assert shown.returncode == 0, shown.stderr.decode()
    assert (SCHEMAS / name).read_bytes() == shown.stdout


def test_the_head_ceiling_rows_parse_with_their_extra_key():
    """The ceiling rows carry `quantization_rows` beside the basic fields; a reader must accept it (3.2a reads it)."""
    doc = json.loads((SCHEMAS / "probe-head-ceiling-cases.json").read_text())
    assert doc["rows"], "no ceiling rows"
    assert any("quantization_rows" in row for row in doc["rows"])

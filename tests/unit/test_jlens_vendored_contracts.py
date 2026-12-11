"""ENH-016 046 FTASKS 1.1/1.2: the four J-Lens contract files miWorkbench publishes, vendored byte-identically.

miWorkbench is the producer (051-A published the handoff schema and both case files; 050 the identity cases). Each
copy here is pinned three ways:

1. its SHA-256 is recorded below, so an edit to the copy goes red even where no sibling is checked out (the mirror);
2. its bytes equal the file at ``SOURCE_COMMIT`` in miWorkbench, and ``SOURCE_COMMIT`` is an ancestor of miWorkbench
   ``origin/main`` (a pin to a rebased-away train commit would pass on a local clone and fail in CI);
3. its bytes equal miWorkbench's working copy, so a producer change shows up here as drift to re-vendor.

It also checks what the copies are FOR: the production readout path reads a semantic case from the vendored file (so a
mount no longer refuses SEMANTIC ``not_run`` for want of it), and the hand mirror ``JLensHandoff`` names exactly the
schema's fields and accepts every valid handoff case.
"""

from __future__ import annotations

import hashlib
import json
import subprocess

import pytest

from miserver.api.schemas import jlens_handoff as jh
from miserver.services import jlens_readout, jlens_validation
from tests.support.sibling_repos import REPO_ROOT, cross_repo_checks_required, workbench_repo

#: The miWorkbench commit the copies were taken from (051 A1 1.1-1.7; on miWorkbench main at `a28b994d5`).
SOURCE_COMMIT = "8a21014727746f607353165ba5919ad8506fc0b2"

VENDORED = {
    "miworkbench-jlens-handoff-v1.json": "e1b8f8b7d1608e669cac18c6b81e4f735eec730df8c32e7ddc0b91b17e368018",
    "jlens-handoff-cases.json": "0468cf639ad99ca01b96d162ed2c6c8e3e7ae6c676089acd204cbc87be60d8e2",
    "jlens-readout-cases.json": "cf0d20429fdf7012d4207b1f7bb1150a424c9e0c8e13046e5d462571d2828b5d",
    "model-weights-identity-cases.json": "058140b1ee3efe960ebffe163f0bf0384180c05f049b718ef921399a81a4e45c",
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


def test_the_source_commit_is_on_miworkbench_main():
    _need_workbench()
    for ref in ("origin/main", "main"):
        if _git("rev-parse", "--verify", "--quiet", ref).returncode == 0:
            break
    else:
        pytest.fail("miWorkbench has neither origin/main nor main")
    assert _git("merge-base", "--is-ancestor", SOURCE_COMMIT, ref).returncode == 0, (
        f"SOURCE_COMMIT {SOURCE_COMMIT} is not an ancestor of miWorkbench {ref}: pin a commit that is on main.")


@pytest.mark.parametrize("name", sorted(VENDORED))
def test_the_vendored_copy_is_the_source_commits_bytes(name):
    _need_workbench()
    shown = _git("show", f"{SOURCE_COMMIT}:docs/schemas/{name}")
    assert shown.returncode == 0, shown.stderr.decode()
    assert (SCHEMAS / name).read_bytes() == shown.stdout


@pytest.mark.parametrize("name", sorted(VENDORED))
def test_the_vendored_copy_matches_miworkbenchs_working_copy(name):
    _need_workbench()
    assert (SCHEMAS / name).read_bytes() == (WORKBENCH / "docs" / "schemas" / name).read_bytes(), (
        f"miWorkbench's {name} has moved on: re-vendor it byte-identically and move SOURCE_COMMIT.")


def test_the_production_readout_path_reads_a_semantic_case():
    """Without the file every mount refused SEMANTIC `not_run` (046 review, debt 1). The production path, no argument."""
    assert jlens_readout.READOUT_CASES == SCHEMAS / "jlens-readout-cases.json"
    cases = jlens_readout.readout_cases()
    assert cases is not None
    case = jlens_validation.semantic_case_for(cases, "some/model-with-no-own-case")
    assert case is not None and case["case"] == "default"
    for model in cases["semantic"]["per_model"]:
        assert jlens_validation.semantic_case_for(cases, model["model_repo"])["case"] == f"per_model:{model['model_repo']}"


# --- the hand mirror against the vendored schema -------------------------------------------------------------------

_SCHEMA = json.loads((SCHEMAS / "miworkbench-jlens-handoff-v1.json").read_text(encoding="utf-8"))
#: Schema fields the mirror deliberately does not declare (kept as received through `extra="allow"`).
_UNDECLARED = {"Publication": {"published_by"}}


@pytest.mark.parametrize("definition, model", [
    ("JLensHandoff", jh.JLensHandoff), ("HandoffLens", jh.JLensHandoffLens), ("Publication", jh.JLensPublication)])
def test_the_mirror_names_the_schemas_fields(definition, model):
    schema_fields = set(_SCHEMA["$defs"][definition]["properties"])
    mirror_fields = set(model.model_fields)
    assert mirror_fields <= schema_fields, f"mirror fields the schema lacks: {sorted(mirror_fields - schema_fields)}"
    undeclared = schema_fields - mirror_fields
    assert undeclared == _UNDECLARED.get(definition, set())
    if undeclared:
        assert model.model_config.get("extra") == "allow"


def test_the_mirror_kind_is_the_schemas():
    assert _SCHEMA["$defs"]["JLensHandoff"]["properties"]["kind"]["const"] == jh.JLENS_HANDOFF_KIND


_CASES = json.loads((SCHEMAS / "jlens-handoff-cases.json").read_text(encoding="utf-8"))["handoff_cases"]


@pytest.mark.parametrize("case", [c for c in _CASES if c["rule"] is None], ids=lambda c: c["name"])
def test_every_valid_handoff_case_is_accepted(case):
    jh.JLensHandoff.model_validate(case["document"])


@pytest.mark.parametrize("case", [c for c in _CASES if c["rule"] == "R3"], ids=lambda c: c["name"])
def test_every_r3_case_is_refused_at_import_or_at_the_gate(case):
    """R3 here: the publication's local digest (refused by the mirror) or the gate's bound digest (the gate reads
    closed in `jlens_gate`) names another file than `lens.lens_sha256`."""
    try:
        doc = jh.JLensHandoff.model_validate(case["document"])
    except ValueError:
        return
    assert jh.gate_bound_digest(doc.gate) != doc.lens.lens_sha256


def test_the_case_file_has_cases_of_both_kinds():
    assert sum(c["rule"] is None for c in _CASES) >= 3 and sum(c["rule"] == "R3" for c in _CASES) >= 2

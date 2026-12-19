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

#: The miWorkbench commit the copies were taken from (051 A1 1.1-1.7; moved to 057-A `aea29dcc7` on 2026-12-17; to 057-C `77f2af3bb` on 2026-12-18).
SOURCE_COMMIT = "77f2af3bba6d05f49a814864954e6882a3046a15"

#: ENH-016 Phase 3: readout cases v2 (the `acceptance` rule) and the reference's evaluation sets, from miWorkbench
#: B3 (`enh016/b3-passk`, d059691c8). Until that commit is on miWorkbench main the ancestor test below is red: push
#: miWorkbench first.
PHASE3_COMMIT = "d059691c8f68cf39d9dca1e797d5ada01a53b8e3"

VENDORED = {
    "miworkbench-jlens-handoff-v1.json": "24a08b2ec3d9fcc4ad1e135b6cff570f55e14b9424cfde80d1f082a7c3c51206",
    "jlens-handoff-cases.json": "f98cc8e0bdd163ffe15c72fbbba38a200e152a0699cef7d31435d8d4105cd088",
    "jlens-readout-cases.json": "9af4b448c44980910ea64431a7202fff07d7f3a328bc74e29dbb6ca190260c11",
    "model-weights-identity-cases.json": "058140b1ee3efe960ebffe163f0bf0384180c05f049b718ef921399a81a4e45c",
    "jlens-eval-sets/lens-eval-association.json": "d1a98cd4911b594282e74168091c77d849dae18ffe2acb5761074853f327d71c",
    "jlens-eval-sets/lens-eval-multihop.json": "50b7e4c9255291c0ca2a8e94615be9f44531fa57bb1a844e4f9616056d987416",
    "jlens-eval-sets/lens-eval-multilingual.json": "fa70b9bd89416a6d8d985a80dc628b109ae6fd3b25b9275c0fc5065d7ff4a0ef",
    "jlens-eval-sets/lens-eval-order-ops.json": "b203206d16ff628152cc86f3838604e06cb54776f3e14fa1c34f150db8bc7560",
    "jlens-eval-sets/lens-eval-poetry.json": "6aeb3415c5a5c3f3827c9efe63f006de02f5ef39a816bbac68e15e733aba60cc",
    "jlens-eval-sets/lens-eval-typo.json": "9d05e16b7234a57d0773d120a4e1c4e94fd3bc2235a8125d4200a70e60ab17aa",
    "jlens-eval-sets/LICENSE": "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30",
    "jlens-eval-sets/MANIFEST.json": "8cf71786a11959e7036e053db1faf246239894f1356e99994a293efbe307e501",
    "jlens-eval-sets/NOTICE": "b0a1dcfe4d57fe86fbaad0a298a6a50a2720c2189e299a74948bcf08a7d9c6a2",
    "jlens-eval-sets/README.md": "e061d9cce02a1cc651d58a81927833b760d3cef65bf4995126ecbe372a0ebe07",
}


def _source_commit(name: str) -> str:
    return PHASE3_COMMIT if name == "jlens-readout-cases.json" or name.startswith("jlens-eval-sets/") else SOURCE_COMMIT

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
    for commit in (SOURCE_COMMIT, PHASE3_COMMIT):
        assert _git("merge-base", "--is-ancestor", commit, ref).returncode == 0, (
            f"source commit {commit} is not an ancestor of miWorkbench {ref}: pin a commit that is on main.")


@pytest.mark.parametrize("name", sorted(VENDORED))
def test_the_vendored_copy_is_the_source_commits_bytes(name):
    _need_workbench()
    shown = _git("show", f"{_source_commit(name)}:docs/schemas/{name}")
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


def test_each_vendored_eval_set_matches_its_manifest_digest():
    """The mount's ACCEPTANCE check refuses a set whose bytes are not the manifest's; the copy must satisfy it."""
    manifest = json.loads((SCHEMAS / "jlens-eval-sets" / "MANIFEST.json").read_text(encoding="utf-8"))
    for name, entry in manifest["sets"].items():
        raw = (SCHEMAS / "jlens-eval-sets" / entry["file"]).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == entry["sha256"], name
        assert len(json.loads(raw)["items"]) == entry["items"], name


def test_the_production_mount_reads_the_vendored_acceptance_rule_and_set():
    from miserver.services import jlens_acceptance

    assert jlens_acceptance.EVAL_SETS_DIR == SCHEMAS / "jlens-eval-sets"
    rule = jlens_readout.readout_cases()["acceptance"]
    assert rule["rule"] == jlens_acceptance.RULE and rule["set"] == "multihop" and rule["k"] == 10
    items, why = jlens_acceptance.load_set(rule["set"])
    assert why is None and len(items) == 93

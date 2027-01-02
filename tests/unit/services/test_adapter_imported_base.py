"""An adapter trained on a miForge saved base imported from the Hub applies to the resident
Hugging Face row when the repository AND revision match; otherwise it is refused
`ADAPTER_BASE_MISMATCH` with `rule == "imported_base"` naming both sides (fail closed).

The saved base is found by its canonical manifest hash (the adapter's `base.manifest_sha256`),
never by parsing the base's name. Regression for the 2026-12-25 refusal of
`llama-adapter-027-7-2c` (an import of the resident's own weights, refused by name).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from miserver.core.errors import AdapterBaseMismatchError
from miserver.services.adapter_artifact import (
    ResidentBase,
    find_imported_base,
    prepare_adapter,
    require_base_match,
    resident_base,
)
from tests.unit.adapter_fixtures import tiny_llama, write_adapter

REPO = "org/some-model"
REV = "0e9e39f249a16976918f6564b8830bc894c89659"
OTHER_REV = "1" * 40
BASE_QNAME = "local:some-model-base@94aa9e835e2d7636:import-some-model-94aa9e835e2d:step-0"


def _canonical(doc) -> str:
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def write_saved_base(root: Path, *, source_kind="hub", source=REPO, revision=REV,
                     run_id="import-some-model-94aa9e835e2d") -> str:
    """A miForge saved-base manifest as `save_base.py` writes it; returns its canonical hash."""
    doc = {
        "base_model": "local:some-model-base@94aa9e835e2d7636", "created_at": "2026-12-24T01:51:58Z",
        "domain": None, "grader_hash": None,
        "imported_from": {"revision": revision, "source": source, "source_kind": source_kind,
                          "source_weights_sha256": "9" * 64},
        "kind": "miforge.checkpoint-manifest", "merged_adapter": None, "name": BASE_QNAME,
        "optimizer": None, "parent": None, "retention": None, "run_id": run_id,
        "schema_version": "1", "selector_hash": None, "signal_source": None, "step": 0,
        "test": None, "weights_sha256": "2" * 64,
    }
    d = root / run_id / "step-000000"
    d.mkdir(parents=True)
    # Written with whitespace and a newline, as a file is: the hash is over canonical bytes.
    (d / "manifest.json").write_text(json.dumps(doc, indent=2) + "\n")
    return _canonical(doc)


def hub_resident(revision=REV) -> ResidentBase:
    row = SimpleNamespace(name="Some-Model", repo_id=REPO, source="huggingface",
                          local_path=None, revision=revision)
    return resident_base(row)


@pytest.fixture
def root(tmp_path) -> Path:
    r = tmp_path / "checkpoints"
    r.mkdir()
    return r


def roots(root: Path):
    return [("primary", str(root))]


class TestResidentRowCarriesRepoAndRevision:
    def test_a_hub_row(self):
        r = hub_resident()
        assert (r.hf_repo, r.hf_revision) == (REPO, REV)

    def test_a_local_row_has_neither(self, tmp_path):
        row = SimpleNamespace(name="x", repo_id=REPO, source="local", local_path=str(tmp_path),
                              revision=REV)
        r = resident_base(row)
        assert (r.hf_repo, r.hf_revision) == (None, None)


class TestImportedBase:
    def test_same_repo_and_revision_is_accepted(self, root):
        h = write_saved_base(root)
        require_base_match({"name": BASE_QNAME, "manifest_sha256": h}, hub_resident(), roots(root))

    def test_revision_case_is_ignored(self, root):
        h = write_saved_base(root, revision=REV.upper())
        require_base_match({"name": BASE_QNAME, "manifest_sha256": h}, hub_resident(), roots(root))

    def test_a_different_revision_is_refused_naming_both(self, root):
        h = write_saved_base(root, revision=OTHER_REV)
        with pytest.raises(AdapterBaseMismatchError) as e:
            require_base_match({"name": BASE_QNAME, "manifest_sha256": h}, hub_resident(),
                               roots(root))
        d = e.value.details
        assert d["rule"] == "imported_base"
        assert d["imported_base"]["reason"] == "revision_differs"
        assert d["imported_base"]["adapter_base_revision"] == OTHER_REV
        assert d["imported_base"]["resident_revision"] == REV
        assert OTHER_REV in str(e.value) and REV in str(e.value)

    @pytest.mark.parametrize("base_rev,res_rev", [(None, REV), (REV, None), (None, None)])
    def test_an_unknown_revision_is_refused(self, root, base_rev, res_rev):
        h = write_saved_base(root, revision=base_rev)
        with pytest.raises(AdapterBaseMismatchError) as e:
            require_base_match({"name": BASE_QNAME, "manifest_sha256": h},
                               hub_resident(revision=res_rev), roots(root))
        assert e.value.details["imported_base"]["reason"] == "revision_unknown"

    def test_a_local_directory_import_is_refused(self, root):
        # The live 2026-12-25 shape: imported from a directory, revision null.
        h = write_saved_base(root, source_kind="local_directory",
                             source="/data/checkpoints/some-model", revision=None)
        with pytest.raises(AdapterBaseMismatchError) as e:
            require_base_match({"name": BASE_QNAME, "manifest_sha256": h}, hub_resident(),
                               roots(root))
        assert e.value.details["imported_base"]["reason"] == "base_not_from_hub"

    def test_another_repo_is_refused(self, root):
        h = write_saved_base(root, source="org/other")
        with pytest.raises(AdapterBaseMismatchError) as e:
            require_base_match({"name": BASE_QNAME, "manifest_sha256": h}, hub_resident(),
                               roots(root))
        assert e.value.details["imported_base"]["reason"] == "repo_differs"

    def test_an_unknown_hash_is_refused(self, root):
        write_saved_base(root)
        with pytest.raises(AdapterBaseMismatchError) as e:
            require_base_match({"name": BASE_QNAME, "manifest_sha256": "f" * 64}, hub_resident(),
                               roots(root))
        assert e.value.details["imported_base"]["reason"] == "base_not_found"

    def test_no_roots_is_refused(self, root):
        h = write_saved_base(root)
        with pytest.raises(AdapterBaseMismatchError):
            require_base_match({"name": BASE_QNAME, "manifest_sha256": h}, hub_resident(), None)

    def test_a_tampered_manifest_does_not_match_its_old_hash(self, root):
        h = write_saved_base(root)
        p = root / "import-some-model-94aa9e835e2d" / "step-000000" / "manifest.json"
        doc = json.loads(p.read_text())
        doc["weights_sha256"] = "3" * 64
        p.write_text(json.dumps(doc))
        assert find_imported_base(h, roots(root)) is None

    def test_a_resident_with_its_own_hash_is_not_widened(self, root):
        h = write_saved_base(root)
        resident = ResidentBase(manifest_sha256="a" * 64, names=frozenset(), hf_repo=REPO,
                                hf_revision=REV)
        with pytest.raises(AdapterBaseMismatchError) as e:
            require_base_match({"name": BASE_QNAME, "manifest_sha256": h}, resident, roots(root))
        assert e.value.details["rule"] == "manifest_sha256"


class TestTheApplyPathUsesIt:
    """Wiring: `prepare_adapter` (the apply) passes its roots to the imported-base match."""

    def test_prepare_accepts_and_refuses(self, root):
        llama = tiny_llama()
        h = write_saved_base(root)
        write_adapter(root / "run" / "adapters" / "step-000020", llama, base_name=BASE_QNAME,
                      base_hash=h)
        art = prepare_adapter("run/adapters/step-000020", llama, hub_resident(),
                              roots=roots(root))
        assert art.fields.base_manifest_sha256 == h
        with pytest.raises(AdapterBaseMismatchError) as e:
            prepare_adapter("run/adapters/step-000020", llama, hub_resident(OTHER_REV),
                            roots=roots(root))
        assert e.value.details["imported_base"]["reason"] == "revision_differs"

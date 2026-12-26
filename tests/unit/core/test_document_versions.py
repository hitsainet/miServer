"""Steering documents are read or refused by name (ENH-018 049 FR-049.13 to .15)."""

from __future__ import annotations

import copy
import json

import pytest

from miserver.core import document_versions as dv
from miserver.core.errors import MiServerError
from tests.support.sibling_repos import REPO_ROOT

SCHEMAS = REPO_ROOT / "docs" / "schemas"
CASES = {c["id"]: c for c in json.loads((SCHEMAS / "steering-document-cases.json").read_text())["cases"]}


def _schema_keys(name: str) -> set[str]:
    doc = json.loads((SCHEMAS / name).read_text())
    keys = set(doc.get("properties", {}))
    for d in doc.get("$defs", {}).values():
        keys |= set(d.get("properties", {}))
    return keys


def v1_cluster(**extra) -> dict:
    doc = copy.deepcopy(CASES["sign_v1_50_1"]["document"])
    doc.update(extra)
    return doc


def test_newer_version_keys_are_derived_from_the_vendored_schemas():
    v1 = _schema_keys("cluster-definition-v1.json") | _schema_keys("circuit-definition-v1.json")
    newer = (_schema_keys("cluster-definition-v2.json") | _schema_keys("circuit-definition-v2.json")
             | _schema_keys("steering-definition-v1.json"))
    derived = newer - v1
    assert {"steering", "scope", "strength_unit", "sign_rule", "effective_bound", "bound_source",
            "activation_basis", "computed_with"} <= derived
    assert derived | {"positions_scope", "strength_range"} == dv.NEWER_VERSION_KEYS


def test_the_reader_table_is_closed():
    assert set(dv.READERS) == {
        ("mistudio.cluster-definition", "1"), ("mistudio.cluster-definition", "2"),
        ("mistudio.circuit-definition", "1"), ("mistudio.circuit-definition", "2"),
        ("mistudio.steering-definition", "1"),
    }


@pytest.mark.parametrize("version", ["9", "3", "0"])
def test_an_unknown_version_is_refused_by_name(version):
    doc = copy.deepcopy(CASES["sign_v2_50_1"]["document"])
    doc["schema_version"] = version
    with pytest.raises(MiServerError) as e:
        dv.check_document(doc)
    assert e.value.code == "DOCUMENT_VERSION_UNSUPPORTED"
    assert e.value.details["schema_version"] == version


@pytest.mark.parametrize("field,where", [
    ("steering", None), ("computed_with", None), ("positions_scope", None), ("strength_range", "budget"),
    ("scope", "member"),
])
def test_a_v1_document_carrying_a_newer_key_is_refused(field, where):
    doc = v1_cluster()
    if where is None:
        doc[field] = {"scope": "generated"} if field == "steering" else ["x"]
    elif where == "budget":
        doc["budget"] = {"intensity": 1.0, field: [0, 1]}
    else:
        doc["members"][0][field] = "generated"
    with pytest.raises(MiServerError) as e:
        dv.check_document(doc)
    assert e.value.code == "DOCUMENT_FIELD_REFUSED"
    assert e.value.details["field"] == field


def test_meta_passes_keys_through_and_is_not_scanned():
    doc = v1_cluster()
    doc["members"][0]["meta"] = {"scope": "anything", "steering": "a label"}
    dv.check_document(doc)


def test_each_new_version_imports_and_its_v1_view_drops_only_the_steering_block():
    for cid in ("sign_v2_50_1", "old_reader_circuit_v1"):
        doc = CASES[cid]["document"]
        spec, block = dv.check_document(doc)
        assert spec.new_version and block.scope == "all" and block.strength_unit == "raw_decoder_absolute"
        view = dv.v1_view(doc)
        assert view["schema_version"] == "1"
        assert "steering" not in view and "computed_with" not in view
        assert view["members"] == doc["members"]
        assert doc["schema_version"] == "2"  # the raw document is untouched


def test_a_v2_document_outside_its_contract_is_refused():
    doc = copy.deepcopy(CASES["sign_v2_50_1"]["document"])
    doc["members"][0]["surprise"] = 1
    with pytest.raises(MiServerError) as e:
        dv.check_document(doc)
    assert e.value.code == "VALIDATION_ERROR"


def test_a_v1_document_is_scope_all():
    assert dv.steering_block(v1_cluster()).scope == "all"
    assert dv.stored_scope(v1_cluster()) == "all"
    assert dv.stored_scope(CASES["scope_generated"]["document"]) == "generated"

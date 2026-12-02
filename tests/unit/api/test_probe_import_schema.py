"""A probe import is refused when the definition fails the vendored `probe-definition-v1.json` (DEBT-044-a,
F-044-1; operator decision 2026-11-28, suite `0xcc/decisions_2026-11-28.md`).

miServer's own mirror (`miserver/api/schemas/probe.py`) is looser than the published contract: evaluations without
`dataset`, extra provenance keys and a single test vector all imported. The import now checks the vendored schema
after the mirror (`miserver/services/probe_definition_schema.py`) and refuses with the mirror's own refusal
(`VALIDATION_ERROR`, 422). Its `details.errors` say where and which rule, never a value of the document.

Controls (record `0xcc/reviews/train_s1_2026-11-28.md` §5): the call removed from `_import_definition` (wiring),
and the check fed a conforming document instead of the payload (payload), each turn these red.
"""

from __future__ import annotations

import base64

from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.probe_fixtures import probe_definition

SENTINEL = "s1sentinel7c41e0qxzv"


def _refusal(response) -> dict:
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["message"] == "Probe definition does not conform to mistudio.probe-definition/v1"
    assert error["details"]["schema"] == "docs/schemas/probe-definition-v1.json"
    return error


def _count(client) -> int:  # noqa: F811
    return len(client.get("/api/probes").json()["data"])


def test_the_shared_fixture_conforms(client):  # noqa: F811
    response = client.post("/api/probes/import", json=probe_definition(name="conforming"))
    assert response.status_code == 200, response.text


def test_one_test_vector_is_refused_and_nothing_is_stored(client):  # noqa: F811
    doc = probe_definition(name="one-vector")
    doc["test_vectors"]["vectors"] = doc["test_vectors"]["vectors"][:1]
    before = _count(client)
    error = _refusal(client.post("/api/probes/import", json=doc))
    assert error["details"]["errors"] == [{"loc": "/test_vectors/vectors", "rule": "minItems", "expected": 8}]
    assert _count(client) == before


def test_an_evaluation_without_its_dataset_is_refused(client):  # noqa: F811
    doc = probe_definition(name="no-dataset")
    doc["evidence"]["evaluations"] = [{"auroc": 0.88, "distribution": "out_of_distribution"}]
    error = _refusal(client.post("/api/probes/import", json=doc))
    assert error["details"]["errors"] == [{"loc": "/evidence/evaluations/0", "rule": "required",
                                           "missing": ["dataset", "n_negative", "n_positive"]}]


def test_an_extra_provenance_key_is_refused(client):  # noqa: F811
    doc = probe_definition(name="extra-provenance")
    doc["provenance"]["built_at"] = "2026-09-27T00:00:00Z"
    error = _refusal(client.post("/api/probes/import", json=doc))
    assert error["details"]["errors"] == [{"loc": "/provenance", "rule": "additionalProperties",
                                           "unexpected": ["built_at"]}]


def test_a_refusal_echoes_none_of_the_document(client):  # noqa: F811
    """A jsonschema message quotes the failing instance; a test vector's instance is prompt text."""
    doc = probe_definition(name="sentinel")
    doc["test_vectors"]["vectors"] = doc["test_vectors"]["vectors"][:1]
    doc["test_vectors"]["vectors"][0]["messages"] = [{"role": "user", "content": SENTINEL}]
    doc["provenance"]["built_at"] = SENTINEL
    response = client.post("/api/probes/import", json=doc)
    _refusal(response)
    text = response.text
    assert SENTINEL not in text
    assert base64.b64encode(SENTINEL.encode()).decode()[:16] not in text
    for start in range(0, len(SENTINEL) - 4):
        assert SENTINEL[start:start + 5] not in text


def test_the_raw_document_is_checked_not_the_mirrors_parsed_form(client):  # noqa: F811
    """The stored definition is the RAW document. The mirror coerces `"2"` to the rung 2, so a check of its
    parsed form passes a document whose stored copy carries text where the contract says integer."""
    doc = probe_definition(name="text-rung")
    doc["evidence"]["rung"] = "2"
    error = _refusal(client.post("/api/probes/import", json=doc))
    assert error["details"]["errors"] == [{"loc": "/evidence/rung", "rule": "type", "expected": "integer"}]


def test_a_refusal_lists_at_most_twenty_errors(client):  # noqa: F811
    """S-1 review (mutation: the limit dropped survived): a document wrong in many places is refused with 20 entries,
    as the mirror's refusal is (`contract_errors(exc, 20)`), not one per fault."""
    doc = probe_definition(name="many-faults")
    for i, vector in enumerate(doc["test_vectors"]["vectors"]):
        vector[f"extra_{i}"] = 1
    for i in range(20):
        doc["provenance"][f"extra_{i}"] = 1
    doc["evidence"]["evaluations"] = [{"auroc": 0.5}] * 25
    error = _refusal(client.post("/api/probes/import", json=doc))
    assert len(error["details"]["errors"]) == 20


def test_an_unexpected_name_is_cut_to_64_characters(client):  # noqa: F811
    """S-1 review (mutation: the cut dropped survived): an undeclared property's NAME is reported, at most 64
    characters of it, so a refusal never carries a long key back."""
    doc = probe_definition(name="long-key")
    doc["provenance"]["k" * 500] = 1
    error = _refusal(client.post("/api/probes/import", json=doc))
    assert error["details"]["errors"] == [{"loc": "/provenance", "rule": "additionalProperties",
                                           "unexpected": ["k" * 64]}]

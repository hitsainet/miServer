"""miWorkbench 057's steering document cases, run through miServer's readers (ENH-018 049 FR-049.11 to .15).

Every document case of `docs/schemas/steering-document-cases.json` (groups `sign`, `range`, `scope`, `unit`,
`old_reader`) is read by `check_document` and, end to end, by the import route of its kind; the outcome must be the
case's (`expect.miserver` where the apps differ). The `old_reader` group also runs the three readers miServer
`9077b6d2` shipped (`tests/fixtures/readers_9077b6d2/`) and requires each to REFUSE (CROSS_CHAIN_LOG X58).

One known divergence, logged for 057 on the suite CROSS_CHAIN_LOG (2026-12-18): `old_reader_profile` carries scope
`generated` with a shared expectation `accepted`, while 049 FR-049.14 refuses `generated` in miServer. miServer
follows its FPRD; the case needs an `expect.miserver`.
"""

from __future__ import annotations

import json
import math
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError as PydanticValidationError
from starlette.requests import Request

from miserver.core.document_versions import check_document, effective_strengths
from miserver.core.errors import MiServerError
from tests.support.sibling_repos import REPO_ROOT

CASES_FILE = json.loads((REPO_ROOT / "docs" / "schemas" / "steering-document-cases.json").read_text())
TOL = CASES_FILE["tolerance"]
DOC_CASES = [c for c in CASES_FILE["cases"] if "document" in c]
#: Case id -> the code miServer answers where its FPRD differs from the case's shared expectation (see above).
MISERVER_DIVERGES = {"old_reader_profile": "STEERING_SCOPE_NOT_SUPPORTED"}


def expectation(case: dict) -> dict:
    exp = case["expect"]
    exp = exp.get("miserver", exp)
    if case["id"] in MISERVER_DIVERGES:
        return {"outcome": "refused", "code": MISERVER_DIVERGES[case["id"]]}
    return exp


def test_every_document_group_is_covered():
    assert {c["group"] for c in DOC_CASES} == {"sign", "range", "scope", "unit", "old_reader"}
    assert len(DOC_CASES) == 24


@pytest.mark.parametrize("case", DOC_CASES, ids=[c["id"] for c in DOC_CASES])
def test_check_document_answers_the_case(case):
    exp = expectation(case)
    if exp["outcome"] == "refused":
        with pytest.raises(MiServerError) as e:
            check_document(case["document"])
        assert e.value.code == exp["code"]
    else:
        check_document(case["document"])
        got = effective_strengths(case["document"])
        assert len(got) == len(exp["effective_strengths"])
        for g, w in zip(got, exp["effective_strengths"]):
            assert math.isclose(g, w, rel_tol=TOL["rtol"], abs_tol=TOL["atol"])


OLD_READERS = [c for c in DOC_CASES if c["group"] == "old_reader"]


@pytest.mark.parametrize("case", OLD_READERS, ids=[c["id"] for c in OLD_READERS])
def test_the_9077b6d2_reader_refuses_the_new_document(case):
    from tests.fixtures.readers_9077b6d2 import circuit_reader, cluster_reader, profile_reader

    model = {"ClusterDefinitionV1": cluster_reader.ClusterDefinitionV1,
             "CircuitDefinitionV1": circuit_reader.CircuitDefinitionV1,
             "ProfileImportRequest": profile_reader.ProfileImportRequest}[case["old_reader"]["model"]]
    assert case["old_reader"]["outcome"] == "refused"
    with pytest.raises(PydanticValidationError):
        model.model_validate(case["document"])


# ── End to end: each kind's import route reads the case the same way ─────────────────────────────────────────


CLUSTER_CASES = [c for c in DOC_CASES if c["document"].get("kind") == "mistudio.cluster-definition"]
STEERING_CASES = [c for c in DOC_CASES if "schema" in c["document"]]


def _body(document: dict) -> Request:
    """A real request carrying `document` as its JSON body: the import routes read and count `request.stream()`
    themselves (DEBT-055-b), so the document reaches them the way a client sends it, never as a keyword argument."""
    raw = json.dumps(document).encode()
    sent = False

    async def receive() -> dict:
        nonlocal sent
        if sent:
            return {"type": "http.disconnect"}
        sent = True
        return {"type": "http.request", "body": raw, "more_body": False}

    return Request({"type": "http", "method": "POST", "path": "/", "query_string": b"",
                    "headers": [(b"content-type", b"application/json"),
                                (b"content-length", str(len(raw)).encode())]}, receive)


@pytest.mark.parametrize("case", CLUSTER_CASES, ids=[c["id"] for c in CLUSTER_CASES])
async def test_the_cluster_import_route_answers_the_case(case):
    from miserver.api.routes.management.clusters import import_clusters
    from miserver.api.schemas.cluster import ClusterImportItem

    service = AsyncMock()
    service.import_definition.return_value = ClusterImportItem(name="case", status="imported")
    exp = expectation(case)
    if exp["outcome"] == "refused":
        with pytest.raises(MiServerError) as e:
            await import_clusters(_body(case["document"]), service, on_conflict="rename", activate=False)
        assert e.value.code == exp["code"]
        service.import_definition.assert_not_called()
    else:
        # No exception is swallowed: a TypeError from a changed route signature (PR #9 CI) must surface here.
        answer = await import_clusters(_body(case["document"]), service, on_conflict="rename", activate=False)
        assert answer.success and answer.data.imported == 1, answer
        service.import_definition.assert_awaited_once()
        assert service.import_definition.await_args.kwargs["raw_payload"] == case["document"]


@pytest.mark.parametrize("case", STEERING_CASES, ids=[c["id"] for c in STEERING_CASES])
async def test_the_profile_import_reads_or_refuses_the_steering_definition(case):
    from miserver.api.routes.management.profiles import import_profile

    class _Created(Exception):
        pass

    service = AsyncMock()
    service.create_profile.side_effect = _Created
    exp = expectation(case)
    if exp["outcome"] == "refused":
        with pytest.raises(MiServerError) as e:
            await import_profile(_body(case["document"]), service)
        assert e.value.code == exp["code"]
        service.create_profile.assert_not_called()
    else:
        with pytest.raises(_Created):
            await import_profile(_body(case["document"]), service)
        steering = service.create_profile.await_args.kwargs["steering"]
        assert list(steering.values()) == exp["effective_strengths"]


async def test_an_accepted_steering_definition_becomes_a_profile_with_its_directional_values():
    """The case file's only steering definition is refused for scope here; the same document at scope `all`
    imports, its values read by the one sign rule."""
    from miserver.api.routes.management.profiles import import_profile

    doc = json.loads(json.dumps(OLD_READERS[-1]["document"]))
    assert "schema" in doc
    doc["definition"]["steering"]["scope"] = "all"
    doc["definition"]["relative_push"]["scope"] = "all"

    class _Created(Exception):
        pass

    service = AsyncMock()
    service.create_profile.side_effect = _Created
    with pytest.raises(_Created):
        await import_profile(_body(doc), service)
    kwargs = service.create_profile.await_args.kwargs
    assert kwargs["steering"] == {100: 60.0, 101: -20.0}
    assert kwargs["layer"] == 6 and kwargs["name"] == "example steering"

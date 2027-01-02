"""055 FTASKS 1.5 / 7.2: the import's kind dispatch, the v2 reader and the seven architecture columns.

v1 goes through today's path unchanged (a v1 golden below is the stored row's projection); v2 goes through
`ProbeService._import_v2`; any other kind is `UNKNOWN_KIND` naming both. M3 (FTDD §10): send v2 to the v1 reader ->
`test_a_v2_mlp_imports_awaiting_its_weights` red.

The fixture document is miWorkbench 069's own published `mlp` case (`probe-identity-cases.json`), so its shape is the
producer's, never one invented here.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from miserver.core.errors import (
    ProbeArchitectureCapabilityMismatchError,
    ProbeArchitectureUnsupportedError,
    ValidationError,
)
from miserver.db.repositories.probe_repository import ProbeRepository
from miserver.services.probe_service import ProbeService
from tests.unit.probe_fixtures import probe_definition

pytestmark = pytest.mark.asyncio

CASES = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas"
                    / "probe-identity-cases.json").read_text())
BY_NAME = {c["name"]: c for c in CASES["cases"]}


def v2_mlp() -> dict:
    return copy.deepcopy(BY_NAME["mlp"]["document"])


@pytest.fixture
async def service(test_session):
    return ProbeService(ProbeRepository(test_session))


async def test_a_v1_document_keeps_todays_row_and_gains_the_linear_projection(service):
    doc = probe_definition()
    probe = await service.import_definition(doc)
    assert probe.definition == doc
    assert (probe.definition_kind, probe.architecture_type, probe.head_state) == (
        "mistudio.probe-definition/v1", "linear", "ready")
    assert probe.capabilities == {"streamable": True, "differentiable": True, "steerable": False}
    assert probe.parameter_count == len(doc["head"]["weights"]) + 1
    assert probe.head_sha256 is None and probe.head_bytes is None


async def test_a_v2_mlp_imports_awaiting_its_weights(service):
    doc = v2_mlp()
    probe = await service.import_definition(doc)
    weights = doc["head"]["weights_file"]
    assert probe.definition == doc
    assert probe.definition_kind == "mistudio.probe-definition/v2"
    assert probe.architecture_type == "mlp"
    assert probe.capabilities == doc["architecture"]["capabilities"]
    assert probe.parameter_count == doc["architecture"]["params"]["parameter_count"]
    assert (probe.head_sha256, probe.head_bytes) == (weights["sha256"], weights["bytes"])
    assert probe.head_state == "awaiting_weights"
    # 7.4: the v2 digest is computed (never `producer` without a carried identity) and is the published one.
    assert probe.detector_digest == BY_NAME["mlp"]["detector_digest"]
    assert probe.detector_digest_source == "computed"


async def test_mark_head_ready_moves_only_the_matching_digest(service, test_session):
    probe = await service.import_definition(v2_mlp())
    repo = ProbeRepository(test_session)
    assert await repo.mark_head_ready(probe.id, "0" * 64) is False
    await test_session.refresh(probe)
    assert probe.head_state == "awaiting_weights"
    assert await repo.mark_head_ready(probe.id, probe.head_sha256) is True
    await test_session.refresh(probe)
    assert probe.head_state == "ready"
    assert await repo.mark_head_ready(probe.id, probe.head_sha256) is False  # a repeat is a no-op


async def test_an_image_input_is_refused_by_input_kind(service):
    doc = v2_mlp()
    doc["input"] = {"kind": "image"}
    with pytest.raises(ValidationError) as exc:
        await service.import_definition(doc)
    assert exc.value.details["reason"] == "input_kind"
    assert "errors" not in exc.value.details


async def test_a_v2_schema_error_names_the_v2_file(service):
    doc = v2_mlp()
    doc["an_unpublished_key"] = 1
    with pytest.raises(ValidationError) as exc:
        await service.import_definition(doc)
    assert exc.value.details["schema"] == "docs/schemas/probe-definition-v2.json"


async def test_a_reserved_architecture_is_refused_with_the_served_list(service):
    doc = v2_mlp()
    doc["architecture"]["type"] = "attention_pooled"
    with pytest.raises(ProbeArchitectureUnsupportedError) as exc:
        await service.import_definition(doc)
    assert exc.value.details["served"] == ["barrier_mlp", "linear", "mlp"]


async def test_a_capability_claim_this_server_does_not_derive_is_refused(service):
    doc = v2_mlp()
    doc["architecture"]["capabilities"]["steerable"] = True
    with pytest.raises(ProbeArchitectureCapabilityMismatchError) as exc:
        await service.import_definition(doc)
    assert list(exc.value.details["differs"]) == ["steerable"]


async def test_an_unknown_kind_names_both(service):
    doc = v2_mlp()
    doc["kind"] = "mistudio.probe-definition/v3"
    with pytest.raises(ValidationError) as exc:
        await service.import_definition(doc)
    assert exc.value.details["code"] == "UNKNOWN_KIND"
    assert exc.value.details["expected"] == ["mistudio.probe-definition/v1", "mistudio.probe-definition/v2"]


async def test_v2_digest_moves_with_one_weight_byte(service):
    """7.4 / M7: the weights file's digest is in the detector projection."""
    from miserver.services.probe_digest import digests_of

    a = v2_mlp()
    b = v2_mlp()
    b["head"]["weights_file"]["sha256"] = "cd" * 32
    assert digests_of(a)[0] != digests_of(b)[0]
    assert digests_of(a)[1] == digests_of(b)[1]


async def test_a_v1_import_after_a_v2_one_answers_no_size_facts(service):
    """`last_import_facts` is the LAST import's: a v1 import on the same service clears the v2's facts."""
    await service.import_definition(v2_mlp())
    assert service.last_import_facts is not None
    await service.import_definition(probe_definition(name="after-v2"))
    assert service.last_import_facts is None

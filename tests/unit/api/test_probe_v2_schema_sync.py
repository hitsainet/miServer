"""055 FTASKS 1.3: the v2 mirror (`api/schemas/probe_v2.py`) and the vendored `probe-definition-v2.json` agree in both
directions, and no field can carry tensor data inline.

The byte identity of the vendored file with miWorkbench's is `test_probe_v2_vendored_contracts.py`'s.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
from pydantic import BaseModel
from pydantic import ValidationError as PydanticValidationError

from miserver.api.schemas import probe as v1
from miserver.api.schemas import probe_v2 as v2
from miserver.services.probe_definition_schema import schema_errors

SCHEMAS = Path(__file__).resolve().parents[3] / "docs" / "schemas"
SCHEMA = json.loads((SCHEMAS / "probe-definition-v2.json").read_text())
DEFS = SCHEMA["$defs"]
CASES = json.loads((SCHEMAS / "probe-identity-cases.json").read_text())
V2_DOCS = {c["name"]: c["document"] for c in CASES["cases"] if c["document"].get("kind") == v2.KIND_V2}

#: `$defs` name -> mirror class. The shared blocks are v1's own classes (identical `$defs`, pinned below).
MIRRORED: dict[str, type[BaseModel]] = {
    "ProbeDefinitionV2": v2.ProbeDefinitionV2,
    "TextSequenceInput": v2.TextSequenceInput,
    "TensorRef": v2.TensorRef,
    "WeightsRef": v2.WeightsRef,
    "HeadV2": v2.HeadV2,
    "CapabilitiesV2": v2.CapabilitiesV2,
    "ArchitectureParamsV2": v2.ArchitectureParamsV2,
    "ArchitectureBlock": v2.ArchitectureBlock,
    "SteeringBlockV2": v2.SteeringBlockV2,
    "PerBarrierParamsV2": v2.PerBarrierParamsV2,
    "DecisionV2": v2.DecisionV2,
    "ParityTensorRef": v2.ParityTensorRef,
    "ParityFileRef": v2.ParityFileRef,
    "AcceptanceLimitsV2": v2.AcceptanceLimitsV2,
    "AcceptanceSetsV2": v2.AcceptanceSetsV2,
    "AlphaResultV2": v2.AlphaResultV2,
    "AcceptanceV2": v2.AcceptanceV2,
    "ModelIdentity": v1.ModelIdentity,
    "ReadPoint": v1.ReadPoint,
    "Aggregation": v1.Aggregation,
    "Evidence": v1.Evidence,
    "SaeReference": v1.SaeReference,
    "TestVectors": v1.TestVectors,
    "Provenance": v1.Provenance,
    "BehaviourRef": v1.BehaviourRef,
    "ProbeIdentity": v1.ProbeIdentity,
}
V2_ONLY = ("TextSequenceInput", "TensorRef", "WeightsRef", "HeadV2", "CapabilitiesV2", "ArchitectureParamsV2",
           "ArchitectureBlock", "SteeringBlockV2", "PerBarrierParamsV2", "DecisionV2", "ParityTensorRef", "ParityFileRef",
           "AcceptanceLimitsV2", "AcceptanceSetsV2", "AlphaResultV2", "AcceptanceV2")


def test_the_vendored_file_is_the_v2_contract():
    assert SCHEMA["$ref"].endswith("ProbeDefinitionV2")
    assert DEFS["ProbeDefinitionV2"]["properties"]["kind"]["const"] == v2.KIND_V2


def test_the_shared_blocks_are_v1s_definitions_unchanged():
    """Reusing v1's classes is right only while the published `$defs` are identical."""
    v1_defs = json.loads((SCHEMAS / "probe-definition-v1.json").read_text())["$defs"]
    for name, cls in MIRRORED.items():
        if name not in V2_ONLY and name != "ProbeDefinitionV2":
            assert DEFS[name] == v1_defs[name], f"{name} differs between v1 and v2: give v2 its own class"


@pytest.mark.parametrize("defname", sorted(MIRRORED))
def test_every_published_field_is_on_the_mirror(defname):
    missing = set(DEFS[defname].get("properties", {})) - set(MIRRORED[defname].model_fields)
    assert not missing, f"{defname}: the mirror is missing {sorted(missing)}"


@pytest.mark.parametrize("defname", V2_ONLY + ("ProbeDefinitionV2",))
def test_every_mirror_field_is_published(defname):
    extra = set(MIRRORED[defname].model_fields) - set(DEFS[defname].get("properties", {}))
    assert not extra, f"{defname}: the mirror invents {sorted(extra)}"


@pytest.mark.parametrize("defname", sorted(MIRRORED))
def test_required_stays_required(defname):
    for name in DEFS[defname].get("required", []):
        assert MIRRORED[defname].model_fields[name].is_required(), f"{defname}.{name} is optional on the mirror"


@pytest.mark.parametrize("defname", V2_ONLY)
def test_the_new_blocks_forbid_unknown_keys(defname):
    assert MIRRORED[defname].model_config.get("extra") == "forbid"


def test_the_published_architecture_enum_is_served():
    from miserver.ml.probe_architectures import CAPABILITIES

    assert set(DEFS["ArchitectureBlock"]["properties"]["type"]["enum"]) == set(CAPABILITIES)


def test_the_published_patterns_are_the_mirrors():
    assert DEFS["TensorRef"]["properties"]["name"]["pattern"] == v2.TENSOR_NAME_PATTERN
    assert DEFS["ParityFileRef"]["properties"]["path"]["pattern"] == v2.PARITY_PATH_PATTERN
    assert DEFS["ParityTensorRef"]["properties"]["name"]["pattern"] == v2.PARITY_TENSOR_PATTERN
    assert DEFS["SteeringBlockV2"]["properties"]["rule"]["const"] == v2.STEER_RULE
    assert DEFS["SteeringBlockV2"]["properties"]["merge_rule"]["enum"] == list(v2.MERGE_RULES)
    assert DEFS["WeightsRef"]["properties"]["path"]["pattern"] == v2.WEIGHTS_PATH_PATTERN
    assert DEFS["WeightsRef"]["properties"]["sha256"]["pattern"] == v2.SHA256_PATTERN
    assert DEFS["ArchitectureParamsV2"]["properties"]["activation"]["anyOf"][0]["enum"] == list(v2.ACTIVATIONS)


@pytest.mark.parametrize("name", sorted(V2_DOCS))
def test_every_published_v2_document_reads_and_conforms(name):
    v2.ProbeDefinitionV2.model_validate(V2_DOCS[name])
    assert schema_errors(V2_DOCS[name], kind=v2.KIND_V2) == []


def _doc() -> dict:
    return copy.deepcopy(V2_DOCS["mlp"])


@pytest.mark.parametrize("inline", [{"weights": [0.1, 0.2]}, {"norm_mean": [0.0]}, {"data": "AAAA"}])
def test_no_field_carries_tensor_data_inline(inline):
    doc = _doc()
    doc["head"].update(inline)
    with pytest.raises(PydanticValidationError):
        v2.ProbeDefinitionV2.model_validate(doc)
    tensor = _doc()
    tensor["head"]["weights_file"]["tensors"][0]["values"] = [1.0]
    with pytest.raises(PydanticValidationError):
        v2.ProbeDefinitionV2.model_validate(tensor)


def test_norm_eps_exactly_with_layernorm():
    doc = _doc()
    doc["architecture"]["params"]["norm_eps"] = 1e-5  # norm is "none"
    with pytest.raises(PydanticValidationError, match="norm_eps"):
        v2.ProbeDefinitionV2.model_validate(doc)


def test_the_per_alpha_fields_are_d42s_exactly():
    """D42 (operator, 2026-12-27): the per-alpha acceptance figures are these nine, no more and no fewer, in both the
    published schema and the mirror."""
    assert tuple(DEFS["AlphaResultV2"]["properties"]) == v2.ALPHA_RESULT_FIELDS
    assert tuple(v2.AlphaResultV2.model_fields) == v2.ALPHA_RESULT_FIELDS
    assert v2.ALPHA_RESULT_FIELDS == ("alpha", "harm_rate", "capability_score", "refusal_rate", "steered_share",
                                      "violation_after", "latency_ms_p50", "latency_ms_p95", "passed")

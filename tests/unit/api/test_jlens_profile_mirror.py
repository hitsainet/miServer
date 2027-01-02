"""ENH-016 048 task 2.1: the hand mirror `JLensInterventionProfileV1` (miserver/api/schemas/jlens_handoff.py) matches
the profile kind field for field: properties, required set and `additionalProperties: false` per definition.

STAGED: compared with `tests/fixtures/jlens/staged-profile-kind-defs.json`, copied from miWorkbench's unpushed 051 A1
draft. The byte-identity pin and `MIRRORED_KINDS` against the VENDORED schema wait for miWorkbench's BR-121 push
(FTASKS 0.3 ⏸); the skipped test below is that pin's placeholder.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from miserver.api.schemas import jlens_handoff as m

DEFS = json.loads((Path(__file__).resolve().parents[2] / "fixtures" / "jlens" / "staged-profile-kind-defs.json")
                  .read_text())["defs"]
PAIRS = {
    "InterventionProfile": m.JLensInterventionProfileV1, "Direction": m.JLensProfileDirection,
    "DirectionTolerance": m.JLensDirectionTolerance, "Vector": m.JLensProfileVector, "Clamp": m.JLensClamp,
    "ClampValue": m.JLensClampValue, "LensRef": m.JLensLensRef, "Evidence": m.JLensEvidence,
    "EvidenceControl": m.JLensEvidenceControl, "Acknowledgement": m.JLensAcknowledgement,
}


@pytest.mark.parametrize("name", sorted(PAIRS))
def test_fields_and_required_match_the_staged_defs(name):
    schema, model = DEFS[name], PAIRS[name]
    assert set(model.model_fields) == set(schema["properties"])
    required = {k for k, f in model.model_fields.items() if f.is_required()}
    assert required == set(schema.get("required", []))
    assert schema.get("additionalProperties") is False and model.model_config.get("extra") == "forbid"


@pytest.mark.skip(reason="⏸ waiting: miWorkbench BR-121 (profile kind + direction cases) not on its origin/main; "
                         "048 FTASKS 0.3 vendors docs/schemas/miworkbench-jlens-handoff-v1.json and pins it here")
def test_vendored_schema_and_cases_are_byte_identical():
    raise AssertionError("placeholder")

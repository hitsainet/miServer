"""ENH-016 047 tasks 1.3 and 1.5 (FR-047.2, FR-047.3): the scoring-definition registry and the strict import.

Pure validation here; the HTTP route and the stored row are `tests/unit/api/test_jlens_watchlist_routes.py`.

Negative controls (0xcc/reviews/047_controls_2026-12-10.md): M2 (the required-field check deleted -> the reference
document refusal), M3 (the registry lookup answers the reference entry for any id -> the unknown-id refusal), M53 (the
aggregation equality check dropped -> the mismatch refusal).
"""

from __future__ import annotations

import pytest

from miserver.core.errors import (
    ValidationError,
    WatchlistDefinitionUnknownError,
    WatchlistUnscorableError,
)
from miserver.services import jlens_watch_registry as reg
from tests.support.jlens_watch_fixtures import (
    complete_entry,
    reference_document,
    scoring_cases_file,
)


def _refusal(body, cls=WatchlistUnscorableError):
    with pytest.raises(cls) as exc:
        reg.validate_entry(body)
    return exc.value.details


# --- the registry (FR-047.3) --------------------------------------------------------------------------------------


def test_v1_holds_exactly_the_reference_definition():
    assert set(reg.DEFINITIONS) == {"jlens.concept_minus_mean_control_logit/1"}
    d = reg.DEFINITIONS["jlens.concept_minus_mean_control_logit/1"]
    assert (d.version, d.uses_controls, d.final_norm, d.token_rule) == (1, True, False, "first_piece")
    assert d.admitted_aggregations == frozenset({"mean", "max"})


def test_the_registry_ids_equal_the_ids_the_cases_file_uses():
    used = {case["definition_id"] for case in scoring_cases_file()["scoring_cases"]}
    assert used == set(reg.DEFINITIONS)


def test_an_unknown_definition_is_refused_naming_it():
    body = complete_entry()
    body["scoring"]["definition_id"] = "jlens.something_else/1"
    details = _refusal(body, WatchlistDefinitionUnknownError)
    assert details["definition_id"] == "jlens.something_else/1"
    assert details["known"] == ["jlens.concept_minus_mean_control_logit/1"]
    with pytest.raises(WatchlistDefinitionUnknownError):
        reg.lookup("jlens.concept_minus_mean_control_logit/2")


# --- what an import refuses (FR-047.2) ----------------------------------------------------------------------------


def test_the_complete_fixture_validates():
    v = reg.validate_entry(complete_entry())
    assert v.definition.id == "jlens.concept_minus_mean_control_logit/1"
    assert v.window_aggregation == "mean"


def test_the_reference_document_is_refused_naming_the_scoring_fields():
    """The bare miWorkbench document carries prose and token strings, no ids: unscorable (BR-009)."""
    details = _refusal(reference_document())
    missing = details["missing"]
    for field in ("control_set.token_ids", "definition_id", "window_aggregation", "lens.slug",
                  "lens.shipped_lens_sha256", "lens.lens_sha256", "layers", "concepts", "calibration",
                  "calibration.scope", "test_vectors", "test_vectors.tolerance"):
        assert field in missing, field
    assert "document" not in missing


def test_the_reference_document_wrapped_without_a_block_is_refused_the_same_way():
    details = _refusal({"document": reference_document()})
    assert {"control_set.token_ids", "definition_id", "window_aggregation"} <= set(details["missing"])


@pytest.mark.parametrize(
    ("path", "named"),
    [
        (("scoring", "definition_id"), "definition_id"),
        (("scoring", "lens", "slug"), "lens.slug"),
        (("scoring", "lens", "shipped_lens_sha256"), "lens.shipped_lens_sha256"),
        (("scoring", "lens", "lens_sha256"), "lens.lens_sha256"),
        (("scoring", "layers"), "layers"),
        (("scoring", "control_set", "token_ids"), "control_set.token_ids"),
        (("scoring", "calibration", "scope"), "calibration.scope"),
        (("scoring", "test_vectors", "tolerance"), "test_vectors.tolerance"),
    ],
)
def test_each_missing_field_is_named_by_its_handoff_name(path, named):
    body = complete_entry()
    node = body
    for key in path[:-1]:
        node = node[key]
    del node[path[-1]]
    assert _refusal(body)["missing"] == [named]


def test_every_missing_concept_field_is_named_at_once():
    body = complete_entry()
    del body["scoring"]["concepts"][0]["token_ids"]
    del body["scoring"]["concepts"][2]["threshold"]
    body["scoring"]["concepts"][1]["concept_index"] = None
    assert _refusal(body)["missing"] == [
        "concepts[0].token_ids", "concepts[1].concept_index", "concepts[2].threshold"]


def test_a_missing_calibration_names_it_and_its_scope():
    body = complete_entry()
    del body["scoring"]["calibration"]
    assert _refusal(body)["missing"] == ["calibration", "calibration.scope"]


def test_an_absent_window_aggregation_reads_mean():
    body = complete_entry()
    del body["scoring"]["window_aggregation"]
    assert reg.validate_entry(body).window_aggregation == "mean"


def test_max_validates_when_the_calibration_says_max():
    body = complete_entry()
    body["scoring"]["window_aggregation"] = "max"
    body["scoring"]["calibration"]["window_aggregation"] = "max"
    assert reg.validate_entry(body).window_aggregation == "max"


def test_an_unadmitted_aggregation_is_refused_as_unsupported():
    body = complete_entry()
    body["scoring"]["window_aggregation"] = "median"
    details = _refusal(body)
    assert details["unsupported"] == ["window_aggregation"]
    assert details["admitted_aggregations"] == ["max", "mean"]


def test_max_against_a_mean_calibration_is_a_mismatch():
    body = complete_entry()
    body["scoring"]["window_aggregation"] = "max"
    details = _refusal(body)
    assert details["mismatch"] == ["window_aggregation", "calibration.window_aggregation"]
    assert (details["window_aggregation"], details["calibration.window_aggregation"]) == ("max", "mean")


def test_a_calibration_scope_that_is_not_a_window_is_unsupported():
    body = complete_entry()
    body["scoring"]["calibration"]["scope"] = "train_split"
    assert _refusal(body)["unsupported"] == ["calibration.scope"]


def test_wrong_types_are_a_validation_error_naming_the_field():
    body = complete_entry()
    body["scoring"]["lens"]["lens_sha256"] = "not-hex"
    details = _refusal(body, ValidationError)
    assert any(e["field"] == "scoring.lens.lens_sha256" for e in details["errors"])


@pytest.mark.parametrize(
    ("mutate", "named"),
    [
        (lambda s: s["concepts"][1].update(concept_index=1), "concepts[].concept_index (duplicate)"),
        (lambda s: s.update(layers=[0, 0]), "layers (duplicate or negative)"),
        (lambda s: s["concepts"][0].update(token_ids=[-1]), "concepts[].token_ids (negative)"),
        (lambda s: s["control_set"].update(token_ids=[[2], []]), "control_set.token_ids (empty or negative)"),
        (lambda s: s["test_vectors"]["vectors"][0]["expected"][0].update(concept_index=9),
         "test_vectors.vectors[0].expected[].concept_index (not in concepts)"),
    ],
)
def test_an_inconsistent_entry_is_refused_as_invalid(mutate, named):
    body = complete_entry()
    mutate(body["scoring"])
    assert named in _refusal(body)["invalid"]


def test_the_canonical_digest_ignores_key_order_and_whitespace():
    a = {"b": 1, "a": [1, 2, {"z": "é", "y": None}]}
    b = {"a": [1, 2, {"y": None, "z": "é"}], "b": 1}
    assert reg.canonical_sha256(a) == reg.canonical_sha256(b)
    assert reg.canonical_sha256(a) != reg.canonical_sha256({**a, "b": 2})


def test_a_new_id_has_the_contract_shape():
    import re

    assert re.fullmatch(r"jw_[0-9a-f]{12}", reg.new_watchlist_id())

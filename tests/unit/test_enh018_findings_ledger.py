"""ENH-018 049 FR-049.27 (BR-001, BR-002; FTASKS 11.1, 11.3): the findings ledger.

Every finding of the miServer math review (`research/miServer-findings.md`, F-01 to F-21 and N-1 to N-4) is listed here
with the test that pins its fix, its withdrawal evidence (F-06, F-12, F-15, F-20: refuted) or, for a convention, its
declaration in the served conventions (F-07, F-08, F-14, F-17). Every mutation that survived the review (M01, M02, M18,
M04, M10, M14) is listed with the test that now kills it. The ids are in Python (IC-5: no test reads `0xcc/`, which
the public mirror strips).

A named test that is deleted or renamed turns this file red (FTASKS 11.3): each entry is resolved in the test file's
syntax tree, never by a substring.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: Every finding id of the review. A new finding must be added here and below.
FINDING_IDS = tuple(f"F-{n:02d}" for n in range(1, 22)) + ("N-1", "N-2", "N-3", "N-4")

SENSE = "tests/unit/ml/test_sensing_encode_basis.py"
CASES = "tests/unit/ml/test_sae_encode_cases.py"
STEER = "tests/unit/core/test_steering_document_cases.py"

#: id -> (how it is closed, the tests that pin it).
FINDINGS: dict[str, tuple[str, tuple[str, ...]]] = {
    "F-01": ("fixed", (f"{CASES}::test_golden_case_on_every_path", f"{SENSE}::test_cluster_sensing",
                       "tests/unit/ml/test_sae_wrapper.py::TestGateThresholdTravels")),
    "F-02": ("fixed", (f"{CASES}::test_golden_case_on_every_path",
                       "tests/unit/ml/test_sae_encode_refusals.py::test_topk_refuses_on_a_member_slice_only")),
    "F-03": ("fixed", (f"{CASES}::test_golden_case_on_every_path",
                       "tests/unit/services/test_probe_sae_slice.py::TestNormalization::test_an_unknown_mode_raises")),
    "F-04": ("fixed", ("tests/unit/ml/test_sae_centring_rule.py::test_the_pre057_case_codes_are_the_centred_ones",
                       f"{CASES}::test_golden_case_on_every_path")),
    "F-05": ("fixed", (f"{CASES}::test_every_rule_pair_has_a_golden_case", f"{CASES}::test_every_path_runs")),
    "F-06": ("withdrawn", (f"{CASES}::test_golden_case_on_every_path",
                           "tests/unit/ml/test_sae_wrapper.py::TestLoadedSAESteering::test_steering_delta_value")),
    "F-07": ("convention", ("tests/unit/api/test_serving_math_routes.py::test_the_served_math_names_equal_057s",
                            "tests/unit/api/test_steering_status_norms.py")),
    "F-08": ("convention", (f"{STEER}::test_check_document_answers_the_case",
                            "tests/unit/api/test_serving_math_routes.py::test_the_served_math_names_equal_057s")),
    "F-09": ("fixed", ("tests/unit/core/test_steering_range.py::test_the_bound_is_300_and_exactly_300_passes",
                       "tests/unit/core/test_steering_range.py::test_two_members_keep_their_direction")),
    "F-10": ("fixed", (f"{STEER}::test_the_cluster_import_route_answers_the_case",
                       "tests/unit/core/test_steering_range.py::test_the_user_story_250_at_0_1_serves_and_at_0_2_names_1_2")),
    "F-11": ("fixed", ("tests/unit/services/test_sensing_threshold_cases.py::test_cluster_sensing_answers_the_case",
                       "tests/unit/services/test_sensing_threshold_cases.py::test_the_default_floor_serves_the_0_05_case_without_an_override")),
    "F-12": ("withdrawn", ("tests/unit/services/test_decision_precedence_cases.py::test_every_case_is_judged_against_the_case_bar",)),
    "F-13": ("fixed", ("tests/unit/services/test_parity_rule.py::test_boundary_inclusive",
                       "tests/unit/services/test_parity_rule.py::test_verdicts_within_tolerance_counts_the_boundary_vector")),
    "F-14": ("convention", ("tests/unit/services/test_jlens_watch_kernel.py::test_the_first_piece_of_a_multi_piece_token_is_read",)),
    "F-15": ("withdrawn", ("tests/unit/services/test_jlens_watch_registry.py::test_v1_holds_exactly_the_reference_definition",)),
    "F-16": ("fixed", ("tests/unit/services/test_jlens_watch_kernel.py::test_layer_logits_takes_no_unembedding_bias",
                       "tests/unit/services/test_jlens_watch_arming.py::TestParity::test_a_model_with_an_unembedding_bias_scores_by_the_contract_formula")),
    "F-17": ("convention", ("tests/unit/api/test_serving_math_routes.py::test_the_served_math_names_equal_057s",)),
    "F-18": ("declared", ("tests/unit/api/test_serving_math_routes.py::test_the_served_math_names_equal_057s",)),
    "F-19": ("fixed", ("tests/unit/services/test_jlens_mount.py::test_another_aggregation_is_refused_and_nothing_is_mounted",
                       "tests/unit/services/test_jlens_mount.py::test_the_same_check_runs_at_import")),
    "F-20": ("withdrawn", ("tests/unit/ml/test_layer_resolution_cases.py::TestGetLayerIsTheTextDecoders",)),
    "F-21": ("fixed", ("tests/unit/core/test_threshold_sources.py::test_every_row_of_section_10_is_listed",
                       "tests/unit/core/test_threshold_sources.py::test_the_declared_value_is_the_live_constant")),
    "N-1": ("fixed", ("tests/unit/ml/test_sae_hook_point_check.py::test_the_n1_mlp_out_sae_refuses_with_no_hook",)),
    "N-2": ("fixed", ("tests/unit/ml/test_sae_orientation.py::test_the_n2_square_linear_file_gives_feature_0s_true_direction",)),
    "N-3": ("fixed", ("tests/unit/services/test_probe_sae_slice.py::TestTheSliceEqualsTheFullEncode",
                      "tests/unit/ml/test_sae_encode_refusals.py::test_topk_refuses_on_a_member_slice_only")),
    "N-4": ("fixed", (f"{STEER}::test_check_document_answers_the_case",
                      "tests/unit/core/test_steering_range.py::test_two_members_keep_their_direction")),
}

#: The mutations that survived the review -> the test that kills each now (FTDD section 11; controls in
#: `0xcc/reviews/049_implementation_controls_2026-12-16.md`).
MUTATIONS: dict[str, tuple[str, ...]] = {
    "M01": (f"{CASES}::test_golden_case_on_every_path",),          # centring dropped in encode_full
    "M02": (f"{SENSE}::test_cluster_sensing",),                     # centring dropped in _sense
    "M18": (f"{SENSE}::test_edge_sensing",),                        # centring dropped in _sense_edges
    "M04": ("tests/unit/ml/test_sae_wrapper.py::TestLoadedSAESteering::test_steering_delta_value",),
    "M10": ("tests/unit/services/test_parity_rule.py::test_boundary_inclusive",),
    # M14: a per-row bias in the kernel (a uniform one cancels against the control mean) or re-gathered at arming.
    "M14": ("tests/unit/services/test_jlens_watch_kernel.py::test_every_golden_case_reproduces_within_the_files_tolerance",
            "tests/unit/services/test_jlens_watch_arming.py::TestParity::test_a_model_with_an_unembedding_bias_scores_by_the_contract_formula"),
}


def _defined(path: Path, dotted: str) -> bool:
    """`dotted` (`test_x`, `TestC`, `TestC::test_y`) is defined at that nesting in `path`'s syntax tree."""
    scope: list[ast.stmt] = ast.parse(path.read_text(encoding="utf-8")).body
    for part in dotted.split("::"):
        found = next((n for n in scope if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                      and n.name == part), None)
        if found is None:
            return False
        scope = found.body
    return True


def _resolve(node_id: str) -> str | None:
    """None when the node exists; else why not."""
    file, _, dotted = node_id.partition("::")
    path = ROOT / file
    if not path.is_file():
        return f"{file} does not exist"
    if dotted and not _defined(path, dotted):
        return f"{node_id} is not defined"
    return None


def test_every_finding_is_listed():
    assert set(FINDINGS) == set(FINDING_IDS)


@pytest.mark.parametrize("finding", FINDING_IDS)
def test_each_finding_names_tests_that_exist(finding):
    how, tests = FINDINGS[finding]
    assert how in {"fixed", "withdrawn", "convention", "declared"}
    assert tests, f"{finding} names no test"
    problems = [p for p in (_resolve(t) for t in tests) if p]
    assert not problems, problems


@pytest.mark.parametrize("mutation", sorted(MUTATIONS))
def test_each_surviving_mutation_names_its_killing_test(mutation):
    problems = [p for p in (_resolve(t) for t in MUTATIONS[mutation]) if p]
    assert not problems, problems


def test_the_conventions_are_declared_where_a_reader_finds_them():
    """F-07 unit, F-08 scope, F-17 no affine bias, F-18 no reference centring: the served conventions say so."""
    from miserver.core.served_conventions import conventions

    served = conventions()
    assert served["strength_unit"] == "raw_decoder_absolute"      # F-07
    assert served["steering_scope"] == "all"                       # F-08
    assert served["affine_bias"] == "none"                         # F-17
    assert served["reference_centring"] == "none"                  # F-18
    assert served["watchlist_bias"] == {"unembedding_bias": "excluded"}   # F-16


def test_the_f12_stale_note_is_gone():
    """F-12 (withdrawn): the matrix read a stale note in `services/probe_arming.py` saying X-1 was open with strict
    xfails; FTASKS 9.4 removed it. The note must not come back."""
    from miserver.services import probe_arming

    text = Path(probe_arming.__file__).read_text(encoding="utf-8")
    assert "strict xfail" not in text and "xfail(strict" not in text

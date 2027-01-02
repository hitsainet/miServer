"""SEMANTIC and ROUND_TRIP's rules, branch by branch (review 046 R1-7; FR-046.21, miWorkbench's `check_semantic` and
`check_round_trip`).

The mount tests reach these through one fixture case, found so that it passes: the intermediate is absent from the
prompt and from the control's top tokens. So dropping the control check, the intermediate-in-prompt check or the
blank-row rule left every test green (review mutations RD12 to RD14). Each branch is driven here with a readout whose
answer is chosen per text.
"""

from __future__ import annotations

from miserver.services import jlens_validation as jv

CASE = {"prompt": "the spider's legs", "expected_intermediate": "eight", "control_prompt": "the table's legs",
        "case": "default"}


def _readout(tops_by_text: dict[str, dict[int, list[str]]]):
    calls: list[tuple[str, list[int], int]] = []

    def read(text, layers, top_n):
        calls.append((text, list(layers), top_n))
        return tops_by_text.get(text, {})

    return read, calls


def test_a_hit_on_the_prompt_and_none_on_the_control_passes():
    read, calls = _readout({CASE["prompt"]: {2: ["four", " Eight "]}, CASE["control_prompt"]: {2: ["four"]}})
    check = jv.check_semantic(read, CASE, [3, 2], model="m")
    assert check.status == "pass", check.detail
    assert (check.detail["hit_layer"], check.detail["hit_rank"], check.detail["control"]) == (2, 1, "absent")
    assert [c[0] for c in calls] == [CASE["prompt"], CASE["control_prompt"]] and calls[0][1] == [2, 3]


def test_the_intermediate_in_the_control_fails():
    read, _ = _readout({CASE["prompt"]: {2: ["eight"]}, CASE["control_prompt"]: {3: ["eight"]}})
    check = jv.check_semantic(read, CASE, [2, 3])
    assert check.status == "fail" and check.detail["reason"] == "also_in_control"
    assert check.detail["control_layer"] == 3


def test_an_intermediate_the_prompt_spells_out_fails_before_any_read():
    read, calls = _readout({})
    case = {**CASE, "prompt": "eight legs on a spider"}
    check = jv.check_semantic(read, case, [2])
    assert check.status == "fail" and check.detail["reason"] == "intermediate_in_prompt" and calls == []


def test_absent_at_every_layer_fails_and_no_case_is_not_run():
    read, _ = _readout({CASE["prompt"]: {2: ["four"]}})
    assert jv.check_semantic(read, CASE, [2]).detail["reason"] == "absent_at_every_layer"
    assert jv.check_semantic(read, None, [2]).status == "not_run"
    assert jv.check_semantic(read, {**CASE, "expected_intermediate": ""}, [2]).status == "not_run"
    assert jv.check_semantic(read, CASE, []).detail["reason"] == "no_fitted_layers"


def test_round_trip_needs_a_non_blank_token():
    assert jv.check_round_trip([["a"]]).status == "pass"
    for rows in (None, [], [[]], [["", "  "]], [[" "], []]):
        assert jv.check_round_trip(rows).status == "fail", rows

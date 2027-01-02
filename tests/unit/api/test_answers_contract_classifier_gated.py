"""The approval-gating classifier rows: ENH014-CLASSIFIER-GATING's two and ENH014-D10-ROW3 (operator, 2026-11-30).

PW1 gates two routes that answered at once before (`DELETE /api/probes/sessions/{session_id}`, `DELETE
/v1/files/{file_id}`), the first new approval actions since FR-044.16's table existed. The regenerated contract then
differs in three ways no row named, so the writer refused it as breaking:
- each route gains its `x-approval-action` marker, beside its new pending 202 (`new status code`, additive);
- `ApprovalRead.allOf` gains one conditional member per new action (its stored result's history form, TD14).

Train PW1-S proposed the rows "newly gated" (the marker added in the same change that adds the route's 202) and
"conditional form added" (an `allOf` member conditioned on one discriminator value the old document never named); the
operator accepted both at about 12:30 AM ET (ENH014-CLASSIFIER-GATING). Every other change of the marker or of an
`allOf`'s length stays unlisted, so breaking. Each pair below is one side of that line.

The third row, "newly covered with its gate" (ENH014-D10-ROW3, about 6:00 AM ET; train PW1-S-b): a route moving from
`excluded` to `responses` is additive only when it arrives with its gate, the marker and a pending 202 as its only JSON
answer, and still answers the media type it answered before. Its tests are at the end, the producer's own document
included.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from miserver.api.schemas import contract_tools as tools

CONTRACT = Path(__file__).resolve().parents[3] / "docs" / "schemas" / "miserver-answers-v1.json"

PENDING = {"$ref": "#/$defs/Pending"}


def _doc() -> dict:
    return {
        "responses": {
            "DELETE /s/{}": {"200": {"$ref": "#/$defs/Deleted"}},
            "POST /m": {"200": {"$ref": "#/$defs/Deleted"}, "202": PENDING, "x-approval-action": "model_load"},
        },
        "excluded": {},
        "$defs": {
            "Deleted": {"type": "object", "properties": {"n": {"type": "integer"}}},
            "Pending": {"type": "object", "properties": {"approval_id": {"type": "string"}}},
            "Read": {
                "type": "object",
                "properties": {"action": {"type": "string"}, "result": {}},
                "allOf": [_form("model_load", "Deleted")],
            },
        },
    }


def _form(action: str, ref: str) -> dict:
    return {
        "if": {"properties": {"action": {"const": action}}, "required": ["action"]},
        "then": {"properties": {"result": {"$ref": f"#/$defs/{ref}"}}},
    }


def _rows(old: dict, new: dict) -> set[tuple[str, str, bool]]:
    return {(c.path, c.row, c.breaking) for c in tools.classify(old, new)}


def test_a_route_that_becomes_gated_with_its_pending_202_is_additive():
    old, new = _doc(), _doc()
    new["responses"]["DELETE /s/{}"].update({"202": PENDING, "x-approval-action": "session_delete"})
    rows = _rows(old, new)
    assert ("responses.DELETE /s/{}.x-approval-action", "newly gated", False) in rows
    assert ("responses.DELETE /s/{}.202", "new status code", False) in rows
    assert not tools.breaking(tools.classify(old, new))


def test_the_marker_without_a_new_202_is_breaking():
    old, new = _doc(), _doc()
    new["responses"]["DELETE /s/{}"]["x-approval-action"] = "session_delete"
    assert ("responses.DELETE /s/{}.x-approval-action", "unlisted change", True) in _rows(old, new)


def test_the_marker_on_a_route_that_already_answered_202_is_breaking():
    """PW1-S-b review (control M12 survived): "newly gated" needs the 202 to be NEW in the same change. A route that
    already answered a 202 of its own (an accepted job) and gains the marker would change what that 202 means."""
    old, new = _doc(), _doc()
    old["responses"]["DELETE /s/{}"]["202"] = {"$ref": "#/$defs/Deleted"}
    new["responses"]["DELETE /s/{}"].update({"202": {"$ref": "#/$defs/Deleted"}, "x-approval-action": "session_delete"})
    assert ("responses.DELETE /s/{}.x-approval-action", "unlisted change", True) in _rows(old, new)
    assert tools.breaking(tools.classify(old, new))


def test_a_marker_changed_or_removed_is_breaking():
    old, new = _doc(), _doc()
    new["responses"]["POST /m"]["x-approval-action"] = "model_unload"
    assert ("responses.POST /m.x-approval-action", "unlisted change", True) in _rows(old, new)
    gone = _doc()
    del gone["responses"]["POST /m"]["x-approval-action"]
    assert ("responses.POST /m.x-approval-action", "unlisted change", True) in _rows(_doc(), gone)


def test_a_new_actions_result_form_is_additive():
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"].insert(0, _form("a_new_action", "Deleted"))
    rows = _rows(old, new)
    assert ("$defs.Read.allOf[0]", "conditional form added", False) in rows
    assert not tools.breaking(tools.classify(old, new))


def test_a_form_for_a_value_the_old_document_named_is_breaking():
    """`model_load` already existed: its results were constrained by nothing new before, so a second form narrows
    objects that could exist."""
    old = _doc()
    old["$defs"]["Read"]["allOf"] = []
    old["responses"]["POST /m"]["x-approval-action"] = "model_load"  # the value is named in the old document
    new = copy.deepcopy(old)
    new["$defs"]["Read"]["allOf"] = [_form("model_load", "Deleted")]
    assert ("$defs.Read.allOf[0]", "unlisted change", True) in _rows(old, new)


def test_an_added_member_of_another_shape_is_breaking():
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"].append({"required": ["result"]})
    assert ("$defs.Read.allOf[1]", "unlisted change", True) in _rows(old, new)


@pytest.mark.parametrize("case, member", [
    ("a condition that does not require its property",
     {"if": {"properties": {"action": {"const": "a_new_action"}}}, "then": {}}),
    # miForge PW4 review control CLS15 (2026-11-30): a `required` naming ANOTHER property. The condition then also
    # holds for an object without `action`, so it is no discriminator; miServer's copy refused it, and no case said so.
    ("a condition that requires another property",
     {"if": {"properties": {"action": {"const": "a_new_action"}}, "required": ["result"]}, "then": {}}),
    ("a condition on a non-string value",
     {"if": {"properties": {"action": {"const": 7}}, "required": ["action"]}, "then": {}}),
    ("a condition on two properties",
     {"if": {"properties": {"action": {"const": "a_new_action"}, "status": {"const": "done"}},
             "required": ["action", "status"]}, "then": {}}),
    ("a condition with an else",
     {"if": {"properties": {"action": {"const": "a_new_action"}}, "required": ["action"]}, "then": {}, "else": {}}),
])
def test_an_added_member_that_is_no_discriminator_is_breaking(case, member):
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"].append(member)
    assert ("$defs.Read.allOf[1]", "unlisted change", True) in _rows(old, new), case


def test_an_old_member_still_compares_and_a_dropped_one_is_breaking():
    old, new = _doc(), _doc()
    new["$defs"]["Read"]["allOf"] = [_form("model_load", "Pending"), _form("a_new_action", "Deleted")]
    rows = _rows(old, new)
    assert ("$defs.Read.allOf[0].then.properties.result.$ref", "retyped", True) in rows
    dropped = _doc()
    dropped["$defs"]["Read"]["allOf"] = [_form("x_one", "Deleted"), _form("x_two", "Deleted")]
    assert ("$defs.Read.allOf", "unlisted change", True) in _rows(_doc(), dropped)


# ── ENH014-D10-ROW3: "newly covered with its gate" ─────────────────────────────────────────────────────────────

def _excluded_doc() -> dict:
    doc = _doc()
    doc["excluded"] = {"GET /e/{}": {"media_type": "text/plain", "reason": "The report, plain text"}}
    return doc


def _gated(entry: dict | None = None) -> dict:
    """The entry the writer emits for a route that gains its gate: the marker, the pending 202, and the media type
    the route already answered, now a variant (`answers_contract.contract_from`)."""
    return entry or {"202": PENDING, "x-approval-action": "session_delete",
                     "x-variants": {"text/plain": "The report, plain text"}}


def _moved(entry: dict) -> dict:
    new = _excluded_doc()
    del new["excluded"]["GET /e/{}"]
    new["responses"]["GET /e/{}"] = entry
    return new


MOVED = "moved between responses and excluded"


def test_a_route_that_leaves_excluded_with_its_gate_is_additive():
    rows = _rows(_excluded_doc(), _moved(_gated()))
    assert rows == {("responses.GET /e/{}", "newly covered with its gate", False)}
    assert not tools.breaking(tools.classify(_excluded_doc(), _moved(_gated())))
    assert tools.NEWLY_COVERED_WITH_GATE in tools.ADDITIVE_ROWS


@pytest.mark.parametrize(
    "case, entry",
    [
        # the negative pair the ruling names: the move WITHOUT its gate (no marker, then no pending 202)
        ("no marker", {"202": PENDING, "x-variants": {"text/plain": "r"}}),
        ("no pending 202", {"x-approval-action": "session_delete", "x-variants": {"text/plain": "r"}}),
        # and the gate with something else: a typed body for an answer the route already sent is a retyping
        ("a JSON 200 besides the 202", {"200": {"$ref": "#/$defs/Deleted"}, "202": PENDING,
                                       "x-approval-action": "session_delete", "x-variants": {"text/plain": "r"}}),
        ("the old media type dropped", {"202": PENDING, "x-approval-action": "session_delete"}),
        ("another media type", {"202": PENDING, "x-approval-action": "session_delete",
                                "x-variants": {"text/csv": "r"}}),
        ("a marker that is not a name", {"202": PENDING, "x-approval-action": ["session_delete"],
                                         "x-variants": {"text/plain": "r"}}),
    ],
)
def test_a_move_out_of_excluded_without_exactly_its_gate_stays_breaking(case, entry):
    old, new = _excluded_doc(), _moved(entry)
    assert ("responses.GET /e/{}", MOVED, True) in _rows(old, new), case
    assert tools.breaking(tools.classify(old, new)), case


def test_a_route_with_no_body_cannot_arrive_under_row_3():
    """miForge's row 3 (PW4 review §2.2) admits a no-body route through its writer's `x-no-body`. miServer's writer
    has no no-body route: `contract_from` refuses a route with no 2xx body ("declares no 2xx body at all"), so an
    `excluded` row always names a media type. A row without one (`media_type: null`) moving with its gate stays
    breaking here (fails closed): admitting it would need the writer's no-body form first."""
    old = _excluded_doc()
    old["excluded"]["GET /e/{}"] = {"media_type": None, "reason": "no body"}
    for entry in (_gated(), {"202": PENDING, "x-approval-action": "session_delete", "x-no-body": ["204"]}):
        new = copy.deepcopy(old)
        del new["excluded"]["GET /e/{}"]
        new["responses"]["GET /e/{}"] = entry
        assert ("responses.GET /e/{}", MOVED, True) in _rows(old, new), entry


def test_the_reverse_move_stays_breaking_even_from_a_gated_route():
    """A gated route leaving `responses` for `excluded` loses its typed answers: breaking, whatever it carried."""
    old = _moved(_gated())
    new = _excluded_doc()
    assert _rows(old, new) == {("excluded.GET /e/{}", MOVED, True)}


def test_the_gated_entry_is_followed_into_its_definitions():
    """The pending 202's definition is compared like any other reference: a changed `Pending` is still seen."""
    new = _moved(_gated())
    new["$defs"]["Pending"]["properties"]["approval_id"] = {"type": "integer"}
    rows = _rows(_excluded_doc(), new)
    assert ("responses.GET /e/{}", "newly covered with its gate", False) in rows
    assert ("$defs.Pending.properties.approval_id.type", "retyped", True) in rows


def _committed() -> dict:
    return json.loads(CONTRACT.read_text(encoding="utf-8"))


def test_the_producers_own_document_moves_one_of_its_excluded_routes_under_the_row():
    """Producer test (ENH014-D10-ROW3): the committed `miserver-answers-v1.json`, with one of its own `excluded`
    routes gated the way the writer writes a gate (a registered action, the document's own pending envelope, the old
    media type kept as a variant), classifies as the row and nothing else. Both of miServer's excluded routes are
    reads with no gate today, so the move is built from the document's pieces rather than regenerated."""
    from miserver.api.approval_gate import APPROVAL_ACTIONS

    old = _committed()
    assert old["excluded"], "the committed contract has no excluded route: this test sees nothing"
    key, row = sorted(old["excluded"].items())[0]
    pending = next(v["202"] for v in old["responses"].values()
                   if v.get("202") == {"$ref": "#/$defs/ApiResponse_ApprovalPending_"})
    action = sorted(APPROVAL_ACTIONS)[0]
    new = copy.deepcopy(old)
    del new["excluded"][key]
    new["responses"][key] = {"202": pending, "x-approval-action": action,
                             "x-variants": {row["media_type"]: row["reason"]}}
    assert _rows(old, new) == {(f"responses.{key}", "newly covered with its gate", False)}
    # The negative pair on the same document: without the marker, and without the old media type.
    unmarked = copy.deepcopy(new)
    del unmarked["responses"][key]["x-approval-action"]
    assert _rows(old, unmarked) == {(f"responses.{key}", MOVED, True)}
    retyped = copy.deepcopy(new)
    del retyped["responses"][key]["x-variants"]
    assert _rows(old, retyped) == {(f"responses.{key}", MOVED, True)}


# ── ENH016-APPROVAL-RESULT-UNION (suite D62, operator, 2026-12-10) ───────────────────────────────────────────────
# An approval action's stored-result union may GAIN a member (047's watch arm stores `WatchlistArmed` under
# `jlens_ungated_use`, beside the override's `JLensOverride`); removing or changing one stays breaking.


def _union_doc(*members: str, defs: tuple[str, ...] = ("JLensOverride", "WatchlistArmed")) -> dict:
    union = [{"$ref": f"#/$defs/{m}"} for m in members] + [{"type": "null"}]
    d = {
        "responses": {"POST /a": {"200": {"$ref": "#/$defs/ApprovalRead"}}},
        "excluded": {},
        "$defs": {name: {"type": "object", "properties": {"x": {"type": "integer"}}} for name in defs},
    }
    d["$defs"]["ApprovalRead"] = {
        "type": "object",
        "properties": {"action": {"type": "string"}, "result": {}},
        "allOf": [
            {
                "if": {"properties": {"action": {"const": "jlens_ungated_use"}}, "required": ["action"]},
                "then": {"properties": {"result": {"anyOf": union}}},
            }
        ],
    }
    return d


def test_an_approval_result_union_that_gains_a_member_is_additive():
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    assert _rows(old, new) == {
        ("$defs.ApprovalRead.allOf[0].then.properties.result.anyOf[1]", tools.APPROVAL_RESULT_MEMBER_ADDED, False)
    }


def test_an_approval_result_union_that_loses_a_member_is_breaking():
    old, new = _union_doc("JLensOverride", "WatchlistArmed"), _union_doc("WatchlistArmed")
    assert tools.breaking(tools.classify(old, new))


def test_a_gained_member_beside_a_removed_one_is_breaking():
    old, new = _union_doc("JLensOverride"), _union_doc("WatchlistArmed", "JLensOverride2", defs=(
        "JLensOverride", "WatchlistArmed", "JLensOverride2"))
    assert tools.breaking(tools.classify(old, new))


def test_a_kept_members_definition_that_changed_is_still_classified():
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    new["$defs"]["JLensOverride"]["properties"]["x"] = {"type": "string"}
    assert tools.breaking(tools.classify(old, new))


def test_a_union_gaining_a_member_outside_an_approval_result_stays_breaking():
    old, new = _union_doc("JLensOverride"), _union_doc("JLensOverride", "WatchlistArmed")
    for d in (old, new):
        d["$defs"]["Other"] = d["$defs"].pop("ApprovalRead")
        d["responses"]["POST /a"]["200"] = {"$ref": "#/$defs/Other"}
    assert tools.breaking(tools.classify(old, new))


# --- ROLE-SET-WIDENING (operator, 2026-12-13, ET) -------------------------------------------------
# Widening a producer-declared role code set (``x-code-set`` + ``x-role-code-set: true``) is additive,
# because consumers must refuse a role they do not know (miDataworks FR-021.34). Any other enum widened
# stays breaking. The same cases are in every copy of the classifier.

ROLE_PATH = "$defs.Mark.properties.role.enum"


def _role_doc(values: list[str], **marks: object) -> dict:
    node: dict = {"type": "string", "enum": values, **marks}
    return {
        "responses": {"GET /m": {"200": {"$ref": "#/$defs/Mark"}}},
        "excluded": {},
        "$defs": {"Mark": {"type": "object", "properties": {"role": node}, "required": ["role"]}},
    }


ROLE_MARKS = {tools.CODE_SET: "x.Role", tools.ROLE_CODE_SET: True}


def test_a_role_code_set_that_gains_a_value_is_additive():
    old = _role_doc(["a", "b"], **ROLE_MARKS)
    new = _role_doc(["a", "b", "c"], **ROLE_MARKS)
    rows = _rows(old, new)
    assert (ROLE_PATH, tools.ROLE_SET_WIDENED, False) in rows
    assert not tools.breaking(tools.classify(old, new)), rows
    # the marker kept on both sides: the same
    assert not tools.breaking(tools.classify(_role_doc(["a"], **ROLE_MARKS), new))


def test_declaring_the_role_set_and_widening_it_in_one_revision_is_breaking():
    # The marker must be on BOTH sides: adding it and a value in one change is an ordinary widening.
    old = _role_doc(["a", "b"])
    new = _role_doc(["a", "b", "c"], **ROLE_MARKS)
    assert (ROLE_PATH, "enum widened", True) in _rows(old, new)
    assert tools.breaking(tools.classify(old, new))
    # the marker dropped in the same change as a widening: breaking too
    assert tools.breaking(tools.classify(_role_doc(["a"], **ROLE_MARKS), _role_doc(["a", "b"])))


@pytest.mark.parametrize(
    "marks",
    [
        {},
        {tools.CODE_SET: "x.Role"},
        {tools.ROLE_CODE_SET: True},
        {tools.CODE_SET: "x.Role", tools.ROLE_CODE_SET: "yes"},
    ],
    ids=["undeclared", "code-set-only", "role-marker-only", "marker-not-true"],
)
def test_an_ordinary_enum_widening_stays_breaking(marks):
    old, new = _role_doc(["a", "b"]), _role_doc(["a", "b", "c"], **marks)
    assert (ROLE_PATH, "enum widened", True) in _rows(old, new)
    assert tools.breaking(tools.classify(old, new))


def test_a_role_set_that_loses_a_value_is_breaking():
    old = _role_doc(["a", "b"], **ROLE_MARKS)
    for values in (["a"], ["a", "c"]):
        assert tools.breaking(tools.classify(old, _role_doc(values, **ROLE_MARKS)))


def test_the_role_marker_must_be_the_registrys():
    doc = _role_doc(["a"], **ROLE_MARKS)
    assert not tools.code_set_problems(doc, {"x.Role": {"enum": ["a"], tools.ROLE_CODE_SET: True}})
    assert tools.code_set_problems(doc, {"x.Role": {"enum": ["a"]}})
    assert tools.code_set_problems(_role_doc(["a"], **{tools.ROLE_CODE_SET: True}), {})


# ── APPROVAL-MARKER-TAKEN_OVER-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A) ───────────────────────────
# miForge's save-base route leaves `gpu_start` for a new `base_save` under v1. The marker change is additive only when
# the new action is new, takes over every result member the old action held for the route, and the old action keeps
# them (an approval row filed before still validates). Everything else about a marker change stays breaking.

H = "#/$defs/{}__history"


def _union_form(action: str, *refs: str) -> dict:
    members = [{"$ref": H.format(r)} for r in refs] + [{"type": "null"}]
    return {
        "if": {"properties": {"action": {"const": action}}, "required": ["action"]},
        "then": {"properties": {"result": {"anyOf": members}}},
    }


def _moved_doc(marker: str = "gpu_start", forms: list | None = None, batch: list | None = None) -> dict:
    defs = {
        "Pending": {"type": "object", "properties": {"approval_id": {"type": "string"}}},
        "Saved": {"type": "object", "properties": {"id": {"type": "string"}}},
        "Saved__history": {"type": "object", "properties": {"id": {"type": "string"}}},
        "Run__history": {"type": "object", "properties": {"run": {"type": "string"}}},
        "PendingOrSaved": {"anyOf": [{"$ref": "#/$defs/Pending"}, {"$ref": "#/$defs/Saved"}]},
        "Read": {
            "type": "object",
            "properties": {"action": {"type": "string"}, "result": {}},
            "allOf": forms if forms is not None else [_union_form("gpu_start", "Saved", "Run")],
        },
    }
    if batch is not None:
        defs["Batch"] = {"type": "object", "properties": {"action": {"type": "string"}}, "allOf": batch}
    return {
        "responses": {"POST /save": {"202": {"$ref": "#/$defs/PendingOrSaved"}, "x-approval-action": marker}},
        "excluded": {},
        "$defs": defs,
    }


TAKEN_OVER = [_union_form("gpu_start", "Saved", "Run"), _union_form("base_save", "Saved")]
MARKER_PATH = "responses.POST /save.x-approval-action"


def test_a_marker_moved_to_a_new_action_that_takes_over_the_routes_result_is_additive():
    old, new = _moved_doc(), _moved_doc("base_save", TAKEN_OVER)
    rows = _rows(old, new)
    assert (MARKER_PATH, tools.MARKER_MOVED_TO_NEW_ACTION, False) in rows
    assert ("$defs.Read.allOf[1]", "conditional form added", False) in rows
    assert not tools.breaking(tools.classify(old, new))


def test_the_row_holds_across_every_approval_definition():
    old = _moved_doc(batch=[_union_form("gpu_start", "Saved", "Run")])
    assert not tools.breaking(tools.classify(old, _moved_doc("base_save", TAKEN_OVER, batch=list(TAKEN_OVER))))
    # One definition (the batch answer) left without the takeover: breaking.
    half = _moved_doc("base_save", TAKEN_OVER, batch=[_union_form("gpu_start", "Saved", "Run")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(old, half)


def test_a_marker_moved_to_an_action_the_old_document_named_is_breaking():
    existing = [_union_form("gpu_start", "Saved", "Run"), _union_form("delete", "Run")]
    old = _moved_doc(forms=existing)
    new = _moved_doc("delete", [_union_form("gpu_start", "Saved", "Run"), _union_form("delete", "Run", "Saved")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(old, new)


def test_a_marker_moved_without_the_result_takeover_is_breaking():
    new = _moved_doc("base_save", [_union_form("gpu_start", "Saved", "Run"), _union_form("base_save", "Run")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(_moved_doc(), new)
    bare = _moved_doc("base_save", [_union_form("gpu_start", "Saved", "Run")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(_moved_doc(), bare)


def test_the_old_action_losing_the_routes_member_is_breaking():
    new = _moved_doc("base_save", [_union_form("gpu_start", "Run"), _union_form("base_save", "Saved")])
    rows = _rows(_moved_doc(), new)
    assert (MARKER_PATH, "unlisted change", True) in rows
    assert tools.breaking(tools.classify(_moved_doc(), new))


def test_a_marker_moved_when_the_old_action_held_nothing_for_the_route_is_breaking():
    old = _moved_doc(forms=[_union_form("gpu_start", "Run")])
    new = _moved_doc("base_save", [_union_form("gpu_start", "Run"), _union_form("base_save", "Run")])
    assert (MARKER_PATH, "unlisted change", True) in _rows(old, new)


def test_a_marker_removed_stays_breaking_even_beside_a_new_form():
    new = _moved_doc("base_save", TAKEN_OVER)
    del new["responses"]["POST /save"]["x-approval-action"]
    assert (MARKER_PATH, "unlisted change", True) in _rows(_moved_doc(), new)

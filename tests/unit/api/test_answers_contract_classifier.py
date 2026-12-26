"""The writer classifies every difference and refuses a breaking one (044 FR-044.16, SH3, SH12, TD11).

One synthetic before-and-after pair per row of FR-044.16's table, plus an unlisted change, which must come out
breaking (the classifier fails closed). Then the writer on a planted file: a removal is refused and leaves the
committed bytes as they were; an always-sent new field raises `revision` by exactly 1.
"""

from __future__ import annotations

import copy
import hashlib
import json

import pytest

from miserver.api.schemas import contract_tools as tools
from miserver.api.schemas.answers_contract import BreakingAnswerChange, write_contract

ENVELOPE = {"$ref": "#/$defs/Env"}


def _base() -> dict:
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "https://hitsai.net/schemas/miserver-answers-v1.json",
        "kind": "miserver.answer-contract/v1",
        "title": "t",
        "description": "d",
        "responses": {"GET /a": {"200": copy.deepcopy(ENVELOPE)}},
        "excluded": {
            "GET /m": {
                "media_type": "text/plain",
                "reason": "text",
                "x-schema": {"$ref": "#/$defs/Fixed"},
            }
        },
        "errors": {"management": {"$ref": "#/$defs/Err"}},
        "external": {},
        "coverage": {"typed": 1, "unions": 0, "excluded": 1, "untyped": 0},
        "$defs": {
            "Env": {
                "type": "object",
                "properties": {"data": {"$ref": "#/$defs/Item"}},
                "required": ["data"],
            },
            "Item": {
                "type": "object",
                "properties": {
                    "n": {"type": "integer"},
                    "s": {"type": "string", "format": "date-time"},
                    "k": {"type": "string", "enum": ["a", "b"]},
                    "c": {"const": "x"},
                    "xs": {"type": "array", "items": {"type": "integer"}},
                    "opt": {"type": "string"},
                    "u": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "m": {"type": "object", "additionalProperties": {"type": "integer"}},
                },
                "allOf": [
                    {
                        "if": {"properties": {"c": {"const": "x"}}},
                        "then": {"properties": {"n": {"type": "integer"}}},
                    }
                ],
                "required": ["c", "k", "m", "n", "s", "u", "xs"],
            },
            "Other": {
                "type": "object",
                "properties": {"z": {"type": "integer"}},
                "required": ["z"],
            },
            "Err": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
            # Reached only through an `excluded` entry's `x-` key (a path the walk does not follow).
            "Fixed": {
                "type": "object",
                "properties": {"z": {"type": "integer"}},
                "required": ["z"],
            },
        },
    }


def _item(doc: dict) -> dict:
    return doc["$defs"]["Item"]


def _rows(old: dict, new: dict) -> set[tuple[str, bool]]:
    return {(c.row, c.breaking) for c in tools.classify(old, new)}


# Each case: (row, edit of the new document, breaking?)
CASES = [
    ("new route", lambda d: d["responses"].__setitem__("GET /b", copy.deepcopy(ENVELOPE)), False),
    (
        "new route",
        lambda d: d["excluded"].__setitem__("GET /t", {"media_type": "text/csv", "reason": "r"}),
        False,
    ),
    (
        "new status code",
        lambda d: d["responses"]["GET /a"].__setitem__("202", copy.deepcopy(ENVELOPE)),
        False,
    ),
    (
        "new optional field",
        lambda d: _item(d)["properties"].__setitem__("o2", {"type": "string"}),
        False,
    ),
    (
        "new always-sent field",
        lambda d: (
            _item(d)["properties"].__setitem__("a2", {"type": "integer"}),
            _item(d)["required"].append("a2"),
        ),
        False,
    ),
    ("descriptive", lambda d: _item(d).__setitem__("description", "now described"), False),
    ("descriptive", lambda d: d["$defs"].__setitem__("Fresh", {"type": "object"}), False),
    ("descriptive", lambda d: d.__setitem__("title", "another title"), False),
    ("removed", lambda d: d["responses"].pop("GET /a"), True),
    ("removed", lambda d: d["responses"]["GET /a"].pop("200"), True),
    ("removed", lambda d: _item(d)["properties"].pop("opt"), True),
    ("retyped", lambda d: _item(d)["properties"]["n"].__setitem__("type", "string"), True),
    (
        "retyped",
        lambda d: d["$defs"]["Env"]["properties"].__setitem__("data", {"$ref": "#/$defs/Other"}),
        True,
    ),
    ("retyped", lambda d: _item(d)["properties"]["s"].__setitem__("format", "date"), True),
    (
        "retyped",
        lambda d: _item(d)["properties"]["xs"]["items"].__setitem__("type", "string"),
        True,
    ),
    ("made required", lambda d: _item(d)["required"].append("opt"), True),
    ("enum widened", lambda d: _item(d)["properties"]["k"]["enum"].append("c"), True),
    ("enum widened", lambda d: _item(d)["properties"]["c"].__setitem__("const", "y"), True),
    ("sometimes absent", lambda d: _item(d)["required"].remove("n"), True),
    (
        "moved between responses and excluded",
        lambda d: (
            d["excluded"].__setitem__("GET /a", {"media_type": "text/plain", "reason": "r"})
            or d["responses"].pop("GET /a")
        ),
        True,
    ),
    (tools.UNLISTED, lambda d: _item(d)["properties"]["n"].__setitem__("minimum", 0), True),
    # 044 review round 1 (R1-7): one case per path the classifier walks, each a breaking difference
    # that a dropped branch would turn into "no change" or additive.
    (tools.UNLISTED, lambda d: d["excluded"]["GET /m"].__setitem__("media_type", "text/csv"), True),
    (
        tools.UNLISTED,
        lambda d: d["responses"]["GET /a"].__setitem__("x-approval-action", "model_load"),
        True,
    ),
    (tools.UNLISTED, lambda d: d.__setitem__("kind", "miserver.answer-contract/v2"), True),
    (
        tools.UNLISTED,
        lambda d: d.__setitem__("$schema", "http://json-schema.org/draft-07/schema#"),
        True,
    ),
    (tools.UNLISTED, lambda d: d["errors"].__setitem__("openai", {"$ref": "#/$defs/Err"}), True),
    ("removed", lambda d: d["errors"].pop("management"), True),
    ("removed", lambda d: d["$defs"].pop("Other"), True),
    (tools.UNLISTED, lambda d: _item(d)["properties"]["k"].__setitem__("enum", ["a"]), True),
    (tools.UNLISTED, lambda d: _item(d)["properties"].__setitem__("n", True), True),
    (
        "retyped",
        lambda d: _item(d)["properties"]["u"]["anyOf"][0].__setitem__("type", "string"),
        True,
    ),
    (
        "retyped",
        lambda d: _item(d)["properties"]["m"]["additionalProperties"].__setitem__("type", "string"),
        True,
    ),
    (
        "retyped",
        lambda d: _item(d)["allOf"][0]["then"]["properties"]["n"].__setitem__("type", "string"),
        True,
    ),
    ("removed", lambda d: d["$defs"]["Err"]["properties"].pop("code"), True),
    ("removed", lambda d: d["$defs"]["Fixed"]["properties"].pop("z"), True),
    # Train CL (CLASSIFIER-EVIDENCE-ROW, 2026-11-29): a free value gains a set. With the producer's declaration it is
    # additive; without it, breaking. F3-2: an introduced enum used to read "enum widened".
    (
        "code set introduced",
        lambda d: _item(d)["properties"]["opt"].update(
            enum=["p", "q"], **{tools.CODE_SET: "X.SET"}
        ),
        False,
    ),
    (
        "constraint introduced",
        lambda d: _item(d)["properties"]["opt"].update(enum=["p", "q"]),
        True,
    ),
    (
        "code set introduced",
        lambda d: _item(d)["properties"]["opt"].update(const="p", **{tools.CODE_SET: "X.ONE"}),
        False,
    ),
    ("constraint introduced", lambda d: _item(d)["properties"]["opt"].update(const="p"), True),
    (
        "code set introduced",
        lambda d: _item(d)["properties"]["opt"].update(pattern="^p", **{tools.CODE_SET: "X.RE"}),
        False,
    ),
    ("constraint introduced", lambda d: _item(d)["properties"]["opt"].update(pattern="^p"), True),
    # `const: null` compares equal to an absent `const`: it is still introduced.
    ("constraint introduced", lambda d: _item(d)["properties"]["opt"].update(const=None), True),
    (
        "descriptive",
        lambda d: _item(d)["properties"]["k"].__setitem__(tools.CODE_SET, "X.K"),
        False,
    ),
    # A published set is a commitment: a new value is breaking with the declaration too.
    (
        "enum widened",
        lambda d: _item(d)["properties"]["k"].update(
            enum=["a", "b", "c"], **{tools.CODE_SET: "X.K"}
        ),
        True,
    ),
    ("enum widened", lambda d: _item(d)["properties"]["k"].pop("enum"), True),
    ("enum widened", lambda d: _item(d)["properties"]["c"].pop("const"), True),
    # Gap 1: a NEW field in an open object narrows a key that could already be sent with any value.
    (
        "constraint introduced",
        lambda d: _item(d)["properties"].__setitem__("code", {"type": "string", "enum": ["e1"]}),
        True,
    ),
    (
        "code set introduced",
        lambda d: _item(d)["properties"].__setitem__(
            "code", {"type": "string", "enum": ["e1"], tools.CODE_SET: "X.CODES"}
        ),
        False,
    ),
    (
        "constraint introduced",
        lambda d: (
            _item(d)["properties"].__setitem__("a3", {"const": "v"}),
            _item(d)["required"].append("a3"),
        ),
        True,
    ),
    (
        "constraint introduced",
        lambda d: (
            d["$defs"].__setitem__(
                "Detail",
                {"type": "object", "properties": {"code": {"type": "string", "enum": ["e1"]}}},
            ),
            _item(d)["properties"].__setitem__("detail", {"$ref": "#/$defs/Detail"}),
        ),
        True,
    ),
    (
        "constraint introduced",
        lambda d: _item(d)["properties"].__setitem__(
            "codes", {"type": "array", "items": {"anyOf": [{"pattern": "^e"}, {"type": "null"}]}}
        ),
        True,
    ),
]


@pytest.mark.parametrize(
    ("row", "edit", "is_breaking"), CASES, ids=[f"{i}-{c[0]}" for i, c in enumerate(CASES)]
)
def test_each_row_of_the_table(row, edit, is_breaking):
    old = _base()
    new = _base()
    edit(new)
    changes = tools.classify(old, new)
    assert (row, is_breaking) in {(c.row, c.breaking) for c in changes}, changes
    assert bool(tools.breaking(changes)) is is_breaking, changes


# ── train CL: the evidence row, gap 1 and the declaration check ─────────────────────────────────────────────────


def _changes(edit) -> list[tuple[str, str, bool]]:
    old, new = _base(), _base()
    edit(new)
    return sorted((c.path, c.row, c.breaking) for c in tools.classify(old, new))


def test_the_old_open_object_gains_its_first_property_code_with_an_enum():
    """W-3's case C: `detail` was an object with no properties (any key, any value); `code` gains an enum."""
    old, new = _base(), _base()
    old["$defs"]["Err"]["properties"]["detail"] = {"type": "object"}
    new["$defs"]["Err"]["properties"]["detail"] = {
        "type": "object",
        "properties": {"code": {"type": "string", "enum": ["e1", "e2"]}},
    }
    rows = sorted((c.path, c.row, c.breaking) for c in tools.classify(old, new))
    assert rows == [
        ("$defs.Err.properties.detail.properties.code", "new optional field", False),
        ("$defs.Err.properties.detail.properties.code.enum", "constraint introduced", True),
    ]


def test_each_narrowed_node_of_a_new_field_is_rated_on_its_own():
    """Two sets in one new field: one declared, one not. The undeclared one alone makes it breaking."""
    rows = _changes(
        lambda d: _item(d)["properties"].__setitem__(
            "pair",
            {
                "type": "object",
                "properties": {
                    "a": {"enum": ["x"], tools.CODE_SET: "X.A"},
                    "b": {"enum": ["y"]},
                },
            },
        )
    )
    assert rows == [
        ("$defs.Item.properties.pair", "new optional field", False),
        ("$defs.Item.properties.pair.properties.a.enum", "code set introduced", False),
        ("$defs.Item.properties.pair.properties.b.enum", "constraint introduced", True),
    ]


def test_a_new_field_referencing_an_already_published_definition_narrows_nothing_new():
    """`Item.k`'s enum was published already: a new field that reuses `Item` adds no new set."""
    rows = _changes(
        lambda d: d["$defs"]["Other"]["properties"].__setitem__("it", {"$ref": "#/$defs/Item"})
    )
    assert rows == [("$defs.Other.properties.it", "new optional field", False)]


def test_a_condition_and_example_data_are_not_narrowings():
    rows = _changes(
        lambda d: _item(d)["properties"].__setitem__(
            "w",
            {
                "type": "object",
                "examples": [{"enum": ["not a schema"]}],
                "allOf": [
                    {"if": {"properties": {"c": {"const": "x"}}}, "then": {"required": ["c"]}}
                ],
            },
        )
    )
    assert rows == [("$defs.Item.properties.w", "new optional field", False)]


def test_a_changed_pattern_is_unlisted_with_or_without_a_declaration():
    for declared in ({}, {tools.CODE_SET: "X.RE"}):
        old, new = _base(), _base()
        _item(old)["properties"]["opt"].update(pattern="^p", **declared)
        _item(new)["properties"]["opt"].update(pattern="^q", **declared)
        assert [(c.row, c.breaking) for c in tools.classify(old, new)] == [(tools.UNLISTED, True)]


def test_a_closed_object_is_not_narrowed_by_a_new_field():
    """Only an open object let the key through before; a closed one refused it (the rule's own condition)."""
    old, new = _base(), _base()
    for doc in (old, new):
        doc["$defs"]["Other"]["additionalProperties"] = False
    new["$defs"]["Other"]["properties"]["e"] = {"enum": ["x"]}
    assert sorted((c.row, c.breaking) for c in tools.classify(old, new)) == [
        ("new optional field", False)
    ]


def test_the_open_object_condition_reads_the_old_document():
    """Review of trains CL and S-4 (2026-11-29), survivor R11: gap 1 asks whether the key could be sent BEFORE, so it
    reads the OLD object. An object that was closed and is opened in the same revision (itself unlisted) refused the
    key before: the new field's enum narrows nothing that was sendable, and no `constraint introduced` row is added.
    Reading the new object instead added one."""
    old, new = _base(), _base()
    old["$defs"]["Other"]["additionalProperties"] = False
    new["$defs"]["Other"]["properties"]["e"] = {"enum": ["x"]}
    assert sorted((c.path, c.row) for c in tools.classify(old, new)) == [
        ("$defs.Other.additionalProperties", tools.UNLISTED),
        ("$defs.Other.properties.e", "new optional field"),
    ]


@pytest.mark.parametrize(
    "declared", ["", 5, None, ["X.S"]], ids=["empty", "not-a-string", "null", "list"]
)
def test_a_declaration_that_names_nothing_is_no_declaration(declared):
    """Review of trains CL and S-4 (2026-11-29), survivor R12: only a non-empty string is a declaration. The writer
    refuses such a node in a producer's own body, but every consumer and parity run classifies documents it did not
    write, so the classifier itself must not read `""`, a number, `null` or a list as the producer's code set. The
    list case is train S-6's (D3): `isinstance(declared, (str, list))` survived every case before it."""
    old, new = _base(), _base()
    _item(new)["properties"]["opt"].update(enum=["a"], **{tools.CODE_SET: declared})
    _item(new)["properties"]["fresh"] = {"type": "string", "pattern": "^x", tools.CODE_SET: declared}
    assert sorted((c.path, c.row) for c in tools.classify(old, new) if c.row != "descriptive") == [
        ("$defs.Item.properties.fresh", "new optional field"),
        ("$defs.Item.properties.fresh.pattern", tools.INTRODUCED),
        ("$defs.Item.properties.opt.enum", tools.INTRODUCED),
    ]


@pytest.mark.parametrize("branch", ["then", "else"])
def test_gap_1_walks_a_new_fields_then_and_else(branch):
    """Train S-6, G5 (found untested in miForge's, miDataworks' and miWorkbench's copies; it survived here too): a new
    field's conditional branches constrain what it sends, so an enum under `then` or `else` is a narrowing. Only the
    `if` (the condition) is skipped. Mutation control: add `"then", "else"` to `_NOT_NARROWING` and this goes red."""
    rows = _changes(
        lambda d: d["$defs"]["Other"]["properties"].__setitem__(
            "e",
            {
                "type": "object",
                "if": {"properties": {"w": {"const": 1}}},
                branch: {"properties": {"v": {"enum": ["x"]}}},
            },
        )
    )
    assert rows == [
        ("$defs.Other.properties.e", "new optional field", False),
        (f"$defs.Other.properties.e.{branch}.properties.v.enum", tools.INTRODUCED, True),
    ]


def test_the_rows_are_the_table():
    additive = {
        "new route",
        "new status code",
        "new optional field",
        "new always-sent field",
        "descriptive",
        "vendored schema revised (additive)",
        "code set introduced",
        # ENH014-CLASSIFIER-GATING and ENH014-D10-ROW3 (operator, 2026-11-30): `test_answers_contract_classifier_gated.py`.
        "newly gated",
        "conditional form added",
        "newly covered with its gate",
        # ENH016-APPROVAL-RESULT-UNION (suite D62, 2026-12-10): `test_answers_contract_classifier_gated.py`.
        "approval result member added",
        # ROLE-SET-WIDENING (operator, 2026-12-13): `test_answers_contract_classifier_gated.py`; every copy carries it.
        "role code set widened",
        # RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18): tests at the end of this file.
        "response union member added",
        # APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A):
        # `test_answers_contract_classifier_gated.py`.
        "approval marker moved to a new action",
    }
    assert additive == tools.ADDITIVE_ROWS
    assert tools.Change("p", tools.INTRODUCED).breaking
    assert not tools.Change("p", tools.CODE_SET_INTRODUCED).breaking


def _declared(**node) -> dict:
    doc = _base()
    _item(doc)["properties"]["opt"].update(node)
    return doc


@pytest.mark.parametrize(
    ("node", "registry", "problem"),
    [
        ({"enum": ["p", "q"], "x-code-set": "S"}, {"S": {"enum": ["q", "p"]}}, None),
        ({"const": "p", "x-code-set": "S"}, {"S": {"const": "p"}}, None),
        ({"pattern": "^p", "x-code-set": "S"}, {"S": {"pattern": "^p"}}, None),
        ({"enum": ["p", "q"], "x-code-set": "S"}, {}, "names no registry entry"),
        ({"enum": ["p", "q"], "x-code-set": "S"}, {"S": {"enum": ["p"]}}, "is not the code's set"),
        ({"enum": ["p"], "x-code-set": "S"}, {"S": {"enum": ["p", "q"]}}, "is not the code's set"),
        ({"const": "p", "x-code-set": "S"}, {"S": {"const": "q"}}, "is not the code's"),
        ({"pattern": "^p", "x-code-set": "S"}, {"S": {"enum": ["p"]}}, "proves"),
        ({"x-code-set": "S"}, {"S": {"enum": ["p"]}}, "needs exactly one"),
        (
            {"enum": ["p"], "const": "p", "x-code-set": "S"},
            {"S": {"enum": ["p"]}},
            "needs exactly one",
        ),
        ({"enum": ["p"], "x-code-set": ""}, {}, "is not a registry name"),
        ({}, {"S": {"enum": ["p"]}}, "declared by no node"),
    ],
)
def test_code_set_problems(node, registry, problem):
    found = tools.code_set_problems(_declared(**node), registry)
    if problem is None:
        assert found == []
    else:
        assert len(found) == 1 and problem in found[0], found


def test_code_set_problems_names_the_node_path():
    found = tools.code_set_problems(_declared(enum=["p"], **{"x-code-set": "S"}), {})
    assert found == [
        "$defs.Item.properties.opt: x-code-set 'S' names no registry entry (answers_code_sets)"
    ]


def test_the_writer_refuses_an_unproven_code_set_and_writes_a_proven_one(tmp_path):
    from miserver.api.schemas.answers_contract import UnprovenCodeSet

    path = tmp_path / "miserver-answers-v1.json"
    write_contract(path, _body(), code_sets={})
    before = _sha(path)
    typed = _declared(enum=["p", "q"], **{tools.CODE_SET: "X.SET"})
    with pytest.raises(UnprovenCodeSet, match="names no registry entry"):
        write_contract(path, typed, code_sets={})
    with pytest.raises(UnprovenCodeSet, match="is not the code's set"):
        write_contract(path, typed, code_sets={"X.SET": {"enum": ["p"]}})
    assert _sha(path) == before
    doc = write_contract(path, typed, code_sets={"X.SET": {"enum": ["p", "q"]}})
    assert doc["revision"] == 2
    # The same set without the declaration is breaking: the writer refuses it as a narrowing.
    other = tmp_path / "other.json"
    write_contract(other, _body(), code_sets={})
    with pytest.raises(BreakingAnswerChange, match="constraint introduced"):
        write_contract(other, _declared(enum=["p", "q"]), code_sets={})


def test_the_writer_checks_the_live_registry_by_default(tmp_path, monkeypatch):
    """The default `code_sets` is `answers_code_sets.registry()`: the wiring, not a parameter a caller must pass. The
    live registry holds the approval id's entry, so a body that declares it nowhere is refused."""
    from miserver.api.schemas import answers_code_sets
    from miserver.api.schemas.answers_contract import UnprovenCodeSet

    path = tmp_path / "miserver-answers-v1.json"
    with pytest.raises(UnprovenCodeSet, match="declared by no node"):
        write_contract(path, _body())
    assert not path.exists()
    monkeypatch.setattr(
        answers_code_sets, "registry", lambda _sets=None: {"X.SET": {"enum": ["p", "q"]}}
    )
    typed = _declared(enum=["p", "q"], **{tools.CODE_SET: "X.SET"})
    assert write_contract(path, typed)["revision"] == 1


def test_a_rename_is_a_removal_plus_an_addition():
    old, new = _base(), _base()
    _item(new)["properties"]["optional"] = _item(new)["properties"].pop("opt")
    rows = _rows(old, new)
    assert ("removed", True) in rows and ("new optional field", False) in rows


def test_equal_documents_have_no_change():
    assert tools.classify(_base(), _base()) == []


def test_a_change_inside_a_referenced_definition_is_seen_through_equal_text():
    """The route's own schema text is equal (`$ref` Env); the change is two references down."""
    old, new = _base(), _base()
    _item(new)["properties"].pop("n")
    assert ("removed", True) in _rows(old, new)


def _sha(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _body() -> dict:
    body = _base()
    return body


def test_the_writer_writes_revision_1_then_refuses_a_removal(tmp_path):
    path = tmp_path / "miserver-answers-v1.json"
    first = write_contract(path, _body(), code_sets={})
    assert first["revision"] == 1
    assert first["content_sha256"] == tools.content_digest(first)
    before = _sha(path)
    smaller = _body()
    _item(smaller)["properties"].pop("opt")
    with pytest.raises(BreakingAnswerChange, match="miserver-answers-v2.json"):
        write_contract(path, smaller, code_sets={})
    assert _sha(path) == before


def test_an_always_sent_new_field_raises_the_revision_by_exactly_one(tmp_path):
    path = tmp_path / "miserver-answers-v1.json"
    write_contract(path, _body(), code_sets={})
    bigger = _body()
    _item(bigger)["properties"]["a2"] = {"type": "integer"}
    _item(bigger)["required"].append("a2")
    doc = write_contract(path, bigger, code_sets={})
    assert doc["revision"] == 2
    assert json.loads(path.read_text())["revision"] == 2
    # Equal again: nothing is written, the revision stays.
    assert write_contract(path, bigger, code_sets={})["revision"] == 2


# ── FR-044.16's re-vendor row (suite decision 2026-11-25): same `$id`, new sha256 in `external` ─────────

SID = "https://hitsai.net/schemas/doc-v1.json"
DOC_V1 = {
    "$id": SID,
    "type": "object",
    "properties": {"a": {"type": "string"}},
    "required": ["a"],
    "$defs": {"Inner": {"type": "object", "properties": {"x": {"type": "integer"}}}},
}


def _doc_sha(doc: dict) -> str:
    return hashlib.sha256(tools.render(doc).encode()).hexdigest()


def _with_external(doc: dict) -> dict:
    contract = _base()
    contract["external"] = {SID: {"file": "docs/schemas/doc-v1.json", "sha256": _doc_sha(doc)}}
    return contract


def _resolver(*docs: dict):
    known = {_doc_sha(d): d for d in docs}
    return lambda sid, sha: known.get(sha) if sid == SID else None


def test_an_additive_re_vendor_passes_as_one_change():
    new = copy.deepcopy(DOC_V1)
    new["properties"]["b"] = {"type": "integer"}  # a new optional field in the vendored schema
    new["$defs"]["Inner"]["description"] = "described"
    changes = tools.classify(_with_external(DOC_V1), _with_external(new), _resolver(DOC_V1, new))
    assert [(c.row, c.breaking) for c in changes] == [("vendored schema revised (additive)", False)]


def test_a_re_vendor_that_changes_only_a_comment_is_additive():
    new = {**copy.deepcopy(DOC_V1), "$comment": "a note"}
    changes = tools.classify(_with_external(DOC_V1), _with_external(new), _resolver(DOC_V1, new))
    assert [(c.row, c.breaking) for c in changes] == [("vendored schema revised (additive)", False)]


def test_a_breaking_re_vendor_is_breaking_and_names_what_broke():
    new = copy.deepcopy(DOC_V1)
    new["$defs"]["Inner"]["properties"].pop("x")  # removed two levels down, under $defs
    changes = tools.classify(_with_external(DOC_V1), _with_external(new), _resolver(DOC_V1, new))
    assert [(c.row, c.path) for c in tools.breaking(changes)] == [
        ("removed", "$defs.Inner.properties.x")
    ]


def test_a_re_vendor_whose_copies_cannot_be_read_fails_closed():
    new = copy.deepcopy(DOC_V1)
    new["properties"]["b"] = {"type": "integer"}
    for resolve in (None, _resolver(new)):  # no resolver; the OLD bytes not found
        changes = tools.classify(_with_external(DOC_V1), _with_external(new), resolve)
        assert [(c.row, c.breaking) for c in changes] == [(tools.UNLISTED, True)]


def test_external_entries_added_removed_and_moved():
    old, new = _with_external(DOC_V1), _with_external(DOC_V1)
    new["external"]["https://x/new.json"] = {"file": "docs/schemas/new.json", "sha256": "0"}
    assert [(c.row, c.breaking) for c in tools.classify(old, new)] == [("descriptive", False)]
    assert [(c.row, c.breaking) for c in tools.classify(new, old)] == [("removed", True)]
    moved = _with_external(DOC_V1)
    moved["external"][SID]["file"] = "docs/schemas/elsewhere.json"
    assert [(c.row, c.breaking) for c in tools.classify(old, moved)] == [(tools.UNLISTED, True)]


def test_the_git_resolver_finds_old_bytes_in_history(tmp_path):
    import subprocess

    def git(*args):
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    target = tmp_path / "docs" / "schemas" / "doc-v1.json"
    target.parent.mkdir(parents=True)
    target.write_text(tools.render(DOC_V1))
    git("add", "-A")
    git("-c", "user.email=t@x", "-c", "user.name=t", "commit", "-qm", "v1")
    new = copy.deepcopy(DOC_V1)
    new["properties"]["b"] = {"type": "integer"}
    target.write_text(tools.render(new))  # re-vendored in the working tree, not committed
    resolve = tools.git_resolver(tmp_path, {SID: "docs/schemas/doc-v1.json"})
    assert resolve(SID, _doc_sha(DOC_V1)) == DOC_V1  # from history
    assert resolve(SID, _doc_sha(new)) == new  # from the working tree
    assert resolve(SID, "0" * 64) is None
    assert resolve("https://x/unknown.json", _doc_sha(DOC_V1)) is None


def test_the_writer_accepts_an_additive_re_vendor_and_refuses_a_breaking_one(tmp_path, monkeypatch):
    import miserver.api.schemas.answers_contract as gen

    path = tmp_path / "miserver-answers-v1.json"
    write_contract(path, _with_external(DOC_V1), code_sets={})
    additive = copy.deepcopy(DOC_V1)
    additive["properties"]["b"] = {"type": "integer"}
    breaking_doc = copy.deepcopy(DOC_V1)
    breaking_doc["properties"]["a"]["type"] = "integer"
    monkeypatch.setattr(gen, "resolver", lambda *_docs: _resolver(DOC_V1, additive, breaking_doc))
    assert write_contract(path, _with_external(additive), code_sets={})["revision"] == 2
    before = _sha_file(path)
    with pytest.raises(BreakingAnswerChange, match="retyped"):
        write_contract(path, _with_external(breaking_doc), code_sets={})
    assert _sha_file(path) == before


def _sha_file(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18; ENH-018 049-C): an answer that was X and becomes
# oneOf [X, Y] is additive; any other change beside it stays breaking.
def _union_new(d: dict, members: list) -> None:
    d["responses"]["GET /a"]["200"] = {"oneOf": members}


def test_a_response_union_member_added_is_additive():
    old = _base()
    new = _base()
    new["responses"]["GET /a"]["200"] = {"anyOf": [copy.deepcopy(ENVELOPE), {"$ref": "https://hitsai.net/schemas/x-v2.json"}]}
    rows = _rows(old, new)
    assert (tools.RESPONSE_UNION_MEMBER_ADDED, False) in rows
    assert not any(b for _, b in rows), rows


def test_a_response_union_widening_an_existing_union_is_additive():
    old = _base()
    _union_new(old, [copy.deepcopy(ENVELOPE)])
    new = _base()
    _union_new(new, [copy.deepcopy(ENVELOPE), {"$ref": "#/$defs/Item"}])
    assert any(b for _, b in _rows(old, new))  # oneOf: neither member names a schema_version (F1)
    old["responses"]["GET /a"]["200"] = {"anyOf": [copy.deepcopy(ENVELOPE)]}
    new["responses"]["GET /a"]["200"] = {"anyOf": [copy.deepcopy(ENVELOPE), {"$ref": "#/$defs/Item"}]}
    assert not any(b for _, b in _rows(old, new))


@pytest.mark.parametrize(
    "members",
    [
        [{"$ref": "#/$defs/Item"}, {"$ref": "#/$defs/Err"}],  # old member changed while one is added
        [{"$ref": "#/$defs/Item"}],  # replaced, nothing added
        [copy.deepcopy(ENVELOPE)],  # no member added
    ],
)
def test_a_response_union_that_changes_an_existing_member_stays_breaking(members):
    old = _base()
    new = _base()
    _union_new(new, members)
    assert any(b for _, b in _rows(old, new))


def test_a_union_with_other_keys_beside_it_stays_breaking():
    old = _base()
    new = _base()
    new["responses"]["GET /a"]["200"] = {"type": "object", "oneOf": [copy.deepcopy(ENVELOPE), {"$ref": "#/$defs/Item"}]}
    assert any(b for _, b in _rows(old, new))


def test_a_union_widened_outside_a_route_answer_stays_breaking():
    old = _base()
    new = _base()
    new["$defs"]["Item"] = {"oneOf": [copy.deepcopy(old["$defs"]["Item"]), {"type": "string"}]}
    assert any(b for _, b in _rows(old, new))


# 049-C review F1: a `oneOf` answer gains a member only when the member is a bare `$ref` to a schema whose
# `schema_version` const no old member (and no other added member) carries; duplicates are never the row.
def _versioned(d: dict, name: str, version, kind: str | None = None) -> dict:
    props = {} if version is None else {"schema_version": {"const": version}}
    if kind is not None:
        props["kind"] = {"const": kind}
    d["$defs"][name] = {"type": "object", "properties": props}
    return {"$ref": f"#/$defs/{name}"}


def _versioned_pair() -> tuple[dict, dict, dict]:
    old = _base()
    x = _versioned(old, "V1", "1")
    old["responses"]["GET /a"]["200"] = copy.deepcopy(x)
    new = _base()
    _versioned(new, "V1", "1")
    return old, new, x


def test_a_one_of_member_with_a_new_schema_version_is_additive():
    old, new, x = _versioned_pair()
    y = _versioned(new, "V2", "2")
    _union_new(new, [copy.deepcopy(x), y])
    rows = _rows(old, new)
    assert (tools.RESPONSE_UNION_MEMBER_ADDED, False) in rows
    assert not any(b for _, b in rows), rows


def _nested(d: dict) -> dict:
    """A bare $ref to a oneOf whose second branch carries schema_version "1", the old member's."""
    _versioned(d, "N2", "2")
    _versioned(d, "N1", "1")
    d["$defs"]["Nested"] = {"oneOf": [{"$ref": "#/$defs/N2"}, {"$ref": "#/$defs/N1"}]}
    return {"$ref": "#/$defs/Nested"}


@pytest.mark.parametrize(
    "added",
    [
        "same",  # {"oneOf": [X, X]}
        "empty",  # {"oneOf": [X, {}]}
        "titled",  # {"oneOf": [X, X-with-title]}
        "same_version",  # a bare $ref whose schema_version is the old member's
        "two_alike",  # two added members carrying the same schema_version
        "no_version",  # an added member with no discriminator
        "old_dropped",  # the old member is gone
        "ref_with_siblings",  # a $ref with a sibling key
        "nested_match",  # an added oneOf whose nested branch carries the old member's const
    ],
)
def test_a_one_of_that_overlaps_an_old_member_stays_breaking(added):
    old, new, x = _versioned_pair()
    members = {
        "same": [copy.deepcopy(x), copy.deepcopy(x)],
        "empty": [copy.deepcopy(x), {}],
        "titled": [copy.deepcopy(x), {**copy.deepcopy(x), "title": "X again"}],
        "same_version": [copy.deepcopy(x), _versioned(new, "V1b", "1")],
        "two_alike": [copy.deepcopy(x), _versioned(new, "V2", "2"), _versioned(new, "V2b", "2")],
        "no_version": [copy.deepcopy(x), _versioned(new, "V0", None)],
        "old_dropped": [_versioned(new, "V2", "2"), _versioned(new, "V3", "3")],
        "ref_with_siblings": [copy.deepcopy(x), {**_versioned(new, "V2", "2"), "description": "v2"}],
        "nested_match": [copy.deepcopy(x), _nested(new)],
    }[added]
    _union_new(new, members)
    rows = _rows(old, new)
    assert any(b for _, b in rows), rows
    assert (tools.RESPONSE_UNION_MEMBER_ADDED, False) not in rows


def test_an_any_of_with_a_duplicate_member_stays_breaking():
    old, new, x = _versioned_pair()
    new["responses"]["GET /a"]["200"] = {"anyOf": [copy.deepcopy(x), copy.deepcopy(x)]}
    assert any(b for _, b in _rows(old, new))


@pytest.mark.parametrize("route", ["GET /api/circuits/{circuit_id}/export", "GET /api/clusters/{cluster_id}/export"])
def test_the_live_v1_v2_export_unions_classify_additive(route):
    """The committed contract's two export answers, v1 then v1|v2, through the real resolver (F1)."""
    import json

    from miserver.api.schemas import answers_contract as gen

    committed = json.loads((gen.SCHEMAS_DIR / "miserver-answers-v1.json").read_text())
    union = committed["responses"][route]["200"]
    assert list(union) == ["oneOf"] and len(union["oneOf"]) == 2
    before = copy.deepcopy(committed)
    before["responses"][route]["200"] = copy.deepcopy(union["oneOf"][0])
    changes = tools.classify(before, committed, gen.resolver(before, committed))
    assert [c for c in changes if c.breaking] == []
    assert [c.row for c in changes] == [tools.RESPONSE_UNION_MEMBER_ADDED]


def test_a_one_of_external_v2_through_the_resolver_is_additive():
    old, new, x = _versioned_pair()
    sid = "https://hitsai.net/schemas/x-v2.json"
    doc = {"$id": sid, "type": "object", "properties": {"schema_version": {"const": "2"}}}
    sha = _doc_sha(doc)
    new["external"] = {sid: {"file": "docs/schemas/x-v2.json", "sha256": sha}}
    _union_new(new, [copy.deepcopy(x), {"$ref": sid}])
    changes = tools.classify(old, new, lambda i, h: doc if (i, h) == (sid, sha) else None)
    assert not [c for c in changes if c.breaking], changes
    assert tools.RESPONSE_UNION_MEMBER_ADDED in {c.row for c in changes}
    # The same member with no resolver cannot be read: fails closed.
    assert tools.breaking(tools.classify(old, new))


def test_the_cluster_bundle_shape_plus_v2_is_additive():
    """oneOf[ClusterDefinitionV1, ClusterBundleV1] then + v2: v2 differs from the definition by schema_version and
    from the bundle by kind."""
    old = _base()
    new = _base()
    for d in (old, new):
        _versioned(d, "Def1", "1", "c.definition")
        _versioned(d, "Bundle1", "1", "c.bundle")
        d["$defs"]["V1"] = {"oneOf": [{"$ref": "#/$defs/Def1"}, {"$ref": "#/$defs/Bundle1"}]}
    old["responses"]["GET /a"]["200"] = {"$ref": "#/$defs/V1"}
    v2 = _versioned(new, "Def2", "2", "c.definition")
    _union_new(new, [{"$ref": "#/$defs/V1"}, v2])
    rows = _rows(old, new)
    assert (tools.RESPONSE_UNION_MEMBER_ADDED, False) in rows and not any(b for _, b in rows), rows
    # A v2 that shares the bundle's kind and version is not disjoint from it.
    clash = _base()
    for name in ("Def1", "Bundle1", "V1"):
        clash["$defs"][name] = copy.deepcopy(new["$defs"][name])
    _union_new(clash, [{"$ref": "#/$defs/V1"}, _versioned(clash, "Def2", "1", "c.bundle")])
    assert any(b for _, b in _rows(old, clash))


def test_a_one_of_member_told_apart_by_kind_alone_is_additive():
    old = _base()
    x = _versioned(old, "A", None, "k.a")
    old["responses"]["GET /a"]["200"] = copy.deepcopy(x)
    new = _base()
    _versioned(new, "A", None, "k.a")
    _union_new(new, [copy.deepcopy(x), _versioned(new, "B", None, "k.b")])
    rows = _rows(old, new)
    assert (tools.RESPONSE_UNION_MEMBER_ADDED, False) in rows and not any(b for _, b in rows), rows


def test_an_external_ref_with_a_fragment_is_not_resolved():
    old, new, x = _versioned_pair()
    sid = "https://hitsai.net/schemas/x-v2.json"
    # Were the fragment ignored and the document read, its top level would be disjoint (schema_version "2").
    doc = {"$id": sid, "type": "object", "properties": {"schema_version": {"const": "2"}}}
    new["external"] = {sid + "#/$defs/D": {"file": "docs/schemas/x-v2.json", "sha256": _doc_sha(doc)}}
    _union_new(new, [copy.deepcopy(x), {"$ref": sid + "#/$defs/D"}])
    assert tools.breaking(tools.classify(old, new, lambda i, h: doc))


def test_a_nested_walk_deeper_than_16_fails_closed():
    old, new, x = _versioned_pair()
    _versioned(new, "L0", "2")
    for n in range(1, 19):
        new["$defs"][f"L{n}"] = {"oneOf": [{"$ref": f"#/$defs/L{n - 1}"}]}
    _union_new(new, [copy.deepcopy(x), {"$ref": "#/$defs/L18"}])
    assert any(b for _, b in _rows(old, new))

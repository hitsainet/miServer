"""The evidence for every code set the answer contract publishes (train CL; FR-044.16's `code set introduced` row).

The operator's decision CLASSIFIER-EVIDENCE-ROW (2026-11-29): a free field may gain an `enum`, `const` or `pattern`
inside v1 only when a test in the producer proves the set is what its own code can send, and that test fails when the
code's set grows without the contract. This is that test for miServer. Revision 4 declares one set: the approval
id's `pattern`, the format `approval_service.new_id` mints (authority `format`, the operator's answer of 2026-11-29 to
the train's open question 6). The mechanism's readers are proven on planted entries below.
"""

from __future__ import annotations

import copy
import enum
import json
import re
from pathlib import Path
from typing import Literal, Optional

import pytest
import sqlalchemy as sa

from miserver.api.schemas import answers_code_sets as sets
from miserver.api.schemas import contract_tools as tools
from miserver.api.schemas.answers_contract import CONTRACT_FILENAME

CONTRACT_PATH = Path(__file__).resolve().parents[3] / "docs" / "schemas" / CONTRACT_FILENAME


def test_the_committed_contract_proves_every_declaration_against_the_live_authorities():
    committed = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert tools.code_set_problems(committed, sets.live_registry()) == []


APPROVAL_ID = "miserver.services.approval_service.APPROVAL_ID_PATTERN"
#: The declared nodes, exactly (the wiring: which node, which entry, and how many).
DECLARED = {
    "$defs.ApprovalPending.properties.approval_id": APPROVAL_ID,
    "$defs.ApprovalRead.properties.approval_id": APPROVAL_ID,
    "$defs.ApprovalBatchOutcome.properties.approval_id": APPROVAL_ID,
}


def _declared(doc, path=""):
    out = {}
    if isinstance(doc, dict):
        if tools.CODE_SET in doc:
            out[path] = doc[tools.CODE_SET]
        for key, sub in doc.items():
            out.update(_declared(sub, f"{path}.{key}" if path else key))
    elif isinstance(doc, list):
        for i, item in enumerate(doc):
            out.update(_declared(item, f"{path}[{i}]"))
    return out


def _node(doc, path):
    node = doc
    for key in path.split("."):
        node = node[key]
    return node


def test_each_entry_renders_what_its_authority_reads():
    assert set(sets.code_sets()) == {APPROVAL_ID}
    for name, entry in sets.code_sets().items():
        assert entry.authority in sets.AUTHORITIES, name
        assert sets.registry()[name] == entry.constraint()
        assert frozenset(entry.values) == entry.read(), (
            f"{name}: the rendered set is not the code's"
        )


def test_the_declarations_are_the_three_approval_ids():
    committed = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    assert _declared(committed) == DECLARED
    for path in DECLARED:
        assert _node(committed, path)["pattern"] == r"^apr_[0-9a-f]{32}$", path


def test_every_minted_id_matches_and_the_routes_validate_the_same_pattern():
    from miserver.api.routes.management import approvals
    from miserver.services import approval_service

    assert approvals.APPROVAL_ID == approval_service.APPROVAL_ID_PATTERN
    assert all(
        re.fullmatch(approval_service.APPROVAL_ID_PATTERN, approval_service.new_id())
        for _ in range(200)
    )


def test_a_minting_format_that_changes_is_red(monkeypatch):
    """Drift: `new_id` mints another format; the live side reads the first id that misses."""
    from miserver.services import approval_service

    committed = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    monkeypatch.setattr(approval_service, "new_id", lambda: "apr_" + "0" * 24)
    sets._SETS.clear()
    try:
        found = tools.code_set_problems(committed, sets.live_registry())
    finally:
        sets._SETS.clear()
    assert len(found) == 3 and all("is not the code's" in f for f in found), found


def test_without_the_declarations_revision_4_would_be_breaking():
    committed = json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))
    free, undeclared = copy.deepcopy(committed), copy.deepcopy(committed)
    for path in DECLARED:
        _node(free, path).pop("pattern")
        _node(free, path).pop(tools.CODE_SET)
        _node(undeclared, path).pop(tools.CODE_SET)
    good = tools.classify(free, committed)
    assert tools.breaking(good) == []
    assert sorted(c.path for c in good if c.row == tools.CODE_SET_INTRODUCED) == sorted(
        f"{p}.pattern" for p in DECLARED
    )
    bad = tools.breaking(tools.classify(free, undeclared))
    assert {c.row for c in bad} == {tools.INTRODUCED} and len(bad) == 3


# ── the mechanism, on planted entries ──────────────────────────────────────────────────────────────────────────


class Colour(enum.Enum):
    RED = "red"
    BLUE = "blue"


def _table(*values: str) -> sa.Table:
    listed = ", ".join("'" + v.replace("'", "''") + "'" for v in values)
    return sa.Table(
        "t",
        sa.MetaData(),
        sa.Column("status", sa.String),
        sa.CheckConstraint(f"status IN ({listed})", name="status_known"),
    )


def test_the_authority_readers():
    assert sets.literal_values(Literal["a", "b"]) == {"a", "b"}
    assert sets.literal_values(Optional[Literal["a"]]) == {"a"}  # noqa: UP045 - the Optional form is the case
    assert sets.enum_values(Colour) == {"red", "blue"}
    assert sets.check_values(_table("a", "it's"), "status_known", "status") == {"a", "it's"}
    with pytest.raises(KeyError):
        sets.check_values(_table("a"), "other", "status")
    with pytest.raises(ValueError, match="is not"):
        sets.check_values(_table("a"), "status_known", "kind")


def _planted(values: tuple[str, ...], read) -> dict[str, sets.CodeSet]:
    return {"t.STATUS": sets.CodeSet("t.STATUS", values, "CHECK", read)}


def _doc(enum_values: list[str]) -> dict:
    return {
        "$defs": {
            "Row": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": enum_values, tools.CODE_SET: "t.STATUS"}
                },
            }
        }
    }


def test_the_code_set_growing_without_the_contract_is_red():
    """Drift: the CHECK gains a value the committed contract does not list. The live side sees it."""
    committed = _doc(["a", "b"])
    same = _planted(
        ("a", "b"), lambda: sets.check_values(_table("a", "b"), "status_known", "status")
    )
    assert tools.code_set_problems(committed, sets.live_registry(same)) == []
    grown = _planted(
        ("a", "b"), lambda: sets.check_values(_table("a", "b", "c"), "status_known", "status")
    )
    found = tools.code_set_problems(committed, sets.live_registry(grown))
    assert found and "is not the code's set" in found[0], found


def test_a_rendered_set_that_drifts_from_its_authority_is_caught():
    """The second half of the evidence: `values` (what the model renders) must equal what the authority reads."""
    entry = sets.CodeSet("t.STATUS", ("a", "b"), "CHECK", lambda: frozenset({"a", "b", "c"}))
    assert frozenset(entry.values) != entry.read()


def test_code_set_renders_the_set_and_the_declaration(monkeypatch):
    from pydantic import BaseModel

    planted = _planted(("a", "b"), lambda: frozenset({"a", "b"}))
    monkeypatch.setattr(sets, "_SETS", planted)

    class Row(BaseModel):
        status: str = sets.code_set("t.STATUS", description="d")

    schema = Row.model_json_schema()
    assert schema["properties"]["status"] == {
        "description": "d",
        "enum": ["a", "b"],
        "title": "Status",
        "type": "string",
        tools.CODE_SET: "t.STATUS",
    }
    assert schema["required"] == ["status"]
    assert tools.code_set_problems(schema, sets.registry()) == []

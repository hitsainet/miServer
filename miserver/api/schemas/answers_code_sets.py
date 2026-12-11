"""The code sets the answer contract may publish as an `enum`, `const` or `pattern` (train CL; FR-044.16's
`code set introduced` row, operator decision CLASSIFIER-EVIDENCE-ROW, 2026-11-29).

A field that was free may gain a set inside v1 only when the set is what miServer's own code can send. Three parts
keep that true (design: `0xcc/reviews/train_cl_2026-11-29.md` §2):

- **The declaration.** The model field renders its set and `x-code-set: <name>` from this registry, through
  `code_set(name)`; nothing is typed in by hand.
- **The writer** (`answers_contract.write_contract`) refuses a body whose declarations `contract_tools.
  code_set_problems` finds unproven against `registry()`.
- **The evidence test** (`tests/unit/api/test_answers_code_sets.py`) runs the same check on the committed file with
  each entry's authority READ LIVE (a `Literal`'s arguments, an Enum's members, a CHECK's `IN` list from the table
  metadata), so the test goes red when the code's set grows without the contract.

The same form is used in every producer (miForge `schemas/answers_code_sets.py`, miWorkbench
`src/api/answers_code_sets.py`, miDataworks `schemas/answers_code_sets.py`). miServer's one entry is the approval
id's `pattern` (answer contract revision 4).
"""

from __future__ import annotations

import enum
import re
import typing
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from pydantic import Field

from miserver.api.schemas.contract_tools import CODE_SET

#: The three kinds of authority the decision accepts as "what the code can send".
#: `format` (train CL, the operator's answer of 2026-11-29 to open question 6): a minting function's
#: id format, for a `pattern`; read by minting ids and matching them.
AUTHORITIES = ("Literal", "enum", "CHECK", "format")


@dataclass(frozen=True)
class CodeSet:
    """One set the contract publishes. `values` is what the model renders; `read()` reads `authority` live."""

    name: str
    values: tuple[Any, ...]
    authority: str
    read: Callable[[], frozenset[Any]]
    #: `enum` (the default), `const` (one value) or `pattern` (`values` holds the one regular expression).
    key: str = "enum"

    def constraint(self) -> dict[str, Any]:
        if self.key == "enum":
            return {"enum": list(self.values)}
        return {self.key: self.values[0]}


def literal_values(annotation: Any) -> frozenset[Any]:
    """The arguments of a `Literal[...]` (through `Optional`/unions of Literals)."""
    if typing.get_origin(annotation) is typing.Literal:
        return frozenset(typing.get_args(annotation))
    out: set[Any] = set()
    for arg in typing.get_args(annotation):
        if arg is not type(None):
            out |= literal_values(arg)
    return frozenset(out)


def enum_values(kind: type[enum.Enum]) -> frozenset[Any]:
    return frozenset(member.value for member in kind)


_IN = re.compile(r"^\s*\(?\s*(\w+)\s+IN\s*\((.*)\)\s*\)?\s*$", re.IGNORECASE | re.DOTALL)


def check_values(table: Any, constraint: str, column: str) -> frozenset[str]:
    """The quoted values of the CHECK named `constraint` on `table` (a SQLAlchemy `Table`), which must read
    `<column> IN ('a', 'b', ...)`. Anything else raises: a CHECK this cannot read proves nothing."""
    for c in table.constraints:
        if getattr(c, "name", None) == constraint:
            text = str(getattr(c, "sqltext", ""))
            found = _IN.match(text)
            if not found or found.group(1) != column:
                raise ValueError(f"{table.name}.{constraint} is not `{column} IN (...)`: {text!r}")
            return frozenset(
                v.replace("''", "'") for v in re.findall(r"'((?:[^']|'')*)'", found.group(2))
            )
    raise KeyError(f"{table.name} has no CHECK named {constraint!r}")


def minted_format(pattern: str, mint: Callable[[], str], samples: int = 64) -> frozenset[str]:
    """A `format` authority: `pattern`, when every id the minting function `mint` makes matches it;
    otherwise the first id that does not, so the comparison with the published pattern fails."""
    compiled = re.compile(pattern)
    for _ in range(samples):
        made = mint()
        if not compiled.fullmatch(made):
            return frozenset({f"<minted {made!r}, not {pattern!r}>"})
    return frozenset({pattern})


def _build() -> dict[str, CodeSet]:
    """The entries, built on first use: their code lives in services, which import schemas."""
    from miserver.services.approval_service import APPROVAL_ID_PATTERN, new_id

    entries = (
        # Every approval id miServer sends is a row id `approval_service.new_id` minted (the
        # approval reads, the gate's 202, an "Approve all" outcome, which names only found rows).
        CodeSet(
            "miserver.services.approval_service.APPROVAL_ID_PATTERN",
            (APPROVAL_ID_PATTERN,),
            "format",
            lambda: minted_format(APPROVAL_ID_PATTERN, new_id),
            key="pattern",
        ),
    )
    return {entry.name: entry for entry in entries}


_SETS: dict[str, CodeSet] = {}


def code_sets() -> dict[str, CodeSet]:
    """name -> the set."""
    if not _SETS:
        _SETS.update(_build())
    return _SETS


def registry(sets: dict[str, CodeSet] | None = None) -> dict[str, dict[str, Any]]:
    """name -> the constraint the model renders (what `code_set_problems` checks against)."""
    return {n: e.constraint() for n, e in (code_sets() if sets is None else sets).items()}


def live_registry(sets: dict[str, CodeSet] | None = None) -> dict[str, dict[str, Any]]:
    """name -> the constraint as each authority reads it NOW (the evidence test's side)."""
    out: dict[str, dict[str, Any]] = {}
    for name, entry in (code_sets() if sets is None else sets).items():
        read = entry.read()
        if entry.key == "enum":
            out[name] = {"enum": sorted(read, key=repr)}
        else:
            out[name] = {entry.key: next(iter(read))}
    return out


def _declare(name: str) -> Callable[[dict[str, Any]], None]:
    def extra(schema: dict[str, Any]) -> None:
        schema.update(code_sets()[name].constraint())
        schema[CODE_SET] = name

    return extra


def code_set(name: str, **kwargs: Any) -> Any:
    """A field (or, inside `Annotated`, a union member) that publishes registry entry `name` as its
    set, declared beside it. The set is read when the schema is generated."""
    return Field(json_schema_extra=_declare(name), **kwargs)

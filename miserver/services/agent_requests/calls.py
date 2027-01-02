"""Check every finished call against the client's own schema, and count what does not fit (057 FR-057.11, FR-057.12).

The call is delivered either way: the client checks its own arguments and tells the model what was wrong. What is
counted and logged is the tool, the keyword and its place in the schema, never a value the model wrote.
"""

from __future__ import annotations

import json
import re
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Optional

from miserver.core.logging import get_logger
from miserver.services.agent_requests.stats import STATS

logger = get_logger(__name__)

#: One search of a client's pattern, and the check of all the calls of one answer. Both the pattern and the text come from outside.
PATTERN_S = 0.05
#: Compiling a pattern writes out its counted repeats, with no limit of its own: `((a{1000}){1000}){10}` takes
#: gigabytes. This many steps take 0.1 s and 0.1 GB. One `{1,65535}` fits.
PATTERN_STEPS = 100_000
CHECK_S = 0.5
_PATH_CHARS = 200

NOT_AN_OBJECT = "not_an_object"
SCHEMA_UNREADABLE = "schema_unreadable"
PATTERN_NOT_CHECKED = "pattern_not_checked"
CHECK_NOT_FINISHED = "check_not_finished"
#: A place the schema allows nothing at (`false`), which has no keyword.
FALSE_SCHEMA = "false_schema"


@dataclass(frozen=True)
class Mismatch:
    """`keyword` is the schema's, or one of the five names above."""

    keyword: str
    #: Where in the SCHEMA. The place in the arguments can hold a name the model chose.
    schema_path: str = ""


class _OutOfTime(Exception):
    pass


_PROPERTY_CLASS = re.compile(r"\\[pP]\{\^?[A-Za-z][\w= ]*\}")


@lru_cache(maxsize=256)
def _compiles_cheaply(pattern: str) -> bool:
    """Whether the pattern stays within `PATTERN_STEPS` once its repeats are written out.

    Read with Python's own parser, which writes nothing out.

    Raises:
        re.error: it is not a pattern Python knows, as the library itself would answer.
    """
    parser: Any = re._parser  # type: ignore[attr-defined]

    def inside(value: Any) -> int:
        if isinstance(value, parser.SubPattern):
            return steps(value)
        return sum(inside(v) for v in value) if isinstance(value, (tuple, list)) else 0

    def steps(pattern: Any) -> int:
        """One for each character, class or group, times the counts of the repeats around it."""
        total = 0
        for kind, value in pattern:
            if str(kind).endswith("_REPEAT"):
                low, high, repeated = value
                total += max(1, low if high is parser.MAXREPEAT else high) * steps(repeated)
            else:
                total += 1 + inside(value)
        return total

    # `\p{L}` is a class in `regex` and unknown to Python: one step, like any other class.
    plain = _PROPERTY_CLASS.sub(".", pattern)
    return steps(parser.parse(plain)) <= PATTERN_STEPS


def _frozen(value: Any) -> Any:
    """`value` as something a set can hold, equal exactly when JSON Schema calls two values equal (1 and 1.0 are,
    1 and true are not)."""
    if isinstance(value, dict):
        return "object", frozenset((k, _frozen(v)) for k, v in value.items())
    if isinstance(value, list):
        return "array", tuple(_frozen(v) for v in value)
    return ("boolean", value) if isinstance(value, bool) else value


def _validator_class(schema: Mapping[str, Any], ends: float) -> Any:
    """The validator for the schema's draft, which stops at `ends` and limits every pattern search.

    One class checks the whole schema. The library would choose again for a part with its own `$schema`, and its
    own class has no limit: one such pattern can hold the interpreter lock, and with it the whole server.
    """
    import regex  # type: ignore[import-untyped]
    from attrs import fields
    from jsonschema import Draft202012Validator, ValidationError  # type: ignore[import-untyped]
    from jsonschema.validators import extend, validator_for  # type: ignore[import-untyped]

    base = validator_for(schema, default=Draft202012Validator)

    def tick() -> float:
        left = ends - time.monotonic()
        if left <= 0:
            raise _OutOfTime
        return left

    def search(pattern: str, text: str) -> Optional[bool]:
        """None when the search took too long, or the pattern would take too much to compile."""
        if not _compiles_cheaply(pattern):
            return None
        try:
            return regex.search(pattern, text, timeout=min(PATTERN_S, tick()), concurrent=True) is not None
        except TimeoutError:
            return None

    def not_checked() -> Any:
        return ValidationError("not checked", validator=PATTERN_NOT_CHECKED)

    def pattern(validator: Any, value: Any, instance: Any, schema: Any) -> Iterator[Any]:
        if validator.is_type(instance, "string"):
            found = search(value, instance)
            if found is None:
                yield not_checked()
            elif not found:
                yield ValidationError("no match")

    def pattern_properties(validator: Any, value: Any, instance: Any, schema: Any) -> Iterator[Any]:
        if validator.is_type(instance, "object"):
            for each, subschema in value.items():
                for name, item in instance.items():
                    found = search(each, name)
                    if found is None:
                        yield not_checked()
                    elif found:
                        yield from validator.descend(item, subschema, path=name, schema_path=each)

    def additional_properties(validator: Any, value: Any, instance: Any, schema: Any) -> Iterator[Any]:
        if validator.is_type(instance, "object"):
            patterns = schema.get("patternProperties") or {}
            # `patternProperties` itself reports a search that took too long: here it counts as a match.
            rest = {k: v for k, v in instance.items() if not any(search(p, k) is not False for p in patterns)}
            without = {k: v for k, v in schema.items() if k != "patternProperties"}
            yield from base.VALIDATORS["additionalProperties"](validator, value, rest, without) or ()

    def unevaluated_properties(validator: Any, value: Any, instance: Any, schema: Any) -> Iterator[Any]:
        if patterned:  # the library searches these patterns itself, with no limit
            yield not_checked()
        else:
            yield from base.VALIDATORS["unevaluatedProperties"](validator, value, instance, schema) or ()

    def unique_items(validator: Any, value: Any, instance: Any, schema: Any) -> Iterator[Any]:
        """The library compares every pair."""
        if value and validator.is_type(instance, "array"):
            seen = set()
            for item in instance:
                seen.add(_frozen(item))
            if len(seen) < len(instance):
                yield ValidationError("not unique")

    def evolve(self: Any, **changes: Any) -> Any:
        """Called for every part of the schema, a reference's target included."""
        tick()
        kept = {f.alias: getattr(self, f.name) for f in fields(type(self)) if f.init}
        return type(self)(**{**kept, **changes})

    patterned = "unevaluatedProperties" in base.VALIDATORS and '"patternProperties"' in json.dumps(schema)
    ours = {"pattern": pattern, "patternProperties": pattern_properties, "uniqueItems": unique_items,
            "additionalProperties": additional_properties, "unevaluatedProperties": unevaluated_properties}
    limited = extend(base, {k: v for k, v in ours.items() if k in base.VALIDATORS})
    limited.evolve = evolve
    return limited


def check_call(schema: Any, arguments: str, ends: Optional[float] = None) -> Optional[Mismatch]:
    """The first thing wrong with a call, or None.

    Args:
        schema: the client's schema for the tool.
        arguments: the call's arguments as JSON text.
        ends: when to stop, on the monotonic clock. None: `CHECK_S` from now.
    """
    from jsonschema.exceptions import best_match  # type: ignore[import-untyped]
    from referencing import Registry

    ends = time.monotonic() + CHECK_S if ends is None else ends
    try:
        value = json.loads(arguments)
    except (ValueError, RecursionError):
        value = None
    if not isinstance(value, dict):
        return Mismatch(NOT_AN_OBJECT)
    try:
        # An empty registry, because the library's own would fetch a remote `$ref`.
        error = best_match(_validator_class(schema, ends)(schema, registry=Registry()).iter_errors(value))
    except _OutOfTime:
        return Mismatch(CHECK_NOT_FINISHED)
    except Exception:  # noqa: BLE001 - a client's schema in third-party code, and its message may quote a value
        return Mismatch(SCHEMA_UNREADABLE)
    if error is None:
        return None
    path = "".join(f"/{part}" for part in error.absolute_schema_path)
    return Mismatch(str(error.validator or FALSE_SCHEMA), path[:_PATH_CHARS])


def check_calls(calls: Sequence[tuple[str, Any, str]]) -> None:
    """Check each (tool, schema, arguments), and count and log what does not fit."""
    ends = time.monotonic() + CHECK_S
    for tool, schema, arguments in calls:
        mismatch = check_call(schema, arguments, ends)
        if mismatch is not None:
            tool = tool[:128]
            STATS.mismatch(tool, mismatch.keyword)
            logger.info("agent_call_mismatch", tool=tool, keyword=mismatch.keyword, schema_path=mismatch.schema_path)

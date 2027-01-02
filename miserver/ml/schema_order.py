"""Optional properties in any order, for the transformers engine's `response_format` (2027-01-01).

THE DEFECT: xgrammar 0.2.8 admits an object's properties in DECLARED order only, and an optional one may be skipped. A
model that wrote a later property first could then never write the earlier optional ones: the answer was valid JSON that
silently lacked what the model meant to say. Its `any_order` option is no cure: it stops checking that required keys are
there and that none repeats. (The GGUF engine had the same defect, fixed 2026-12-31: `llamacpp_tools.any_order`.)

THE CURE is in the schema, not the grammar: an object with optional properties becomes an `anyOf` of the same object
with its properties declared in each order. Required properties keep their declared order among themselves (each is
written anyway, so nothing is lost). Every other keyword is untouched, so every alternative enforces what the original
did. The output is still validated against the ORIGINAL schema.

xgrammar compiles two objects that differ only in property order as ONE (it compares them without the order), so each
alternative's first property goes through a `$defs` entry of its own: a different reference, the same schema."""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from typing import Any

#: Most orders one object is given (120: four optional properties and one required). Compiling 120 took 0.02 s on a
#: 125,017-token vocabulary. Past it, each optional property alone may move (`_orders`).
MAX_ORDERS = 120
#: Most properties one schema's orders write in all, shared evenly by its objects. The grammar compiles while the
#: request waits: without this, one object of 256 optional properties took 25 s, and with it 0.4 s.
MAX_WRITTEN = 5_000


def _orders(names: list[str], required: set[str], limit: int = MAX_ORDERS) -> Iterator[tuple[str, ...]]:
    """Orders of `names` with the required ones in their declared order, the declared order first: all of them when
    they are at most `limit`; else those one optional property away from the declared one, up to that many."""
    fixed = [n for n in names if n in required]
    if math.perm(len(names), len(names) - len(fixed)) <= limit:
        declared = tuple(names)
        yield declared
        optional = [n for n in names if n not in required]
        for places in itertools.permutations(range(len(names)), len(optional)):
            at = dict(zip(places, optional, strict=True))
            rest = iter(fixed)
            order = tuple(at[i] if i in at else next(rest) for i in range(len(names)))
            if order != declared:
                yield order
        return
    seen = {tuple(names)}
    yield tuple(names)
    moved = [n for n in names if n not in required]
    # Nearest the front first: a property written early is the one that used to cost the others.
    for place in range(len(names)):
        for name in moved:
            order_list = [n for n in names if n != name]
            order_list.insert(place, name)
            order = tuple(order_list)
            if order not in seen:
                if len(seen) >= limit:
                    return
                seen.add(order)
                yield order


def _loses_properties(node: dict[str, Any]) -> bool:
    """Whether `node` is an object whose optional properties the declared order can cost. Not one where another
    keyword decides the value beside `properties`, or whose `required` names a property it does not declare."""
    properties, required = node.get("properties"), set(node.get("required") or [])
    if not isinstance(properties, dict) or len(properties) < 2 or not required < set(properties):
        return False
    kinds = node.get("type", "object")
    return "object" in (kinds if isinstance(kinds, list) else [kinds]) and not (
        {"$ref", "anyOf", "enum", "const"} & set(node))


def _count(node: Any) -> int:
    """How many properties the objects `_loses_properties` names declare, over the whole schema."""
    if isinstance(node, list):
        return sum(map(_count, node))
    if not isinstance(node, dict):
        return 0
    own = len(node["properties"]) if _loses_properties(node) else 0
    below = [*(node.get("properties") or {}).values(), *(node.get("$defs") or {}).values(),
             node.get("items"), node.get("additionalProperties"), node.get("anyOf")]
    return own + sum(map(_count, below))


class _Rewriter:
    def __init__(self, taken: set[str], limit: int) -> None:
        self.taken = taken
        self.limit = limit
        self.defs: dict[str, Any] = {}

    def define(self, schema: Any) -> dict[str, str]:
        name = f"order_{len(self.defs)}"
        while name in self.taken or name in self.defs:
            name = f"_{name}"
        self.defs[name] = schema
        return {"$ref": f"#/$defs/{name}"}

    def visit(self, node: Any) -> Any:
        if not isinstance(node, dict):
            return node
        out = dict(node)
        for key in ("items", "additionalProperties"):
            if key in out:
                out[key] = self.visit(out[key])
        if isinstance(out.get("anyOf"), list):
            out["anyOf"] = [self.visit(one) for one in out["anyOf"]]
        if isinstance(out.get("properties"), dict):
            out["properties"] = {name: self.visit(sub) for name, sub in out["properties"].items()}
        return self.any_order(out) if _loses_properties(out) else out

    def any_order(self, node: dict[str, Any]) -> dict[str, Any]:
        others = [k for k in node["type"] if k != "object"] if isinstance(node.get("type"), list) else []
        if others:
            bare = {k: v for k, v in node.items() if k not in ("properties", "required", "additionalProperties")}
            as_object = self.any_order({**node, "type": "object"})
            return {"anyOf": [*as_object["anyOf"], {**bare, "type": others}]}
        names, required = list(node["properties"]), set(node.get("required") or [])
        values = {name: self.define(sub) for name, sub in node["properties"].items()}
        alternatives = []
        for order in _orders(names, required, self.limit):
            first = self.define(values[order[0]])   # this alternative's own reference (module docstring)
            alternatives.append({**node, "properties": {
                name: first if i == 0 else values[name] for i, name in enumerate(order)}})
        return {"anyOf": alternatives}


def any_property_order(schema: Any) -> Any:
    """`schema` with every object's optional properties accepted in any order. The input is not changed."""
    if not isinstance(schema, dict):
        return schema
    declared = _count(schema)
    limit = min(MAX_ORDERS, MAX_WRITTEN // declared) if declared else 0
    if limit < 2:
        return schema
    given = schema.get("$defs") or {}
    rewriter = _Rewriter(set(given), limit)
    root = rewriter.visit({k: v for k, v in schema.items() if k != "$defs"})
    defs = {name: rewriter.visit(sub) for name, sub in given.items()}
    return {**root, "$defs": {**defs, **rewriter.defs}}

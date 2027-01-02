"""`response_format` on the transformers engine accepts optional properties in any order, and enforces all it enforced
before (2027-01-01). Judged by the installed xgrammar, through the cache every request compiles with."""

from __future__ import annotations

import copy
import itertools
import json

import pytest

from miserver.ml.constrained_decoding import GrammarCache
from miserver.ml.schema_order import MAX_ORDERS, MAX_WRITTEN, _orders, any_property_order
from tests.unit.f25_fixtures import CHAR_VOCAB, char_tokenizer
from tests.unit.ml.test_constrained_decoding import fmt

INT, TEXT = {"type": "integer"}, {"type": "string"}


def obj(properties, required=(), **more):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False, **more}


def accepts(schema, text) -> bool:
    """Whether the grammar a request with `schema` runs under takes `text` as a whole document."""
    import xgrammar as xgr

    cache = GrammarCache(char_tokenizer(), len(CHAR_VOCAB), [0], capacity=1)
    matcher = xgr.GrammarMatcher(cache.compile(fmt(schema=schema)))
    return matcher.accept_string(text) and matcher.accept_token(0)


def test_every_order_is_accepted_and_every_optional_may_be_left_out():
    schema = obj({"layer": INT, "head": INT, "why": TEXT}, ["why"])
    values = {"layer": 3, "head": 1, "why": "x"}
    for kept in ({"layer", "head", "why"}, {"layer", "why"}, {"head", "why"}, {"why"}):
        for order in itertools.permutations(sorted(kept)):
            assert accepts(schema, json.dumps({k: values[k] for k in order})), order


@pytest.mark.parametrize("text", [
    '{"layer": 3, "head": 1}',                     # a required one missing
    '{"why": "x", "layer": 3, "layer": 4}',        # one written twice
    '{"head": "1", "why": "x"}',                   # a wrong type, in a place only the new orders reach
    '{"why": "x", "other": 1}',                    # a name the schema does not have
])
def test_what_was_refused_still_is(text):
    assert not accepts(obj({"layer": INT, "head": INT, "why": TEXT}, ["why"]), text)


def test_it_reaches_nested_objects():
    inner = obj({"a": INT, "b": INT})
    late = {"b": 1, "a": 2}
    assert accepts(obj({"x": inner}, ["x"]), json.dumps({"x": late}))
    assert accepts({"type": "array", "items": inner}, json.dumps([late]))
    assert accepts({"anyOf": [INT, inner]}, json.dumps(late))
    assert accepts({"$defs": {"n": inner}, "$ref": "#/$defs/n"}, json.dumps(late))
    assert accepts(obj({}, additionalProperties=inner), json.dumps({"k": late}))
    nullable = {**inner, "type": ["object", "null"]}
    assert accepts(nullable, json.dumps(late)) and accepts(nullable, "null") and not accepts(nullable, "1")


def test_extra_properties_stay_allowed_when_the_schema_allows_them():
    open_ = {**obj({"a": INT, "b": INT}), "additionalProperties": INT}
    assert accepts(open_, '{"b": 1, "a": 2, "z": 3}') and not accepts(open_, '{"b": 1, "a": 2, "z": "3"}')


def test_a_name_the_schema_already_uses_is_not_taken():
    schema = {**obj({"a": {"$ref": "#/$defs/order_0"}, "b": INT}), "$defs": {"order_0": TEXT}}
    before = copy.deepcopy(schema)
    assert accepts(schema, '{"b": 1, "a": "x"}') and not accepts(schema, '{"b": 1, "a": 1}')
    assert schema == before, "the caller's schema was changed"


@pytest.mark.parametrize("schema", [
    INT, True, obj({"a": INT, "b": INT}, ["a", "b"]), obj({"a": INT}), {"enum": [{"properties": {"a": 1, "b": 2}}]},
])
def test_a_schema_with_nothing_to_reorder_is_returned_as_it_is(schema):
    assert any_property_order(schema) == schema


def test_the_declared_order_is_first_and_required_ones_keep_theirs():
    made = list(_orders(["a", "r", "b", "s"], {"r", "s"}))
    assert made[0] == ("a", "r", "b", "s") and len(made) == len(set(made)) == 12
    assert all(order.index("r") < order.index("s") for order in made)


def test_past_the_limit_any_one_optional_property_may_still_come_first():
    names = [f"p{i}" for i in range(20)]   # 361 orders move one property; only the nearest the front are kept
    schema = obj(dict.fromkeys(names, INT))
    assert len(list(_orders(names, set()))) <= MAX_ORDERS
    for first in names:
        written = [first, *(n for n in names if n != first)]
        assert accepts(schema, json.dumps(dict.fromkeys(written, 1))), first


INNER = obj(dict.fromkeys("abcd", INT))


@pytest.mark.parametrize("schema, late", [
    (obj({f"p{i}": INT for i in range(256)}), {"p9": 1, "p0": 1}),
    (obj({f"o{i}": INNER for i in range(256)}, [f"o{i}" for i in range(256)]),
     {f"o{i}": {"d": 1, "a": 1} for i in range(256)}),
], ids=["one object of 256", "256 objects of 4"])
def test_the_widest_schemas_stay_small_and_still_gain(schema, late):
    """The grammar compiles while the request waits. What grows is the written properties, so those are bounded:
    a clock here would only measure the machine."""
    def written(node):
        if isinstance(node, list):
            return sum(map(written, node))
        if not isinstance(node, dict):
            return 0
        return len(node.get("properties") or {}) + sum(map(written, node.values()))

    assert written(any_property_order(schema)) <= MAX_WRITTEN + written(schema)
    assert accepts(schema, json.dumps(late))

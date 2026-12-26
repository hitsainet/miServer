"""Pure transforms for the published answer contract (044, FTID §3.1). STANDARD LIBRARY ONLY.

`answers_contract.py` builds the published answer contract from the live OpenAPI document with these
functions, the test validator derives its strict form with them, and the cross-repo consumer test
(`tests/unit/test_answers_contract_consumers.py`) classifies a vendored copy with `classify`. That last test runs in
the `cross-repo-contract` CI job, which installs only pytest, mcp, pydantic, pydantic-settings, sqlalchemy, httpx and
rfc8785, so nothing here may import outside the standard library (IC-2; held by
`tests/unit/test_answers_contract_consumers_need_only_job_deps.py`).
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any

OPEN_KEY = "additionalProperties"
#: TD4: a field a route sometimes leaves out (`common.may_be_absent()`); never `required` in the contract.
MAY_BE_ABSENT = "x-may-be-absent"
#: TD14 (IC-3): a field whose stored value may predate its model; its schema keeps types, drops every `required`.
HISTORY_FORM = "x-history-form"
DEFS_REF = "#/$defs/"
HISTORY_SUFFIX = "__history"
#: The two top-level keys a digest leaves out (TD11): the writer sets both.
UNDIGESTED = ("revision", "content_sha256")


def render(doc: dict[str, Any]) -> str:
    """The committed byte form. Identical to `weights_contract.render`, which `answers_contract` uses (TD12); the copy
    here exists only so the digest can be recomputed where `miserver` is not importable."""
    return json.dumps(doc, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _walk(node: Any) -> Iterator[dict[str, Any]]:
    """Every dict below `node`, depth first (the node itself included)."""
    if isinstance(node, dict):
        yield node
        for value in node.values():
            yield from _walk(value)
    elif isinstance(node, list):
        for item in node:
            yield from _walk(item)


def always_sent_required(node: Any) -> None:
    """SH7 / FR-044.14, in place: every object schema with `properties` requires every property not marked
    `x-may-be-absent`, and the marker is removed. An object whose list comes out empty carries no `required`."""
    for schema in list(_walk(node)):
        props = schema.get("properties")
        if not isinstance(props, dict):
            continue
        required = []
        for name, prop in props.items():
            if isinstance(prop, dict) and prop.pop(MAY_BE_ABSENT, False):
                continue
            required.append(name)
        if required:
            schema["required"] = sorted(required)
        else:
            schema.pop("required", None)


def open_objects(node: Any) -> Any:
    """SH7, in place: delete every `additionalProperties: false`. A schema-valued `additionalProperties` (a map) stays."""
    for schema in _walk(node):
        if schema.get(OPEN_KEY) is False:
            del schema[OPEN_KEY]
    return node


def strict_form(node: Any) -> Any:
    """SH13 / TD5, on a COPY: every object with `properties` refuses keys it does not declare. Maps (only
    `additionalProperties`) are left alone, so a new card line in an approval `summary` is still accepted."""
    out = copy.deepcopy(node)

    def close(value: Any, conditional: bool) -> None:
        if isinstance(value, dict):
            # A condition (`if`/`then`/`else`) is a partial view of its object: closing it would refuse
            # every key the view does not name. Its own nested objects are closed as usual. A model
            # that DECLARES extras (`extra="allow"`, rendered `additionalProperties: true`) keeps
            # them: that is a declaration, not an omission (the weights handles carry PyTorch's
            # reducer fields); `test_answers_contract_coverage.py` pins which models may do it.
            if (
                not conditional
                and isinstance(value.get("properties"), dict)
                and OPEN_KEY not in value
            ):
                value[OPEN_KEY] = False
            for key, sub in value.items():
                if key == "properties" and isinstance(sub, dict):
                    for prop in sub.values():
                        close(prop, False)
                elif key == "allOf" and isinstance(sub, list):
                    # 044 R2-4: `allOf` members are views of ONE object, like a condition: a closed
                    # member would refuse the keys its sibling members declare.
                    for member in sub:
                        close(member, True)
                else:
                    close(sub, key in ("if", "then", "else"))
        elif isinstance(value, list):
            for item in value:
                close(item, False)

    close(out, False)
    return out


def _refs(node: Any) -> list[str]:
    return [
        s["$ref"][len(DEFS_REF) :]
        for s in _walk(node)
        if isinstance(s.get("$ref"), str) and s["$ref"].startswith(DEFS_REF)
    ]


def reachable_defs(roots: list[Any], defs: dict[str, Any]) -> dict[str, Any]:
    """FR-044.15: only the definitions a `#/$defs/<name>` reference reaches from `roots`, sorted by name."""
    seen: dict[str, Any] = {}
    pending = sorted({name for root in roots for name in _refs(root)})
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen[name] = defs[name]
        pending.extend(sorted(set(_refs(defs[name])) - set(seen)))
    return dict(sorted(seen.items()))


def history_form(node: Any, defs: dict[str, Any]) -> Any:
    """TD14: a copy of `node` whose every reference points at a `<Name>__history` copy of its definition, made (in
    `defs`) with no `required` at any depth. The live definitions keep theirs. `__history` is not a suffix Pydantic
    produces, so a copy's name cannot collide with a component's."""
    out = copy.deepcopy(node)

    def strip(schema: Any) -> None:
        for s in _walk(schema):
            s.pop("required", None)
            ref = s.get("$ref")
            if isinstance(ref, str) and ref.startswith(DEFS_REF):
                name = ref[len(DEFS_REF) :]
                if not name.endswith(HISTORY_SUFFIX):
                    target = name + HISTORY_SUFFIX
                    s["$ref"] = DEFS_REF + target
                    if target not in defs:
                        defs[target] = copy.deepcopy(defs[name])
                        strip(defs[target])

    strip(out)
    return out


def _deref(schema: Any, defs: dict[str, Any]) -> Any:
    seen = 0
    while (
        isinstance(schema, dict)
        and isinstance(schema.get("$ref"), str)
        and schema["$ref"].startswith(DEFS_REF)
    ):
        schema = defs.get(schema["$ref"][len(DEFS_REF) :], {})
        seen += 1
        if seen > 50:
            return {}
    return schema


def is_typed(
    schema: Any,
    defs: dict[str, Any],
    external: frozenset[str] | set[str] = frozenset(),
    _depth: int = 0,
) -> bool:
    """FR-044.4. Typed: an object with named properties; an array of typed items; an `anyOf`/`oneOf` whose non-null
    members are all typed; the envelope whose `data` is typed or null-only; an external `$ref` listed in `external`.
    Not typed: `{}`, an object without properties (a map), an array of untyped items, anything else."""
    if _depth > 40 or not isinstance(schema, dict) or not schema:
        return False
    ref = schema.get("$ref")
    if isinstance(ref, str) and not ref.startswith(DEFS_REF):
        return ref in external
    schema = _deref(schema, defs)
    if not isinstance(schema, dict) or not schema:
        return False
    for key in ("anyOf", "oneOf"):
        if key in schema:
            members = [m for m in schema[key] if _deref(m, defs).get("type") != "null"]
            return bool(members) and all(is_typed(m, defs, external, _depth + 1) for m in members)
    props = schema.get("properties")
    if isinstance(props, dict) and {"success", "data", "error"} <= set(props):
        data = props["data"]
        if _deref(data, defs).get("type") == "null":
            return True
        members = [m for m in data.get("anyOf", [data]) if _deref(m, defs).get("type") != "null"]
        return not members or all(is_typed(m, defs, external, _depth + 1) for m in members)
    if isinstance(props, dict) and props:
        return True
    if schema.get("type") == "array":
        return is_typed(schema.get("items") or {}, defs, external, _depth + 1)
    return False


def content_digest(doc: dict[str, Any]) -> str:
    """TD11 / FR-044.18: sha256 of the rendered document with `revision` and `content_sha256` left out."""
    body = {k: v for k, v in doc.items() if k not in UNDIGESTED}
    return hashlib.sha256(render(body).encode("utf-8")).hexdigest()


# ── the classifier (FR-044.16; D6 plus SH12) ─────────────────────────────────────────────────────────────────

#: ENH014-CLASSIFIER-GATING's two rows (operator, 2026-11-30, about 12:30 AM ET; see `ADDITIVE_ROWS`).
NEWLY_GATED = "newly gated"
CONDITIONAL_FORM_ADDED = "conditional form added"
#: ENH014-D10-ROW3 (operator, 2026-11-30, about 6:00 AM ET): a route leaving `excluded` because it gained a gate.
NEWLY_COVERED_WITH_GATE = "newly covered with its gate"
#: ENH016-APPROVAL-RESULT-UNION (suite D62): an approval action's result union gains a member.
APPROVAL_RESULT_MEMBER_ADDED = "approval result member added"
#: Where that row applies: the `result` of one action's conditional member of `ApprovalRead`.
_APPROVAL_RESULT_PATH = re.compile(r"^\$defs\.ApprovalRead\.allOf\[\d+\]\.then\.properties\.result$")
#: RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18; ENH-018 049-C). See `ADDITIVE_ROWS`.
RESPONSE_UNION_MEMBER_ADDED = "response union member added"
#: Where that row applies: one status code's answer schema in `responses`.
_RESPONSE_ANSWER_PATH = re.compile(r"^responses\.[^.]+ [^.]+(?:\.[^.]+)*?\.[1-5]\d\d$")
#: ROLE-SET-WIDENING (operator, 2026-12-13, ET): a producer-declared role code set gains values. See `ADDITIVE_ROWS`.
ROLE_SET_WIDENED = "role code set widened"
#: The declaration that a code set (``x-code-set``) is a ROLE set: a consumer must refuse a role it does not know
#: (miDataworks FR-021.34), so a reader of the old set is never misled by a new value. Valid only beside ``x-code-set``
#: (``code_set_problems`` refuses it alone); the producer renders it from its code-set registry, never by hand.
ROLE_CODE_SET = "x-role-code-set"
#: The route annotation a gated route carries in the contract (`x-approval-action`).
APPROVAL_MARKER = "x-approval-action"
#: APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A; miForge's save-base route
#: leaving `gpu_start` for a new `base_save`). See `ADDITIVE_ROWS` and `_marker_moved`.
MARKER_MOVED_TO_NEW_ACTION = "approval marker moved to a new action"

#: FR-044.16's table, by row name. Every row not marked additive is breaking, and so is anything no row names.
ADDITIVE_ROWS = frozenset(
    {
        "new route",
        "new status code",
        "new optional field",
        "new always-sent field",
        "descriptive",
        "vendored schema revised (additive)",
        # CLASSIFIER-EVIDENCE-ROW (operator, 2026-11-29): a free value gains an `enum`, `const` or `pattern` that the
        # node declares as the producer's code set (`x-code-set`). The writer refuses an unproven declaration
        # (`code_set_problems`), and the producer's evidence test keeps the committed one equal to its code.
        "code set introduced",
        # ENH014-CLASSIFIER-GATING (operator, 2026-11-30, about 12:30 AM ET; proposed by train PW1-S, accepted). A
        # covered route that becomes gated gains its `x-approval-action` marker ONLY together with its pending 202
        # (itself "new status code"): "newly gated". A new action's stored result gains its history form, an `allOf`
        # member keyed on an action value the old document never named: "conditional form added". Every other change
        # of a marker or of an `allOf`'s length stays unlisted. Every copy of this classifier (miWorkbench,
        # miDataworks, miForge) carries the same rows, as CLASSIFIER-EVIDENCE-ROW's did.
        NEWLY_GATED,
        CONDITIONAL_FORM_ADDED,
        # ENH014-D10-ROW3 (operator, 2026-11-30, about 6:00 AM ET): a route moving from `excluded` to the typed
        # `responses` section is additive ONLY when it arrives with its gate in the same change: the marker, a pending
        # 202 as its only JSON answer, and the media type it answered before still answered (`x-variants`). See
        # `_gate_arrival`. Every other move between the two sections stays breaking.
        NEWLY_COVERED_WITH_GATE,
        # ENH016-APPROVAL-RESULT-UNION (suite D62, operator, 2026-12-10): an approval action's stored-result union
        # (`$defs.ApprovalRead.allOf[i].then.properties.result.anyOf`) GAINS a member while keeping every old one: a
        # reader of the old union still reads every old result. A member removed (or changed) stays breaking. Every
        # copy of this classifier (miWorkbench, miDataworks, miForge) carries the same row.
        APPROVAL_RESULT_MEMBER_ADDED,
        # ROLE-SET-WIDENING (operator, 2026-12-13, ET): an ``enum`` that GAINS values while keeping every old one is
        # additive ONLY on a node the producer declares a role code set (``x-code-set`` with ``x-role-code-set:
        # true``, proven against the code's set by ``code_set_problems``), because consumers must refuse a role they
        # do not know (miDataworks FR-021.34). Any other enum widened stays breaking ("enum widened"), and so does a
        # role value removed. Every copy of this classifier (miWorkbench, miDataworks, miForge) carries the same row.
        ROLE_SET_WIDENED,
        # RESPONSE-UNION-MEMBER-ADDED (operator, Sean McIntyre, 2026-12-18; ENH-018 049-C): a route's answer schema
        # (`responses.<route>.<status>`) that was one schema X, or a `oneOf`/`anyOf` union, becomes a `oneOf`/`anyOf`
        # union that keeps every old member UNCHANGED (X itself, or each old member, by its text) and gains members.
        # A reader of the old answer still reads every answer it read before. An old member changed or dropped, any
        # other key changed beside the union, or the same shape anywhere but a route's answer stays breaking. Every
        # copy of this classifier (miWorkbench, miDataworks, miForge, miAssist) carries the same row.
        RESPONSE_UNION_MEMBER_ADDED,
        # APPROVAL-MARKER-MOVED-TO-NEW-ACTION (operator, Sean McIntyre, 2026-12-25, option A): a route's
        # `x-approval-action` marker that changes from action X to action Y is additive ONLY when (1) Y is new in this
        # change (the old document never names it), (2) every approval definition that kept a result form for X
        # holding members for this route (the `__history` forms of the definitions the route's old answers reach)
        # now has a form for Y holding every one of them, and (3) X's form still holds them, so an approval row filed
        # before (action X, a result of this route) still validates. At least one such member must exist. A marker
        # removed, moved to an action the old document named, moved without the result takeover, or X losing a
        # member stays breaking. Every copy of this classifier (miWorkbench, miDataworks, miForge) carries the row.
        MARKER_MOVED_TO_NEW_ACTION,
    }
)
UNLISTED = "unlisted change"
#: The same narrowing without the declaration: breaking (train CL; it was mislabelled "enum widened", debt F3-2).
INTRODUCED = "constraint introduced"
CODE_SET_INTRODUCED = "code set introduced"
#: The declaration that a node's `enum`, `const` or `pattern` is the producer's code set (train CL, §2.1 of
#: `0xcc/reviews/train_cl_2026-11-29.md`). Its value names an entry of the producer's `answers_code_sets` registry.
CODE_SET = "x-code-set"
#: The keys that narrow a value to a set (or a shape) of strings.
CONSTRAINTS = ("enum", "const", "pattern")
# `$comment` is JSON Schema's annotation for comments; like a description it validates nothing
# (044, the re-vendor row: the rule-set schema's last re-vendor changed only its `$comment`).
_DESCRIPTIVE = ("description", "title", "$comment", CODE_SET, ROLE_CODE_SET)
_RETYPING = ("type", "format")
#: Keys that derive from others and are not compared on their own: `coverage` (from `responses`/`excluded`), and the
#: two the writer sets.
_DERIVED_TOP = ("coverage", "revision", "content_sha256")


@dataclass(frozen=True)
class Change:
    path: str
    row: str

    @property
    def breaking(self) -> bool:
        return self.row not in ADDITIVE_ROWS

    def __str__(self) -> str:
        return f"{self.row}: {self.path}"


#: `resolve(sid, sha256)` -> the vendored document with that `$id` whose bytes have that sha256, or None.
Resolver = Callable[[str, str], "dict[str, Any] | None"]


class _Classifier:
    def __init__(
        self, old: dict[str, Any], new: dict[str, Any], resolve: Resolver | None = None
    ) -> None:
        #: Every string the old document holds, for the proposed "conditional form added" row's evidence.
        self.old_strings: set[str] = set(_strings(old))
        self.old_defs: dict[str, Any] = old.get("$defs", {}) or {}
        self.new_defs: dict[str, Any] = new.get("$defs", {}) or {}
        self.changes: list[Change] = []
        self.compared: set[tuple[str, str]] = set()
        self.resolve = resolve
        self.old_external: dict[str, Any] = old.get("external") or {}
        self.new_external: dict[str, Any] = new.get("external") or {}

    def external(self, a: dict[str, Any], b: dict[str, Any]) -> None:
        """FR-044.16's row for `external` (suite decision, 2026-11-25): an entry removed is breaking, a
        new one additive (its `$ref` site is classified where it appears), a moved file unlisted. The
        SAME `$id` and file with a NEW sha256 (a re-vendor) is classified by running this classifier on
        the old and the new vendored schema themselves: additive passes as one
        `vendored schema revised (additive)` change; anything else is breaking. A copy that cannot be
        read (no resolver, or its bytes not found by sha256) fails closed."""
        for sid in sorted(set(a) | set(b)):
            path = f"external.{sid}"
            if sid not in b:
                self.add(path, "removed")
            elif sid not in a:
                self.add(path, "descriptive")
            elif a[sid] != b[sid]:
                if a[sid].get("file") != b[sid].get("file"):
                    self.add(f"{path}.file", UNLISTED)
                    continue
                old_doc = self.resolve(sid, a[sid]["sha256"]) if self.resolve else None
                new_doc = self.resolve(sid, b[sid]["sha256"]) if self.resolve else None
                if old_doc is None or new_doc is None:
                    self.add(f"{path}.sha256", UNLISTED)
                    continue
                inner = _Classifier(old_doc, new_doc)
                inner.schema(_without_defs(old_doc), _without_defs(new_doc), path)
                inner.sweep()
                bad = [c for c in inner.changes if c.breaking]
                if bad:
                    self.changes.extend(bad)
                else:
                    self.add(f"{path}.sha256", "vendored schema revised (additive)")

    def sweep(self) -> None:
        """Compare every definition both sides hold that nothing compared yet (044 R1-4)."""
        for name in sorted(set(self.old_defs) & set(self.new_defs)):
            if (name, name) not in self.compared:
                self.compared.add((name, name))
                self.schema(self.old_defs[name], self.new_defs[name], f"$defs.{name}")

    def add(self, path: str, row: str) -> None:
        self.changes.append(Change(path, row))

    def schema(self, old: Any, new: Any, path: str) -> None:
        if old != new and self._response_union_widened(old, new, path):
            return
        if old == new:
            # Equal text can still reference definitions whose CONTENT changed: follow its references.
            self._follow(new)
            return
        if not isinstance(old, dict) or not isinstance(new, dict):
            if old != new:
                self.add(path, UNLISTED)
            return
        old_ref, new_ref = old.get("$ref"), new.get("$ref")
        if old_ref != new_ref:
            self.add(f"{path}.$ref", "retyped")
        elif isinstance(old_ref, str) and old_ref.startswith(DEFS_REF):
            name = old_ref[len(DEFS_REF) :]
            if (name, name) not in self.compared:
                self.compared.add((name, name))
                if name not in self.new_defs:
                    self.add(f"$defs.{name}", "removed")
                elif name in self.old_defs:
                    self.schema(self.old_defs[name], self.new_defs[name], f"$defs.{name}")
        for key in sorted(set(old) | set(new)):
            if key == "$ref":
                continue
            a, b = old.get(key), new.get(key)
            sub = f"{path}.{key}"
            if a == b and not (key in CONSTRAINTS and (key in old) != (key in new)):
                # (A `const: null` added or dropped compares equal to the absent key: train CL counts it.)
                self._follow(b)
                continue
            if key in _DESCRIPTIVE:
                self.add(sub, "descriptive")
            elif key in _RETYPING:
                self.add(sub, "retyped")
            elif key == "properties":
                self.properties(a or {}, b or {}, old, new, sub)
            elif key == "required":
                self.required(
                    set(a or ()),
                    set(b or ()),
                    old.get("properties") or {},
                    new.get("properties") or {},
                    path,
                )
            elif key in CONSTRAINTS and key not in old:
                # Train CL: a free value narrowed. Additive only with the producer's declaration (F3-2: this was
                # "enum widened", a misnomer, since an absent enum is the widest set).
                self.add(sub, _introduced(new))
            elif key == "enum":
                # ROLE-SET-WIDENING: a declared role code set that keeps every old value and gains some is additive.
                kept = set(map(_key, a or ())) <= set(map(_key, b or ()))
                gained = set(map(_key, b or ())) - set(map(_key, a or ()))
                if key in new and gained and kept and _role_set(old) and _role_set(new):
                    self.add(sub, ROLE_SET_WIDENED)
                    continue
                # Dropped (no `enum` now), or a value added: wider. Only values removed: narrowed, unlisted.
                self.add(
                    sub,
                    "enum widened"
                    if key not in new or set(map(_key, b or ())) - set(map(_key, a or ()))
                    else UNLISTED,
                )
            elif key == "const":
                self.add(sub, "enum widened")
            elif (
                key == "items"
                or (key == OPEN_KEY and isinstance(a, dict) and isinstance(b, dict))
                or (key in ("if", "then", "else") and isinstance(a, dict) and isinstance(b, dict))
            ):
                self.schema(a, b, sub)
            elif key == "allOf" and isinstance(a, list) and isinstance(b, list) and len(b) > len(a):
                self.conditional_members(a, b, sub)
            elif (
                key == "anyOf"
                and isinstance(a, list)
                and isinstance(b, list)
                and len(b) > len(a)
                and _APPROVAL_RESULT_PATH.match(path)
            ):
                self.result_members(a, b, sub)
            elif (
                key in ("anyOf", "oneOf", "allOf")
                and isinstance(a, list)
                and isinstance(b, list)
                and len(a) == len(b)
            ):
                for i, (x, y) in enumerate(zip(a, b, strict=True)):
                    self.schema(x, y, f"{sub}[{i}]")
            else:
                self.add(sub, UNLISTED)

    def _response_union_widened(self, old: Any, new: Any, path: str) -> bool:
        """RESPONSE-UNION-MEMBER-ADDED: True (and the row recorded) only when `new` is `{oneOf|anyOf: [...]}` and
        nothing else, at a route's answer path, holding every old member unchanged and at least one new member.

        049-C review F1: no two members of the new list may be the same text. Under `anyOf` any added member
        qualifies. Under `oneOf` (exactly one member may match, so an added member that overlaps an old one makes
        answers that were valid invalid) the members must be disjoint by discriminator (`_disjoint_versions`).
        Anything else is not this row."""
        if not (isinstance(old, dict) and isinstance(new, dict) and _RESPONSE_ANSWER_PATH.match(path)):
            return False
        keys = [k for k in ("oneOf", "anyOf") if k in new]
        if len(keys) != 1 or set(new) != {keys[0]} or not isinstance(new[keys[0]], list):
            return False
        key = keys[0]
        if set(old) == {key} and isinstance(old[key], list):
            old_members = old[key]
        elif "oneOf" in old or "anyOf" in old:
            return False
        else:
            old_members = [old]
        new_keys = [_key(m) for m in new[key]]
        if len(set(new_keys)) != len(new_keys):
            return False
        if any(_key(m) not in new_keys for m in old_members) or len(new[key]) <= len(old_members):
            return False
        old_keys = {_key(m) for m in old_members}
        added = [m for m in new[key] if _key(m) not in old_keys]
        if key == "oneOf" and not self._disjoint_versions(old_members, added):
            return False
        for i, member in enumerate(new[key]):
            if _key(member) in old_keys:
                self._follow(member)
            else:
                self.add(f"{path}.{key}[{i}]", RESPONSE_UNION_MEMBER_ADDED)
                self._follow(member)
        return True

    def _disjoint_versions(self, old_members: list[Any], added: list[Any]) -> bool:
        """F1 (the rule shared with miWorkbench, miDataworks and miForge): every added member is a bare `{"$ref"}`;
        each member's branches (a member that is itself a oneOf/anyOf contributes each branch) carry discriminators
        `properties.schema_version.const` and `properties.kind.const`; two members are disjoint when every pair of
        their branches shares a discriminator key whose consts differ. Each added member must be disjoint from every
        old member and every other added member. A const that cannot be read fails closed."""
        olds: list[list[dict[str, Any]]] = []
        for member in old_members:
            found = self._branches(member, self.old_defs, self.old_external, 0)
            if found is None:
                return False
            olds.append(found)
        news: list[list[dict[str, Any]]] = []
        for member in added:
            if not (isinstance(member, dict) and set(member) == {"$ref"} and isinstance(member["$ref"], str)):
                return False
            found = self._branches(member, self.new_defs, self.new_external, 0)
            if found is None:
                return False
            if not all(_disjoint(found, other) for other in olds + news):
                return False
            news.append(found)
        return True

    def _branches(self, node: Any, defs: dict[str, Any], external: dict[str, Any], depth: int
                  ) -> "list[dict[str, Any]] | None":
        """The discriminators of each branch an answer matching `node` can take, or None when a reference
        cannot be read."""
        if depth > 16 or not isinstance(node, dict):
            return None
        ref = node.get("$ref")
        if isinstance(ref, str):
            if ref.startswith(DEFS_REF):
                target = defs.get(ref[len(DEFS_REF) :])
                return None if target is None else self._branches(target, defs, external, depth + 1)
            row = None if "#" in ref else external.get(ref)  # only a bare-path external $ref is resolved
            if not (isinstance(row, dict) and self.resolve and isinstance(row.get("sha256"), str)):
                return None
            doc = self.resolve(ref, row["sha256"])
            if not isinstance(doc, dict):
                return None
            return self._branches(_without_defs(doc), doc.get("$defs") or {}, {}, depth + 1)
        for union in ("oneOf", "anyOf"):
            if isinstance(node.get(union), list) and node[union]:
                out: list[dict[str, Any]] = []
                for branch in node[union]:
                    found = self._branches(branch, defs, external, depth + 1)
                    if found is None:
                        return None
                    out.extend(found)
                return out
        props = node.get("properties")
        marks: dict[str, Any] = {}
        for name in ("schema_version", "kind"):
            prop = props.get(name) if isinstance(props, dict) else None
            if isinstance(prop, dict) and "const" in prop:
                marks[name] = prop["const"]
        return [marks]

    def conditional_members(self, a: list[Any], b: list[Any], path: str) -> None:
        """ENH014-CLASSIFIER-GATING row 2 ("conditional form added"): an `allOf` that GAINS members. Each old member must be found in
        the new list by its `if` (then compared as usual), and each added member must be a condition on one
        discriminator value the old document never named (`{"if": {"properties": {P: {"const": V}}, "required":
        [P]}, "then": ...}`): it constrains only objects that could not have existed before. Anything else is
        unlisted (breaking)."""
        old_by_if = {_key(m.get("if")) if isinstance(m, dict) else _key(m): m for m in a}
        seen: set[str] = set()
        for i, member in enumerate(b):
            ident = _key(member.get("if")) if isinstance(member, dict) else _key(member)
            if ident in old_by_if and ident not in seen:
                seen.add(ident)
                self.schema(old_by_if[ident], member, f"{path}[{i}]")
                continue
            value = _discriminator(member)
            if value is None or value in self.old_strings:
                self.add(f"{path}[{i}]", UNLISTED)
            else:
                self.add(f"{path}[{i}]", CONDITIONAL_FORM_ADDED)
                self._follow(member)
        if len(seen) != len(old_by_if) or len(old_by_if) != len(a):
            self.add(path, UNLISTED)

    def result_members(self, a: list[Any], b: list[Any], path: str) -> None:
        """ENH016-APPROVAL-RESULT-UNION (D62): every old member must still be in the new union (found by its text;
        a definition it references that changed is still classified by `sweep`); each new member is "approval result
        member added". An old member missing is unlisted (breaking)."""
        new_keys = [_key(m) for m in b]
        for i, member in enumerate(a):
            if _key(member) not in new_keys:
                self.add(f"{path}[{i}]", UNLISTED)
        old_keys = {_key(m) for m in a}
        for i, member in enumerate(b):
            if _key(member) not in old_keys:
                self.add(f"{path}[{i}]", APPROVAL_RESULT_MEMBER_ADDED)
                self._follow(member)

    def _follow(self, node: Any) -> None:
        """Compare, once each, the definitions `node` references by name, old against new: equal text
        can still reference a definition whose content changed."""
        for name in sorted(set(_refs(node))):
            if (name, name) in self.compared:
                continue
            self.compared.add((name, name))
            if name not in self.new_defs:
                self.add(f"$defs.{name}", "removed")
            elif name in self.old_defs:
                self.schema(self.old_defs[name], self.new_defs[name], f"$defs.{name}")

    def properties(
        self,
        a: dict[str, Any],
        b: dict[str, Any],
        old: dict[str, Any],
        new: dict[str, Any],
        path: str,
    ) -> None:
        new_required = set(new.get("required") or ())
        for name in sorted(set(a) | set(b)):
            sub = f"{path}.{name}"
            if name not in b:
                self.add(sub, "removed")
            elif name not in a:
                self.add(
                    sub, "new always-sent field" if name in new_required else "new optional field"
                )
                if old.get(OPEN_KEY) is not False:
                    # Gap 1 (train CL): in an open object the key could already be sent with any value, so each
                    # set the new field's schema imposes is a narrowing, rated as one.
                    self.narrowed(b[name], sub, set())
                self._follow(b[name])
            else:
                self.schema(a[name], b[name], sub)

    def narrowed(self, node: Any, path: str, seen: set[str]) -> None:
        """Rate every `enum`, `const` and `pattern` in a new field's schema `node` (train CL, gap 1), following
        references into definitions the old document lacks. A definition the old document holds was published
        already and is compared where it is reached; an `if` is a condition and constrains nothing."""
        if isinstance(node, list):
            for i, item in enumerate(node):
                self.narrowed(item, f"{path}[{i}]", seen)
            return
        if not isinstance(node, dict):
            return
        for key in CONSTRAINTS:
            if key in node:
                self.add(f"{path}.{key}", _introduced(node))
        ref = node.get("$ref")
        if isinstance(ref, str) and ref.startswith(DEFS_REF):
            name = ref[len(DEFS_REF) :]
            if name not in self.old_defs and name in self.new_defs and name not in seen:
                seen.add(name)
                self.narrowed(self.new_defs[name], f"$defs.{name}", seen)
        for key, sub in sorted(node.items()):
            if key in _NOT_NARROWING:
                continue
            if key == "properties" and isinstance(sub, dict):
                for prop, schema in sorted(sub.items()):
                    self.narrowed(schema, f"{path}.properties.{prop}", seen)
            elif isinstance(sub, dict | list):
                self.narrowed(sub, f"{path}.{key}", seen)

    def required(
        self,
        a: set[str],
        b: set[str],
        old_props: dict[str, Any],
        new_props: dict[str, Any],
        path: str,
    ) -> None:
        for name in sorted(b - a):
            if name in old_props:
                self.add(f"{path}.required.{name}", "made required")
        for name in sorted(a - b):
            if name in new_props:
                self.add(f"{path}.required.{name}", "sometimes absent")

    def routes(self, old: dict[str, Any], new: dict[str, Any]) -> None:
        old_r, new_r = old.get("responses", {}) or {}, new.get("responses", {}) or {}
        old_x, new_x = old.get("excluded", {}) or {}, new.get("excluded", {}) or {}
        for key in sorted(set(old_r) | set(new_r) | set(old_x) | set(new_x)):
            was = "responses" if key in old_r else "excluded" if key in old_x else None
            now = "responses" if key in new_r else "excluded" if key in new_x else None
            if was and now and was != now:
                if was == "excluded" and now == "responses" and _gate_arrival(old_x[key], new_r[key]):
                    # ENH014-D10-ROW3: the only JSON the route now answers is the gate's pending 202, and the body it
                    # sent before is still sent in the same media type, so a consumer that read it loses nothing.
                    self.add(f"responses.{key}", NEWLY_COVERED_WITH_GATE)
                    self._follow(new_r[key])
                else:
                    self.add(f"{now}.{key}", "moved between responses and excluded")
            elif was is None:
                self.add(f"{now}.{key}", "new route")
            elif now is None:
                self.add(f"{was}.{key}", "removed")
            elif now == "excluded":
                if old_x[key] != new_x[key]:
                    self.add(f"excluded.{key}", UNLISTED)
            else:
                self.statuses(old_r[key], new_r[key], f"responses.{key}")

    def statuses(self, a: dict[str, Any], b: dict[str, Any], path: str) -> None:
        for status in sorted(set(a) | set(b)):
            sub = f"{path}.{status}"
            if not status[:1].isdigit():
                if a.get(status) == b.get(status):
                    continue
                if (status == APPROVAL_MARKER and status not in a and isinstance(b.get(status), str)
                        and "202" in b and "202" not in a):
                    # ENH014-CLASSIFIER-GATING row 1 ("newly gated"): the route became gated, and its pending 202 is
                    # new in the same change (rated "new status code" on its own). Its 2xx answers only grew.
                    self.add(sub, NEWLY_GATED)
                elif status == APPROVAL_MARKER and _marker_moved(
                    a, b, self.old_defs, self.new_defs, self.old_strings
                ):
                    self.add(sub, MARKER_MOVED_TO_NEW_ACTION)
                else:
                    self.add(sub, UNLISTED)
                continue
            if status not in b:
                self.add(sub, "removed")
            elif status not in a:
                self.add(sub, "new status code")
                self._follow(b[status])
            else:
                self.schema(a[status], b[status], sub)

    def top(self, old: dict[str, Any], new: dict[str, Any]) -> None:
        self.routes(old, new)
        for key in sorted(set(old) | set(new)):
            if key in ("responses", "excluded", "$defs") or key in _DERIVED_TOP:
                continue
            a, b = old.get(key), new.get(key)
            if a == b:
                if key == "errors":
                    self._follow(b)
                continue
            if key in _DESCRIPTIVE:
                self.add(key, "descriptive")
            elif key == "external" and isinstance(a, dict) and isinstance(b, dict):
                self.external(a, b)
            elif key == "errors" and isinstance(a, dict) and isinstance(b, dict):
                for name in sorted(set(a) | set(b)):
                    if name not in b:
                        self.add(f"errors.{name}", "removed")
                    elif name not in a:
                        self.add(f"errors.{name}", UNLISTED)
                    else:
                        self.schema(a[name], b[name], f"errors.{name}")
            else:
                self.add(key, UNLISTED)
        # 044 R1-4: every definition both files hold is compared, even one reached only through a path
        # the walk above does not follow (an `excluded` entry, an `x-` key): nothing is left unseen.
        self.sweep()
        # A definition only the new file has, and that nothing compared above reached, is a new definition.
        for name in sorted(set(self.new_defs) - set(self.old_defs)):
            self.add(f"$defs.{name}", "descriptive")
        for name in sorted(set(self.old_defs) - set(self.new_defs)):
            if not any(c.path == f"$defs.{name}" for c in self.changes):
                self.add(f"$defs.{name}", "removed")


#: Keys `narrowed` does not descend into: the reference (followed above), a condition (`if`, `not`), example data,
#: and the keys that hold no schema.
_NOT_NARROWING = ("$ref", "if", "not", "default", "examples", *CONSTRAINTS, *_DESCRIPTIVE)


def _introduced(node: dict[str, Any]) -> str:
    """The row for a constraint `node` carries that it did not before: additive only when `node` declares it the
    producer's code set."""
    declared = node.get(CODE_SET)
    return CODE_SET_INTRODUCED if isinstance(declared, str) and declared else INTRODUCED


def _role_set(node: dict[str, Any]) -> bool:
    """ROLE-SET-WIDENING: ``node`` is a producer-declared role code set (both markers, the code set named)."""
    declared = node.get(CODE_SET)
    return isinstance(declared, str) and bool(declared) and node.get(ROLE_CODE_SET) is True


def code_set_problems(doc: Any, registry: dict[str, dict[str, Any]]) -> list[str]:
    """What is unproven about `doc`'s `x-code-set` declarations against `registry` (train CL): name -> the one
    constraint the producer's code proves, `{"enum": [...]}`, `{"const": v}` or `{"pattern": p}`. Empty when every
    declaration names an entry and carries exactly its constraint (an `enum` compared as a set), and every entry is
    named. The writer refuses a body with problems; each producer's evidence test runs this on the committed file
    with the registry read from its authorities live."""
    out: list[str] = []
    named: set[str] = set()

    def visit(node: Any, path: str) -> None:
        if isinstance(node, list):
            for i, item in enumerate(node):
                visit(item, f"{path}[{i}]")
            return
        if not isinstance(node, dict):
            return
        if ROLE_CODE_SET in node and (CODE_SET not in node or node[ROLE_CODE_SET] is not True):
            out.append(f"{path}: {ROLE_CODE_SET} is valid only as true beside {CODE_SET}")
        if CODE_SET in node:
            name = node[CODE_SET]
            held = [k for k in CONSTRAINTS if k in node]
            if not isinstance(name, str) or not name:
                out.append(f"{path}: {CODE_SET} {name!r} is not a registry name")
            elif name not in registry:
                out.append(
                    f"{path}: {CODE_SET} {name!r} names no registry entry (answers_code_sets)"
                )
            elif len(held) != 1:
                named.add(name)
                out.append(
                    f"{path}: {CODE_SET} {name!r} needs exactly one of {', '.join(CONSTRAINTS)}, has {held}"
                )
            else:
                named.add(name)
                key = held[0]
                proven = registry[name]
                if (node.get(ROLE_CODE_SET) is True) != (proven.get(ROLE_CODE_SET) is True):
                    # ROLE-SET-WIDENING: the role marker is the registry's, never typed in by hand.
                    out.append(f"{path}: {ROLE_CODE_SET} differs from registry entry {name!r}")
                if set(proven) - {ROLE_CODE_SET} != {key}:
                    out.append(
                        f"{path}: carries {key}, its registry entry {name!r} proves {sorted(proven)}"
                    )
                elif key == "enum":
                    if not isinstance(node["enum"], list) or set(map(_key, node["enum"])) != set(
                        map(_key, proven["enum"])
                    ):
                        out.append(
                            f"{path}.enum: {node['enum']!r} is not the code's set {sorted(proven['enum'])!r} "
                            f"({name})"
                        )
                elif node[key] != proven[key]:
                    out.append(
                        f"{path}.{key}: {node[key]!r} is not the code's {proven[key]!r} ({name})"
                    )
        for key, sub in sorted(node.items()):
            visit(sub, f"{path}.{key}" if path else key)

    visit(doc, "")
    for name in sorted(set(registry) - named):
        out.append(f"registry entry {name!r} is declared by no node of the document")
    return out


def _without_defs(doc: dict[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in doc.items() if k != "$defs"}


def git_resolver(root: Any, files: dict[str, str]) -> Resolver:
    """A `Resolver` over a git checkout: `files` maps each `$id` to its path under `root`; the bytes
    are looked for in the working tree, then in every commit that touched the file, by sha256. Uses
    the `git` command only (standard library), so it also runs in the cross-repo CI job."""
    import subprocess
    from pathlib import Path

    def resolve(sid: str, sha: str) -> "dict[str, Any] | None":
        rel = files.get(sid)
        if rel is None:
            return None
        here = Path(root) / rel
        candidates: list[bytes] = [here.read_bytes()] if here.is_file() else []
        try:
            revs = subprocess.run(
                ["git", "rev-list", "--all", "--", rel],
                cwd=root,
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            ).stdout.split()
        except (OSError, subprocess.SubprocessError):
            revs = []
        for raw in candidates:
            if hashlib.sha256(raw).hexdigest() == sha:
                found: dict[str, Any] = json.loads(raw)
                return found
        for rev in revs:
            shown = subprocess.run(
                ["git", "show", f"{rev}:{rel}"], cwd=root, capture_output=True, timeout=60
            )
            if shown.returncode == 0 and hashlib.sha256(shown.stdout).hexdigest() == sha:
                shown_doc: dict[str, Any] = json.loads(shown.stdout)
                return shown_doc
        return None

    return resolve


def _gate_arrival(was: Any, now: Any) -> bool:
    """ENH014-D10-ROW3: does an `excluded` row's move into `responses` arrive with its gate, and only with it?

    `now` must carry the `x-approval-action` marker (a string) and a JSON `202`, and no other JSON status: a typed body
    for an answer the route already sent would be a retyping, not a gate. The media type `was` named must still be
    answered (a key of `now`'s `x-variants`), so the answer every old caller read is unchanged."""
    if not isinstance(was, dict) or not isinstance(now, dict):
        return False
    if not isinstance(now.get(APPROVAL_MARKER), str):
        return False
    if {k for k in now if k[:1].isdigit()} != {"202"}:
        return False
    media = was.get("media_type")
    variants = now.get("x-variants")
    return isinstance(media, str) and isinstance(variants, dict) and media in variants


def _strings(node: Any) -> Iterator[str]:
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for k, v in node.items():
            yield k
            yield from _strings(v)
    elif isinstance(node, list):
        for v in node:
            yield from _strings(v)


def _discriminator(member: Any) -> str | None:
    """`V` when `member` is `{"if": {"properties": {P: {"const": V}}, "required": [P]}, "then": {...}}` with a
    string `V`; else None."""
    if not isinstance(member, dict) or set(member) != {"if", "then"}:
        return None
    cond = member["if"]
    if not isinstance(cond, dict) or set(cond) != {"properties", "required"}:
        return None
    props, req = cond["properties"], cond["required"]
    if not isinstance(props, dict) or len(props) != 1 or req != list(props):
        return None
    (only,) = props.values()
    if not isinstance(only, dict) or set(only) != {"const"} or not isinstance(only["const"], str):
        return None
    return only["const"]


def _action_results(defs: dict[str, Any]) -> dict[str, dict[str, set[str]]]:
    """Per definition, per approval action: the members (by text) of the stored-result union of that action's
    conditional form (`allOf[i] = {"if": <action const>, "then": {"properties": {"result": {"anyOf": [...]}}}}`)."""
    out: dict[str, dict[str, set[str]]] = {}
    for name, node in defs.items():
        members = node.get("allOf") if isinstance(node, dict) else None
        if not isinstance(members, list):
            continue
        for member in members:
            action = _discriminator(member)
            if action is None:
                continue
            result = ((member["then"] or {}).get("properties") or {}).get("result")
            union = result.get("anyOf") if isinstance(result, dict) else None
            if isinstance(union, list):
                out.setdefault(name, {})[action] = {_key(m) for m in union}
    return out


def _route_history_members(entry: dict[str, Any], defs: dict[str, Any]) -> set[str]:
    """The history-form references (`#/$defs/<N>__history`, by text) of every definition N the route's answers reach."""
    reached: set[str] = set()
    pending = [n for status, ans in entry.items() if status[:1].isdigit() for n in _refs(ans)]
    while pending:
        name = pending.pop()
        if name in reached or name not in defs:
            continue
        reached.add(name)
        pending.extend(_refs(defs[name]))
    return {_key({"$ref": f"{DEFS_REF}{n}{HISTORY_SUFFIX}"}) for n in reached}


def _marker_moved(
    a: dict[str, Any], b: dict[str, Any], old_defs: dict[str, Any], new_defs: dict[str, Any], old_strings: set[str]
) -> bool:
    """APPROVAL-MARKER-MOVED-TO-NEW-ACTION (see `ADDITIVE_ROWS`): the route's marker moved from X to a NEW action Y
    that takes over every result member X's form held for this route, while X keeps them."""
    x, y = a.get(APPROVAL_MARKER), b.get(APPROVAL_MARKER)
    if not isinstance(x, str) or not isinstance(y, str) or x == y or y in old_strings:
        return False
    route = _route_history_members(a, old_defs)
    new_forms = _action_results(new_defs)
    found = False
    for name, forms in _action_results(old_defs).items():
        held = route & forms.get(x, set())
        if not held:
            continue
        now = new_forms.get(name, {})
        if not held <= now.get(x, set()) or not held <= now.get(y, set()):
            return False
        found = True
    return found


def _disjoint(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> bool:
    """Every pair of branches shares a discriminator key whose consts differ (no shared key: not disjoint)."""
    return all(any(k in y and x[k] != y[k] for k in x) for x in a for y in b)


def _key(value: Any) -> str:
    return json.dumps(value, sort_keys=True)


def classify(
    old: dict[str, Any], new: dict[str, Any], resolve: Resolver | None = None
) -> list[Change]:
    """Every difference between two contract documents, each mapped onto a row of FR-044.16's table. A difference
    no row names is `unlisted change`, which is breaking (fails closed). A rename is a removal plus an addition.
    `resolve` reads a vendored schema by `$id` and sha256, for a re-vendored `external` entry."""
    run = _Classifier(old, new, resolve)
    run.top(old, new)
    return run.changes


def breaking(changes: list[Change]) -> list[Change]:
    return [c for c in changes if c.breaking]

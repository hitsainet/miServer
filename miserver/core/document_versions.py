"""Steering documents are read or refused by name (ENH-018 049 FR-049.13 to .15; CROSS_CHAIN_LOG X58).

One closed table of readers keyed `(kind, schema_version)`: cluster `"1"` and `"2"`, circuit `"1"` and `"2"`, and
miWorkbench 057's `mistudio.steering-definition/v1` (dispatched on its `schema` envelope; it has no top-level
`kind` or `name`). Anything else refuses `DOCUMENT_VERSION_UNSUPPORTED`.

- A **v1** document carrying a key only a newer version defines refuses `DOCUMENT_FIELD_REFUSED`: a v1 reader
  that ignored `steering.scope` would serve a scoped document at every position. `NEWER_VERSION_KEYS` is derived
  from the vendored v2 and v1 schemas (`tests/unit/core/test_document_versions.py` re-derives it), plus
  `positions_scope` and `strength_range` kept as guards. The scan covers the top level, `budget` and each member
  (and a circuit member's `feature` and `expanded_members`), never `meta`, which passes keys through by contract
  (FTID T7).
- A **new-version** document is validated against the vendored JSON Schema (byte-identical to miWorkbench's,
  `docs/schemas/`), its steering block is read (scope `all` and unit `raw_decoder_absolute` are served; anything
  else refuses), and its signs must agree with its strengths (`core/steering_sign.py`).
- Every version passes 057's range rule (`core/steering_range.py`).

Checks run on the RAW payload in the service, before `model_validate` (FTID IC-3), so the v1 pydantic mirrors stay
byte-identical to the frozen v1 contracts. `v1_view` gives the existing v1 pipeline a new-version document's
v1-shaped projection; the RAW document is what is stored and re-exported.
"""

from __future__ import annotations

import copy
import functools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from miserver.core.errors import MiServerError, ValidationError
from miserver.core.steering_range import check_document_range, document_intensity_hi
from miserver.core.steering_sign import check_sign_conflict, directional

CLUSTER_KIND = "mistudio.cluster-definition"
CIRCUIT_KIND = "mistudio.circuit-definition"
STEERING_KIND = "mistudio.steering-definition"  # frozen wire kind (miWorkbench 057; register DR-01)

#: The scope and unit miServer serves (FR-049.14, .15). A v1 document is read as these.
SERVED_SCOPE = "all"
SERVED_UNIT = "raw_decoder_absolute"

SCHEMAS_DIR = Path(__file__).resolve().parents[2] / "docs" / "schemas"


@dataclass(frozen=True)
class ReaderSpec:
    kind: str
    version: str
    #: The vendored JSON Schema file and its `$defs` entry; None for v1, read by the frozen v1 mirror.
    schema_file: Optional[str]
    schema_def: Optional[str]

    @property
    def new_version(self) -> bool:
        return self.schema_file is not None


READERS: dict[tuple[str, str], ReaderSpec] = {
    (CLUSTER_KIND, "1"): ReaderSpec(CLUSTER_KIND, "1", None, None),
    (CLUSTER_KIND, "2"): ReaderSpec(CLUSTER_KIND, "2", "cluster-definition-v2.json", "ClusterDefinitionV2"),
    (CIRCUIT_KIND, "1"): ReaderSpec(CIRCUIT_KIND, "1", None, None),
    (CIRCUIT_KIND, "2"): ReaderSpec(CIRCUIT_KIND, "2", "circuit-definition-v2.json", "CircuitDefinitionV2"),
    (STEERING_KIND, "1"): ReaderSpec(STEERING_KIND, "1", "steering-definition-v1.json", "SteeringDefinitionV1"),
}

#: Keys only a newer document version defines (derived from the vendored v2 and v1 schemas; the derivation is
#: re-run by `test_document_versions.py`), plus `positions_scope` and `strength_range`, kept as guards.
NEWER_VERSION_KEYS: frozenset[str] = frozenset({
    "ablation", "activation_basis", "bound_source", "complement", "computed_with", "controls", "definition",
    "effective_bound", "features", "h_norm_mean", "n_positions", "necessity_members", "relative_push",
    "sae_ref", "schema", "scope", "sign_rule", "steering", "strength_unit",
    "positions_scope", "strength_range",
})


class DocumentVersionUnsupported(MiServerError):
    code = "DOCUMENT_VERSION_UNSUPPORTED"
    status_code = 400
    message_is_client_safe = True

    def __init__(self, kind: Any, version: Any) -> None:
        readable = sorted(f"{k} v{v}" for k, v in READERS)
        super().__init__(
            f"Document kind {kind!r} schema_version {version!r} is not one miServer reads; it reads "
            + ", ".join(readable),
            details={"kind": kind, "schema_version": version, "readable": readable},
        )


class DocumentFieldRefused(MiServerError):
    code = "DOCUMENT_FIELD_REFUSED"
    status_code = 400
    message_is_client_safe = True

    def __init__(self, field: str, where: str, version: str) -> None:
        super().__init__(
            f"Field {field!r} at {where} is defined only by a newer document version than {version!r}; a "
            "v1 reader would drop it and serve something else, so the document is refused",
            details={"field": field, "where": where, "schema_version": version},
        )


class SteeringScopeNotSupported(MiServerError):
    code = "STEERING_SCOPE_NOT_SUPPORTED"
    status_code = 400
    message_is_client_safe = True

    def __init__(self, scope: Any) -> None:
        super().__init__(
            f"Steering scope {scope!r} is not served by miServer; it serves scope {SERVED_SCOPE!r} (every position)",
            details={"scope": scope, "served": [SERVED_SCOPE]},
        )


class SteeringUnitUnsupported(MiServerError):
    code = "STEERING_UNIT_UNSUPPORTED"
    status_code = 400
    message_is_client_safe = True

    def __init__(self, unit: Any) -> None:
        super().__init__(
            f"Steering strength unit {unit!r} is not served by miServer; it serves {SERVED_UNIT!r}",
            details={"strength_unit": unit, "served": [SERVED_UNIT]},
        )


@dataclass(frozen=True)
class SteeringBlock:
    scope: str
    strength_unit: str
    sign_rule: Optional[str]
    effective_bound: Optional[float]


def kind_and_version(payload: Mapping[str, Any]) -> tuple[Any, Any]:
    """`(kind, schema_version)`, read from the `schema` envelope for 057's steering definition."""
    env = payload.get("schema") if isinstance(payload, Mapping) else None
    if "kind" not in payload and isinstance(env, Mapping):
        return env.get("kind"), env.get("schema_version")
    return payload.get("kind"), payload.get("schema_version", "1")


def reader_for(payload: Mapping[str, Any]) -> ReaderSpec:
    kind, version = kind_and_version(payload)
    spec = READERS.get((kind, str(version) if version is not None else None))
    if spec is None:
        raise DocumentVersionUnsupported(kind, version)
    return spec


def _members(payload: Mapping[str, Any], spec: ReaderSpec) -> list[Mapping[str, Any]]:
    if spec.kind == STEERING_KIND:
        body = payload.get("definition")
        items = body.get("features") if isinstance(body, Mapping) else None
    else:
        items = payload.get("members")
    return [m for m in items if isinstance(m, Mapping)] if isinstance(items, list) else []


def refuse_newer_fields(payload: Mapping[str, Any], spec: Optional[ReaderSpec] = None) -> None:
    """v1 only: refuse a key a newer version defines (top level, `budget`, each member; never `meta`)."""
    spec = spec or reader_for(payload)
    if spec.new_version:
        return

    def scan(obj: Any, where: str) -> None:
        if isinstance(obj, Mapping):
            for key in obj:
                if key in NEWER_VERSION_KEYS:
                    raise DocumentFieldRefused(str(key), where, spec.version)

    scan(payload, "top level")
    scan(payload.get("budget"), "budget")
    for i, m in enumerate(_members(payload, spec)):
        scan(m, f"members[{i}]")
        scan(m.get("feature"), f"members[{i}].feature")
        expanded = m.get("expanded_members")
        for j, em in enumerate(expanded if isinstance(expanded, list) else []):
            scan(em, f"members[{i}].expanded_members[{j}]")


@functools.lru_cache(maxsize=None)
def _validator(schema_file: str, schema_def: str):
    import jsonschema

    doc = json.loads((SCHEMAS_DIR / schema_file).read_text())
    schema = {"$schema": doc.get("$schema"), "$defs": doc["$defs"], "$ref": f"#/$defs/{schema_def}"}
    cls = jsonschema.validators.validator_for(schema)
    return cls(schema)


def validate_new_version(payload: Mapping[str, Any], spec: ReaderSpec) -> None:
    """A new-version document must match miWorkbench's vendored JSON Schema exactly."""
    errors = sorted(_validator(spec.schema_file, spec.schema_def).iter_errors(payload),
                    key=lambda e: list(e.absolute_path))
    if errors:
        raise ValidationError(
            f"Payload does not match the {spec.kind} v{spec.version} contract: {len(errors)} error(s)",
            details={"errors": [{"loc": list(e.absolute_path), "msg": e.message[:300]} for e in errors[:10]]},
        )


def steering_block(payload: Mapping[str, Any], spec: Optional[ReaderSpec] = None) -> SteeringBlock:
    """The declared scope and unit; a v1 document is `all` and `raw_decoder_absolute`. Refuses what is not served."""
    spec = spec or reader_for(payload)
    if not spec.new_version:
        return SteeringBlock(SERVED_SCOPE, SERVED_UNIT, None, None)
    body = payload.get("definition") if spec.kind == STEERING_KIND else payload
    block = body.get("steering") if isinstance(body, Mapping) else None
    block = block if isinstance(block, Mapping) else {}
    scope, unit = block.get("scope"), block.get("strength_unit")
    if scope != SERVED_SCOPE:
        raise SteeringScopeNotSupported(scope)
    if unit != SERVED_UNIT:
        raise SteeringUnitUnsupported(unit)
    return SteeringBlock(scope, unit, block.get("sign_rule"), block.get("effective_bound"))


def _strength(value: Any) -> Optional[float]:
    """A numeric strength, or None for a malformed one (the contract check that follows refuses it with a 422)."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def member_strengths(payload: Mapping[str, Any], spec: Optional[ReaderSpec] = None
                     ) -> list[tuple[Any, Optional[int], float, Any]]:
    """Every steered member as `(feature_idx, layer, strength, sign)`, as authored. A malformed member is left to
    the contract check (v1 mirror or v2 JSON Schema), which refuses it as a validation error, never a 500."""
    spec = spec or reader_for(payload)
    out: list[tuple[Any, Optional[int], float, Any]] = []

    def add(f: Any, layer: Any) -> None:
        if not isinstance(f, Mapping):
            return
        s = _strength(f.get("strength", 0.0))
        if s is not None:
            sign = f.get("sign")
            out.append((f.get("feature_idx"), layer, s, sign if sign in (1, -1) else None))

    if spec.kind == CLUSTER_KIND:
        layer = (payload.get("sae") or {}).get("layer") if isinstance(payload.get("sae"), Mapping) else None
        for m in _members(payload, spec):
            add(m, layer)
    elif spec.kind == CIRCUIT_KIND:
        for m in _members(payload, spec):
            for f in list(m.get("expanded_members") or []) + [m.get("feature")]:
                add(f, m.get("layer"))
    else:
        for f in _members(payload, spec):
            add(f, f.get("layer") if isinstance(f, Mapping) else None)
    return out


def effective_strengths(payload: Mapping[str, Any], spec: Optional[ReaderSpec] = None) -> list[float]:
    """The directional strength of each member at λ = 1, by the one sign rule."""
    return [directional(s, sign) for _f, _l, s, sign in member_strengths(payload, spec)]


def check_range(payload: Mapping[str, Any], spec: Optional[ReaderSpec] = None, *, where: str = "import") -> None:
    """057's range rule on the raw document: `|strength| x intensity_range[1]` (1.0 when absent) <= the bound."""
    spec = spec or reader_for(payload)
    body = payload.get("definition") if spec.kind == STEERING_KIND else payload
    body = body if isinstance(body, Mapping) else {}
    members = [(f, lay, directional(s, sign)) for f, lay, s, sign in member_strengths(payload, spec)]
    check_document_range(members, document_intensity_hi(body), where=where)


def check_document(payload: Mapping[str, Any], *, expect_kind: Optional[str] = None,
                   where: str = "import") -> tuple[ReaderSpec, SteeringBlock]:
    """Every read-or-refuse check, in one order: version, newer fields (v1), scope and unit, contract (new
    versions), sign, range."""
    if not isinstance(payload, Mapping):
        raise ValidationError("A steering document must be a JSON object")
    spec = reader_for(payload)
    if expect_kind is not None and spec.kind != expect_kind:
        raise DocumentVersionUnsupported(spec.kind, spec.version)
    if not spec.new_version:
        refuse_newer_fields(payload, spec)
    # Scope and unit before the contract check: an unknown scope or unit is an enum error in the schema, and the
    # refusal must name what is not served, not report a generic contract mismatch.
    block = steering_block(payload, spec)
    if spec.new_version:
        validate_new_version(payload, spec)
    if spec.new_version:
        check_sign_conflict(member_strengths(payload, spec))
    check_range(payload, spec, where=where)
    return spec, block


def v1_view(payload: Mapping[str, Any]) -> dict[str, Any]:
    """A cluster or circuit document as the v1 mirror reads it. A v1 document is returned as is (a copy); a
    v2 document loses its `steering` block and `computed_with` and is labelled `"1"`: its strengths already
    carry their signs, which the v1 reading (a negative strength is directional) serves identically."""
    out = copy.deepcopy(dict(payload))
    if str(out.get("schema_version", "1")) != "1":
        out.pop("steering", None)
        out.pop("computed_with", None)
        out["schema_version"] = "1"
    return out


def stored_scope(meta: Optional[Mapping[str, Any]]) -> str:
    """The scope a stored raw document declares (FR-049.14; read from the raw document until 10.1's column)."""
    block = (meta or {}).get("steering")
    if isinstance(block, Mapping) and isinstance(block.get("scope"), str):
        return block["scope"]
    return SERVED_SCOPE

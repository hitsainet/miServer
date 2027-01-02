"""A probe import is checked against the vendored contract itself (DEBT-044-a, F-044-1; operator 2026-11-28).

`ProbeService._import_definition` validated a definition with miServer's own Pydantic mirror
(`miserver/api/schemas/probe.py`), which is looser than miWorkbench's published
`docs/schemas/probe-definition-v1.json` (vendored byte-identically): evaluations without `dataset`, extra provenance
keys and a single test vector all imported. The operator chose to REFUSE an off-schema definition at import (suite
`0xcc/decisions_2026-11-28.md`), so the import now runs this check before the mirror, with the mirror's own refusal
(`VALIDATION_ERROR`, "does not conform to mistudio.probe-definition/v1").

The refusal's `details.errors` name WHERE and WHICH rule, never the document's values: a jsonschema message quotes
the failing instance, and a test vector's instance is prompt text (the mirror's `contract_errors` drops `input` for
the same reason). Missing and unexpected property NAMES are kept; values are not.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

#: The vendored contract (the image copies `docs/schemas/`; `tests/unit/deploy/test_dockerfile_ships_schemas.py`).
VENDORED_SCHEMA = Path(__file__).resolve().parents[2] / "docs" / "schemas" / "probe-definition-v1.json"
#: 055 FR-055.3: miWorkbench 069's `mistudio.probe-definition/v2`, vendored byte-identically the same way.
VENDORED_SCHEMA_V2 = Path(__file__).resolve().parents[2] / "docs" / "schemas" / "probe-definition-v2.json"

KIND_V1 = "mistudio.probe-definition/v1"
KIND_V2 = "mistudio.probe-definition/v2"
#: One schema per kind (055 1.5): the kind decides the file, never a merged schema.
SCHEMAS: dict[str, Path] = {KIND_V1: VENDORED_SCHEMA, KIND_V2: VENDORED_SCHEMA_V2}


def schema_file(kind: str) -> str:
    """The repo-relative path of `kind`'s vendored schema, for refusal details."""
    return f"docs/schemas/{SCHEMAS[kind].name}"

#: Schema keywords whose value (from the SCHEMA, never the document) is safe to echo.
_ECHO_EXPECTED = frozenset({
    "type", "const", "enum", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum",
    "minItems", "maxItems", "minLength", "maxLength", "pattern", "format",
})
_NAME_LIMIT = 64


@lru_cache(maxsize=len(SCHEMAS))
def _validator(kind: str = KIND_V1) -> Draft202012Validator:
    schema = json.loads(SCHEMAS[kind].read_text(encoding="utf-8"))
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _names(names: Any) -> list[str]:
    return sorted(str(n)[:_NAME_LIMIT] for n in names)[:20]


def schema_errors(payload: Any, limit: int = 20, *, kind: str = KIND_V1) -> list[dict[str, Any]]:
    """Every way `payload` fails `kind`'s vendored schema (at most `limit`), as {loc, rule, ...}; [] when it conforms."""
    errors = sorted(_validator(kind).iter_errors(payload),
                    key=lambda e: ([str(p) for p in e.absolute_path], str(e.validator)))
    out: list[dict[str, Any]] = []
    for error in errors:
        if len(out) >= limit:
            break
        entry: dict[str, Any] = {
            "loc": "/" + "/".join(str(p) for p in error.absolute_path),
            "rule": str(error.validator),
        }
        instance = error.instance
        if error.validator == "required" and isinstance(instance, dict):
            entry["missing"] = _names(n for n in error.validator_value if n not in instance)
        elif error.validator == "additionalProperties" and isinstance(instance, dict):
            declared = set((error.schema.get("properties") or {}))
            entry["unexpected"] = _names(k for k in instance if k not in declared)
        elif error.validator in _ECHO_EXPECTED:
            entry["expected"] = error.validator_value
        if entry not in out:  # `required` reports once per missing name; the entry already lists them all
            out.append(entry)
    return out

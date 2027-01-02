"""A JSON body read with a running count, refused before it is parsed (055 FR-055.7a, D21; DEBT-055-a fixed).

`Body(...)` makes FastAPI read the WHOLE body and parse it before the route runs, so a size cap checked in the route
measured a document that had already been walked. `read_counted_json` reads `request.stream()` chunk by chunk and
refuses the moment the count passes `max_bytes`, before `json.loads` sees a byte; a `Content-Length` over the bound
is refused before the first chunk is read.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import Request

from miserver.core.errors import ValidationError


def _too_large(max_bytes: int, setting: str | None, **counts: int) -> ValidationError:
    details: dict[str, Any] = {**counts, "max_bytes": max_bytes, "code": "PAYLOAD_TOO_LARGE"}
    if setting:
        details["setting"] = setting
        details["fix"] = f"Send a smaller document, or ask the operator to raise {setting}."
    return ValidationError(f"Request body exceeds the {max_bytes} byte bound", details=details)


async def read_counted_json(request: Request, max_bytes: int, *, setting: str | None = None) -> tuple[Any, int]:
    """`(document, bytes read)`; refuses (`PAYLOAD_TOO_LARGE`, naming `setting` when given) past `max_bytes`
    without parsing anything."""
    declared = request.headers.get("content-length")
    if declared is not None and declared.isdigit() and int(declared) > max_bytes:
        raise _too_large(max_bytes, setting, bytes=int(declared), bytes_read_at_least=0)
    buf = bytearray()
    async for chunk in request.stream():
        if len(buf) + len(chunk) > max_bytes:
            raise _too_large(max_bytes, setting, bytes_read_at_least=len(buf) + len(chunk))
        buf += chunk
    try:
        return json.loads(bytes(buf)), len(buf)
    except ValueError:
        raise ValidationError("Request body is not JSON", details={"code": "INVALID_JSON"}) from None


async def read_counted_object(request: Request, max_bytes: int, *, setting: str | None = None
                              ) -> tuple[dict[str, Any], int]:
    """`read_counted_json` for a route whose body is a JSON object (DEBT-055-b): anything else is a 422."""
    document, raw = await read_counted_json(request, max_bytes, setting=setting)
    if not isinstance(document, dict):
        raise ValidationError("The request body must be a JSON object", details={"code": "VALIDATION_ERROR"})
    return document, raw


def object_body(title: str, description: str | None = None) -> dict[str, Any]:
    """The OpenAPI request body a `Body(...)` dict parameter named `title` (with its `description`) published, so the
    contract and the MCP relays read the same shape after a route switches to a counted read (DEBT-055-b)."""
    schema: dict[str, Any] = {"type": "object", "additionalProperties": True, "title": title}
    if description:
        schema["description"] = description
    return {"requestBody": {"required": True, "content": {"application/json": {"schema": schema}}}}


#: The import route's OpenAPI request body, kept as `Body(...)` published it (a JSON object), so the MCP relays and
#: the contract read the same request shape after the route switched to a counted read.
JSON_OBJECT_BODY = object_body("Payload")

#: The weights upload's request body: the raw safetensors file.
OCTET_STREAM_BODY = {
    "requestBody": {
        "required": True,
        "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
    }
}

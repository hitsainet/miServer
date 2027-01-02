"""DEBT-055-b (closed 2026-12-28): the five other import routes count their body before parsing it, as the probe import
does since DEBT-055-a (`_bounded_body.read_counted_json`).

Each route was `Body(...)`: FastAPI read and parsed the WHOLE body before the route ran, so a size cap checked in the
route measured a document that had already been walked. Now each reads `request.stream()` with a running count and
refuses past its bound before `json.loads` sees a byte. Per route, a body four times the bound, sent chunked with no
`Content-Length`, is refused while counting: the parser is never called and the chunks pulled stop just past the bound.
Each route keeps its refusal's answer (circuits and clusters: `success: false`, `PAYLOAD_TOO_LARGE`; the others: 422
`VALIDATION_ERROR` with `details.code` `PAYLOAD_TOO_LARGE`), a small body is parsed once, a body that is not a JSON
object is a 422, and the published request body is the one `Body(...)` published (title and description).

Bounds: circuits `MAX_CIRCUIT_IMPORT_BYTES`, clusters `MAX_IMPORT_BYTES` (their constants); the J-Lens watchlist entry
`PROBE_MAX_IMPORT_BYTES` (the cap `import_entry` applies); the J-Lens profile and the steering profile
`PROBE_DEFINITION_MAX_BYTES` (the definition-document runtime setting, named in the refusal).
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import httpx
import pytest

from miserver.api.routes.management import _bounded_body
from miserver.api.routes.management import circuits as circuit_routes
from miserver.api.routes.management import clusters as cluster_routes
from miserver.core.config import settings
from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture

BOUND = 256 * 1024
#: The definition-document bound, set apart from BOUND so each route's own bound is the one pinned.
DEFINITION_BOUND = 2 * BOUND
CHUNK = 64 * 1024


@dataclass(frozen=True)
class Route:
    path: str
    #: True: the route answers its refusal as `ApiResponse.fail` (200, `success: false`), as it did before.
    soft: bool
    #: The setting the refusal names, or None.
    setting: str | None
    title: str
    description: str | None
    bound: int = BOUND


ROUTES = [
    Route("/api/circuits/import", True, None, "Payload", "circuit-definition/v1 JSON"),
    Route("/api/clusters/import", True, None, "Payload", "Definition or bundle JSON"),
    Route("/api/jlens/watchlists/import", False, None, "Payload", None),
    Route("/api/jlens/profiles/import", False, "PROBE_DEFINITION_MAX_BYTES", "Document", None, DEFINITION_BOUND),
    Route("/api/profiles/import", False, "PROBE_DEFINITION_MAX_BYTES", "Payload",
          "A flat profile (version \"1.0\", as the export writes it) or a miWorkbench "
          "`mistudio.steering-definition/v1` document (its `schema` envelope)", DEFINITION_BOUND),
]
IDS = [r.path for r in ROUTES]


@pytest.fixture
def parser_spy(monkeypatch, tmp_path):
    """Every route's bound set to BOUND, and the counted reader's parser recorded."""
    calls: list[int] = []
    monkeypatch.setattr(settings, "SAE_CACHE_DIR", str(tmp_path / "saes"))  # the profile routes' SAE service

    class Spy:
        @staticmethod
        def loads(raw):
            calls.append(len(raw))
            return json.loads(raw)

    monkeypatch.setattr(_bounded_body, "json", Spy)
    monkeypatch.setattr(circuit_routes, "MAX_CIRCUIT_IMPORT_BYTES", BOUND)
    monkeypatch.setattr(cluster_routes, "MAX_IMPORT_BYTES", BOUND)
    monkeypatch.setattr(settings, "PROBE_MAX_IMPORT_BYTES", BOUND)
    monkeypatch.setattr(settings, "PROBE_DEFINITION_MAX_BYTES", DEFINITION_BOUND)
    return calls


def _big() -> bytes:
    return json.dumps({"name": "big", "description": "x" * (4 * BOUND)}).encode()


async def _post_chunked(app, path: str, raw: bytes, pulled: dict) -> httpx.Response:
    async def body():
        for i in range(0, len(raw), CHUNK):
            pulled["n"] += 1
            yield raw[i:i + CHUNK]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as ac:
        return await ac.post(path, content=body(), headers={"content-type": "application/json"})


def _refusal(route: Route, response: httpx.Response) -> dict:
    """The refusal's error object, checked for the route's own answer shape."""
    if route.soft:
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["success"] is False and body["error"]["code"] == "PAYLOAD_TOO_LARGE", body
        return body["error"]
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["details"]["code"] == "PAYLOAD_TOO_LARGE", error
    return error


@pytest.mark.asyncio
@pytest.mark.parametrize("route", ROUTES, ids=IDS)
async def test_a_chunked_body_past_the_bound_is_refused_while_counting_never_parsed(client, parser_spy, route):  # noqa: F811
    pulled = {"n": 0}
    response = await _post_chunked(client.app, route.path, _big(), pulled)
    error = _refusal(route, response)
    assert parser_spy == [], f"{route.path} parsed a body past its bound"
    assert pulled["n"] <= route.bound // CHUNK + 2, pulled
    if not route.soft:
        assert error["details"]["max_bytes"] == route.bound, error
        assert error["details"].get("setting") == route.setting, error


@pytest.mark.parametrize("route", ROUTES, ids=IDS)
def test_a_declared_length_past_the_bound_is_refused_before_a_chunk(client, parser_spy, route):  # noqa: F811
    response = client.post(route.path, content=_big(), headers={"content-type": "application/json"})
    _refusal(route, response)
    assert parser_spy == []


@pytest.mark.asyncio
async def test_a_declared_length_past_the_bound_is_refused_before_the_first_chunk_is_pulled():
    """056 review r2 (D-B-cl survived): the route test above passes with the `Content-Length` check removed, because
    the running count refuses the same body a chunk later. Here the declared length is past the bound and the body
    itself is small: only the header check can refuse it, and the stream is never pulled."""
    from miserver.core.errors import ValidationError

    pulled: list[int] = []

    class _Request:
        def __init__(self, declared: int) -> None:
            self.headers = {"content-length": str(declared)}

        async def stream(self):
            pulled.append(1)
            yield b"{}"

    with pytest.raises(ValidationError) as refused:
        await _bounded_body.read_counted_json(_Request(BOUND + 1), BOUND, setting="PROBE_DEFINITION_MAX_BYTES")
    assert pulled == []
    assert (refused.value.details["bytes"], refused.value.details["bytes_read_at_least"]) == (BOUND + 1, 0)
    # The control: a declared length within the bound is read.
    assert await _bounded_body.read_counted_json(_Request(2), BOUND) == ({}, 2)
    assert pulled == [1]


@pytest.mark.parametrize("route", ROUTES, ids=IDS)
def test_a_small_body_is_parsed_once_and_judged_on_its_content(client, parser_spy, route):  # noqa: F811
    raw = json.dumps({"name": "small"}).encode()
    response = client.post(route.path, content=raw, headers={"content-type": "application/json"})
    assert parser_spy == [len(raw)], parser_spy
    text = response.text
    assert "PAYLOAD_TOO_LARGE" not in text, text


@pytest.mark.parametrize("route", ROUTES, ids=IDS)
def test_a_body_that_is_not_a_json_object_is_a_422(client, parser_spy, route):  # noqa: F811
    response = client.post(route.path, content=b"[1, 2]", headers={"content-type": "application/json"})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["code"] == "VALIDATION_ERROR", response.text


def test_each_published_request_body_is_the_one_body_published():
    from miserver.main import create_app

    paths = create_app().openapi()["paths"]
    for route in ROUTES:
        schema = {"type": "object", "additionalProperties": True, "title": route.title}
        if route.description:
            schema["description"] = route.description
        assert paths[route.path]["post"]["requestBody"] == {
            "required": True, "content": {"application/json": {"schema": schema}}}, route.path

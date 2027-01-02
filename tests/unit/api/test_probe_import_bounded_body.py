"""055 FTASKS 3.1 (FR-055.7a, DEBT-055-a fixed): the import body is counted before it is parsed. M17 (FTDD §10).

With no model and no override the pre-parse bound is the v1 cap, so a 3 MB body is refused `PAYLOAD_TOO_LARGE`
with the JSON parser never called: by its `Content-Length` before a chunk is read, and, sent chunked with no
length, at the chunk that passes the bound. The OpenAPI request body is the one `Body(...)` published.
"""

from __future__ import annotations

import json

import pytest

from miserver.api.routes.management import _bounded_body
from miserver.core.config import settings
from miserver.services import probe_head_ceiling as ceiling_module
from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.probe_fixtures import probe_definition

BIG = 3 * 1024 * 1024


@pytest.fixture
def parser_spy(monkeypatch):
    calls = []

    class Spy:
        @staticmethod
        def loads(raw):
            calls.append(len(raw))
            return json.loads(raw)

    monkeypatch.setattr(_bounded_body, "json", Spy)
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", None)
    monkeypatch.setattr(settings, "PROBE_DEFINITION_MAX_BYTES", settings.PROBE_MAX_IMPORT_BYTES)
    monkeypatch.setattr(ceiling_module, "_served", lambda: None)
    return calls


def _big_v1() -> bytes:
    doc = probe_definition(name="big")
    doc["description"] = "x" * BIG
    return json.dumps(doc).encode()


def test_a_3mb_body_is_refused_by_its_length_with_no_parse(client, parser_spy):  # noqa: F811
    response = client.post("/api/probes/import", content=_big_v1(), headers={"content-type": "application/json"})
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["details"]["code"] == "PAYLOAD_TOO_LARGE"
    assert error["details"]["max_bytes"] == settings.PROBE_MAX_IMPORT_BYTES
    assert parser_spy == []


@pytest.mark.asyncio
async def test_a_chunked_3mb_body_is_refused_while_counting_with_no_parse(client, parser_spy):  # noqa: F811
    import httpx

    raw = _big_v1()
    pulled = {"n": 0}

    async def body():
        for i in range(0, len(raw), 65536):
            pulled["n"] += 1
            yield raw[i:i + 65536]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://t") as ac:
        response = await ac.post("/api/probes/import", content=body(), headers={"content-type": "application/json"})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["details"]["code"] == "PAYLOAD_TOO_LARGE"
    assert parser_spy == []
    assert pulled["n"] <= settings.PROBE_MAX_IMPORT_BYTES // 65536 + 2


def test_a_normal_v1_import_is_parsed_once(client, parser_spy):  # noqa: F811
    response = client.post("/api/probes/import", json=probe_definition(name="small"))
    assert response.status_code == 200, response.text
    assert len(parser_spy) == 1


def test_the_published_request_body_is_unchanged():
    from miserver.main import create_app

    body = create_app().openapi()["paths"]["/api/probes/import"]["post"]["requestBody"]
    assert body == {"required": True, "content": {"application/json": {"schema": {
        "type": "object", "additionalProperties": True, "title": "Payload"}}}}


@pytest.mark.asyncio
async def test_a_declared_length_over_the_bound_reads_no_chunk(client, parser_spy):  # noqa: F811
    """Review 2026-12-27 (survivor b_cl): the `Content-Length` refusal happens before the first chunk is pulled."""
    import httpx

    raw = _big_v1()
    pulled = {"n": 0}

    async def body():
        for i in range(0, len(raw), 65536):
            pulled["n"] += 1
            yield raw[i:i + 65536]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://t") as ac:
        response = await ac.post("/api/probes/import", content=body(),
                                 headers={"content-type": "application/json", "content-length": str(len(raw))})
    assert response.status_code == 422, response.text
    assert response.json()["error"]["details"]["bytes_read_at_least"] == 0
    assert parser_spy == []


@pytest.mark.asyncio
async def test_a_body_over_the_definition_bound_is_refused_whatever_the_model_admits(client, parser_spy, monkeypatch):  # noqa: F811,E501
    """Review F2: with a served model admitting gigabytes and a head override of 1 GiB, a 5 MiB definition body sent
    with no length is refused against PROBE_DEFINITION_MAX_BYTES (4 MiB here) while counting: never parsed, never read
    whole (the chunks pulled stop just past the bound), and the refusal names the setting."""
    from types import SimpleNamespace

    import httpx

    bound = 4 * 1024 * 1024
    monkeypatch.setattr(settings, "PROBE_DEFINITION_MAX_BYTES", bound)
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 1024 * 1024 * 1024)
    monkeypatch.setattr(ceiling_module, "_served",
                        lambda: SimpleNamespace(model_id=None, model_name="x/y", parameter_bytes=16 * 1024 ** 3))
    doc = probe_definition(name="huge")
    doc["description"] = "x" * (5 * 1024 * 1024)
    raw = json.dumps(doc).encode()
    pulled = {"n": 0}

    async def body():
        for i in range(0, len(raw), 65536):
            pulled["n"] += 1
            yield raw[i:i + 65536]

    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=client.app), base_url="http://t") as ac:
        response = await ac.post("/api/probes/import", content=body(), headers={"content-type": "application/json"})
    assert response.status_code == 422, response.text
    details = response.json()["error"]["details"]
    assert details["code"] == "PAYLOAD_TOO_LARGE" and details["max_bytes"] == bound
    assert details["setting"] == "PROBE_DEFINITION_MAX_BYTES"
    assert parser_spy == []
    assert pulled["n"] <= bound // 65536 + 2

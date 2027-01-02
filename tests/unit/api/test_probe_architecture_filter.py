"""The probe type filter (operator request 2026-12-29): "Everywhere there are combined lists of linear and non-linear
probes, we need to add ways to filter between the types".

`GET /api/probes` (`miserver_list_probes`) takes `architecture` (`all`, `linear`, `nonlinear`, or one served type),
`hf_id` and `layer`; `GET /api/probes/events` (`miserver_probe_events`) takes `architecture`. Every list row carries
the head type as `architecture` (the suite's consumers, miDataworks and miAssist, filter on that name).

Each fixture probe differs from the others in the field under test, so a filter that is accepted and ignored returns
them all and the assertion goes red. `nonlinear` is read from the LIVE registry: a type registered at test time joins
it with no edit to the filter.
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sqlalchemy import update

from miserver.db.models.probe import Probe, ProbeEvent
from miserver.db.repositories.probe_repository import ProbeRepository
from miserver.ml import probe_architectures
from miserver.services.probe_service import ProbeService
from tests.support.probe_event_rows import event_row
from tests.unit.api.test_probe_event_filters import client  # noqa: F401 - fixture
from tests.unit.f28_fixtures import db  # noqa: F401 - fixture
from tests.unit.probe_fixtures import probe_definition

T = datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc)

#: name -> (architecture_type, hf_id, layer). Every pair differs in the type; model and layer vary independently.
ROWS = {
    "lin": ("linear", "org/a", 4),
    "mlp": ("mlp", "org/a", 6),
    "bar": ("barrier_mlp", "org/b", 4),
}


async def _seed(db, rows=ROWS):  # noqa: F811
    ids: dict[str, str] = {}
    async with db() as session:
        for name in rows:
            probe = await ProbeService(ProbeRepository(session)).import_definition(
                probe_definition(name=name), raw_bytes=1, on_conflict="fail", origin="file")
            ids[name] = probe.id
        await session.commit()
        for name, (arch, hf_id, layer) in rows.items():
            await session.execute(update(Probe).where(Probe.id == ids[name])
                                  .values(architecture_type=arch, hf_id=hf_id, layer=layer))
            session.add(ProbeEvent(**event_row(probe_id=ids[name], request_id="r", scored=True, score=0.5,
                                               threshold=1.0, verdict=False, rung=2, window="all", origin="live",
                                               created_at=T)))
        await session.commit()
    return ids


def _names(client, ids, route="/api/probes", **params):  # noqa: F811
    response = client.get(route, params=params)
    assert response.status_code == 200, response.text
    by_id = {v: k for k, v in ids.items()}
    key = "id" if route == "/api/probes" else "probe_id"
    return sorted(by_id[row[key]] for row in response.json()["data"])


@pytest.mark.parametrize("value, expected", [
    (None, ["bar", "lin", "mlp"]),
    ("all", ["bar", "lin", "mlp"]),
    ("linear", ["lin"]),
    ("nonlinear", ["bar", "mlp"]),
    ("mlp", ["mlp"]),
    ("barrier_mlp", ["bar"]),
])
async def test_the_list_filters_by_architecture(client, db, value, expected):  # noqa: F811
    ids = await _seed(db)
    params = {} if value is None else {"architecture": value}
    assert _names(client, ids, **params) == expected


async def test_every_list_row_carries_architecture(client, db):  # noqa: F811
    ids = await _seed(db)
    rows = {r["id"]: r for r in client.get("/api/probes").json()["data"]}
    for name, (arch, _hf, _layer) in ROWS.items():
        assert rows[ids[name]]["architecture"] == arch == rows[ids[name]]["architecture_type"]
    detail = client.get(f"/api/probes/{ids['mlp']}").json()["data"]
    assert detail["architecture"] == "mlp"


async def test_the_list_filters_by_model_and_layer(client, db):  # noqa: F811
    ids = await _seed(db)
    assert _names(client, ids, hf_id="org/a") == ["lin", "mlp"]
    assert _names(client, ids, layer=4) == ["bar", "lin"]
    # Filters compose: all of them narrow together.
    assert _names(client, ids, hf_id="org/a", layer=4, architecture="linear") == ["lin"]
    assert _names(client, ids, hf_id="org/b", architecture="linear") == []


async def test_the_filter_holds_across_pages(client, db):  # noqa: F811
    ids = await _seed(db)
    seen, cursor = [], None
    while True:
        params = {"architecture": "nonlinear", "limit": 1, **({"cursor": cursor} if cursor else {})}
        body = client.get("/api/probes", params=params).json()
        seen += [r["id"] for r in body["data"]]
        cursor = body["meta"]["next"]
        if not cursor:
            break
    assert sorted(seen) == sorted([ids["mlp"], ids["bar"]])


@pytest.mark.parametrize("route", ["/api/probes", "/api/probes/events"])
async def test_an_unknown_architecture_is_refused_with_the_accepted_list(client, db, route):  # noqa: F811
    await _seed(db)
    response = client.get(route, params={"architecture": "nonlinar"})
    assert response.status_code == 422, response.text
    error = response.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert error["details"]["field"] == "architecture"
    assert error["details"]["accepted"] == ["all", "linear", "nonlinear", "barrier_mlp", "mlp"]


@pytest.mark.parametrize("value, expected", [
    ("linear", ["lin"]),
    ("nonlinear", ["bar", "mlp"]),
    ("barrier_mlp", ["bar"]),
    ("all", ["bar", "lin", "mlp"]),
])
async def test_the_events_filter_by_architecture(client, db, value, expected):  # noqa: F811
    ids = await _seed(db)
    assert _names(client, ids, route="/api/probes/events", architecture=value) == expected


async def test_nonlinear_is_read_from_the_live_registry(client, db, monkeypatch):  # noqa: F811
    """A type registered at run time is nonlinear, accepted by name, and listed in the refusal: no hard-coded list."""
    rows = {**ROWS, "new": ("zz_test", "org/a", 4)}
    ids = await _seed(db, rows)
    monkeypatch.setitem(probe_architectures.CAPABILITIES, "zz_test",
                        probe_architectures.Capabilities(streamable=True, differentiable=False, steerable=False))
    assert probe_architectures.nonlinear_types() == ["barrier_mlp", "mlp", "zz_test"]
    assert _names(client, ids, architecture="nonlinear") == ["bar", "mlp", "new"]
    assert _names(client, ids, architecture="zz_test") == ["new"]
    assert _names(client, ids, route="/api/probes/events", architecture="nonlinear") == ["bar", "mlp", "new"]
    accepted = client.get("/api/probes", params={"architecture": "x"}).json()["error"]["details"]["accepted"]
    assert accepted == ["all", "linear", "nonlinear", "barrier_mlp", "mlp", "zz_test"]

# ruff: noqa: F811 - pytest fixtures imported from the S-1 late-bind file are redefined as arguments
"""Every API schema's SAE id limit is the column's, and the profile routes take a real Hub-derived id (train S-4).

The live check 3.3 (2026-11-29, 9:16–9:20 AM ET) re-pointed cluster `clp_c9f6e1fbb02e` from SAE X to SAE Y with
`PATCH /api/profiles/{id}`, and the route refused with FastAPI's own 422: `CreateProfileRequest.sae_id` and
`UpdateProfileRequest.sae_id` were capped at 50 characters while `profiles.sae_id` has been String(100) since
migration 009, like `saes.id` and `sae_attachments.sae_id`. Hub-derived ids are 56–64 characters
(`mistudio--sae-lfm2p5-1p2b-instruct-l12-jumprelu--layer_12` is 57). The S-3 and S3R-1 tests called
`profile_service.update_profile` directly, so the route's own schema was never in a test.

1. Every API model (schemas and route modules) with a field holding an SAE id: any length limit is the column's,
   read from the ORM; the request fields that are written to a column declare it.
2. Through the LIVE app (`create_app`, its own handlers): `POST` and `PATCH /api/profiles` take a 57- and a 64-character
   id and a 100-character one, store it, and refuse 101.
3. The S-3 edit-bind, through the routes, with real-length ids: a bound cluster re-pointed at another SAE by `PATCH`,
   and an unbound one bound by `PATCH` (S3R-1), record the bind and are judged at `POST /api/clusters/{id}/activate`
   (`422 VALIDATION_ERROR`, the bind's SAE named); an SAE with the definition's own weights serves.

Controls: record `0xcc/reviews/train_s4_2026-11-29.md`.
"""

from __future__ import annotations

import importlib
import inspect
import pkgutil

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import BaseModel

from miserver.services.profile_service import BOUND_SAE
from miserver.services.sae_service import AttachedSAEState
from tests.unit.services.test_cluster_late_bind_weights import (  # noqa: F401 - fixtures
    H_A,
    H_B,
    _attach,
    _definition,
    _import_unbound,
    _registry,
    sae_service,
    service,
)

#: Real ids of the shape the Hub-derived downloads take (57 and 64 characters).
SAE_X = "mistudio--sae-lfm2p5-1p2b-instruct-l12-jumprelu--layer_12"
SAE_Y = "mistudio--sae-lfm2p5-1p2b-instruct-l12-jumprelu-w16k-b--layer_12"
assert len(SAE_X) == 57 and len(SAE_Y) == 64 and SAE_X != SAE_Y


def _column_length() -> int:
    from miserver.db.models.profile import Profile
    from miserver.db.models.sae import SAE, SAEAttachment

    lengths = {SAE.__table__.c.id.type.length, SAEAttachment.__table__.c.sae_id.type.length,
               Profile.__table__.c.sae_id.type.length}
    assert len(lengths) == 1, f"the SAE id columns disagree among themselves: {lengths}"
    return lengths.pop()


# ----------------------------------------------------------------------------- 1. every schema


def _api_models() -> list[type[BaseModel]]:
    import miserver.api.routes as routes
    import miserver.api.schemas as schemas

    found: dict[str, type[BaseModel]] = {}
    for package in (schemas, routes):
        for info in pkgutil.walk_packages(package.__path__, package.__name__ + "."):
            module = importlib.import_module(info.name)
            for _, obj in inspect.getmembers(module, inspect.isclass):
                if issubclass(obj, BaseModel) and obj.__module__ == module.__name__:
                    found[f"{obj.__module__}.{obj.__qualname__}"] = obj
    return list(found.values())


def _sae_id_fields() -> dict[str, int | None]:
    """`{"<module>.<Model>.<field>": max_length or None}` for every field holding an SAE id."""
    out: dict[str, int | None] = {}
    for model in _api_models():
        for name, field in model.model_fields.items():
            if name == "sae_id" or name.endswith("_sae_id"):
                limits = [m.max_length for m in field.metadata if hasattr(m, "max_length")]
                out[f"{model.__module__}.{model.__qualname__}.{name}"] = limits[0] if limits else None
    return out


#: Request fields whose value is written to an SAE id column, so they must state the column's limit.
WRITTEN = {
    "miserver.api.schemas.profile.CreateProfileRequest.sae_id",
    "miserver.api.schemas.profile.UpdateProfileRequest.sae_id",
    "miserver.api.schemas.sae.AttachSetItem.sae_id",
    "miserver.api.schemas.openai.InlineSteering.sae_id",
    "miserver.api.routes.management.profiles.ProfileImportRequest.sae_id",
}


def test_every_sae_id_limit_in_the_api_schemas_is_the_columns():
    column = _column_length()
    fields = _sae_id_fields()
    # Not vacuous: the walk reaches profiles, clusters, circuits and SAE schemas.
    for expected in WRITTEN | {"miserver.api.schemas.cluster.DefinitionSAERef.mistudio_sae_id",
                               "miserver.api.schemas.circuit.CircuitMember.sae_id"}:
        assert expected in fields, f"the walk no longer finds {expected}: {sorted(fields)[:20]}"
    wrong = {name: limit for name, limit in fields.items() if limit is not None and limit != column}
    assert not wrong, f"SAE id limits other than the column's {column}: {wrong}"
    missing = {name for name in WRITTEN if fields[name] != column}
    assert not missing, f"request fields written to an SAE id column without its limit {column}: {missing}"


def test_the_sae_routes_path_parameter_is_the_columns_length():
    from miserver.main import create_app

    column = _column_length()
    spec = create_app().openapi()
    limits = {
        (path, method): param["schema"].get("maxLength")
        for path, item in spec["paths"].items() if "{sae_id}" in path
        for method, op in item.items() if isinstance(op, dict)
        for param in op.get("parameters", []) if param.get("name") == "sae_id"
    }
    assert limits, "no route takes an {sae_id} path parameter any more"
    assert set(limits.values()) == {column}, limits


# ----------------------------------------------------------------------------- 2. the profile routes


@pytest.fixture
def app(test_session, sae_service):
    """The live app with the test database and the S-1 files' SAE service double (no lifespan: ASGI transport)."""
    from miserver.api.dependencies import get_db, get_sae_service
    from miserver.main import create_app

    application = create_app()

    async def _db():
        yield test_session

    application.dependency_overrides[get_db] = _db
    application.dependency_overrides[get_sae_service] = lambda: sae_service
    return application


@pytest.fixture
async def client(app):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as http:
        yield http


@pytest.mark.parametrize("sae_id", [SAE_X, SAE_Y, "s" * 100], ids=["57", "64", "100"])
async def test_create_and_patch_take_a_real_length_sae_id(client, sae_id):
    created = await client.post("/api/profiles", json={"name": f"p{len(sae_id)}", "sae_id": SAE_X, "layer": 12})
    assert created.status_code == 200 and created.json()["success"] is True, created.text
    profile_id = created.json()["data"]["id"]
    assert created.json()["data"]["sae_id"] == SAE_X

    patched = await client.patch(f"/api/profiles/{profile_id}", json={"sae_id": sae_id})
    assert patched.status_code == 200, patched.text
    assert patched.json()["data"]["sae_id"] == sae_id
    read = await client.get(f"/api/profiles/{profile_id}")
    assert read.json()["data"]["sae_id"] == sae_id


async def test_an_id_longer_than_the_column_is_refused_by_both_routes(client):
    too_long = "s" * (_column_length() + 1)
    created = await client.post("/api/profiles", json={"name": "p", "sae_id": too_long})
    assert created.status_code == 422, created.text
    ok = await client.post("/api/profiles", json={"name": "q"})
    patched = await client.patch(f"/api/profiles/{ok.json()['data']['id']}", json={"sae_id": too_long})
    assert patched.status_code == 422, patched.text


def _model_id_column_length() -> int:
    from miserver.db.models.profile import Profile

    return Profile.__table__.c.model_id.type.length


@pytest.mark.parametrize("field", ["model_id", "sae_id"])
async def test_the_import_route_takes_its_columns_lengths_and_refuses_longer(client, field):
    """Review of trains CL and S-4 (2026-11-29), survivor P1: `ProfileImportRequest.model_id`'s limit (d33b6749) was
    in no test, because the walk reads SAE id fields only. Both fields are written to `profiles` String(100) columns,
    so through the live route: the column's length is stored and read back, one more is refused before any write."""
    limit = _model_id_column_length() if field == "model_id" else _column_length()
    fits = await client.post("/api/profiles/import", json={"name": f"fits-{field}", field: "m" * limit})
    assert fits.status_code == 200 and fits.json()["success"] is True, fits.text
    assert fits.json()["data"][field] == "m" * limit
    longer = await client.post("/api/profiles/import", json={"name": f"long-{field}", field: "m" * (limit + 1)})
    assert longer.status_code == 422, longer.text
    listed = await client.get("/api/profiles")
    assert f"long-{field}" not in listed.text, "a refused import was written"


# ----------------------------------------------------------------------------- 3. the edit-bind, through the routes


def _attach_only(digest, sae_id: str):
    """Detach everything at the definition's layer, then attach `sae_id` there with weights `digest` (same shape)."""
    definition = _definition(H_A)
    AttachedSAEState().clear(layer=int(definition.sae.layer))
    return _attach(definition, digest, sae_id=sae_id)


async def _import_bound_to_x(service) -> str:
    _attach_only(H_A, SAE_X)
    item = await service.import_definition(_definition(H_A))
    assert item.status == "imported", item
    row = await service.repository.get(item.profile_id)
    assert row.sae_id == SAE_X and row.cluster_meta[BOUND_SAE] == {"sae_id": SAE_X, "weights_sha256": H_A}
    return item.profile_id


async def test_a_bound_cluster_re_pointed_by_patch_is_judged_at_activation(client, service, sae_service):
    """The live check 3.3's sequence: bound to X, Y attached, `PATCH sae_id=Y`, activate: refused, X named."""
    profile_id = await _import_bound_to_x(service)
    _attach_only(H_B, SAE_Y)

    patched = await client.patch(f"/api/profiles/{profile_id}", json={"sae_id": SAE_Y})
    assert patched.status_code == 200, patched.text
    row = await service.repository.get(profile_id)
    assert row.sae_id == SAE_Y
    assert row.cluster_meta[BOUND_SAE] == {"sae_id": SAE_X, "weights_sha256": H_A}, "the bind's record was lost"

    refused = await client.post(f"/api/clusters/{profile_id}/activate")
    assert refused.status_code == 422, refused.text
    error = refused.json()["error"]
    assert error["code"] == "VALIDATION_ERROR"
    assert {k: error["details"][k] for k in ("declared_weights_sha256", "attached_weights_sha256", "attached_sae_id",
                                              "import_sae_id", "import_weights_sha256")} == {
        "declared_weights_sha256": H_A, "attached_weights_sha256": H_B, "attached_sae_id": SAE_Y,
        "import_sae_id": SAE_X, "import_weights_sha256": H_A}
    sae_service.steer_entry.assert_not_called()
    assert (await service.repository.get(profile_id)).is_active is False


async def test_an_unbound_cluster_bound_by_patch_records_the_edit_and_is_judged(client, service, sae_service):
    """S3R-1 through the route: the edit compares nothing, so it records "bound by an edit" and the serve is judged."""
    profile_id = await _import_unbound(service, H_A)
    _attach_only(H_B, SAE_Y)

    patched = await client.patch(f"/api/profiles/{profile_id}", json={"sae_id": SAE_Y})
    assert patched.status_code == 200, patched.text
    row = await service.repository.get(profile_id)
    assert row.sae_id == SAE_Y and row.cluster_meta[BOUND_SAE] == {"sae_id": None, "weights_sha256": None}

    refused = await client.post(f"/api/clusters/{profile_id}/activate")
    assert refused.status_code == 422, refused.text
    details = refused.json()["error"]["details"]
    assert details["import_sae_id"] is None and details["attached_sae_id"] == SAE_Y
    assert "by an edit" in refused.json()["error"]["message"]
    sae_service.steer_entry.assert_not_called()


async def test_a_re_point_to_an_sae_with_the_definitions_weights_serves(client, service, sae_service):
    """The positive control: the same edit to an SAE whose file is the definition's activates."""
    profile_id = await _import_bound_to_x(service)
    _attach_only(H_A, SAE_Y)
    assert (await client.patch(f"/api/profiles/{profile_id}", json={"sae_id": SAE_Y})).status_code == 200
    activated = await client.post(f"/api/clusters/{profile_id}/activate")
    assert activated.status_code == 200 and activated.json()["success"] is True, activated.text
    assert sae_service.steer_entry.call_count == 1
    assert sae_service.steer_entry.call_args.args[0].sae_id == SAE_Y

"""ENH-018 049 (FTDD 5, 10.4): the SAE answer and the compatibility answer carry the encode rule miServer serves.

`GET /api/saes`, `GET /api/saes/{id}` and `GET /api/saes/{id}/compatibility` answer `encode` (rule, activation,
normalisation, centring and its source, hook) for a served SAE and `encode_refusal` (`SAE_ENCODE_UNSUPPORTED` and its
reason) for a refused one, read through the REAL loader from the files a download leaves. The SAE page shows them;
`miserver_list_saes` and `miserver_sae` relay the same answers.
"""

from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from miserver.api.dependencies import get_sae_service
from miserver.api.exception_handlers import miserver_error_handler
from miserver.api.routes.management.saes import router
from miserver.core.errors import MiServerError
from miserver.db.models.sae import SAEStatus
from tests.unit.ml.test_sae_encode_refusals import DOC, REFUSALS, real_loader_service
from tests.unit.sae_encode_fixtures import write_sae_dir

SERVED = next(c for c in DOC["cases"] if c["id"] == "jumprelu_cnr")
REFUSED = REFUSALS["threshold_missing"]


def _row(cache_path: str) -> SimpleNamespace:
    now = datetime(2026, 12, 18, tzinfo=timezone.utc)
    return SimpleNamespace(
        id="case-sae", repository_id="org/sae", revision="main", name="case", format="saelens", d_in=8, d_sae=16,
        trained_on=None, trained_layer=None, width=None, average_l0=None, file_size_bytes=1024,
        status=SAEStatus.CACHED, error_message=None, created_at=now, updated_at=now, cache_path=cache_path,
    )


async def _answers(case: dict, tmp_path) -> dict[str, dict]:
    sae_dir = write_sae_dir(tmp_path / case["id"], case)
    with real_loader_service(sae_dir) as (svc, _):
        row = _row(str(sae_dir))
        svc.get_sae = AsyncMock(return_value=row)
        svc.list_saes = AsyncMock(return_value=[row])
        app = FastAPI()
        app.include_router(router)
        app.add_exception_handler(MiServerError, miserver_error_handler)
        app.dependency_overrides[get_sae_service] = lambda: svc
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            out = {}
            for name, url in (("list", "/api/saes"), ("get", "/api/saes/case-sae"),
                              ("compat", "/api/saes/case-sae/compatibility?layer=0")):
                r = await client.get(url)
                assert r.status_code == 200, r.text
                out[name] = r.json()["data"]
    out["list"] = out["list"]["saes"][0]
    return out


@pytest.mark.asyncio
async def test_a_served_sae_answers_its_encode_rule_on_every_route(tmp_path):
    answers = await _answers(SERVED, tmp_path)
    for name, body in answers.items():
        enc = body["encode"]
        assert enc is not None, name
        assert enc["activation"] == "jumprelu"
        assert enc["normalization"] == "rescale"
        assert isinstance(enc["centring"], bool) and enc["centring_source"]
        assert body["encode_refusal"] is None, name


@pytest.mark.asyncio
async def test_a_refused_sae_answers_the_code_and_reason_on_every_route(tmp_path):
    answers = await _answers(REFUSED, tmp_path)
    for name, body in answers.items():
        assert body["encode"] is None, name
        assert body["encode_refusal"]["code"] == "SAE_ENCODE_UNSUPPORTED", name
        assert body["encode_refusal"]["reason"] == "threshold_missing", name
    assert answers["compat"]["compatible"] is False


def test_an_sae_not_cached_has_no_encode_facts():
    from miserver.services.sae_service import SAEService

    row = _row("/nowhere")
    row.status = SAEStatus.DOWNLOADING
    assert SAEService.encode_facts(SimpleNamespace(), row) == (None, None)


@pytest.mark.asyncio
async def test_compatibility_names_a_layer_refusal_the_sae_answer_cannot(tmp_path):
    """The encode rule is served, but `hook_resid_pre` at 3 is block 2's output: at layer 0 compatibility refuses
    `hook_layer_mismatch` while the layer-free SAE answer still shows the rule."""
    import copy

    case = copy.deepcopy(SERVED)
    case["cfg"].update({"hook_name": "blocks.3.hook_resid_pre", "hook_layer": 3})
    answers = await _answers(case, tmp_path)
    assert answers["get"]["encode"]["hook_kind"] == "resid_pre"
    assert answers["compat"]["encode_refusal"]["reason"] == "hook_layer_mismatch"
    assert answers["compat"]["compatible"] is False


def test_an_npz_sae_answers_the_encode_facts_the_loader_serves(tmp_path):
    """049-C review F7: for a Gemma-Scope `.npz` download, the encode facts the answers carry equal the encode params
    of the SAE the loader actually serves (the check runs `from_npz_only`, the load reads the tensors)."""
    from miserver.ml.sae_loader import SAELoader
    from miserver.services.sae_service import SAEService

    import copy

    # Gemma-Scope's own cfg names no architecture: only an `.npz` download with a threshold tensor reads as JumpReLU
    # (a safetensors one is refused `architecture_unknown`), so this case exercises the npz-only rule on both sides.
    case = copy.deepcopy(next(c for c in DOC["cases"] if c["id"] == "gemma_scope_style"))
    case["cfg"].pop("architecture")
    sae_dir = write_sae_dir(tmp_path / "npz", case, fmt="npz")
    assert (sae_dir / "params.npz").is_file() and not list(sae_dir.glob("*.safetensors"))
    svc = SAEService.__new__(SAEService)
    svc._loader = SAELoader()
    encode, refusal = svc.encode_facts(_row(str(sae_dir)))
    served = SAELoader().load(sae_dir, device="cpu")
    assert refusal is None and encode is not None
    assert encode == served.encode_params.describe()
    assert encode["activation"] == "jumprelu"

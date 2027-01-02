"""The arm / parity / hub routes, exercised through the LIVE app.

⚠ These routes did not exist until 2026-09-27. The arming service, the identity gate, the parity
engine and the k-sparse slice were all built, unit-tested and unreachable — see
`test_probe_route_surface.py` for how a passing subset assertion hid that.

What is asserted here is not "the route returns 200". It is that a REFUSAL reaches the caller
saying which gate refused, because the entire value of the four gates is in what they refuse:

* a probe fitted on another model,
* a probe below rung 2 that nobody has acknowledged,
* a build that does not reproduce miWorkbench's recorded scores,
* and the case where nothing is loaded at all.

An arm route that swallowed any of these into a 500 would leave an operator unable to tell "wrong
model" from "server broken".
"""

from contextlib import asynccontextmanager
from unittest.mock import AsyncMock, MagicMock

import pytest
import torch
from fastapi.testclient import TestClient

from miserver.core.errors import (
    ProbeLimitError,
    ProbeModelMismatchError,
    ProbeParityFailedError,
    UnvalidatedProbeError,
)
from miserver.main import create_app


def _probe_row(**over):
    """A real `Probe` row (unsaved), every column set as the database would hold it.

    044 (fake finding F-A1): this was a MagicMock, which answers EVERY attribute, so the summary the
    route sends carried `n_layers: []` and other values no stored row can hold; the answer validator
    refused them. A stand-in must never be more forgiving than the thing it stands in for.
    """
    from datetime import datetime, timezone

    from miserver.db.models.probe import Probe

    values = {}
    for column in Probe.__table__.columns:
        default = column.default.arg if column.default is not None else None
        values[column.key] = None if callable(default) else default
    created = datetime(2026, 9, 27, tzinfo=timezone.utc)
    values.update(
        id="pr_1", name="high-stakes", hf_id="LiquidAI/LFM2.5-1.2B-Instruct", d_model=2048,
        n_layers=16, layer=11, rule="mean", scope="all", basis="residual", streamable=True,
        threshold=1.07, target_fpr=0.01, rung=2, armed=False, paused_reason=None, parity=None,
        created_at=created, updated_at=created,
        definition={"test_vectors": {"tolerance": 1e-3, "vectors": []}},
    )
    values.update({k: v for k, v in over.items()})
    return Probe(**values)


def _parity_report(*, passed: bool):
    """A REAL `ParityReport`, as `ProbeParityEngine.run` returns one (044, fake finding F-A3: the
    stand-in returned two of its keys, a shape the real report never has)."""
    from miserver.services.probe_parity import ParityReport, VectorResult, dtype_comparison

    vector = VectorResult(index=0, max_abs_diff=0.01 if passed else 3.2,
                          combined_diff=0.001 if passed else 2.0, n_tokens=8)
    return ParityReport(
        tolerance=1e-3, vectors=[vector], dtype=dtype_comparison({}, "bfloat16"),
        model={"hf_id": "LiquidAI/LFM2.5-1.2B-Instruct", "revision": None, "dtype": "bfloat16",
               "quantization": None,
               "served_weights": {"name": "LFM2.5-1.2B-Instruct", "origin": "model",
                                  "commits_since_load": 0, "differs_from_base": False}},
        checked_at="2026-09-27T00:00:00+00:00",
    )


def _client(*, probe=None, arm_side_effect=None, identity_side_effect=None):
    from miserver.api.dependencies import (
        get_probe_arming_service,
        get_probe_hub_service,
        get_probe_repository,
        get_probe_service,
    )

    repo = MagicMock()
    repo.get = AsyncMock(return_value=probe)
    repo.update = AsyncMock()

    arming = MagicMock()
    # ⚠ A REAL `ArmedProbe`, not a MagicMock. A MagicMock answers every attribute, so the route
    # reading `armed.basis` — a field `ArmedProbe` does not have — passed here and raised
    # AttributeError in production, AFTER the probe was already armed and hooked. The operator
    # saw INTERNAL_ERROR for an operation that had fully succeeded.
    #
    # This file's own `RecordingClient` note in test_reachability.py states the rule: a stand-in
    # must never be more forgiving than the thing it stands in for.
    from miserver.ml.probe_head import ProbeHead
    from miserver.services.probe_runtime import ArmedProbe

    armed = ArmedProbe(
        probe_id="pr_1",
        name="high-stakes",
        head=ProbeHead(weight=torch.randn(4)),
        rule="mean",
        scope="all",
        layer=11,
        rung=2,
        rung_language="detects on unseen tasks",
    )
    arming.arm = AsyncMock(side_effect=arm_side_effect, return_value=armed)
    arming.disarm = AsyncMock(return_value=True)

    hub = MagicMock()
    # 044 (fake finding F-A2): the real shapes (`cluster_hub_service`: `HubRepoInfo` rows and
    # `HubDefinitionRef` rows, whose key is `file`, not `filename`).
    hub.search = AsyncMock(return_value=[{
        "repo_id": "mistudio/probes", "likes": 0, "downloads": 0,
        "last_modified": "2026-09-27T00:00:00+00:00", "tags": []}])
    hub.list_definitions = AsyncMock(return_value=[
        {"file": "a.probe.json", "name": None, "member_count": None, "base_model": None}])
    hub.fetch_definition = AsyncMock(return_value=(MagicMock(), {"kind": "x"}, {"repo": "r"}))

    service = MagicMock()
    service.import_definition = AsyncMock(return_value=probe or _probe_row())

    app = create_app()
    app.dependency_overrides[get_probe_repository] = lambda: repo
    app.dependency_overrides[get_probe_arming_service] = lambda: arming
    app.dependency_overrides[get_probe_hub_service] = lambda: hub
    app.dependency_overrides[get_probe_service] = lambda: service
    return TestClient(app, raise_server_exceptions=False), repo, arming, hub, service


@pytest.fixture
def patched_bridge(monkeypatch):
    """A loaded model, without one.

    ⚠ Patched on the ROUTE MODULE's name, not the bridge's. `probes.py` does
    `from ...probe_arm_bridge import loaded_identity`, which binds the function into that module at
    import; patching the bridge's attribute would leave the route calling the original — a
    monkeypatch that silently does nothing, which this estate has shipped twice.
    """
    import miserver.api.routes.management.probes as routes
    from miserver.services.probe_identity import LoadedIdentity

    identity = LoadedIdentity(
        hf_id="LiquidAI/LFM2.5-1.2B-Instruct", d_model=2048, n_layers=16, chat_template="x"
    )
    model, tokenizer = MagicMock(), MagicMock()
    monkeypatch.setattr(
        routes, "loaded_identity", AsyncMock(return_value=(identity, model, tokenizer))
    )
    monkeypatch.setattr(routes, "build_parity_forward", lambda *_a, **_k: (lambda *a, **k: None))
    monkeypatch.setattr(routes, "build_probe_encoder", AsyncMock(return_value=None))
    return identity


class TestArming:
    def test_a_missing_probe_is_404_not_500(self, patched_bridge):
        client, *_ = _client(probe=None)
        response = client.post("/api/probes/pr_missing/arm", json={})
        assert response.status_code == 404

    def test_arming_passes_the_operator_acknowledgement_through(self, patched_bridge):
        probe = _probe_row(rung=1)
        client, _repo, arming, *_ = _client(probe=probe)
        response = client.post(
            "/api/probes/pr_1/arm",
            json={"acknowledge_below_rung2": True, "reason": "triage only"},
        )
        assert response.status_code == 200
        # ⚠ The PAYLOAD, not just that it was called. A call sending False would satisfy a
        # was-called assertion and leave the acknowledgement impossible to give.
        kwargs = arming.arm.await_args.kwargs
        assert kwargs["acknowledge_below_rung2"] is True
        assert kwargs["reason"] == "triage only"
        assert kwargs["loaded"] is patched_bridge

    def test_the_window_choice_REACHES_the_arming_service(self, patched_bridge):
        """⚠ REACHABILITY, NOT SHAPE. `ProbeArmRequest` gaining a field proves nothing; the
        question is whether the route hands it on. A body field that parses and is then dropped
        is the defect this estate keeps shipping — a whole MCP tool surface was once fully
        implemented, unit-tested and documented while never registered, and every test passed by
        importing the module directly.

        MUTATION CONTROL: delete `windows=request.windows` from the route -> this goes red.
        """
        client, _repo, arming, *_ = _client(probe=_probe_row())
        response = client.post(
            "/api/probes/pr_1/arm", json={"windows": ["prompt", "response"]}
        )
        assert response.status_code == 200
        assert arming.arm.await_args.kwargs["windows"] == ["prompt", "response"]

    def test_saying_nothing_about_windows_sends_None_not_an_empty_list(self, patched_bridge):
        """⚠ `None` AND `[]` MEAN DIFFERENT THINGS. Null is "the default set — all three"; an
        explicit empty list is "the probe's own scope alone". A route that normalised the absent
        case to `[]` would silently arm every probe on one window, and nothing would look wrong.
        """
        client, _repo, arming, *_ = _client(probe=_probe_row())
        client.post("/api/probes/pr_1/arm", json={})
        assert arming.arm.await_args.kwargs["windows"] is None

    def test_an_explicit_empty_list_survives_as_an_empty_list(self, patched_bridge):
        client, _repo, arming, *_ = _client(probe=_probe_row())
        client.post("/api/probes/pr_1/arm", json={"windows": []})
        assert arming.arm.await_args.kwargs["windows"] == []

    def test_the_default_is_NOT_acknowledged(self, patched_bridge):
        """An omitted field must not read as consent."""
        client, _repo, arming, *_ = _client(probe=_probe_row(rung=1))
        client.post("/api/probes/pr_1/arm", json={})
        assert arming.arm.await_args.kwargs["acknowledge_below_rung2"] is False

    @pytest.mark.parametrize(
        ("error", "code"),
        [
            (ProbeModelMismatchError("wrong model", details={"mismatches": ["hf_id"]}),
             "PROBE_MODEL_MISMATCH"),
            (UnvalidatedProbeError("rung 1", details={"rung": 1}), "UNVALIDATED_PROBE"),
            (ProbeParityFailedError("does not reproduce", details={"max_abs_diff": 3.2}),
             "PROBE_PARITY_FAILED"),
            (ProbeLimitError("8 already armed", details={"max_armed": 8}), "PROBE_LIMIT"),
        ],
    )
    def test_every_gate_refuses_by_NAME(self, patched_bridge, error, code):
        """Each refusal names its own gate. A generic 500 would make them indistinguishable.

        ⚠ Asserted on `error.code`, not `code in str(body)`. A substring match over the whole
        response passes when the code happens to appear in a traceback or a message — the
        "satisfied by the wrong occurrence" trap this estate has now hit in six arcs.
        """
        client, *_ = _client(probe=_probe_row(), arm_side_effect=error)
        response = client.post("/api/probes/pr_1/arm", json={})
        body = response.json()
        assert body["success"] is False
        assert body["error"]["code"] == code
        assert response.status_code == error.status_code

    def test_nothing_loaded_is_a_refusal_not_a_crash(self, monkeypatch):
        import miserver.api.routes.management.probes as routes
        from miserver.core.errors import ProbeNoModelLoadedError

        monkeypatch.setattr(
            routes,
            "loaded_identity",
            AsyncMock(side_effect=ProbeNoModelLoadedError("no model is loaded")),
        )
        client, *_ = _client(probe=_probe_row())
        response = client.post("/api/probes/pr_1/arm", json={})
        assert response.json()["error"]["code"] == "PROBE_NO_MODEL_LOADED"


class TestOnDemandParity:
    def test_parity_can_be_checked_without_arming(self, patched_bridge, monkeypatch):
        import miserver.api.routes.management.probes as routes

        report = _parity_report(passed=True)
        engine = MagicMock()
        engine.run.return_value = report
        monkeypatch.setattr(routes, "armed_probe_from_row", lambda *_a, **_k: MagicMock())
        monkeypatch.setattr(
            "miserver.services.probe_parity.ProbeParityEngine", lambda *_a, **_k: engine
        )
        client, _repo, arming, *_ = _client(probe=_probe_row())
        response = client.post("/api/probes/pr_1/parity", json={})
        assert response.status_code == 200
        assert response.json()["data"]["passed"] is True
        # ⚠ Checking parity must NOT arm. A route that armed as a side effect of a check would put
        # a probe on live traffic that nobody asked to arm.
        arming.arm.assert_not_awaited()
        # And it must not flip the ROW either. `arm.assert_not_awaited()` alone survived a mutation
        # that passed `armed=True` to `repository.update`: the row would then be listed as armed and
        # counted against PROBE_MAX_ARMED while no hook was ever installed — a probe reporting
        # nothing, with no `paused_reason` to say why.
        assert "armed" not in _repo.update.await_args.kwargs

    def test_parity_builds_the_head_from_its_verified_tensors(self, patched_bridge, monkeypatch):
        """055 seam: the on-demand parity route verifies the head's file once and builds the head from those
        tensors (an awaiting or changed file refuses before the forward)."""
        import miserver.api.routes.management.probes as routes

        engine = MagicMock()
        engine.run.return_value = _parity_report(passed=True)
        sentinel = object()
        verified = AsyncMock(return_value=sentinel)
        seen: list = []
        monkeypatch.setattr(routes, "verified_head_tensors", verified)
        monkeypatch.setattr(routes, "armed_probe_from_row",
                            lambda *_a, **k: (seen.append(k.get("tensors", "absent")), MagicMock())[1])
        monkeypatch.setattr("miserver.services.probe_parity.ProbeParityEngine", lambda *_a, **_k: engine)
        client, *_ = _client(probe=_probe_row())
        assert client.post("/api/probes/pr_1/parity", json={}).status_code == 200
        assert verified.await_count == 1
        assert seen == [sentinel]

    def test_the_report_is_stored_so_the_operator_can_see_it_later(
        self, patched_bridge, monkeypatch
    ):
        import miserver.api.routes.management.probes as routes

        report = _parity_report(passed=False)
        monkeypatch.setattr(routes, "armed_probe_from_row", lambda *_a, **_k: MagicMock())
        monkeypatch.setattr(
            "miserver.services.probe_parity.ProbeParityEngine",
            lambda *_a, **_k: MagicMock(run=MagicMock(return_value=report)),
        )
        probe = _probe_row()
        client, repo, *_ = _client(probe=probe)
        client.post("/api/probes/pr_1/parity", json={})
        stored = repo.update.await_args.kwargs["parity"]
        # 056 (FR-056.5 gate 8): the stored verdict also names the base epoch it was measured at.
        from miserver.services.resident_identity import base_epoch

        assert stored == {**report.as_details(), "base_epoch": base_epoch()}
        assert stored["passed"] is False and stored["max_abs_diff"] == 3.2


    def test_the_stored_epoch_is_the_one_the_forward_ran_at(self, patched_bridge, monkeypatch):
        """056 review r2 (R2-3): the base epoch is read in the forward's slot. A base replaced after the slot is
        released (here: the executor advances the epoch once the forward returns) leaves the stored epoch behind the
        current one, so gate 8 asks for the check again; read after the slot, the old weights' verdict wore the new
        epoch and gate 8 accepted it."""
        import miserver.api.routes.management.probes as routes
        from miserver.services import resident_identity
        from miserver.services.inference_service import InferenceService

        report = _parity_report(passed=True)
        monkeypatch.setattr(routes, "armed_probe_from_row", lambda *_a, **_k: MagicMock())
        monkeypatch.setattr("miserver.services.probe_parity.ProbeParityEngine",
                            lambda *_a, **_k: MagicMock(run=MagicMock(return_value=report)))

        async def replaced_after_the_forward(_self, fn):
            out = fn()
            resident_identity.advance_base_epoch("test_replaced_after_the_forward")
            return out

        monkeypatch.setattr(InferenceService, "run_model_work", replaced_after_the_forward)
        before = resident_identity.base_epoch()
        client, repo, *_ = _client(probe=_probe_row())
        assert client.post("/api/probes/pr_1/parity", json={}).status_code == 200
        assert repo.update.await_args.kwargs["parity"]["base_epoch"] == before
        assert resident_identity.base_epoch() > before

    def test_the_steer_parity_is_run_stored_and_answered(self, patched_bridge, monkeypatch):
        """056 amendment 2026-12-28: the parity route also runs a steerable barrier's steer-parity cases
        (`barrier_steer_parity.check`, through `stamp`) once, for this probe, on the served model in the model slot;
        the stored record and the answer both carry it."""
        import miserver.api.routes.management.probes as routes
        from miserver.services import barrier_steer_parity

        report = _parity_report(passed=True)
        monkeypatch.setattr(routes, "armed_probe_from_row", lambda *_a, **_k: MagicMock())
        monkeypatch.setattr("miserver.services.probe_parity.ProbeParityEngine",
                            lambda *_a, **_k: MagicMock(run=MagicMock(return_value=report)))
        steer = {"passed": True, "reason": None, "error": None, "rule": "mi.barrier-steer/1", "sha256": "c" * 64,
                 "cases": 8, "steered": 5, "mismatched": [], "max_abs_err": 2.0e-7, "worst_case": 3, "rtol": 1e-5,
                 "atol": 1e-6, "alpha": 0.1, "kappa": 100.0, "delta": 0.0, "merge_rule": "lse", "qp_iters": 200,
                 "device": "cpu", "device_note": None}
        calls = []

        async def check(probe, *, model, executor):
            calls.append((probe, model, executor))
            return steer

        monkeypatch.setattr(barrier_steer_parity, "check", check)
        probe = _probe_row()
        client, repo, *_ = _client(probe=probe)
        response = client.post("/api/probes/pr_1/parity", json={})
        assert response.status_code == 200, response.text
        stored = repo.update.await_args.kwargs["parity"]
        assert stored["steer_parity"] == steer == response.json()["data"]["steer_parity"]
        assert len(calls) == 1 and calls[0][0] is probe and callable(calls[0][2])


class TestHubRoutes:
    def test_search_reaches_the_hub_service(self):
        client, _repo, _arming, hub, _service = _client()
        response = client.get("/api/probes/hub/search?q=stakes&limit=5")
        assert response.status_code == 200
        assert hub.search.await_args.kwargs == {
            "query": "stakes",
            "base_model": None,
            "limit": 5,
        }

    def test_a_repo_id_with_a_slash_survives_the_path(self):
        """`{repo_id:path}` exists so `org/name` is one parameter, not two segments."""
        client, _repo, _arming, hub, _service = _client()
        response = client.get("/api/probes/hub/mistudio/probes-lfm2/definitions")
        assert response.status_code == 200
        assert hub.list_definitions.await_args.args[0] == "mistudio/probes-lfm2"

    def test_a_hub_import_is_recorded_as_origin_hub(self):
        """Origin is how an operator later tells a file import from a Hub one."""
        client, _repo, _arming, hub, service = _client(probe=_probe_row())
        response = client.post(
            "/api/probes/hub/import",
            json={"repo_id": "mistudio/probes", "filename": "a.probe.json"},
        )
        assert response.status_code == 200
        assert service.import_definition.await_args.kwargs["origin"] == "hub"

    def test_hub_import_defaults_to_rename_never_replace(self):
        client, _repo, _arming, _hub, service = _client(probe=_probe_row())
        client.post(
            "/api/probes/hub/import",
            json={"repo_id": "mistudio/probes", "filename": "a.probe.json"},
        )
        assert service.import_definition.await_args.kwargs["on_conflict"] == "rename"

    def test_replace_is_refused_by_the_schema(self):
        """There is deliberately no `replace`: it would change the detector under a running
        monitor while every event before and after kept the same probe id."""
        client, *_ = _client(probe=_probe_row())
        response = client.post(
            "/api/probes/hub/import",
            json={
                "repo_id": "mistudio/probes",
                "filename": "a.probe.json",
                "on_conflict": "replace",
            },
        )
        assert response.status_code == 422


async def test_a_v2_mlp_probe_arms_through_the_route_and_scores_the_next_request(test_session, monkeypatch, tmp_path):
    """055 FR-055.14 and FR-055.22 ACs, nothing stubbed but the loaded model's identity: import, upload and
    `POST /api/probes/{id}/arm` through the live app with the REAL arming service (identity, rung, parity, cost), then
    one served chat request. The arm answer is held to the strict answers contract (the suite's autouse validator)
    and `MlpProbeHead.token_scores` runs once per forward pass on `(T, d)` float32."""
    import miserver.api.routes.management.probes as routes
    from miserver.api.dependencies import get_db, get_inference_service, get_probe_repository
    from miserver.core.config import settings
    from miserver.db.repositories.probe_repository import ProbeRepository
    from miserver.ml.mlp_probe_head import MlpProbeHead
    from miserver.ml.probe_head import combine
    from miserver.services import probe_head_store as store_module
    from miserver.services.probe_arm_bridge import build_parity_forward
    from miserver.services.probe_runtime import ProbeRuntimeState
    from tests.unit.f25_fixtures import clear_loaded, make_service, word_model, word_tokenizer
    from tests.unit.probe_v2_fixtures import FakeSource, mlp_document
    from tests.unit.score_fixtures import tiny_identity
    from tests.unit.services.test_probe_nonlinear_runtime import D_TINY, _serve, tiny_model_block, widened

    @asynccontextmanager
    async def no_db():
        raise RuntimeError("no database here")   # the event write after the served request is not this test's subject
        yield  # pragma: no cover

    monkeypatch.setattr("miserver.db.base.async_session_factory", no_db)
    ProbeRuntimeState.reset_for_tests()
    store = store_module.ProbeHeadStore(tmp_path / "heads_root")
    monkeypatch.setattr(store_module, "get_probe_head_store", lambda: store)
    monkeypatch.setattr(settings, "PROBE_HEAD_MAX_BYTES", 1024 * 1024)
    model, tokenizer = word_model(), word_tokenizer()
    inference = make_service(model, tokenizer)
    monkeypatch.setattr(routes, "loaded_identity", AsyncMock(return_value=(tiny_identity(), model, tokenizer)))
    repo = ProbeRepository(test_session)

    async def db():
        yield test_session

    app = create_app()
    app.dependency_overrides[get_db] = db
    app.dependency_overrides[get_inference_service] = lambda: inference
    app.dependency_overrides[get_probe_repository] = lambda: repo
    client = TestClient(app)

    # The document's test vectors are this model's own activations at the probe's layer, so parity really runs.
    source, seen = FakeSource(), []

    class Capture:
        def observe(self, layer, hidden):
            seen.append(torch.tensor(hidden.detach().float().tolist()))

    build_parity_forward(model, 1)(torch.tensor([[1, 2, 3]]), Capture())
    tensors = widened("relu-none-mean", D_TINY)
    doc = mlp_document(source, layer=1, tensors=tensors, base_model=tiny_model_block())
    scores = MlpProbeHead.from_tensors(tensors, activation="relu", norm="none").token_scores(seen[0])[0]
    combined = float(combine("mean", scores.unsqueeze(0))[0])
    for vector in doc["test_vectors"]["vectors"]:
        vector.update(token_ids=[1, 2, 3], token_scores=[float(s) for s in scores], score=combined,
                      verdict=combined >= doc["decision"]["threshold"])
    try:
        probe = client.post("/api/probes/import", json=doc).json()["data"]
        assert probe["head_state"] == "awaiting_weights"
        (data,) = source.files.values()
        assert client.put(f"/api/probes/{probe['id']}/weights", content=data,
                          headers={"content-type": "application/octet-stream"}).status_code == 200
        response = client.post(f"/api/probes/{probe['id']}/arm", json={"acknowledge_below_rung2": True})
        assert response.status_code == 200, response.text
        answer = response.json()["data"]
        assert answer["armed"] is True and answer["parity"]["passed"] is True
        assert (answer["definition_kind"], answer["architecture_type"], answer["head_state"]) == (
            "mistudio.probe-definition/v2", "mlp", "ready")
        assert answer["capabilities"] == doc["architecture"]["capabilities"]
        assert answer["parameter_count"] == doc["architecture"]["params"]["parameter_count"]
        assert (answer["head_sha256"], answer["head_bytes"]) == (doc["head"]["weights_file"]["sha256"], len(data))

        calls, outputs, records = [], [], []
        real = MlpProbeHead.token_scores

        def spy(self, acts):
            calls.append((tuple(acts.shape), acts.dtype))
            outputs.append(real(self, acts).detach().clone())
            return outputs[-1]

        monkeypatch.setattr(MlpProbeHead, "token_scores", spy)
        await _serve(model, records)
        ((context, verdicts),) = records
        assert len(calls) == context.n_passes >= 2
        assert all(len(s) == 2 and s[1] == D_TINY and dt == torch.float32 for s, dt in calls), calls
        verdict = next(v for v in verdicts if v.probe_id == probe["id"] and v.window == "all")
        every = torch.cat([o.reshape(-1) for o in outputs])
        assert verdict.score == pytest.approx(float(combine("mean", every.unsqueeze(0))[0]), abs=1e-6)
    finally:
        ProbeRuntimeState.reset_for_tests()
        clear_loaded()

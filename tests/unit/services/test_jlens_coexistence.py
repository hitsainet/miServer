"""ENH-016 048 P1 (FR-048.11, FR-048.12; FTID §3.1, §3.3, §8.2): J-Lens profiles coexist with circuits, SAE profiles,
clusters, manual steering and per-request steering by LAYER, and never compose.

The rows here are the ones P1 can drive (the holder side is a J-Lens claim or an installed runtime entry). The
J-Lens-activation-second rows (a J-Lens activation refused by a circuit / SAE profile / manual steer) join this file
with task 3.1, which builds `JLensProfileService.activate`.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from miserver.core.errors import CircuitLayerContentionError, JLensLayerContentionError
from miserver.db.models.circuit import Circuit
from miserver.db.models.circuit_layer_claim import CircuitLayerClaim
from miserver.db.models.jlens_lens import JLensLens
from miserver.db.models.jlens_profile import JLensProfile
from miserver.services.circuit_claim_registry import CircuitClaimRegistry
from miserver.services.jlens_runtime import InstalledProfile, JLensRuntime
from tests.unit.f28_fixtures import clean_state  # noqa: F401 - fixture

LENS_SHA = "c" * 64


async def _lens(session) -> None:
    session.add(JLensLens(id="jl_000000000001", lens_sha256=LENS_SHA, source="local", import_status="imported"))
    await session.flush()


async def _profile(session, pid: str = "jp_000000000001", name: str = "swap cat/dog", layers=(3,)) -> None:
    if (await session.get(JLensLens, "jl_000000000001")) is None:
        await _lens(session)
    session.add(JLensProfile(
        id=pid, name=name, lens_id="jl_000000000001", lens_sha256=LENS_SHA, primitive="coordinate_swap",
        direction_basis="unembedding_row_mean_unit", positions="all", layers=list(layers), layers_stated=True,
        tokens=[], document_path="/x", document_sha256="d" * 64, direction_check="pass"))
    await session.flush()


async def _circuit(session, cid: str, name: str | None = None, layers=(3,)) -> None:
    session.add(Circuit(
        id=cid, name=name or cid, circuit_meta={"kind": "mistudio.circuit-definition", "schema_version": "1"},
        rung=2, edge_count=0, layers=list(layers), per_sae_warnings=[], serveable=True, is_active=True,
        provenance={}))
    await session.flush()


def _install(pid: str = "jp_000000000001", name: str = "swap cat/dog", layers=(3,)) -> None:
    JLensRuntime().install(InstalledProfile(profile_id=pid, name=name, layers=tuple(layers)))


pytestmark = pytest.mark.asyncio


class TestRegistry:
    async def test_a_jlens_holder_is_reported_apart_and_never_as_an_overridable_incumbent(self, test_session):
        await _profile(test_session)
        await _circuit(test_session, "cA")
        reg = CircuitClaimRegistry(test_session)
        assert await reg.claim_for_jlens("jp_000000000001", {3}) == [3]

        verdict = await reg.assess("cA", {3, 4})
        assert verdict.has_jlens_holder and not verdict.is_clear
        assert verdict.jlens_incumbents == (("jp_000000000001", "swap cat/dog", (3,)),)
        assert verdict.incumbents == {} and not verdict.has_contention, (
            "a J-Lens holder reached the overridable incumbents, so allow_layer_overlap could compose onto it")
        assert (await reg.assess("cA", {4})).is_clear

    async def test_live_claims_name_each_owner_from_its_own_table(self, test_session):
        await _profile(test_session)
        await _circuit(test_session, "cA", name="fear")
        reg = CircuitClaimRegistry(test_session)
        await reg.claim_for_jlens("jp_000000000001", {3})
        await reg.claim("cA", {5})
        rows = sorted((c.layer, c.owner_kind, c.owner_id, c.owner_name, c.circuit_id, c.circuit_name)
                      for c in await reg.live_claims())
        assert rows == [(3, "jlens_profile", "jp_000000000001", "swap cat/dog", None, None),
                        (5, "circuit", "cA", "fear", "cA", "fear")]

    async def test_jlens_against_a_held_layer_is_refused_naming_the_holder_of_either_kind(self, test_session):
        await _profile(test_session)
        await _profile(test_session, "jp_000000000002", "second")
        await _circuit(test_session, "cA", name="fear")
        reg = CircuitClaimRegistry(test_session)
        await reg.claim("cA", {3})
        with pytest.raises(JLensLayerContentionError) as exc:
            await reg.claim_for_jlens("jp_000000000001", {3, 4})
        d = exc.value.details
        assert exc.value.code == "JLENS_LAYER_CONTENTION" and exc.value.status_code == 409
        assert d["incumbent"] == {"kind": "circuit", "id": "cA", "name": "fear"}
        assert exc.value.next_tool == "miserver_deactivate_circuit"  # 048 9.1: the incumbent's deactivate tool
        assert d["contended_layers"] == [3] and d["overridable"] is False
        # all-or-nothing: layer 4 was not left held
        assert [(c.layer, c.owner_id) for c in await reg.live_claims()] == [(3, "cA")]

        await reg.claim_for_jlens("jp_000000000002", {7})
        with pytest.raises(JLensLayerContentionError) as exc2:
            await reg.claim_for_jlens("jp_000000000001", {7})
        assert exc2.value.details["incumbent"] == {"kind": "jlens_profile", "id": "jp_000000000002", "name": "second"}
        assert exc2.value.next_tool == "miserver_deactivate_jlens_profile"
        assert await reg.claim_for_jlens("jp_000000000001", {8}) == [8], "disjoint J-Lens profiles run together"

    async def test_a_circuit_losing_the_race_to_a_jlens_claim_is_told_the_jlens_winner(self, test_session):
        """The race (FR-048.11 AC): both passed `assess`; the index decides; the loser names the winner of the
        other kind."""
        await _profile(test_session)
        await _circuit(test_session, "cA")
        reg = CircuitClaimRegistry(test_session)
        await reg.claim_for_jlens("jp_000000000001", {3})
        with pytest.raises(JLensLayerContentionError) as exc:
            await reg.claim("cA", {3})
        assert exc.value.details["incumbent"]["id"] == "jp_000000000001"
        assert exc.value.details["requested"]["kind"] == "circuit"
        holders = [(c.layer, c.owner_kind) for c in await reg.live_claims()]
        assert holders == [(3, "jlens_profile")], "exactly one holder after the race"

    async def test_mark_composed_never_touches_a_jlens_row(self, test_session):
        """M14. Two circuits composed on L5, and a J-Lens hold on L3 passed in: only circuit rows flip."""
        await _profile(test_session)
        await _circuit(test_session, "cA")
        await _circuit(test_session, "cB")
        reg = CircuitClaimRegistry(test_session)
        await reg.claim_for_jlens("jp_000000000001", {3})
        await reg.claim("cA", {5})
        await reg.claim("cB", {5}, composed=True)
        # Force the count path to see a shared L3 too: a stray circuit row on L3 would be composed with the J-Lens
        # row only if the owner filter is gone. A composed circuit row may share the layer at the index level.
        await _circuit(test_session, "cC")
        await _circuit(test_session, "cD")
        test_session.add(CircuitLayerClaim(circuit_id="cC", layer=3, composed=True))
        test_session.add(CircuitLayerClaim(circuit_id="cD", layer=3, composed=True))
        await test_session.flush()
        await reg.mark_composed("cB", {3, 5})
        jl = (await test_session.execute(sa.select(CircuitLayerClaim).where(
            CircuitLayerClaim.owner_kind == "jlens_profile"))).scalar_one()
        assert jl.composed is False, "a J-Lens row was marked composed, losing its exclusivity"

    async def test_release_jlens_releases_only_that_profile(self, test_session):
        await _profile(test_session)
        await _profile(test_session, "jp_000000000002", "second")
        reg = CircuitClaimRegistry(test_session)
        await reg.claim_for_jlens("jp_000000000001", {3, 4})
        await reg.claim_for_jlens("jp_000000000002", {9})
        assert await reg.release_jlens("jp_000000000001") == [3, 4]
        assert [(c.layer, c.owner_id) for c in await reg.live_claims()] == [(9, "jp_000000000002")]

    async def test_reconcile_never_treats_a_jlens_row_as_an_orphan_circuit(self, test_session):
        await _profile(test_session)
        reg = CircuitClaimRegistry(test_session)
        await reg.claim_for_jlens("jp_000000000001", {3})
        result = await reg.reconcile(allow_concurrent=True)
        assert result["orphans_released"] == []


class TestCircuitActivation:
    """M13: the overlap override never reaches a J-Lens claim (circuit second)."""

    async def test_a_circuit_with_the_override_and_the_flag_on_is_refused_by_a_jlens_hold(
            self, test_session, monkeypatch):
        from tests.unit.services.test_circuit_import_workflow import attach, load_fixture, make_sae
        from miserver.db.repositories.circuit_repository import CircuitRepository
        from miserver.services.circuit_service import CircuitService
        from miserver.services.sae_service import AttachedSAEState, SAEService

        AttachedSAEState().reset_for_tests()
        monkeypatch.setattr("miserver.core.config.settings.CIRCUIT_ALLOW_CONCURRENT", True)
        sae_service = SAEService.__new__(SAEService)
        sae_service._sae_state = AttachedSAEState()
        cluster_service = MagicMock()
        cluster_service.get_active_cluster = AsyncMock(return_value=None)
        cluster_service.deactivate = AsyncMock()
        service = CircuitService(CircuitRepository(test_session), sae_service=sae_service,
                                 cluster_service=cluster_service)
        try:
            attach("sae-10", 10, make_sae())
            attach("sae-13", 13, make_sae())
            await _profile(test_session, layers=(13,))
            await CircuitClaimRegistry(test_session).claim_for_jlens("jp_000000000001", {13})
            circuit = await service.import_definition(load_fixture())
            with pytest.raises(JLensLayerContentionError) as exc:
                await service.activate(circuit.id, allow_layer_overlap=True)
            d = exc.value.details
            assert d["incumbent"] == {"kind": "jlens_profile", "id": "jp_000000000001", "name": "swap cat/dog"}
            assert d["requested"]["kind"] == "circuit" and d["overridable"] is False
            assert not isinstance(exc.value, CircuitLayerContentionError)
            assert AttachedSAEState().owner_keys(f"circuit:{circuit.id}") == {}, "the circuit steered anyway"
            owners = {(c.layer, c.owner_kind) for c in await CircuitClaimRegistry(test_session).live_claims()}
            assert owners == {(13, "jlens_profile")}
        finally:
            AttachedSAEState().reset_for_tests()


    async def test_composing_onto_a_circuit_never_reaches_a_jlens_layer_it_also_wants(self, test_session, monkeypatch):
        """M13's sharp case: the new circuit contends with a circuit on L10 (overridable) and wants L13, which a
        J-Lens profile holds. With the override its claims are written COMPOSED, and composed rows are outside the
        unique index, so only the early `has_jlens_holder` refusal stops a composition onto the J-Lens layer."""
        from tests.unit.services.test_circuit_import_workflow import attach, load_fixture, make_sae
        from miserver.db.repositories.circuit_repository import CircuitRepository
        from miserver.services.circuit_service import CircuitService
        from miserver.services.sae_service import AttachedSAEState, SAEService

        AttachedSAEState().reset_for_tests()
        monkeypatch.setattr("miserver.core.config.settings.CIRCUIT_ALLOW_CONCURRENT", True)
        sae_service = SAEService.__new__(SAEService)
        sae_service._sae_state = AttachedSAEState()
        cluster_service = MagicMock()
        cluster_service.get_active_cluster = AsyncMock(return_value=None)
        cluster_service.deactivate = AsyncMock()
        service = CircuitService(CircuitRepository(test_session), sae_service=sae_service,
                                 cluster_service=cluster_service)
        try:
            attach("sae-10", 10, make_sae())
            attach("sae-13", 13, make_sae())
            await _circuit(test_session, "c_inc", name="incumbent", layers=(10,))
            reg = CircuitClaimRegistry(test_session)
            await reg.claim("c_inc", {10}, steering_keys={10: {1}})
            await _profile(test_session, layers=(13,))
            await reg.claim_for_jlens("jp_000000000001", {13})
            circuit = await service.import_definition(load_fixture())
            with pytest.raises(JLensLayerContentionError):
                await service.activate(circuit.id, allow_layer_overlap=True)
            rows = sorted((c.layer, c.owner_kind, c.owner_id, c.composed) for c in await reg.live_claims())
            assert rows == [(10, "circuit", "c_inc", False), (13, "jlens_profile", "jp_000000000001", False)], rows
        finally:
            AttachedSAEState().reset_for_tests()


class TestSAEProfileSide:
    """M12: an SAE profile (and so a cluster, which activates through it) on a held layer is refused before
    anything is released or steered."""

    async def test_profile_on_a_held_layer_is_refused_and_touches_nothing(self):
        from miserver.services.profile_service import ProfileService

        repo = AsyncMock()
        target = SimpleNamespace(layer=5, sae_id="sae-5")
        sae_service = MagicMock()
        sae_service.profile_target.return_value = target
        repo.get.return_value = _prof = MagicMock(id="prof_1", steering={"1": 2.0}, intensity=1.0,
                                          sae_id="sae-5", layer=5, source_kind="manual")
        _prof.name = "calm"
        service = ProfileService(repository=repo, sae_service=sae_service)
        service._release_active_circuit = AsyncMock(return_value=[])
        _install(layers=(5,))

        with pytest.raises(JLensLayerContentionError) as exc:
            await service.activate_profile("prof_1", apply_steering=True)
        assert exc.value.details["incumbent"]["id"] == "jp_000000000001"
        assert exc.value.details["requested"] == {"kind": "profile", "id": "prof_1", "name": "calm"}
        service._release_active_circuit.assert_not_called()
        sae_service.steer_entry.assert_not_called()
        repo.set_active.assert_not_called()

    async def test_profile_on_another_layer_activates(self):
        from miserver.services.profile_service import ProfileService

        repo = AsyncMock()
        sae_service = MagicMock()
        sae_service.profile_target.return_value = SimpleNamespace(layer=5, sae_id="sae-5")
        repo.get.return_value = _prof = MagicMock(id="prof_1", steering={"1": 2.0}, intensity=1.0,
                                          sae_id="sae-5", layer=5, source_kind="manual")
        _prof.name = "calm"
        service = ProfileService(repository=repo, sae_service=sae_service)
        service._release_active_circuit = AsyncMock(return_value=[])
        service._validate_activation = MagicMock()
        _install(layers=(6,))
        await service.activate_profile("prof_1", apply_steering=True)
        repo.set_active.assert_awaited_once_with("prof_1")
        sae_service.steer_entry.assert_called_once()


class TestManualAndPerRequestSteering:
    """M15 and the manual-steer row: in-memory checks against the runtime."""

    def test_manual_steer_on_a_held_layer_is_refused_and_another_layer_steers(self):
        from tests.unit.services.test_circuit_import_workflow import attach, make_sae
        from miserver.services.sae_service import AttachedSAEState, SAEService

        AttachedSAEState().reset_for_tests()
        try:
            svc = SAEService.__new__(SAEService)
            svc._sae_state = AttachedSAEState()
            held, free = make_sae(d_sae=16), make_sae(d_sae=16)
            attach("sae-3", 3, held)
            attach("sae-4", 4, free)
            _install(layers=(3,))
            with pytest.raises(JLensLayerContentionError) as exc:
                svc.set_steering_batch({1: 2.0}, sae_id="sae-3", layer=3)
            assert exc.value.details["requested"]["kind"] == "manual"
            with pytest.raises(JLensLayerContentionError):
                svc.set_steering(1, 2.0, sae_id="sae-3", layer=3)
            assert held.get_steering_values() == {}
            svc.set_steering_batch({1: 2.0}, sae_id="sae-4", layer=4)
            assert free.get_steering_values() == {1: 2.0}
        finally:
            AttachedSAEState().reset_for_tests()

    def test_enabling_steering_on_a_held_layer_is_refused(self):
        """Review R048-1: values set while steering was off, then a J-Lens profile takes the layer (an SAE with
        steering off is no incumbent); turning steering on must be refused, or the SAE writes onto the held layer."""
        from tests.unit.services.test_circuit_import_workflow import attach, make_sae
        from miserver.services.sae_service import AttachedSAEState, SAEService

        AttachedSAEState().reset_for_tests()
        try:
            svc = SAEService.__new__(SAEService)
            svc._sae_state = AttachedSAEState()
            held, free = make_sae(d_sae=16), make_sae(d_sae=16)
            attach("sae-3", 3, held)
            attach("sae-4", 4, free)
            svc.set_steering_batch({1: 2.0}, sae_id="sae-3", layer=3)
            svc.enable_steering(False, sae_id="sae-3", layer=3)
            _install(layers=(3,))
            with pytest.raises(JLensLayerContentionError) as exc:
                svc.enable_steering(True, sae_id="sae-3", layer=3)
            assert exc.value.details["requested"]["kind"] == "manual"
            assert not held.is_steering_enabled
            svc.enable_steering(False, sae_id="sae-3", layer=3)  # turning it off is never refused
            svc.enable_steering(True, sae_id="sae-4", layer=4)  # another layer still steers
            assert free.is_steering_enabled
        finally:
            AttachedSAEState().reset_for_tests()

    async def test_a_named_per_request_profile_on_a_held_layer_is_refused(self):
        """Review R048-2 (mutation `named`): `X-miLLM-Profile` naming a profile whose SAE sits on a layer a J-Lens
        profile holds is refused before any steering is written; another layer's profile still applies."""
        from miserver.services.inference_service import InferenceService
        from tests.unit.services.test_request_intensity import apply_ctx, make_profile, make_sae

        service = InferenceService(model_service=MagicMock())
        sae = make_sae()  # the fixture's one entry sits on layer 12
        _install(layers=(12,))
        try:
            with apply_ctx(sae, by_name=make_profile(steering={"10": 100.0})):
                with pytest.raises(JLensLayerContentionError) as exc:
                    await service._apply_request_steering("p", None)
            assert exc.value.details["requested"]["kind"] == "profile"
            sae.set_steering_batch.assert_not_called()
            JLensRuntime().disable("jp_000000000001")
            with apply_ctx(sae, by_name=make_profile(steering={"10": 100.0})):
                await service._apply_request_steering("p", None)
            sae.set_steering_batch.assert_called_once_with({10: 100.0})
        finally:
            JLensRuntime().reset()

    def test_inline_steering_on_a_held_layer_is_refused_by_the_dry_run_and_the_in_slot_check(self, clean_state):
        from miserver.api.schemas.openai import InlineSteering
        from tests.unit.f28_fixtures import SAE_A, SAE_B, build

        served = build([(SAE_A, 0, 11), (SAE_B, 1, 22)])
        try:
            _install(layers=(1,))
            on_held = InlineSteering(sae_id=SAE_B, features=[{"index": 1, "strength": 2.0}])
            with pytest.raises(JLensLayerContentionError) as exc:
                served.svc.check_inline_steering(SimpleNamespace(steering=on_held))  # streaming dry run
            assert exc.value.details["incumbent"]["id"] == "jp_000000000001"
            assert exc.value.details["requested"]["kind"] == "inline"
            with pytest.raises(JLensLayerContentionError):
                served.svc._validate_inline_steering(on_held)  # the non-streaming in-slot check
            other = InlineSteering(sae_id=SAE_A, features=[{"index": 1, "strength": 2.0}])
            assert served.svc._validate_inline_steering(other).layer == 0
            JLensRuntime().disable("jp_000000000001")
            assert served.svc._validate_inline_steering(on_held).layer == 1, "an inert profile still held"
        finally:
            for handle in served.handles:
                handle.remove()


class TestStartupRelease:
    """M30: startup with a live J-Lens claim row releases it, raises nothing (so no degraded flag) and names the
    owners per kind."""

    async def test_a_jlens_claim_row_is_released_and_named_per_kind(self, test_engine, test_session):
        from miserver.main import release_live_claims_on_startup

        await _profile(test_session)
        await _circuit(test_session, "cA")
        reg = CircuitClaimRegistry(test_session)
        await reg.claim_for_jlens("jp_000000000001", {3})
        await reg.claim("cA", {5})
        await test_session.commit()

        factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
        owners = await release_live_claims_on_startup(factory)
        assert owners == {"circuit": ["cA"], "jlens_profile": ["jp_000000000001"]}
        async with factory() as s:
            live = (await s.execute(sa.select(CircuitLayerClaim).where(
                CircuitLayerClaim.released_at.is_(None)))).scalars().all()
        assert live == []


class TestClaimsView:
    """Task 1.4, closed by operator decision D-048-P1a (suite D63, 2026-12-10): `GET /api/circuits/claims` keeps its
    circuit rows exactly v1 (`circuit_id` a string) and lists J-Lens holds ONLY in a separate `jlens_claims` list
    beside `data` (owner_kind, owner_id, owner_name, layers). NC: route a J-Lens claim into `data` -> red."""

    async def _answer(self, test_session):
        from miserver.api.routes.management.circuits import list_claims

        await _profile(test_session)
        await _circuit(test_session, "cA", name="fear")
        reg = CircuitClaimRegistry(test_session)
        await reg.claim("cA", {3, 5})
        await reg.release("cA")
        await reg.claim("cA", {5})
        await reg.claim_for_jlens("jp_000000000001", {3, 7})
        return await list_claims(SimpleNamespace(repository=SimpleNamespace(session=test_session)))

    async def test_a_jlens_hold_appears_only_in_jlens_claims(self, test_session):
        from miserver.api.schemas.circuit_answers import CircuitClaim, CircuitClaimsResponse

        answer = await self._answer(test_session)
        sent = CircuitClaimsResponse.model_validate(answer.model_dump(mode="json")).model_dump(mode="json")
        assert sent["data"] == [{"layer": 5, "circuit_id": "cA", "circuit_name": "fear", "composed": False,
                                 "steering_keys": []}]
        assert set(sent["data"][0]) == set(CircuitClaim.model_fields)  # exactly the v1 row, no owner fields
        assert sent["jlens_claims"] == [{"owner_kind": "jlens_profile", "owner_id": "jp_000000000001",
                                         "owner_name": "swap cat/dog", "layers": [3, 7]}]

    async def test_the_route_serialises_jlens_claims_beside_data(self):
        """The decorator's response_model is the D63 envelope: with a bare `ApiResponse[list[dict]]` FastAPI would
        silently drop `jlens_claims` from the wire."""
        from miserver.api.routes.management.circuits import router
        from miserver.api.schemas.circuit_answers import CircuitClaimsResponse

        route = next(r for r in router.routes if getattr(r, "path", "") == "/api/circuits/claims"
                     and "GET" in getattr(r, "methods", set()))
        assert route.response_model is CircuitClaimsResponse

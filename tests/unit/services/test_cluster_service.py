"""
Unit tests for ClusterService (Feature 8, Task 3.4/3.5): import mapping,
compatibility outcomes, name dedupe, the activation gate, lambda/clamp math,
intensity, and lossless export.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.support.attached_state import FakeAttachedState, patched_state, wire_profile_target

from miserver.api.schemas.cluster import ClusterBundleV1, ClusterDefinitionV1
from miserver.core.errors import ValidationError
from miserver.db.repositories.profile_repository import ProfileRepository
from miserver.services.cluster_service import ClusterService
from miserver.services.profile_service import ProfileService


def make_definition(**overrides) -> ClusterDefinitionV1:
    base = {
        "kind": "mistudio.cluster-definition",
        "schema_version": "1",
        "name": "fear cluster",
        "narrative": "Steers toward fear.",
        "display_token": "fear",
        "model": {"hf_id": "google/gemma-2-2b"},
        "sae": {"mistudio_sae_id": "sae_a", "layer": 12, "n_features": 16384},
        "members": [
            {"feature_idx": 100, "strength": 1.2, "sign": 1, "max_activation": 3.1},
            {"feature_idx": 200, "strength": 0.8, "sign": -1},
        ],
        "budget": {"B": 2.4, "intensity": 1.25, "intensity_range": [0.5, 1.5]},
    }
    base.update(overrides)
    return ClusterDefinitionV1.model_validate(base)



@pytest.fixture
def mock_sae_service():
    svc = MagicMock()
    svc.get_attachment_status.return_value = MagicMock(
        is_attached=True, sae_id="sae_local", layer=12
    )
    return wire_profile_target(svc)


@pytest.fixture
async def service(test_session, mock_sae_service):
    repo = ProfileRepository(test_session)
    profile_service = ProfileService(repo, mock_sae_service)
    return ClusterService(profile_service, repo, mock_sae_service)




class TestImportMapping:
    async def test_sign_folds_into_steering_at_lambda1_basis(self, service):
        with patched_state():
            item = await service.import_definition(make_definition())
        assert item.status == "imported"
        profile = await service.repository.get(item.profile_id)
        assert profile.steering == {"100": 1.2, "200": -0.8}
        assert profile.source_kind == "cluster"
        assert profile.intensity == 1.25  # from budget.intensity, NOT baked in
        assert profile.description == "Steers toward fear."
        assert profile.cluster_meta["display_token"] == "fear"
        assert profile.sae_id == "sae_local"

    async def test_unbound_when_no_sae_attached(self, service):
        with patched_state(attached=False):
            item = await service.import_definition(make_definition())
        assert item.status == "imported_unbound"
        assert any("No SAE attached" in w for w in item.warnings)
        profile = await service.repository.get(item.profile_id)
        assert profile.sae_id is None

    async def test_feature_space_mismatch_imports_unbound_with_warning(self, service):
        with patched_state(d_sae=4096):
            item = await service.import_definition(make_definition())
        assert item.status == "imported_unbound"
        assert any("Feature-space mismatch" in w for w in item.warnings)

    async def test_layer_mismatch_warn_binds(self, service):
        with patched_state(layer=6):
            item = await service.import_definition(make_definition())
        assert item.status == "imported"
        assert any("Layer mismatch" in w for w in item.warnings)

    async def test_import_refuses_outside_the_range_and_stores_nothing(self, service):
        """ENH-018 049 (FR-049.11): 151 at intensity_range [0, 2] exceeds 300 at λ_max and is refused at import,
        naming the largest dial that fits; 150 at [0, 2] imports and answers max_servable_intensity."""
        from miserver.core.steering_range import SteeringStrengthOutOfRange

        hot = make_definition(members=[{"feature_idx": 1, "strength": 151.0, "sign": 1}],
                              budget={"intensity": 1.0, "intensity_range": [0.0, 2.0]})
        with patched_state(), pytest.raises(SteeringStrengthOutOfRange) as e:
            await service.import_definition(hot)
        assert e.value.details["max_intensity"] == pytest.approx(300 / 151, abs=1e-6)
        assert await service.list_clusters() == []
        ok = make_definition(members=[{"feature_idx": 1, "strength": 150.0, "sign": 1}],
                             budget={"intensity": 1.0, "intensity_range": [0.0, 2.0]})
        with patched_state():
            item = await service.import_definition(ok)
        assert item.status == "imported" and item.max_servable_intensity == 2.0

    async def test_a_raw_v1_document_without_a_range_reads_1_not_the_mirror_default(self, service):
        """The raw document decides: 300 with no intensity_range imports (λ_max 1.0, not the mirror's 2.0)."""
        raw = make_definition(members=[{"feature_idx": 1, "strength": 300.0, "sign": 1}],
                              budget=None).model_dump(mode="json", exclude_none=True)
        raw.pop("budget", None)
        from miserver.services.cluster_service import parse_cluster_document

        with patched_state():
            item = await service.import_definition(parse_cluster_document(raw), raw_payload=raw)
        assert item.status == "imported"

    async def test_name_dedupe_rename(self, service):
        with patched_state():
            first = await service.import_definition(make_definition())
            second = await service.import_definition(make_definition())
        assert first.name == "fear cluster"
        assert second.name == "fear cluster (2)"

    async def test_name_conflict_fail_mode(self, service):
        with patched_state():
            await service.import_definition(make_definition())
            item = await service.import_definition(
                make_definition(), on_conflict="fail"
            )
        assert item.status == "error"
        assert "already exists" in item.error

    async def test_bundle_per_item_isolation(self, service):
        bundle = ClusterBundleV1.model_validate({
            "kind": "mistudio.cluster-bundle",
            "schema_version": "1",
            "definitions": [
                make_definition(name="a").model_dump(mode="json"),
                make_definition(name="b").model_dump(mode="json"),
            ],
        })
        with patched_state():
            # Force the second import to explode inside the service
            original = service.import_definition
            calls = {"n": 0}

            async def flaky(definition, **kw):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise RuntimeError("boom")
                return await original(definition, **kw)

            service.import_definition = flaky
            result = await service.import_bundle(bundle)
        assert result.imported == 1
        assert result.errors == 1
        assert [r.status for r in result.results] == ["imported", "error"]


class TestActivationGate:
    async def test_activation_scales_by_lambda_and_refuses_above_the_range(
        self, service, mock_sae_service
    ):
        """ENH-018 049 (FR-049.11): λ·s within 300 serves unchanged; a dial past it is refused at set_intensity
        and nothing is stored or applied (it used to be stored and clamped per member, turning the direction)."""
        from miserver.core.steering_range import SteeringStrengthOutOfRange

        d = make_definition(members=[
            {"feature_idx": 10, "strength": 100.0, "sign": 1},
            {"feature_idx": 20, "strength": 180.0, "sign": 1},
        ])
        with patched_state():
            item = await service.import_definition(d)
            await service.set_intensity(item.profile_id, 1.5, reapply=False)
            await service.activate(item.profile_id)
        applied = mock_sae_service.steer_entry.call_args[0][1]
        assert applied == {10: 150.0, 20: 270.0}   # unchanged ratio: direction kept
        mock_sae_service.steer_entry.reset_mock()
        # A row stored before the rule (250 at λ = 1): a dial of 1.5 would serve 375.
        await service.repository.update(item.profile_id, steering={"10": 100.0, "20": 250.0}, intensity=1.0)
        with patched_state(), pytest.raises(SteeringStrengthOutOfRange) as e:
            await service.set_intensity(item.profile_id, 1.5, reapply=True)
        assert e.value.details["max_intensity"] == 1.2
        assert (await service.repository.get(item.profile_id)).intensity == 1.0
        mock_sae_service.steer_entry.assert_not_called()
        # Without a re-apply nothing else would catch it: the dial itself refuses before it is stored
        # (control B24: dropping check_dial from set_intensity stores 1.5 here).
        with patched_state(), pytest.raises(SteeringStrengthOutOfRange):
            await service.set_intensity(item.profile_id, 1.5, reapply=False)
        assert (await service.repository.get(item.profile_id)).intensity == 1.0

    async def test_activation_refuses_a_stored_value_outside_the_range(self, service, mock_sae_service):
        """A row stored before the rule (strength 200 at λ 2.0) refuses at activation; nothing is applied."""
        from miserver.core.steering_range import SteeringStrengthOutOfRange

        with patched_state():
            item = await service.import_definition(make_definition(
                members=[{"feature_idx": 10, "strength": 100.0, "sign": 1}]))
        await service.repository.update(item.profile_id, steering={"10": 200.0}, intensity=2.0)
        with patched_state(), pytest.raises(SteeringStrengthOutOfRange):
            await service.activate(item.profile_id)
        mock_sae_service.steer_entry.assert_not_called()

    async def test_export_refuses_a_stored_document_outside_the_range(self, service):
        from miserver.core.steering_range import SteeringStrengthOutOfRange

        with patched_state():
            item = await service.import_definition(make_definition(
                members=[{"feature_idx": 10, "strength": 100.0, "sign": 1}]))
        row = await service.repository.get(item.profile_id)
        meta = dict(row.cluster_meta)
        meta["members"] = [{"feature_idx": 10, "strength": 250.0, "sign": 1}]
        meta["budget"] = {"intensity": 1.0, "intensity_range": [0.0, 2.0]}
        await service.repository.update(item.profile_id, cluster_meta=meta)
        with pytest.raises(SteeringStrengthOutOfRange) as e:
            await service.export_definition(item.profile_id)
        assert e.value.details["max_intensity"] == 1.2

    async def test_bundle_refuses_one_item_and_imports_the_rest(self, service):
        good = make_definition(name="good").model_dump(mode="json")
        bad = {**make_definition(name="bad").model_dump(mode="json"), "steering": {"scope": "generated"}}
        bundle = ClusterBundleV1.model_validate({"kind": "mistudio.cluster-bundle", "schema_version": "1",
                                                 "definitions": [good, make_definition(name="bad").model_dump(mode="json")]})
        with patched_state():
            result = await service.import_bundle(
                bundle, raw_payload={"definitions": [good, bad]})
        assert [r.status for r in result.results] == ["imported", "error"]
        assert "newer document version" in result.results[1].error

    async def test_activation_blocked_on_declared_feature_space_mismatch(self, service):
        with patched_state():
            item = await service.import_definition(make_definition())
        # SAE swapped for a smaller one after import
        with patched_state(d_sae=4096):
            with pytest.raises(ValidationError, match="meaningless"):
                await service.activate(item.profile_id)

    async def test_activation_blocked_on_out_of_bounds_member(self, service):
        d = make_definition(
            sae={"layer": 12},  # no declared n_features — bounds check is backstop
            members=[{"feature_idx": 99999, "strength": 1.0}],
        )
        with patched_state(d_sae=16384):
            item = await service.import_definition(d)
            with pytest.raises(ValidationError, match="out of range"):
                await service.activate(item.profile_id)

    async def test_unbound_import_binds_on_successful_activation(self, service):
        with patched_state(attached=False):
            item = await service.import_definition(make_definition(sae={"layer": 12}))
        profile = await service.repository.get(item.profile_id)
        assert profile.sae_id is None
        with patched_state():
            await service.activate(item.profile_id)
        profile = await service.repository.get(item.profile_id)
        assert profile.sae_id == "sae_local"

    async def test_non_cluster_profile_refused(self, service):
        manual = await service.repository.create(
            profile_id="prof_manual1", name="manual", steering={"1": 1.0}
        )
        with pytest.raises(ValidationError, match="not an imported cluster"):
            await service.activate(manual.id)


class TestIntensityAndExport:
    async def test_set_intensity_reapplies_when_active(self, service, mock_sae_service):
        with patched_state():
            item = await service.import_definition(make_definition())
            await service.activate(item.profile_id)
            mock_sae_service.steer_entry.reset_mock()
            result = await service.set_intensity(item.profile_id, 0.5)
        assert result["reapplied"] is True
        applied = mock_sae_service.steer_entry.call_args[0][1]
        assert applied[100] == pytest.approx(0.6)   # 1.2 × 0.5

    async def test_set_intensity_no_reapply_when_inactive(self, service, mock_sae_service):
        with patched_state():
            item = await service.import_definition(make_definition())
            result = await service.set_intensity(item.profile_id, 0.5)
        assert result["reapplied"] is False
        mock_sae_service.steer_entry.assert_not_called()

    async def test_export_is_lossless(self, service):
        original = make_definition()
        with patched_state():
            item = await service.import_definition(original)
            exported = await service.export_definition(item.profile_id)
        # export returns the RAW stored dict (no pydantic strip)
        assert exported == original.model_dump(mode="json")

    async def test_list_clusters_excludes_manual(self, service):
        await service.repository.create(
            profile_id="prof_manual2", name="manual2", steering={}
        )
        with patched_state():
            await service.import_definition(make_definition())
            clusters = await service.list_clusters()
        assert len(clusters) == 1
        assert clusters[0].display_token == "fear"
        assert clusters[0].member_count == 2
        assert clusters[0].bound is True

    async def test_the_list_answer_carries_max_servable_intensity(self, service):
        """ENH-018 049 (FR-049.11): the card reads the largest servable dial from the list answer, equal to the
        import answer's; peak |strength| 1.2 gives 300 / 1.2 = 250."""
        with patched_state():
            item = await service.import_definition(make_definition())
            clusters = await service.list_clusters()
        assert clusters[0].max_servable_intensity == item.max_servable_intensity == 250.0
        assert clusters[0].model_dump()["max_servable_intensity"] == 250.0


class TestSharedRangeParser:
    """010 R2: one interpreter for budget.intensity_range everywhere."""

    def test_garbage_range_degrades_instead_of_500(self):
        from miserver.core.steering_range import declared_intensity_range

        assert declared_intensity_range(
            {"budget": {"intensity_range": [None, "x"]}}) is None
        assert declared_intensity_range(
            {"budget": {"intensity_range": [1.0]}}) is None
        assert declared_intensity_range({"budget": {}}) is None
        assert declared_intensity_range(None) is None

    def test_swapped_range_normalized_ascending(self):
        from miserver.core.steering_range import declared_intensity_range

        assert declared_intensity_range(
            {"budget": {"intensity_range": [1.5, 0.5]}}) == (0.5, 1.5)



class TestDelete:
    """DELETE /api/clusters/{id}: removal, active-cleanup, kind guard."""

    async def test_delete_removes_cluster(self, service):
        with patched_state():
            result = await service.import_definition(make_definition())
            await service.delete(result.profile_id)
            clusters = await service.list_clusters()
        assert clusters == []

    async def test_delete_active_cluster_clears_live_steering(
        self, service, mock_sae_service
    ):
        with patched_state() as state:
            result = await service.import_definition(make_definition())
            await service.activate(result.profile_id)
            state.attached_sae.clear_steering.reset_mock()
            out = await service.delete(result.profile_id)
        assert out["was_active"] is True
        # The orphaned-steering leak: deleting the active cluster must clear
        # what it applied — no profile owns those live values afterwards.
        # 028 FU-1: on the cluster's OWN entry.
        state.attached_sae.clear_steering.assert_called_once()

    async def test_delete_refuses_manual_profile(self, service):
        await service.repository.create(
            profile_id="prof_manual3", name="manual3", steering={}
        )
        with pytest.raises(Exception):
            await service.delete("prof_manual3")


class TestMultiSAEBinding:
    """Feature 12/13 (inherited F12 R3 finding): once a multi-SAE circuit is
    attached, `attached_sae` is an ARBITRARY first entry. A cluster must bind
    by its DECLARED LAYER, never to whatever happens to be first — that would
    be the silent wrong-basis serve the circuit path fails closed on."""

    async def test_binds_to_the_sae_on_its_declared_layer_not_the_first(self, service):
        # Registry: L12 (first) + L20. The definition targets L20.
        with patched_state(
            sae_id="sae_first", layer=12,
            extra_entries=[("sae_on_20", 20, 16384)],
        ):
            definition = make_definition(sae={"layer": 20, "n_features": 16384})
            result = await service.import_definition(definition)
        row = await service.repository.get(result.profile_id)
        # Bound to L20's SAE, NOT the first entry.
        assert row.sae_id == "sae_on_20"

    async def test_no_unique_sae_on_declared_layer_is_a_hard_block(self, service):
        """Several SAEs attached but none uniquely serves the declared layer —
        refuse to guess (import unbound), rather than warn-and-bind wrongly."""
        with patched_state(
            sae_id="sae_first", layer=12,
            extra_entries=[("sae_on_20", 20, 16384)],
        ):
            definition = make_definition(sae={"layer": 99, "n_features": 16384})
            result = await service.import_definition(definition)
        row = await service.repository.get(result.profile_id)
        assert row.sae_id is None  # unbound, not mis-bound
        assert any("no unique SAE" in w for w in result.warnings)

    async def test_single_sae_deployment_unchanged(self, service):
        """The common single-SAE case must behave exactly as before."""
        with patched_state(sae_id="sae_local", layer=12):
            result = await service.import_definition(
                make_definition(sae={"layer": 12, "n_features": 16384})
            )
        row = await service.repository.get(result.profile_id)
        assert row.sae_id == "sae_local"

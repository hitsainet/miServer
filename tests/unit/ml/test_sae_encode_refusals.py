"""FR-049.2: the closed encode rule table and its refusals (ENH-018 049; F-02, F-05).

Each reason refuses (a) in `check_encodable`, (b) at `SAELoader.load`, and (c) at `attach_sae` and
`attach_set` BEFORE any hook is installed (hook count 0), and the compatibility answer names the code.
"""

from __future__ import annotations

from contextlib import contextmanager
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from miserver.db.models.sae import SAE, SAEStatus
from miserver.ml.sae_config import SAEConfig
from miserver.ml.sae_encode import REASONS, SaeEncodeUnsupported, check_encodable
from miserver.ml.sae_loader import SAELoader
from tests.unit.sae_encode_fixtures import local_document, write_sae_dir

DOC = local_document()
REFUSALS = {r["id"]: r for r in DOC["refusals"]}


@pytest.mark.parametrize("case_id", sorted(REFUSALS))
def test_check_encodable_refuses_with_the_reason(case_id):
    case = REFUSALS[case_id]
    with pytest.raises(SaeEncodeUnsupported) as err:
        check_encodable(SAEConfig.from_dict(case["cfg"]), frozenset(case["weights"]))
    assert err.value.code == "SAE_ENCODE_UNSUPPORTED"
    assert err.value.reason == case["expect"]["full_width"]["reason"]
    assert err.value.details["reason"] == err.value.reason and err.value.details["next"]


@pytest.mark.parametrize("case_id", sorted(REFUSALS))
def test_the_loader_refuses_before_building_an_sae(case_id, tmp_path):
    with patch("miserver.ml.sae_loader.LoadedSAE") as built:
        with pytest.raises(SaeEncodeUnsupported):
            SAELoader().load(write_sae_dir(tmp_path / case_id, REFUSALS[case_id]))
    built.assert_not_called()


def test_topk_refuses_on_a_member_slice_only():
    cfg = SAEConfig.from_dict({"d_in": 8, "d_sae": 16, "architecture": "topk",
                               "activation_fn_kwargs": {"k": 3}, "apply_b_dec_to_input": True})
    assert check_encodable(cfg, frozenset({"W_enc"})).activation == "topk"
    with pytest.raises(SaeEncodeUnsupported) as err:
        check_encodable(cfg, frozenset({"W_enc"}), path_kind="member_slice")
    assert err.value.reason == "topk_member_slice"


def test_batchtopk_without_a_threshold_refuses():
    cfg = SAEConfig.from_dict({"d_in": 8, "d_sae": 16, "architecture": "batchtopk",
                               "apply_b_dec_to_input": True})
    with pytest.raises(SaeEncodeUnsupported) as err:
        check_encodable(cfg, frozenset({"W_enc"}))
    assert err.value.reason == "architecture_unknown"
    assert check_encodable(cfg, frozenset({"W_enc", "threshold"})).activation == "jumprelu"


def test_an_unknown_reason_cannot_be_raised():
    with pytest.raises(ValueError):
        SaeEncodeUnsupported("relu_fallback")
    assert "topk_member_slice" in REASONS


# ── the service: refusals before any hook ─────────────────────────────────────────


@contextmanager
def real_loader_service(sae_dir, *, layer_count=8):
    """An SAEService whose loader is REAL (reads the files) and whose hooker is a spy."""
    from miserver.services.sae_service import AttachedSAEState, SAEService

    AttachedSAEState().reset_for_tests()
    repo = MagicMock()
    sae = MagicMock(spec=SAE)
    sae.id, sae.cache_path, sae.status = "case-sae", str(sae_dir), SAEStatus.CACHED
    sae.d_in, sae.d_sae, sae.trained_layer, sae.trained_on = 8, 16, None, None
    sae.file_size_bytes = 1024
    repo.get = AsyncMock(return_value=sae)
    with patch("miserver.services.sae_service.SAEDownloader"), \
         patch("miserver.services.sae_service.SAEHooker") as Hooker, \
         patch("miserver.services.sae_service.LoadedModelState") as State, \
         patch("miserver.services.sae_service.torch") as fake_torch:
        hooker = MagicMock()
        hooker.get_layer_count = MagicMock(return_value=layer_count)
        Hooker.return_value = hooker
        model = MagicMock()
        model.config.hidden_size = 8
        state = MagicMock(is_loaded=True)
        state.current.model = model
        state.current.supports_hooks = True
        State.return_value = state
        fake_torch.cuda.is_available.return_value = False
        svc = SAEService(repository=repo, cache_dir=str(sae_dir.parent), emitter=None)
        svc._loader = SAELoader()
        yield svc, hooker
    AttachedSAEState().reset_for_tests()


@pytest.mark.asyncio
@pytest.mark.parametrize("case_id", sorted(REFUSALS))
async def test_attach_refuses_with_no_hook_installed(case_id, tmp_path):
    with real_loader_service(write_sae_dir(tmp_path / case_id, REFUSALS[case_id])) as (svc, hooker):
        with pytest.raises(SaeEncodeUnsupported) as err:
            await svc.attach_sae("case-sae", 0)
        assert err.value.reason == REFUSALS[case_id]["expect"]["full_width"]["reason"]
        with pytest.raises(SaeEncodeUnsupported):
            await svc.attach_set([("case-sae", 0)])
        assert hooker.install.call_count == 0


@pytest.mark.asyncio
async def test_compatibility_answers_the_code_as_an_error(tmp_path):
    case = REFUSALS["threshold_missing"]
    with real_loader_service(write_sae_dir(tmp_path / "t", case)) as (svc, _):
        result = await svc.check_compatibility("case-sae", 0)
    assert result.compatible is False
    assert any(e.startswith("SAE_ENCODE_UNSUPPORTED (threshold_missing)") for e in result.errors)


@pytest.mark.asyncio
async def test_a_served_case_passes_compatibility(tmp_path):
    case = next(c for c in DOC["cases"] if c["id"] == "jumprelu_cnr")
    with real_loader_service(write_sae_dir(tmp_path / "ok", case)) as (svc, _):
        result = await svc.check_compatibility("case-sae", 0)
    assert result.compatible is True, result.errors

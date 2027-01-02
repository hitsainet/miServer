# ruff: noqa: F811 - pytest fixtures imported from the late-bind and SAE service files are redefined as arguments
"""Two false warnings from the live 3.3 run (2026-11-30, through MCP; train PW1-S-b).

1. A cluster imported unbound and bound at its first activation still listed its import warning ("No SAE attached —
   imported unbound; bind by activating …") beside `bound: true` (`miserver_list_clusters`). The bind now drops the
   import's unbound warnings from the stored row, and a bound row's summary never shows one (a row bound before this
   fix, or by the generic profile activation); the other warnings stay.
2. `miserver_attach_sae` warned "SAE was trained on 'lfm2.5-1.2b-instruct', current model is
   '/data/model_cache/huggingface/LiquidAI--LFM2.5-1.2B-Instruct--FP16'" on the right model: it compared a model name
   with the local cache directory (`config.name_or_path`). It now compares name segments (`trained_on_matches`), and
   a real mismatch still warns, naming the readable model.

Controls (record `0xcc/reviews/train_pw1s-b_2026-11-30.md`): the bind's cleanup removed, the summary's filter removed,
and the old raw comparison restored, each turns its tests red.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from miserver.services.cluster_service import UNBOUND_WARNING, still_true_warnings
from miserver.services.sae_service import trained_on_matches
from tests.unit.services.test_cluster_late_bind_weights import (  # noqa: F401 - fixtures
    H_A,
    _attach,
    _definition,
    _import_unbound,
    _registry,
    sae_service,
    service,
)
from tests.unit.services.test_sae_service import (  # noqa: F401 - fixtures
    mock_emitter,
    mock_repository,
    reset_sae_state,
    sample_sae,
)
from tests.unit.services.test_sae_service import service as sae_svc  # noqa: F401 - fixture

# ── 1. the stale import warning ──────────────────────────────────────────────────────────────────────────────────


def _summary(rows, profile_id):
    (row,) = [r for r in rows if r.id == profile_id]
    return row


async def test_a_late_bind_clears_the_unbound_warning_from_the_listing_and_the_row(service):
    profile_id = await _import_unbound(service, H_A)
    before = _summary(await service.list_clusters(), profile_id)
    assert before.bound is False and any(UNBOUND_WARNING in w for w in before.warnings), before.warnings

    _attach(_definition(H_A), H_A)
    await service.activate(profile_id)

    after = _summary(await service.list_clusters(), profile_id)
    assert after.bound is True
    assert not [w for w in after.warnings if UNBOUND_WARNING in w], after.warnings
    stored = (await service.repository.get(profile_id)).cluster_meta["warnings"]
    assert not [w for w in stored if UNBOUND_WARNING in w], stored


async def test_a_row_bound_with_its_old_warning_stored_lists_without_it(service):
    """A row bound before this fix (or by `POST /api/profiles/{id}/activate`) still holds the warning: the summary
    drops it, and keeps every other warning."""
    profile_id = await _import_unbound(service, H_A)
    row = await service.repository.get(profile_id)
    meta = {**row.cluster_meta, "warnings": ["No SAE attached — imported unbound; bind by activating once a "
                                             "compatible SAE is attached", "Intensity range is narrow"]}
    await service.repository.update(profile_id, sae_id="sae-late", layer=row.layer, cluster_meta=meta)
    assert _summary(await service.list_clusters(), profile_id).warnings == ["Intensity range is narrow"]


def test_an_unbound_row_keeps_its_warning():
    w = ["No SAE attached — imported unbound; bind by activating", "other"]
    assert still_true_warnings(w, bound=False) == w
    assert still_true_warnings(w, bound=True) == ["other"]
    assert still_true_warnings(None, bound=True) == []


# ── 2. the false attach warning ──────────────────────────────────────────────────────────────────────────────────

CACHE = "/data/model_cache/huggingface/LiquidAI--LFM2.5-1.2B-Instruct--FP16"


@pytest.mark.parametrize("trained_on, loaded", [
    ("lfm2.5-1.2b-instruct", (CACHE, "LFM2.5-1.2B-Instruct")),
    ("lfm2.5-1.2b-instruct", (CACHE, "")),
    ("LiquidAI/LFM2.5-1.2B-Instruct", (CACHE, "")),
    ("google/gemma-2-2b", ("google/gemma-2-2b", "")),
    ("gemma-2-2b", ("/root/.cache/huggingface/hub/models--google--gemma-2-2b/snapshots/abc", "")),
    # a registered GGUF name carries its quantisation tag (`name:label`) and no config path
    ("LiquidAI/LFM2.5-1.2B-Instruct", ("", "LFM2.5-1.2B-Instruct:Q8_0")),
])
def test_the_same_model_written_two_ways_matches(trained_on, loaded):
    assert trained_on_matches(trained_on, *loaded)


@pytest.mark.parametrize("trained_on, loaded", [
    ("google/gemma-2-2b", (CACHE, "LFM2.5-1.2B-Instruct")),
    ("lfm2.5-1.2b-instruct", ("/data/model_cache/huggingface/google--gemma-2-2b--BF16", "gemma-2-2b")),
    # PW1-S-b review F1: a base model's SAE on its instruct sibling, downloaded (cache directory) or by repository id,
    # is a mismatch; a name that is only a PREFIX of the loaded one never matches.
    ("meta-llama/Llama-3.1-8B", ("/data/model_cache/huggingface/meta-llama--Llama-3.1-8B-Instruct--BF16",
                                 "Llama-3.1-8B-Instruct")),
    ("google/gemma-2-2b", ("/data/model_cache/huggingface/google--gemma-2-2b-it--BF16", "gemma-2-2b-it")),
    ("gpt2", ("gpt2-medium", "")),
    ("google/gemma-2-2b", ("", "gemma")),
])
def test_another_model_does_not_match(trained_on, loaded):
    assert not trained_on_matches(trained_on, *loaded)


async def _attach_warnings(sae_svc, mock_repository, sample_sae, trained_on, path, readable):
    sample_sae.trained_on = trained_on
    mock_repository.get.return_value = sample_sae
    model = MagicMock()
    model.config.hidden_size = 2304
    model.config.name_or_path = path
    with patch("miserver.services.sae_service.LoadedModelState") as state_cls:
        state_cls.return_value = MagicMock(is_loaded=True, current=SimpleNamespace(
            model=model, model_name=readable, supports_hooks=True, engine="transformers"))
        result = await sae_svc.check_compatibility(sample_sae.id, 12)
    return [w for w in result.warnings if "trained on '" in w]


async def test_attach_on_the_right_model_from_its_cache_dir_does_not_warn(sae_svc, mock_repository, sample_sae):
    assert await _attach_warnings(sae_svc, mock_repository, sample_sae, "lfm2.5-1.2b-instruct", CACHE,
                                  "LFM2.5-1.2B-Instruct") == []


async def test_attach_on_another_model_still_warns_naming_it(sae_svc, mock_repository, sample_sae):
    warned = await _attach_warnings(sae_svc, mock_repository, sample_sae, "google/gemma-2-2b", CACHE,
                                    "LFM2.5-1.2B-Instruct")
    assert warned == ["SAE was trained on 'google/gemma-2-2b', current model is 'LFM2.5-1.2B-Instruct'"]


async def test_a_base_models_sae_on_its_instruct_sibling_still_warns(sae_svc, mock_repository, sample_sae):
    """PW1-S-b review F1: the attach on Llama-3.1-8B-Instruct, downloaded to its cache directory, of an SAE trained on
    the base model warns. The build's matcher compared by substring and silenced it (the old rule warned)."""
    warned = await _attach_warnings(sae_svc, mock_repository, sample_sae, "meta-llama/Llama-3.1-8B",
                                    "/data/model_cache/huggingface/meta-llama--Llama-3.1-8B-Instruct--BF16",
                                    "Llama-3.1-8B-Instruct")
    assert warned == ["SAE was trained on 'meta-llama/Llama-3.1-8B', current model is 'Llama-3.1-8B-Instruct'"]

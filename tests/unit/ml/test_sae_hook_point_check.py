"""FR-049.9: the hook point is checked at attach (ENH-018 049; N-1).

Before 049 `SAEHooker.install` hooked the decoder layer's output whatever `hook_name` said, so an SAE
trained on `blocks.1.hook_mlp_out` was attached to the residual stream and encoded the wrong vector.
"""

from __future__ import annotations

import pytest

from miserver.ml.sae_encode import EncodeParams, SaeEncodeUnsupported, attach_block, parse_hook
from tests.unit.ml.test_sae_encode_refusals import real_loader_service
from tests.unit.sae_encode_fixtures import local_document, write_sae_dir

BASE = next(c for c in local_document()["cases"] if c["id"] == "standard_cnr")


def _case(hook_name, hook_layer):
    return {**BASE, "cfg": {**BASE["cfg"], "hook_name": hook_name, "hook_layer": hook_layer}}


@pytest.mark.parametrize("name,kind", [
    ("blocks.3.hook_resid_post", "resid_post"), ("blocks.3.hook_resid_pre", "resid_pre"),
    ("model.layers.3", "resid_post"), ("blocks.3", "resid_post"), ("", "unstated"),
])
def test_parse_hook_residual(name, kind):
    assert parse_hook(name) == kind


@pytest.mark.parametrize("name,reason", [
    ("blocks.1.hook_mlp_out", "hook_point_not_residual"),
    ("blocks.1.hook_attn_out", "hook_point_not_residual"),
    ("blocks.1.attn.hook_z", "hook_point_not_residual"),
    ("model.layers.1.mlp", "hook_point_not_residual"),
    ("model.layers.1.self_attn", "hook_point_not_residual"),
    ("something.odd", "hook_point_unparseable"),
])
def test_parse_hook_refuses(name, reason):
    with pytest.raises(SaeEncodeUnsupported) as err:
        parse_hook(name)
    assert err.value.reason == reason


@pytest.mark.asyncio
async def test_the_n1_mlp_out_sae_refuses_with_no_hook(tmp_path):
    with real_loader_service(write_sae_dir(tmp_path / "mlp", _case("blocks.1.hook_mlp_out", 1))) \
            as (svc, hooker):
        with pytest.raises(SaeEncodeUnsupported) as err:
            await svc.attach_sae("case-sae", 1)
        assert err.value.reason == "hook_point_not_residual"
        assert hooker.install.call_count == 0


@pytest.mark.asyncio
async def test_resid_pre_at_3_attached_at_3_refuses_naming_2(tmp_path):
    with real_loader_service(write_sae_dir(tmp_path / "pre", _case("blocks.3.hook_resid_pre", 3))) \
            as (svc, hooker):
        with pytest.raises(SaeEncodeUnsupported) as err:
            await svc.attach_sae("case-sae", 3)
        assert "layer 2" in err.value.details["next"]
        assert hooker.install.call_count == 0
        compat = await svc.check_compatibility("case-sae", 2)
        assert compat.compatible, compat.errors


def test_resid_pre_block_arithmetic():
    p = EncodeParams(activation="relu", normalization="none", centred=False,
                     centring_source="cfg_field", hook_kind="resid_pre", hook_layer=3)
    assert attach_block(p, 2) == 2
    with pytest.raises(SaeEncodeUnsupported):
        attach_block(EncodeParams(**{**p.__dict__, "hook_layer": 0}), 0)


@pytest.mark.asyncio
async def test_an_unstated_hook_attaches_with_a_warning(tmp_path):
    with real_loader_service(write_sae_dir(tmp_path / "u", _case("", 0))) as (svc, _):
        compat = await svc.check_compatibility("case-sae", 0)
    assert compat.compatible and any(w.startswith("hook_point_unstated") for w in compat.warnings)

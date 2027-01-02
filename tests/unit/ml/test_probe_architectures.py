"""055 FTASKS 1.4: the live architecture registry equals miWorkbench 069's published cases, reserved and unknown
names are refused with the served list, and a declared capability that differs is refused naming every key.

M2 / M34 (FTDD §10): flip a capability in `CAPABILITIES` -> `test_capabilities_match_vendored_cases` red.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from miserver.core.errors import ProbeArchitectureCapabilityMismatchError, ProbeArchitectureUnsupportedError
from miserver.ml import probe_architectures as pa

CASES = json.loads((Path(__file__).resolve().parents[3] / "docs" / "schemas"
                    / "probe-architecture-cases.json").read_text())


def test_capabilities_match_vendored_cases():
    """The LIVE registry against the published types (both directions)."""
    published = {t["type"]: t["capabilities"] for t in CASES["types"] if t["registered"]}
    assert {k: v.as_dict() for k, v in pa.CAPABILITIES.items()} == published


@pytest.mark.parametrize("row", CASES["capabilities"], ids=lambda r: f"{r['type']}-{r['params']}")
def test_every_published_derivation(row):
    assert pa.capabilities(row["type"], row["params"]).as_dict() == row["capabilities"]


@pytest.mark.parametrize("row", CASES["refused"], ids=lambda r: r["type"])
def test_every_published_refusal(row):
    with pytest.raises(ProbeArchitectureUnsupportedError) as exc:
        pa.capabilities(row["type"])
    assert exc.value.details["type"] == row["type"]
    assert exc.value.details["served"] == sorted(pa.CAPABILITIES)
    assert exc.value.details["reason"] == ("reserved" if row["reason"].startswith("reserved") else "unknown")


def test_the_reserved_names_are_the_published_ones():
    published = {r["type"] for r in CASES["refused"] if r["reason"].startswith("reserved")}
    assert pa.RESERVED == published


@pytest.mark.parametrize("key", ["streamable", "differentiable", "steerable"])
def test_one_flipped_key_is_refused_by_name(key):
    declared = pa.capabilities("mlp", {"activation": "relu"}).as_dict()
    declared[key] = not declared[key]
    with pytest.raises(ProbeArchitectureCapabilityMismatchError) as exc:
        pa.check_declared("mlp", {"activation": "relu"}, declared)
    assert list(exc.value.details["differs"]) == [key]


def test_every_differing_key_is_named():
    declared = {k: not v for k, v in pa.capabilities("linear").as_dict().items()}
    with pytest.raises(ProbeArchitectureCapabilityMismatchError) as exc:
        pa.check_declared("linear", None, declared)
    assert sorted(exc.value.details["differs"]) == ["differentiable", "steerable", "streamable"]


def test_score_semantics_is_read_from_the_registry():
    assert set(pa.SCORE_SEMANTICS) == set(pa.CAPABILITIES)
    assert pa.score_semantics("mlp") == "raw_margin"


def test_a_reserved_name_stays_refused_even_if_registered(monkeypatch):
    """The reserved check runs first: registering a reserved name by mistake does not serve it."""
    monkeypatch.setitem(pa.CAPABILITIES, "kernel", pa.Capabilities(True, True, False))
    with pytest.raises(ProbeArchitectureUnsupportedError):
        pa.capabilities("kernel")


# ── 055 FTASKS 5.1 / 5.5 / 6.2: the heads, the admitted rules and bases, the default shapes ──────────────────────


def test_heads_are_the_served_types():
    """The LIVE `HEADS` serves exactly the registered types (barrier_mlp joins both with 070)."""
    assert set(pa.HEADS) == set(pa.CAPABILITIES) == {"linear", "mlp", "barrier_mlp"}


@pytest.mark.parametrize("field,live", [("allowed_rules", "ALLOWED_RULES"), ("allowed_bases", "ALLOWED_BASES")])
def test_allowed_rules_and_bases_match_vendored_cases(field, live):
    published = {t["type"]: sorted(t[field]) for t in CASES["types"] if t["registered"]}
    assert {k: sorted(v) for k, v in getattr(pa, live).items()} == published


def test_default_params_match_vendored_cases():
    assert pa.DEFAULT_PARAMS == {t["type"]: t["default_params"] for t in CASES["types"] if t["registered"]}


def test_score_semantics_is_derived_from_the_head_classes():
    assert pa.SCORE_SEMANTICS == {k: c.SCORE_SEMANTICS for k, c in pa.HEAD_CLASSES.items()}
    assert set(pa.HEAD_CLASSES) == set(pa.HEADS)


@pytest.mark.parametrize("rule", ["mean", "max", "last", "softmax", "rolling_mean_max"])
def test_the_mlp_admits_every_rule_but_attention(rule):
    pa.check_rule_and_basis("mlp", rule, "residual")
    with pytest.raises(ProbeArchitectureUnsupportedError) as exc:
        pa.check_rule_and_basis("mlp", "attention", "residual")
    assert exc.value.details["reason"] == "rule"


def test_a_linear_admits_attention_and_sae_features():
    pa.check_rule_and_basis("linear", "attention", "sae_features")


def test_head_from_block_refuses_an_unserved_type():
    doc = {"kind": "mistudio.probe-definition/v2", "architecture": {"type": "kernel"}}
    with pytest.raises(ProbeArchitectureUnsupportedError) as exc:
        pa.head_from_block(doc, source=None)
    assert exc.value.details["served"] == sorted(pa.HEADS)

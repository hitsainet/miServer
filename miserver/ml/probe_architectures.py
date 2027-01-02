"""The probe architecture registry (055 FR-055.4, FTID §3.1, IC-055-2).

One literal ``dict`` built at import, never a decorator registry: the live object is what the tests read
(`tests/unit/ml/test_probe_architectures.py` compares ``CAPABILITIES`` with the vendored
``docs/schemas/probe-architecture-cases.json``, miWorkbench 069's published rows).

A document's ``architecture.capabilities`` is a CLAIM. This server re-derives it from ``architecture.type`` and
``architecture.params`` and refuses a document whose claim differs (``PROBE_ARCHITECTURE_CAPABILITY_MISMATCH``, every
differing key named), so a producer cannot mark a head steerable that this server would not steer with.

The reserved names are refused ``PROBE_ARCHITECTURE_UNSUPPORTED`` with the served list; an unknown name the same way.
``barrier_mlp`` (miWorkbench 070, `BarrierProbeHead`, 056) is registered in every table below: steerable only with a
C¹ activation (REVIEW m5), rule ``max`` only, basis ``residual`` only.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any, Protocol, runtime_checkable

import torch

from miserver.core import next_tools
from miserver.core.errors import (
    ProbeArchitectureCapabilityMismatchError,
    ProbeArchitectureUnsupportedError,
    ProbeNotStreamableError,
)
from miserver.ml.barrier_probe_head import BarrierProbeHead
from miserver.ml.mlp_probe_head import MlpProbeHead
from miserver.ml.probe_head import ProbeHead


@dataclass(frozen=True)
class Capabilities:
    """What a head can do: score while text streams, give a gradient, steer (a barrier with a C¹ activation)."""

    streamable: bool
    differentiable: bool
    steerable: bool

    def as_dict(self) -> dict[str, bool]:
        return asdict(self)


#: The registered architecture types and their capabilities (the type's default; ``capabilities()`` refines by
#: params). Equal to the vendored cases' ``types[*].capabilities`` (pinned by test).
CAPABILITIES: dict[str, Capabilities] = {
    "linear": Capabilities(streamable=True, differentiable=True, steerable=False),
    "mlp": Capabilities(streamable=True, differentiable=True, steerable=False),
    "barrier_mlp": Capabilities(streamable=True, differentiable=True, steerable=True),
}

#: The class that serves each type (IC-055-8). ⚠ EXTENSION POINT (070, FTASKS 4.2/4.3): `barrier_mlp` joins here,
#: in `HEADS`, `CAPABILITIES`, `ALLOWED_RULES`/`ALLOWED_BASES` and `DEFAULT_PARAMS` together, once miWorkbench 070
#: publishes `barrier-probe-cases.json`; `BarrierProbeHead.SCORE_SEMANTICS` is then `barrier_margin`.
HEAD_CLASSES: dict[str, type] = {"linear": ProbeHead, "mlp": MlpProbeHead, "barrier_mlp": BarrierProbeHead}

#: What a head's score means, per type, DERIVED from the head classes (IC-055-8). Read by
#: `probe_arming.descriptor_from_row` through `score_semantics()`, never a type-name `if`.
SCORE_SEMANTICS: dict[str, str] = {name: cls.SCORE_SEMANTICS for name, cls in HEAD_CLASSES.items()}

#: The combining rules and bases each type admits (vendored cases `types[*].allowed_rules|allowed_bases`, pinned by
#: test). PD-055-10: a nonlinear head reads the residual only and has no attention query.
ALLOWED_RULES: dict[str, frozenset[str]] = {
    "linear": frozenset({"attention", "last", "max", "mean", "rolling_mean_max", "softmax"}),
    "mlp": frozenset({"last", "max", "mean", "rolling_mean_max", "softmax"}),
    "barrier_mlp": frozenset({"max"}),
}
ALLOWED_BASES: dict[str, frozenset[str]] = {
    "linear": frozenset({"residual", "sae_features"}),
    "mlp": frozenset({"residual"}),
    "barrier_mlp": frozenset({"residual"}),
}

#: The default shape of each type (vendored cases `types[*].default_params`, pinned by test): what the capacity
#: reading's per-architecture lines are built from (FR-055.20, FTID §3.9).
DEFAULT_PARAMS: dict[str, dict[str, Any]] = {
    "linear": {},
    "mlp": {"hidden_widths": [256, 256], "activation": "relu", "norm": "none", "norm_eps": 1e-05},
    # 070's paper head (arXiv 2602.20102 App. C): K = 4, d → 2048 → 1024 → 512 → 256 → 1, LayerNorm, exact GELU.
    "barrier_mlp": {
        "k": 4, "concepts": None, "training_mode": "joint",
        "per_barrier": {"hidden_widths": [2048, 1024, 512, 256], "activation": "gelu", "norm": "layernorm",
                        "norm_eps": 1e-05},
        "kappa": 100.0, "delta": 0.0, "eps_margin": None, "lambda_unsafe": None, "merge_rule_default": "lse",
    },
}

#: Names miWorkbench reserves; refused until specified (vendored cases ``refused``).
RESERVED: frozenset[str] = frozenset({"attention_pooled", "sequence", "kernel", "tree_ensemble", "ensemble"})

#: Activations whose derivative is continuous: the only ones a barrier may steer with (REVIEW m5, 070).
C1_ACTIVATIONS: frozenset[str] = frozenset({"gelu", "gelu_tanh", "silu"})


def score_semantics(arch_type: str) -> str:
    """The result's `score_semantics` for a head of `arch_type` (a registered type; `raw_margin` otherwise)."""
    return SCORE_SEMANTICS.get(arch_type, "raw_margin")


def served() -> list[str]:
    """The registered types, sorted (the ``served`` list every refusal carries)."""
    return sorted(CAPABILITIES)


def architectures() -> list[dict[str, Any]]:
    """The status answer's `architectures` (IC-055-14): each served type from the LIVE registry, its capabilities,
    and whether it can be armed here (`type in HEADS and streamable`)."""
    return [
        {"type": name, "capabilities": CAPABILITIES[name].as_dict(),
         "armable": name in HEADS and CAPABILITIES[name].streamable}
        for name in served()
    ]


def capabilities(arch_type: str, params: Mapping[str, Any] | None = None) -> Capabilities:
    """The capabilities this server derives for ``arch_type`` with ``params``; refuses a reserved or unknown type."""
    if arch_type in RESERVED or arch_type not in CAPABILITIES:
        reason = "reserved" if arch_type in RESERVED else "unknown"
        raise ProbeArchitectureUnsupportedError(
            f"architecture {arch_type!r} is {reason}; this server serves {', '.join(served())}",
            details={"type": arch_type, "reason": reason, "served": served(),
                     "fix": "Export the probe with a served architecture, or upgrade miServer."},
        )
    if arch_type == "barrier_mlp":
        # steerable only with a C¹ activation (REVIEW m5): a ReLU barrier's gradient jumps, so it only monitors.
        per = (params or {}).get("per_barrier") or {}
        activation = per.get("activation", DEFAULT_PARAMS["barrier_mlp"]["per_barrier"]["activation"])
        base = CAPABILITIES[arch_type]
        return Capabilities(streamable=base.streamable, differentiable=base.differentiable,
                            steerable=activation in C1_ACTIVATIONS)
    return CAPABILITIES[arch_type]


def check_declared(arch_type: str, params: Mapping[str, Any] | None, declared: Mapping[str, Any]) -> Capabilities:
    """Re-derive and compare with the document's claim; refuse naming EVERY differing key."""
    derived = capabilities(arch_type, params).as_dict()
    keys = sorted(set(derived) | set(declared))
    differs = {k: {"declared": declared.get(k), "derived": derived.get(k)}
               for k in keys if declared.get(k) != derived.get(k)}
    if differs:
        raise ProbeArchitectureCapabilityMismatchError(
            f"architecture.capabilities differ from what this server derives for {arch_type!r}: "
            f"{', '.join(differs)}",
            details={"type": arch_type, "differs": differs,
                     "fix": "Re-export the probe: the producer and this server must derive the same capabilities."},
        )
    return Capabilities(**derived)


def check_rule_and_basis(arch_type: str, rule: str, basis: str) -> None:
    """PD-055-10 (FR-055.17): refuse a rule or a basis the type does not admit, naming which."""
    for what, value, allowed in (("rule", rule, ALLOWED_RULES.get(arch_type)),
                                 ("basis", basis, ALLOWED_BASES.get(arch_type))):
        if allowed is not None and value not in allowed:
            raise ProbeArchitectureUnsupportedError(
                f"a {arch_type!r} head does not serve {what} {value!r}; it serves {', '.join(sorted(allowed))}",
                details={"type": arch_type, "reason": what, what: value, "allowed": sorted(allowed),
                         "served": served(),
                         "fix": f"Export the probe with an allowed {what}, or as a linear head."},
                next_tool=next_tools.EXPORT_PROBE_DEFINITION,  # 055 11.1: the type is served; the export must change
            )


# ── the heads (FTID §3.1) ─────────────────────────────────────────────────────────────────────────


@runtime_checkable
class HeadSource(Protocol):
    """Where a v2 head's tensors come from: the head store in production (`load_verified` re-hashes the file and
    refuses a mismatch, FTID §3.6); a dict-backed fake in tests."""

    def load_verified(self, sha256: str) -> dict[str, torch.Tensor]: ...


@runtime_checkable
class ProbeHeadLike(Protocol):
    """What the runtime needs of any head (`ProbeRequestContext.observe`, `probe_cost`, parity)."""

    SCORE_SEMANTICS: str

    @property
    def device(self) -> torch.device: ...

    @property
    def parameter_count(self) -> int: ...

    def token_scores(self, activations: torch.Tensor) -> torch.Tensor: ...

    def to_device(self, device: torch.device) -> ProbeHeadLike: ...


def _linear_from_block(definition: Mapping[str, Any], source: Any = None, *,
                       dtype: torch.dtype = torch.float32) -> ProbeHead:
    """A linear head. v1: today's `head_from_definition` body, moved verbatim (inline weights). v2 `linear`: the same
    fields from the weights file (`layers.0.weight` [1, d], `layers.0.bias` [1], `mean`, `std`), so a v2 linear and
    its v1 twin score `torch.equal`.

    float32 regardless of the model's dtype: the head is a handful of kilobytes, and scoring in half precision would
    introduce a difference from miWorkbench's float32 fit that parity would then have to absorb.
    """
    head = definition["head"]
    if "weights_file" not in head:
        query = head.get("attention_query")
        return ProbeHead(
            weight=torch.tensor(head["weights"], dtype=dtype),
            bias=float(head.get("bias", 0.0)),
            mean=torch.tensor(head["norm_mean"], dtype=dtype),
            std=torch.tensor(head["norm_std"], dtype=dtype),
            attention_query=torch.tensor(query, dtype=dtype) if query else None,
            layer=int(definition["read"]["layer"]),
        )
    from miserver.core.errors import ProbeHeadTensorMismatchError

    state = source.load_verified(head["weights_file"]["sha256"])
    expected = {"mean", "std", "layers.0.weight", "layers.0.bias"}
    if set(state) != expected:
        raise ProbeHeadTensorMismatchError(
            "the weights file's tensors are not the linear layout",
            details={"reason": "names", "missing": sorted(expected - set(state)),
                     "unexpected": sorted(set(state) - expected)},
        )
    w = torch.as_tensor(state["layers.0.weight"], dtype=dtype)
    b = torch.as_tensor(state["layers.0.bias"], dtype=dtype)
    if w.ndim != 2 or w.shape[0] != 1 or b.shape != (1,):
        raise ProbeHeadTensorMismatchError(
            "a linear head's layers.0 must be [1, d] and [1]",
            details={"reason": "shape", "weight": list(w.shape), "bias": list(b.shape)},
        )
    return ProbeHead(
        weight=w[0].clone(),
        bias=float(b[0]),
        mean=torch.as_tensor(state["mean"], dtype=dtype),
        std=torch.as_tensor(state["std"], dtype=dtype),
        layer=int(definition["read"]["layer"]),
    )


#: The builder of each served type: `(definition, source) -> head`. One literal dict, read live by the tests
#: (`HEADS.keys()` is the served set). ⚠ 070 adds `"barrier_mlp": BarrierProbeHead.from_block` (see HEAD_CLASSES).
HEADS: dict[str, Callable[[Mapping[str, Any], Any], Any]] = {
    "linear": _linear_from_block,
    "mlp": MlpProbeHead.from_block,
    "barrier_mlp": BarrierProbeHead.from_block,
}


def head_from_block(definition: Mapping[str, Any], *, source: Any) -> Any:
    """The runtime head for a stored definition, v1 or v2 (FTID §3.1). A v1 document is a linear head."""
    from miserver.api.schemas.probe_v2 import KIND_V2

    kind = definition.get("kind")
    arch = ((definition.get("architecture") or {}).get("type") or "linear") if kind == KIND_V2 else "linear"
    if arch in RESERVED or arch not in HEADS:
        reason = "reserved" if arch in RESERVED else "unknown"
        raise ProbeArchitectureUnsupportedError(
            f"architecture {arch!r} is {reason}; this server serves {', '.join(sorted(HEADS))}",
            details={"type": arch, "reason": reason, "served": sorted(HEADS),
                     "fix": "Export the probe with a served architecture, or upgrade miServer."},
        )
    if not CAPABILITIES[arch].streamable:
        raise ProbeNotStreamableError(
            f"architecture {arch!r} cannot score while text streams",
            details={"type": arch},
        )
    return HEADS[arch](definition, source)


#: The architecture filter's groups (operator request 2026-12-29: every combined list of linear and nonlinear probes
#: filters by type). `nonlinear` is every SERVED type but `linear`, read from the live registry at each call, never a
#: hard-coded list: a type registered later joins it with no edit here.
LINEAR = "linear"
FILTER_ALL = "all"
FILTER_NONLINEAR = "nonlinear"


def nonlinear_types() -> list[str]:
    """Every served type other than `linear`, sorted (from the live registry)."""
    return [name for name in served() if name != LINEAR]


def architecture_filter_values() -> list[str]:
    """The values an `architecture` filter accepts: `all`, `linear`, `nonlinear`, then each served nonlinear type."""
    return [FILTER_ALL, LINEAR, FILTER_NONLINEAR, *nonlinear_types()]


def architecture_filter_types(value: str | None) -> frozenset[str] | None:
    """The `architecture_type` values a filter admits; None for no filter (absent or `all`).

    An unknown value is refused (422 `VALIDATION_ERROR`, `details.field: architecture`, `details.accepted`), never
    read as "no filter": a typo must not silently list every probe."""
    from miserver.core.errors import ValidationError

    if value is None or value == FILTER_ALL:
        return None
    if value == FILTER_NONLINEAR:
        return frozenset(nonlinear_types())
    if value in served():
        return frozenset({value})
    accepted = architecture_filter_values()
    raise ValidationError(
        f"architecture {value!r} is not a filter this server accepts; use one of {', '.join(accepted)}",
        details={"field": "architecture", "value": value, "accepted": accepted},
    )

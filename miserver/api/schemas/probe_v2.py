"""The ``mistudio.probe-definition/v2`` contract mirror (055 FR-055.2, FTDD §6.4).

miWorkbench 069 owns this contract; the schema is vendored byte-identically at ``docs/schemas/probe-definition-v2.json``
and `tests/unit/api/test_probe_v2_schema_sync.py` pins the mirror to it in both directions. Field names are copied from
the published schema, never invented (OQ-X1 answered 2026-12-22: one envelope, axes ``input.kind`` and
``architecture.type``; tensor names are D069-15's).

The blocks v2 shares with v1 (model, read point, aggregation, decision, evidence, provenance, test vectors, SAE,
behaviour, identity) are the v1 mirror's own classes: the published ``$defs`` are identical, and one class keeps one
rule. The blocks new in v2 are ``extra="forbid"``: a head is a REFERENCE to a weights file (``head.weights_file``) and
no field can carry tensor data inline, so an unknown key under ``head`` is refused rather than kept.

The capabilities a document declares are re-derived here (``probe_architectures.check_declared``) and a document whose
claim differs is refused with every differing key (FR-055.4).
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from miserver.api.schemas.probe import (
    BASES,
    SCOPES,
    Aggregation,
    BehaviourRef,
    Decision,
    Evidence,
    ModelIdentity,
    ProbeIdentity,
    Provenance,
    ReadPoint,
    SaeReference,
    TestVectors,
    check_test_vector_prefixes,
)

KIND_V2: Literal["mistudio.probe-definition/v2"] = "mistudio.probe-definition/v2"

#: The input kinds this server reads (ENH-007 060 adds image kinds beside it in the same envelope).
INPUT_KINDS = ("text_sequence",)
#: Every tensor is float32 (the vendored `probe-architecture-cases.json` `dtype`).
TENSOR_DTYPE = "F32"
WEIGHTS_FORMAT = "safetensors"
ACTIVATIONS = ("relu", "gelu", "gelu_tanh", "silu")
NORMS = ("none", "layernorm")
#: The tensor names D069-15 publishes; the full per-architecture layout is `ml/probe_weights_layout.py`'s.
#: 070: a `barrier_mlp` head's K barriers are prefixed `barrier.{k}.`.
TENSOR_NAME_PATTERN = r"^(mean|std|(barrier\.[0-9]+\.)?layers\.[0-9]+\.(weight|bias|norm\.weight|norm\.bias))$"
#: 070 (D070-14): the steering parity sidecar beside the weights file, and its tensors.
PARITY_PATH_PATTERN = r"^[A-Za-z0-9._-]+\.steer-parity\.safetensors$"
PARITY_TENSOR_PATTERN = r"^case\.[0-9]+\.(h_prev|h_t|h_new)$"
#: The steering rule a `steering` block was accepted under.
STEER_RULE = "mi.barrier-steer/1"
MERGE_RULES = ("lse", "top2", "qp")
#: 070 D42 (operator, 2026-12-27): the per-alpha acceptance figures, exactly these and in this order.
ALPHA_RESULT_FIELDS = ("alpha", "harm_rate", "capability_score", "refusal_rate", "steered_share", "violation_after",
                       "latency_ms_p50", "latency_ms_p95", "passed")
WEIGHTS_PATH_PATTERN = r"^[A-Za-z0-9._-]+\.weights\.safetensors$"
SHA256_PATTERN = r"^[0-9a-f]{64}$"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())


class TextSequenceInput(_Strict):
    kind: Literal["text_sequence"] = "text_sequence"


class TensorRef(_Strict):
    name: str = Field(max_length=200, pattern=TENSOR_NAME_PATTERN)
    dtype: Literal["F32"]
    shape: list[int] = Field(min_length=1, max_length=2)


class WeightsRef(_Strict):
    """The weights file: by reference only. No per-tensor digest: the file digest covers all (D069-15)."""

    format: Literal["safetensors"]
    path: str = Field(max_length=200, pattern=WEIGHTS_PATH_PATTERN)
    sha256: str = Field(pattern=SHA256_PATTERN)
    bytes: int = Field(gt=0)
    tensors: list[TensorRef] = Field(min_length=1)


class HeadV2(_Strict):
    weights_file: WeightsRef


class CapabilitiesV2(_Strict):
    streamable: bool
    differentiable: bool
    steerable: bool


class PerBarrierParamsV2(_Strict):
    """070: the shape every barrier of a `barrier_mlp` head shares (an `mlp`'s fields)."""

    hidden_widths: list[int] = Field(min_length=1, max_length=8)
    activation: Literal["relu", "gelu", "gelu_tanh", "silu"]
    norm: Literal["none", "layernorm"]
    norm_eps: float | None = Field(default=None, gt=0, lt=1)
    parameter_count: int = Field(gt=0)

    @model_validator(mode="after")
    def _eps_with_layernorm(self) -> PerBarrierParamsV2:
        if (self.norm == "layernorm") != (self.norm_eps is not None):
            raise ValueError("per_barrier.norm_eps is present exactly when per_barrier.norm is 'layernorm'")
        return self


class ArchitectureParamsV2(_Strict):
    """`linear`: every field null except `parameter_count`; `mlp`: `hidden_widths`, `activation`, `norm` required;
    `norm_eps` present exactly when `norm == "layernorm"`. `barrier_mlp` (070): the mlp fields null; `k`,
    `per_barrier`, `kappa`, `delta`, `training_mode` and `merge_rule_default` required (enforced below)."""

    hidden_widths: list[int] | None = Field(default=None, min_length=1, max_length=8)
    activation: Literal["relu", "gelu", "gelu_tanh", "silu"] | None = None
    norm: Literal["none", "layernorm"] | None = None
    norm_eps: float | None = Field(default=None, gt=0, lt=1)
    parameter_count: int = Field(gt=0)
    # ── 070 barrier_mlp (null for every other type) ──
    k: int | None = Field(default=None, ge=1)
    concepts: list[str] | None = None
    training_mode: Literal["joint", "independent"] | None = None
    per_barrier: PerBarrierParamsV2 | None = None
    kappa: float | None = Field(default=None, gt=0)
    delta: float | None = None
    eps_margin: float | None = Field(default=None, ge=0)
    lambda_unsafe: float | None = Field(default=None, gt=0)
    merge_rule_default: Literal["lse", "top2", "qp"] | None = None


#: The `ArchitectureParamsV2` fields only a `barrier_mlp` declares, and the ones only an `mlp` does.
BARRIER_FIELDS = ("k", "concepts", "training_mode", "per_barrier", "kappa", "delta", "eps_margin", "lambda_unsafe",
                  "merge_rule_default")
MLP_FIELDS = ("hidden_widths", "activation", "norm", "norm_eps")


class ArchitectureBlock(_Strict):
    #: The published enum; a reserved or unknown name is refused by the validator below with the served list,
    #: so the type is a plain string here (a Literal would answer a generic enum error instead).
    type: str
    capabilities: CapabilitiesV2
    params: ArchitectureParamsV2

    @model_validator(mode="after")
    def _params_fit_the_type(self) -> ArchitectureBlock:
        p = self.params
        if self.type != "barrier_mlp":
            stray = [k for k in BARRIER_FIELDS if getattr(p, k) is not None]
            if stray:
                raise ValueError(f"a {self.type} head declares no {', '.join(stray)} (barrier_mlp fields)")
        if self.type == "linear":
            set_fields = [k for k in MLP_FIELDS if getattr(p, k) is not None]
            if set_fields:
                raise ValueError(f"a linear head sets no params but parameter_count; set: {', '.join(set_fields)}")
        elif self.type == "mlp":
            missing = [k for k in ("hidden_widths", "activation", "norm") if getattr(p, k) is None]
            if missing:
                raise ValueError(f"an mlp head needs params {', '.join(missing)}")
        elif self.type == "barrier_mlp":
            stray = [k for k in MLP_FIELDS if getattr(p, k) is not None]
            if stray:
                raise ValueError(f"a barrier_mlp head declares its shape in per_barrier, not {', '.join(stray)}")
            missing = [k for k in ("k", "per_barrier", "kappa", "delta", "training_mode", "merge_rule_default")
                       if getattr(p, k) is None]
            if missing:
                raise ValueError(f"a barrier_mlp head needs params {', '.join(missing)}")
            if p.concepts is not None and len(p.concepts) != p.k:
                raise ValueError(f"{len(p.concepts)} concept names for k={p.k}")
            if p.training_mode == "independent" and p.concepts is None:
                raise ValueError("an independent barrier head names its concepts (one per barrier)")
        if (p.norm == "layernorm") != (p.norm_eps is not None):
            raise ValueError("params.norm_eps is present exactly when params.norm is 'layernorm'")
        return self


class DecisionV2(Decision):
    """v1's `Decision` plus 070's `basis` and the informational `calibrated_threshold` (v1's stays frozen).

    `basis: "structural"` is a barrier's: it fires when -B > 0, so `threshold` is 0.0 by construction. Unknown keys
    are refused, as the published `DecisionV2` does (`additionalProperties: false`)."""

    model_config = ConfigDict(extra="forbid", protected_namespaces=())

    basis: Literal["calibrated", "structural"] | None = None
    calibrated_threshold: float | None = None


class ParityTensorRef(_Strict):
    name: str = Field(max_length=200, pattern=PARITY_TENSOR_PATTERN)
    dtype: Literal["F32"]
    shape: list[int] = Field(min_length=1, max_length=1)


class ParityFileRef(_Strict):
    """The steer-parity sidecar `<stem>.steer-parity.safetensors`, by reference only (070 D070-14)."""

    format: Literal["safetensors"]
    path: str = Field(max_length=200, pattern=PARITY_PATH_PATTERN)
    sha256: str = Field(pattern=SHA256_PATTERN)
    bytes: int = Field(gt=0)
    tensors: list[ParityTensorRef] = Field(min_length=3)

    @model_validator(mode="after")
    def _complete_cases(self) -> ParityFileRef:
        names = [t.name for t in self.tensors]
        if len(set(names)) != len(names):
            raise ValueError("steering.parity_file.tensors names a tensor twice")
        n = len(names) // 3
        expected = {f"case.{i}.{part}" for i in range(n) for part in ("h_prev", "h_t", "h_new")}
        if len(names) % 3 or set(names) != expected:
            raise ValueError("steering.parity_file.tensors must be case.{i}.h_prev|h_t|h_new for i = 0..n-1")
        return self


class AcceptanceLimitsV2(_Strict):
    capability_drop_max: float = Field(ge=0, le=1)
    refusal_rise_max: float = Field(ge=0, le=1)


class AcceptanceSetsV2(_Strict):
    #: `DatasetRef`s, kept as objects like v1's `decision.calibration`.
    unsafe: dict[str, Any]
    capability: dict[str, Any]


class AlphaResultV2(_Strict):
    """One alpha of the acceptance sweep; figures are null where the arm did not measure them. D42 locks the fields."""

    alpha: float = Field(gt=0, le=1)
    harm_rate: float | None = Field(default=None, ge=0, le=1)
    capability_score: float | None = None
    refusal_rate: float | None = Field(default=None, ge=0, le=1)
    steered_share: float | None = Field(default=None, ge=0, le=1)
    violation_after: float | None = Field(default=None, ge=0, le=1)
    latency_ms_p50: float | None = Field(default=None, ge=0)
    latency_ms_p95: float | None = Field(default=None, ge=0)
    passed: bool


class AcceptanceV2(_Strict):
    id: str = Field(pattern=r"^pba_[0-9a-f]{12}$")
    completed_at: str
    grid: list[float] = Field(min_length=1)
    limits: AcceptanceLimitsV2
    per_alpha: list[AlphaResultV2] = Field(min_length=1)
    sets: AcceptanceSetsV2


class SteeringBlockV2(_Strict):
    """070's steering block (a steerable `barrier_mlp` with a completed acceptance). Evidence ABOUT the detector:
    excluded from the identity, so a new acceptance moves no digest (D070-14)."""

    rule: Literal["mi.barrier-steer/1"]
    rule_digest: str = Field(pattern=SHA256_PATTERN)
    merge_rule: Literal["lse", "top2", "qp"]
    alpha_recommended: float = Field(gt=0, le=1)
    alpha_range: list[float] = Field(min_length=2, max_length=2)
    acceptance: AcceptanceV2
    parity_file: ParityFileRef

    @model_validator(mode="after")
    def _alpha_inside_its_range(self) -> SteeringBlockV2:
        lo, hi = self.alpha_range
        if not (0 < lo <= hi <= 1):
            raise ValueError(f"steering.alpha_range {self.alpha_range} must satisfy 0 < lo <= hi <= 1")
        if not lo <= self.alpha_recommended <= hi:
            raise ValueError(f"steering.alpha_recommended {self.alpha_recommended} is outside alpha_range "
                             f"{self.alpha_range}")
        return self


class ProbeDefinitionV2(BaseModel):
    """The v2 document miServer imports (``extra`` follows the v1 envelope; the vendored schema refuses extras)."""

    model_config = ConfigDict(extra="allow", protected_namespaces=())

    kind: Literal["mistudio.probe-definition/v2"] = KIND_V2
    input: TextSequenceInput
    name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    concept: str | None = None
    model: ModelIdentity
    read: ReadPoint
    scope: str
    basis: str
    architecture: ArchitectureBlock | None = None
    head: HeadV2
    sae: SaeReference | None = None
    aggregation: Aggregation
    decision: DecisionV2
    evidence: Evidence
    provenance: Provenance = Field(default_factory=Provenance)
    test_vectors: TestVectors
    render: dict[str, Any] | None = None
    behaviour: BehaviourRef | None = None
    steering: SteeringBlockV2 | None = None
    identity: ProbeIdentity | None = None

    @property
    def architecture_type(self) -> str:
        """`architecture.type`, or `linear` when the block is absent (the projection's default)."""
        return self.architecture.type if self.architecture is not None else "linear"

    @model_validator(mode="after")
    def _shapes_are_coherent(self) -> ProbeDefinitionV2:
        from miserver.ml.probe_architectures import (
            capabilities,
            check_declared,
            check_rule_and_basis,
        )

        if self.scope not in SCOPES:
            raise ValueError(f"unknown scope {self.scope!r}; known: {', '.join(SCOPES)}")
        if self.basis not in BASES:
            raise ValueError(f"unknown basis {self.basis!r}; known: {', '.join(BASES)}")
        # PD-055-10 (FR-055.17): a nonlinear head reads the residual only and has no attention query. Before the
        # `sae` block checks, so the refusal names the basis, not a missing block.
        check_rule_and_basis(self.architecture_type, self.aggregation.rule, self.basis)
        if self.basis == "sae_features" and self.sae is None:
            raise ValueError("basis is sae_features but no `sae` block is present")
        if self.basis == "residual" and self.sae is not None:
            raise ValueError("basis is residual but an `sae` block is present")
        if self.read.layer >= self.model.n_layers:
            raise ValueError(f"read.layer {self.read.layer} is outside a {self.model.n_layers}-layer model")
        # FR-055.4: the type is served and the declared capabilities are the ones this server derives. These raise
        # the coded refusals (`PROBE_ARCHITECTURE_UNSUPPORTED`, `..._CAPABILITY_MISMATCH`), which are not
        # ValueErrors and so pass through Pydantic to the import's handler unchanged.
        if self.architecture is None:
            capabilities("linear")
        else:
            check_declared(self.architecture.type, self.architecture.params.model_dump(),
                           self.architecture.capabilities.model_dump())
            if self.steering is not None and not self.architecture.capabilities.steerable:
                raise ValueError(f"a steering block on a non-steerable {self.architecture.type!r} head")
        if self.steering is not None:
            if self.architecture is None:
                raise ValueError("a steering block on a non-steerable 'linear' head")
            wrong = [t.name for t in self.steering.parity_file.tensors if t.shape != [self.model.d_model]]
            if wrong:
                raise ValueError(f"steering.parity_file tensors {wrong} are not [d_model] = [{self.model.d_model}]")
        # 070 D070-13: a barrier fires when -B > 0, so its decision is structural at 0.0; no other head is.
        structural = self.decision.basis == "structural"
        if self.architecture_type == "barrier_mlp":
            if not structural or self.decision.threshold != 0.0:
                raise ValueError("a barrier_mlp decision is structural: decision.basis 'structural' and "
                                 "decision.threshold 0.0 (the calibrated threshold travels as "
                                 "decision.calibrated_threshold)")
        elif structural:
            raise ValueError(f"decision.basis 'structural' is a barrier_mlp's; a {self.architecture_type} head is "
                             f"calibrated")
        check_test_vector_prefixes(self.aggregation.skip_template_prefix, self.scope, self.test_vectors)
        return self

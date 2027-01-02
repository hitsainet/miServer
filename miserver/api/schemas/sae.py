"""
Pydantic schemas for SAE API endpoints.
"""

from datetime import datetime
from typing import Annotated, Any, Optional

from pydantic import BaseModel, Field, field_validator

from miserver.api.schemas.common import SAE_ID_MAX_LENGTH
from miserver.core.steering_range import STEERING_RANGE
from miserver.db.models.sae import SAEStatus


class DownloadSAERequest(BaseModel):
    """Request schema for downloading an SAE."""

    repository_id: str = Field(
        ...,
        pattern=r"^[\w-]+/[\w.-]+$",
        max_length=255,
        description="HuggingFace repository ID (e.g., 'jbloom/gemma-2-2b-res-jb')",
        examples=["jbloom/gemma-2-2b-res-jb", "ckkissane/tinystories-1M-saes"],
    )
    revision: str = Field(
        default="main",
        max_length=100,
        description="Git revision (branch, tag, or commit hash)",
    )
    file_path: str | None = Field(
        default=None,
        max_length=500,
        description="Specific SAE file path to download (e.g., 'layer_12/width_16k/average_l0_50/params.npz'). Downloads only this file and its directory.",
        examples=["layer_12/width_16k/average_l0_50/params.npz"],
    )
    hf_token: Annotated[str | None, Field(exclude=True)] = Field(
        default=None,
        description="HuggingFace access token for gated repositories (never logged or serialized)",
    )

    @field_validator("file_path")
    @classmethod
    def validate_file_path(cls, v: str | None) -> str | None:
        """Reject path traversal sequences in file_path.

        file_path is used to build an allow_patterns glob for snapshot_download.
        A '..' component could expand the pattern to match unintended repository
        files (e.g., sibling directories). Repository files are remote, so this
        is not a local filesystem risk, but it is still an input-integrity issue.
        """
        if v is None:
            return v
        from pathlib import PurePosixPath
        parts = PurePosixPath(v).parts
        if ".." in parts or v.startswith("/"):
            raise ValueError(
                "file_path must be a relative path with no '..' components"
            )
        return v


class AttachSAERequest(BaseModel):
    """Request schema for attaching an SAE to a model."""

    layer: int = Field(
        ...,
        ge=0,
        description="Layer index to attach the SAE to (0-indexed)",
    )

    @field_validator("layer")
    @classmethod
    def validate_layer(cls, v: int) -> int:
        """Validate layer is non-negative."""
        if v < 0:
            raise ValueError("layer must be non-negative")
        return v


class SteeringRequest(BaseModel):
    """Request schema for setting steering values."""

    feature_idx: int = Field(
        ...,
        ge=0,
        description="Feature index to steer",
    )
    value: float = Field(
        ...,
        ge=-STEERING_RANGE,
        le=STEERING_RANGE,
        description=(f"Steering strength (-{STEERING_RANGE:g} to +{STEERING_RANGE:g}, positive=amplify, "
                     "negative=suppress); outside the range is refused, never clamped"),
    )
    # DEF-8 (operator ENH015-DEF8, 2026-12-01; train S-7): which attached SAE to steer when several are
    # attached. Neither -> the first attached, as before; a name that matches no entry, or several, is refused.
    sae_id: Optional[str] = Field(
        default=None, max_length=SAE_ID_MAX_LENGTH,
        description="The attached SAE to steer; omitted with layer -> the first attached SAE")
    layer: Optional[int] = Field(
        default=None, ge=0,
        description="The layer of the attached SAE to steer (needed when that SAE is attached at several)")


class SteeringBatchRequest(BaseModel):
    """Request schema for setting multiple steering values."""

    steering: dict[int, float] = Field(
        ...,
        description="Dictionary mapping feature indices to steering values",
    )
    # DEF-8 (operator ENH015-DEF8, 2026-12-01; train S-7): which attached SAE to steer when several are
    # attached. Neither -> the first attached, as before; a name that matches no entry, or several, is refused.
    sae_id: Optional[str] = Field(
        default=None, max_length=SAE_ID_MAX_LENGTH,
        description="The attached SAE to steer; omitted with layer -> the first attached SAE")
    layer: Optional[int] = Field(
        default=None, ge=0,
        description="The layer of the attached SAE to steer (needed when that SAE is attached at several)")

    @field_validator("steering")
    @classmethod
    def validate_steering(cls, v: dict[int, float]) -> dict[int, float]:
        """Validate indices are non-negative and the batch is a reasonable size."""
        _MAX_BATCH_FEATURES = 1000
        if len(v) > _MAX_BATCH_FEATURES:
            raise ValueError(
                f"Batch steering may not specify more than {_MAX_BATCH_FEATURES} features"
            )
        for idx, val in v.items():
            if idx < 0:
                raise ValueError(f"Feature index {idx} must be non-negative")
            if not (-STEERING_RANGE <= val <= STEERING_RANGE):
                raise ValueError(
                    f"STEERING_STRENGTH_OUT_OF_RANGE: steering value {val} for feature {idx} must be in "
                    f"[-{STEERING_RANGE:g}, {STEERING_RANGE:g}]"
                )
        return v


class MonitoringRequest(BaseModel):
    """Request schema for enabling monitoring."""

    enabled: bool = Field(
        default=True,
        description="Whether to enable monitoring",
    )
    features: list[int] | None = Field(
        default=None,
        description="Specific features to monitor (None = all)",
    )

    @field_validator("features")
    @classmethod
    def validate_features(cls, v: list[int] | None) -> list[int] | None:
        """Validate all feature indices are non-negative."""
        if v is not None:
            for idx in v:
                if idx < 0:
                    raise ValueError(f"Feature index {idx} must be non-negative")
        return v


class SAEEncodeFacts(BaseModel):
    """ENH-018 049 (FTDD 5): the encode rule miServer serves one SAE with, read from its cfg and weight keys."""

    rule: str = Field(..., description="The encode rule version miServer applies")
    activation: str = Field(..., description="relu, jumprelu or topk")
    normalization: str = Field(..., description="none, rescale or centred_rescale")
    centring: bool = Field(..., description="Whether the input has b_dec subtracted before encoding")
    centring_source: str = Field(
        ..., description="encode_marker, inferred_pre057_export, gemma_scope_npz, cfg_field or unchecked"
    )
    k: int | None = Field(default=None, description="TopK's k; None for other activations")
    hook_kind: str = Field(..., description="resid_post, resid_pre or unstated")
    hook_layer: int | None = None


class SAEEncodeRefusal(BaseModel):
    """ENH-018 049: why miServer refuses to encode with this SAE (`SAE_ENCODE_UNSUPPORTED`, error-codes.md)."""

    code: str = Field(default="SAE_ENCODE_UNSUPPORTED", description="Always SAE_ENCODE_UNSUPPORTED")
    reason: str
    field: str | None = None
    value: Any = None
    next: str | None = None


class SAEMetadata(BaseModel):
    """Response schema for SAE metadata."""

    id: str = Field(..., description="Unique SAE identifier")
    repository_id: str = Field(..., description="HuggingFace repository ID")
    revision: str = Field(..., description="Git revision")
    name: str = Field(..., description="Display name")
    format: str = Field(..., description="SAE format (e.g., 'saelens')")
    d_in: int = Field(..., description="Input dimension (model hidden size)")
    d_sae: int = Field(..., description="SAE feature dimension")
    trained_on: str | None = Field(
        default=None,
        description="Model the SAE was trained on",
    )
    trained_layer: int | None = Field(
        default=None,
        description="Layer the SAE was trained for",
    )
    width: str | None = Field(
        default=None,
        description="SAE width (e.g., '16k', '65k')",
    )
    average_l0: int | None = Field(
        default=None,
        description="Average L0 sparsity value",
    )
    file_size_bytes: int | None = Field(
        default=None,
        description="Size on disk in bytes",
    )
    status: SAEStatus = Field(..., description="Current SAE status")
    error_message: str | None = Field(
        default=None,
        description="Error message if status is ERROR",
    )
    created_at: datetime = Field(..., description="When the SAE was added")
    updated_at: datetime = Field(..., description="When the SAE was last updated")

    encode: SAEEncodeFacts | None = Field(
        default=None,
        description="ENH-018 049: the encode rule served for a cached SAE; None when not cached, unreadable or refused",
    )
    encode_refusal: SAEEncodeRefusal | None = Field(
        default=None, description="ENH-018 049: the SAE_ENCODE_UNSUPPORTED refusal its cfg draws, or None",
    )

    model_config = {"from_attributes": True}

    @classmethod
    def from_sae(cls, sae: Any) -> "SAEMetadata":
        """
        Create a response from an ORM model.

        Args:
            sae: The SAE ORM instance.

        Returns:
            SAEMetadata populated from the ORM model.
        """
        return cls.model_validate(sae)


class AttachmentStatus(BaseModel):
    """Response schema for SAE attachment status."""

    is_attached: bool = Field(..., description="Whether an SAE is attached")
    sae_id: str | None = Field(
        default=None,
        description="ID of attached SAE",
    )
    layer: int | None = Field(
        default=None,
        description="Layer where SAE is attached",
    )
    memory_usage_mb: int | None = Field(
        default=None,
        description="GPU memory used by SAE in MB",
    )
    steering_enabled: bool = Field(
        default=False,
        description="Whether steering is enabled",
    )
    monitoring_enabled: bool = Field(
        default=False,
        description="Whether monitoring is enabled",
    )
    steering_apply_count: int = Field(
        default=0,
        description=(
            "Number of forward passes in which the steering delta was applied. "
            "Stays 0 if the steering hook never fired (diagnostic for verifying "
            "steering is active under torch.compile)."
        ),
    )


class AttachSetItem(BaseModel):
    """One (sae_id, layer) pair to attach in a multi-SAE set (Feature 12)."""

    sae_id: str = Field(..., min_length=1, max_length=SAE_ID_MAX_LENGTH, description="SAE id to attach")
    layer: int = Field(..., ge=0, description="Layer index to attach it to")


class AttachSetRequest(BaseModel):
    """Request schema for attaching several SAEs at once (Feature 12)."""

    saes: list[AttachSetItem] = Field(
        ..., min_length=1, max_length=16, description="SAEs to attach (1–16)"
    )


class AttachSetResponse(BaseModel):
    """Response schema for the multi-SAE attach-set operation."""

    status: str = Field(..., description="'attached'")
    entries: list[dict] = Field(
        default_factory=list, description="Per-request attach outcome"
    )
    attached_count: int = Field(..., description="Total attached entries after the call")
    total_memory_usage_mb: int = Field(..., description="Summed attached-set VRAM in MB")
    vram_envelope_mb: int = Field(..., description="Configured VRAM envelope in MB")
    vram_warning: bool = Field(..., description="True when the set exceeds the envelope")


class AttachedEntrySchema(BaseModel):
    """One attached ``(sae_id, layer)`` entry in the multi-SAE set (Feature 12)."""

    sae_id: str = Field(..., description="Attached SAE id")
    layer: int = Field(..., description="Layer the SAE is attached to")
    memory_usage_mb: int | None = Field(
        default=None, description="GPU memory used by this SAE in MB"
    )
    steering_enabled: bool = Field(default=False)
    monitoring_enabled: bool = Field(default=False)
    steering_apply_count: int = Field(default=0)


class AttachmentStatusSet(BaseModel):
    """Plural attachment status across all attached SAEs (Feature 12).

    Back-compat: single-SAE clients keep using ``AttachmentStatus``; this is
    the additive plural view for multi-SAE circuit serving.
    """

    is_attached: bool = Field(..., description="Whether any SAE is attached")
    count: int = Field(..., description="Number of attached (sae_id, layer) entries")
    entries: list[AttachedEntrySchema] = Field(
        default_factory=list, description="Per-SAE attachment entries"
    )
    total_memory_usage_mb: int | None = Field(
        default=None, description="Summed GPU memory of the attached set in MB"
    )
    vram_envelope_mb: int | None = Field(
        default=None, description="Configured VRAM close-out envelope"
    )
    vram_warning: bool = Field(
        default=False,
        description="True when the attached-set memory exceeds the envelope",
    )


class CompatibilityResult(BaseModel):
    """Response schema for SAE-model compatibility check."""

    compatible: bool = Field(..., description="Whether SAE is compatible with model")
    errors: list[str] = Field(
        default_factory=list,
        description="Compatibility errors (if any)",
    )
    warnings: list[str] = Field(
        default_factory=list,
        description="Compatibility warnings",
    )
    encode: SAEEncodeFacts | None = Field(default=None, description="ENH-018 049 (FTDD 5): the served encode rule")
    encode_refusal: SAEEncodeRefusal | None = Field(
        default=None, description="ENH-018 049: the SAE_ENCODE_UNSUPPORTED refusal, layer included, or None",
    )


class SAEListResponse(BaseModel):
    """Response schema for SAE list endpoint."""

    saes: list[SAEMetadata] = Field(
        ...,
        description="List of SAEs",
    )
    total: int = Field(..., description="Total number of SAEs")
    attachment: AttachmentStatus = Field(
        ...,
        description="Current attachment status",
    )


class AttachResponse(BaseModel):
    """Response schema for SAE attach operation."""

    status: str = Field(..., description="Operation status")
    sae_id: str = Field(..., description="SAE ID")
    layer: int = Field(..., description="Attached layer")
    memory_usage_mb: int = Field(..., description="GPU memory used in MB")
    warnings: list[str] = Field(
        default_factory=list,
        description="Compatibility warnings",
    )
    layer_module_path: str | None = Field(
        default=None,
        description=(
            "Dotted path of the model submodule the steering hook was installed "
            "on (e.g. 'model.layers.12'), for operator verification."
        ),
    )


class DetachResponse(BaseModel):
    """Response schema for SAE detach operation."""

    status: str = Field(..., description="Operation status")
    sae_id: str = Field(..., description="SAE ID")
    memory_freed_mb: int = Field(..., description="GPU memory freed in MB")
    # RR-8 (contract v1.31): what the detach turned off first, because it steered through this SAE.
    deactivated_circuits: list[dict[str, str]] = Field(
        default_factory=list,
        description="Circuits deactivated because they steered through this SAE: {id, name, kind}")
    deactivated_profiles: list[dict[str, str]] = Field(
        default_factory=list,
        description="The profile or cluster deactivated because it steered through this SAE: "
                    "{id, name, kind} (kind 'profile' or 'cluster')")
    warnings: list[str] = Field(
        default_factory=list, description="A deactivation that failed; the row may still read active")


class DeleteResponse(BaseModel):
    """Response schema for SAE delete operation."""

    status: str = Field(..., description="Operation status")
    sae_id: str = Field(..., description="SAE ID")
    freed_disk_mb: float = Field(..., description="Disk space freed in MB")


class SteeringFeatureNorm(BaseModel):
    """One steered feature's size in the residual stream (ENH-018 049 FR-049.15)."""

    decoder_norm: float = Field(..., description="‖d_i‖: the L2 norm of the feature's decoder row W_dec[i, :]")
    push_norm: float = Field(..., description="|s_i|·‖d_i‖: the L2 norm this feature adds to the residual stream")


class SteeringRangeInfo(BaseModel):
    """The steering range and where its value comes from (ENH-018 049 FR-049.11, FR-049.23)."""

    value: float = Field(..., description="Largest |strength x intensity| served; beyond it is refused, never clamped")
    source: dict[str, str] = Field(..., description="Where the value comes from, e.g. {kind: to_be_measured, ref}")


class SteeringStatus(BaseModel):
    """Response schema for steering status."""

    enabled: bool = Field(..., description="Whether steering is enabled")
    values: dict[int, float] = Field(
        default_factory=dict,
        description="Current steering values (feature_idx -> value)",
    )
    # DEF-8 (operator ENH015-DEF8, 2026-12-01; train S-7; answers contract revision 6): the attached SAE these
    # values belong to, so a caller with several SAEs attached can tell what it steered. Null when none is attached.
    sae_id: Optional[str] = Field(
        default=None, description="The attached SAE this steering is on; null when no SAE is attached")
    layer: Optional[int] = Field(
        default=None, description="The layer of that SAE; null when no SAE is attached")
    # ENH-018 049 (FR-049.15, FR-049.11): the unit strengths are in, each steered feature's decoder and push norms,
    # and the range with its source.
    strength_unit: str = Field(
        default="raw_decoder_absolute",
        description="The unit of every strength served: an absolute multiple of the raw decoder row W_dec[i, :]")
    norms: dict[int, SteeringFeatureNorm] = Field(
        default_factory=dict, description="Per steered feature: its decoder norm and the norm it pushes")
    range: Optional[SteeringRangeInfo] = Field(default=None, description="The steering range and its source")


class DownloadResponse(BaseModel):
    """Response schema for SAE download initiation."""

    sae_id: str = Field(..., description="SAE ID")
    status: str = Field(
        default="downloading",
        description="Download status",
    )
    message: str = Field(
        default="Download started",
        description="Status message",
    )


class CancelResponse(BaseModel):
    """Response schema for SAE download cancellation."""

    sae_id: str = Field(..., description="SAE ID")
    status: str = Field(..., description="Current SAE status")
    message: str = Field(
        default="Download cancelled",
        description="Status message",
    )


class PreviewSAERequest(BaseModel):
    """Request schema for previewing an SAE repository."""

    repository_id: str = Field(
        ...,
        pattern=r"^[\w-]+/[\w.-]+$",
        max_length=255,
        description="HuggingFace repository ID (e.g., 'google/gemma-scope-2b-pt-res')",
        examples=["google/gemma-scope-2b-pt-res", "jbloom/gemma-2-2b-res-jb"],
    )
    revision: str = Field(
        default="main",
        max_length=100,
        description="Git revision (branch, tag, or commit hash)",
    )
    hf_token: Annotated[str | None, Field(exclude=True)] = Field(
        default=None,
        max_length=255,
        description="HuggingFace access token for gated repositories (never logged or serialized)",
    )


class SAEFileInfo(BaseModel):
    """Information about a single SAE file in a repository."""

    path: str = Field(..., description="File path within the repository")
    size_bytes: int = Field(default=0, description="File size in bytes")
    layer: int | None = Field(default=None, description="Layer number extracted from path")
    width: str | None = Field(default=None, description="SAE width (e.g., '16k')")


class PreviewSAEResponse(BaseModel):
    """Response schema for SAE repository preview."""

    repository_id: str = Field(..., description="HuggingFace repository ID")
    revision: str = Field(..., description="Git revision")
    model_id: str | None = Field(
        default=None,
        description="Model ID extracted from repository name",
    )
    files: list[SAEFileInfo] = Field(
        default_factory=list,
        description="List of SAE files in the repository",
    )
    total_files: int = Field(..., description="Total number of SAE files found")

"""
Pydantic schemas for Model API endpoints.
"""

from datetime import datetime
from typing import Annotated, Any

from pydantic import BaseModel, Field, field_validator, model_validator

from miserver.db.models.model import ModelSource, ModelStatus, QuantizationType
from miserver.api.schemas.lease import LeaseSummary


class ModelDownloadRequest(BaseModel):
    """Request schema for downloading a model."""

    source: ModelSource = Field(
        ...,
        description="Source of the model (huggingface or local)",
    )
    repo_id: str | None = Field(
        default=None,
        pattern=r"^[\w-]+/[\w.-]+$",
        max_length=255,
        description="HuggingFace repository ID (e.g., 'google/gemma-2-2b')",
        examples=["google/gemma-2-2b", "meta-llama/Llama-3.2-3B"],
    )
    local_path: str | None = Field(
        default=None,
        max_length=500,
        description="Path to local model directory",
    )
    quantization: QuantizationType = Field(
        default=QuantizationType.Q4,
        description="Quantization level for the model",
    )
    trust_remote_code: bool = Field(
        default=False,
        description="Whether to trust remote code (required for some models)",
    )
    hf_token: Annotated[str | None, Field(exclude=True)] = Field(
        default=None,
        description="HuggingFace access token for gated models (never logged)",
    )
    custom_name: str | None = Field(
        default=None,
        max_length=100,
        description="Optional custom display name for the model",
    )
    revision: str | None = Field(
        default=None,
        max_length=100,
        description="Git revision (branch, tag, or commit hash) to download",
    )
    gguf_files: list[str] | None = Field(
        default=None,
        max_length=64,
        description=(
            "Exact repo-relative paths of the ONE quantization to download. "
            "Omit for an ordinary model, which downloads the whole repo. Pass "
            "EVERY file of a split quantization — a subset yields a directory "
            "that looks complete and a model that cannot load."
        ),
        examples=[["Qwen2.5-7B-Instruct-Q4_K_M.gguf"]],
    )
    gguf_label: str | None = Field(
        default=None,
        max_length=64,
        description=(
            "The quantization's label (Q4_K_M, IQ4_XS). Distinguishes downloads "
            "that share a coarse QuantizationType — Q4_K_M, Q4_K_S and Q4_0 are "
            "all 'Q4' — which would otherwise collide on one cache directory."
        ),
    )

    @field_validator("gguf_files")
    @classmethod
    def validate_gguf_files(cls, v: list[str] | None) -> list[str] | None:
        """Reject traversal sequences and non-GGUF paths.

        These become `allow_patterns` for snapshot_download. A '..' component
        could widen the pattern to match files the caller never chose. Repo
        files are remote, so this is input integrity rather than a local
        filesystem risk — the same reasoning as the SAE download path, whose
        validator this mirrors.

        An EMPTY list is rejected rather than accepted: an empty allow list
        matches nothing, and the download would report success over an empty
        directory. Absent means "whole repo"; present means "these files".
        """
        if v is None:
            return v
        if not v:
            raise ValueError(
                "gguf_files may not be empty — omit it to download the whole repository"
            )
        from pathlib import PurePosixPath

        for path in v:
            if path.startswith("/") or ".." in PurePosixPath(path).parts:
                raise ValueError(
                    "gguf_files entries must be relative paths with no '..' components"
                )
            if not path.lower().endswith(".gguf"):
                raise ValueError(f"gguf_files entries must be .gguf files, got: {path}")
        return v

    @model_validator(mode="after")
    def validate_source_fields(self) -> "ModelDownloadRequest":
        """Validate that required fields are present based on source."""
        if self.source == ModelSource.HUGGINGFACE and not self.repo_id:
            raise ValueError("repo_id is required for HuggingFace source")
        if self.source == ModelSource.LOCAL and not self.local_path:
            raise ValueError("local_path is required for local source")
        return self

    @field_validator("local_path")
    @classmethod
    def validate_local_path(cls, v: str | None) -> str | None:
        """Validate that local_path is an absolute path outside system directories."""
        if v is None:
            return v
        if not v.startswith("/"):
            raise ValueError("local_path must be an absolute path")
        # Normalise to collapse any .. segments before the prefix check.
        from pathlib import Path
        try:
            normalised = str(Path(v).resolve())
        except (ValueError, OSError):
            raise ValueError("local_path contains invalid characters")
        # Block directories that can never contain model files and whose
        # existence could be probed via error messages.
        _BLOCKED = ("/proc", "/sys", "/dev", "/run", "/boot", "/etc", "/var/run", "/tmp")
        for blocked in _BLOCKED:
            if normalised == blocked or normalised.startswith(blocked + "/"):
                raise ValueError(
                    f"local_path may not point to system directory: {blocked}"
                )
        return v


class ModelPreviewRequest(BaseModel):
    """Request schema for previewing a model before download."""

    repo_id: str = Field(
        ...,
        pattern=r"^[\w-]+/[\w.-]+$",
        description="HuggingFace repository ID",
    )
    revision: str | None = Field(
        default=None,
        max_length=100,
        description="Git revision (branch, tag, or commit hash) to inspect",
    )
    hf_token: Annotated[str | None, Field(exclude=True)] = Field(
        default=None,
        description="HuggingFace access token for gated models",
    )


class SizeEstimate(BaseModel):
    """Estimated size for a model at different quantization levels."""

    disk_mb: int = Field(..., description="Estimated disk size in MB")
    memory_mb: int = Field(..., description="Estimated VRAM requirement in MB")


class GGUFFileInfo(BaseModel):
    """One `.gguf` file within a quantization."""

    path: str = Field(..., description="Repo-relative path")
    size_bytes: int = Field(..., description="Exact size, from HuggingFace file metadata")


class GGUFQuantInfo(BaseModel):
    """One selectable GGUF quantization.

    The unit here is a QUANTIZATION, not a file. On large models a quant is
    split into numbered parts inside its own directory, and downloading one part
    produces a directory that looks populated and a model that cannot load. Every
    quant on a 7B repo happens to be a single file, which is why this distinction
    is easy to miss and expensive to get wrong.

    Sizes are MEASURED, never estimated from a parameter count — for a
    mixed-precision quant a bytes-per-parameter figure means nothing.
    """

    label: str = Field(..., description="Quantization label, e.g. Q4_K_M, IQ4_XS, F16")
    files: list[GGUFFileInfo] = Field(..., description="Every file this quant needs")
    total_size_bytes: int = Field(..., description="Sum of the files' true sizes")
    is_split: bool = Field(
        default=False, description="Whether this quant is split across several files"
    )
    quant_parsed: bool = Field(
        default=True,
        description=(
            "False when the label could not be read from the filename and is the "
            "filename itself. The file is still selectable; it is just not named "
            "by a recognised quantization token."
        ),
    )


class ModelPreviewResponse(BaseModel):
    """Response schema for model preview."""

    name: str = Field(..., description="Model name")
    params: str | None = Field(default=None, description="Parameter count (e.g., '2.5B')")
    architecture: str | None = Field(default=None, description="Model architecture / pipeline tag")
    requires_trust_remote_code: bool = Field(
        default=False,
        description="Whether the model requires trust_remote_code",
    )
    is_gated: bool = Field(
        default=False,
        description="Whether the model is gated and requires authentication",
    )
    estimated_sizes: dict[str, SizeEstimate] | None = Field(
        default=None,
        description="Estimated sizes for each quantization level",
    )
    downloads: int = Field(default=0, description="Total downloads from HuggingFace")
    likes: int = Field(default=0, description="Total likes on HuggingFace")
    tags: list[str] | None = Field(default=None, description="Model tags from HuggingFace")
    pipeline_tag: str | None = Field(default=None, description="Pipeline tag (e.g., text-generation)")
    model_type: str | None = Field(default=None, description="Model type from config (e.g., llama)")
    architectures: list[str] | None = Field(
        default=None, description="Model architectures from config (e.g., ['LlamaForCausalLM'])"
    )
    license: str | None = Field(default=None, description="Model license")
    language: str | list[str] | None = Field(default=None, description="Model language(s)")
    revision: str | None = Field(
        default=None,
        description="Resolved commit the listing and sizes were measured against",
    )
    gguf_quants: list[GGUFQuantInfo] | None = Field(
        default=None,
        description=(
            "GGUF quantizations offered by this repo, smallest first. None or "
            "empty for an ordinary safetensors repo — which is the signal the UI "
            "branches on."
        ),
    )
    gguf_companions: list[GGUFFileInfo] | None = Field(
        default=None,
        description=(
            "Sidecar .gguf files that are NOT servable models — chiefly the "
            "multimodal projector (mmproj) a VLM needs to see images. Reported "
            "so the information is not lost: a quantization downloaded without "
            "its projector loads as a silently text-only model. Which projector "
            "precision to pair with a given quant is a serving decision."
        ),
    )
    gguf_architecture: str | None = Field(
        default=None, description="Architecture from HuggingFace's GGUF metadata, when indexed"
    )
    gguf_context_length: int | None = Field(
        default=None, description="Context length from HuggingFace's GGUF metadata, when indexed"
    )
    gguf_total_params: int | None = Field(
        default=None, description="Parameter count from HuggingFace's GGUF metadata, when indexed"
    )


class ModelLoadRequest(BaseModel):
    """Optional body for POST /api/models/{id}/load."""

    gpu: int | str | None = Field(
        default=None,
        description=(
            "Which GPU to load on: null or 'auto' for the card with the most "
            "free memory that fits (split across the fewest cards when none "
            "does), 'all' to split across every visible card, a CUDA index "
            "(0, 1, ...), or a GPU UUID as nvidia-smi prints it (GPU-...). A "
            "named card, or 'all', that lacks the memory is refused, never "
            "swapped for other cards or the CPU."
        ),
        examples=[None, "auto", "all", 1, "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"],
    )

    @field_validator("gpu", mode="before")
    @classmethod
    def validate_gpu(cls, v: Any) -> int | str | None:
        """Normalise to None (auto), 'all', an index, or a `GPU-...` UUID; reject the rest.

        Checked BEFORE coercion so `true` is not read as card 1, and a typo is
        a 422 rather than a load that quietly picks a card nobody chose.
        """
        from miserver.ml.gpu_placement import parse_gpu_request

        return parse_gpu_request(v)

    context_ceiling: int | str | None = Field(
        default=None,
        description=(
            "GGUF models only: the most context to load with, for THIS load, in tokens; 'max' "
            "(or 0) for as large a window as fits on the card, up to the length the model "
            "declares. Null uses the model's own setting (PUT /api/models/{id}/context-ceiling), "
            "else the server's GGUF_CONTEXT_LENGTH. Refused (422) on a transformers model, below "
            "2048, or above the declared length. An agent's request carries it to the approval "
            "card and its request_digest."
        ),
        examples=[None, "max", 65536],
    )

    @field_validator("context_ceiling", mode="before")
    @classmethod
    def validate_context_ceiling(cls, v: Any) -> int | None:
        """Normalise to None, 0 ("max") or a token count; a typo is a 422, never a guess."""
        from miserver.services.context_ceiling import parse_ceiling

        return parse_ceiling(v)

    gpu_uuid: str | None = Field(
        default=None,
        max_length=128,
        description=(
            "The one card to load on, by its UUID as nvidia-smi prints it (GPU-...). Checked "
            "against the cards miServer sees now (422 GPU_UUID_UNKNOWN, details.live_gpu_uuids, "
            "when none matches), again when an approved load runs. The model goes on exactly that "
            "card or the load is refused, never placed elsewhere. Omitted or null: `gpu` decides "
            "(automatic by default). Not sent together with a `gpu` other than null/'auto'."
        ),
        examples=[None, "GPU-aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"],
    )

    @field_validator("gpu_uuid", mode="before")
    @classmethod
    def validate_gpu_uuid(cls, v: Any) -> str | None:
        """A string, trimmed and normalised to `GPU-...` when it parses; blank is null. Liveness is the route's."""
        if v is None:
            return None
        if not isinstance(v, str):
            raise ValueError("gpu_uuid must be a GPU UUID string (GPU-...)")
        text = v.strip()
        if not text:
            return None
        from miserver.ml.gpu_placement import normalize_gpu_uuid

        return normalize_gpu_uuid(text) or text

    @model_validator(mode="after")
    def _one_card_choice(self) -> "ModelLoadRequest":
        if self.gpu_uuid is not None and self.gpu is not None:
            raise ValueError("send gpu_uuid or gpu, not both")
        return self

    @property
    def wanted_gpu(self) -> int | str | None:
        """What the load places by: the live-checked `gpu_uuid`, else `gpu`."""
        return self.gpu_uuid if self.gpu_uuid is not None else self.gpu


class ContextCeilingRequest(BaseModel):
    """Body for PUT /api/models/{id}/context-ceiling."""

    context_ceiling: int | str | None = Field(
        ...,
        description=(
            "The most context this GGUF model is loaded with, in tokens, at every later load "
            "(the OpenAI path's auto-loads included); 'max' (or 0) for as large a window as fits, "
            "up to the declared length; null to go back to the server's GGUF_CONTEXT_LENGTH. "
            "The loaded window does not change until the model is loaded again."
        ),
        examples=["max", 131072, None],
    )

    @field_validator("context_ceiling", mode="before")
    @classmethod
    def validate_context_ceiling(cls, v: Any) -> int | None:
        from miserver.services.context_ceiling import parse_ceiling

        return parse_ceiling(v)


class ModelPlacement(BaseModel):
    """Where the loaded model lives and how that was decided."""

    mode: str = Field(
        ...,
        description=(
            "'single' (one card), 'shard' (split across GPUs, never the CPU for a "
            "transformers model), or 'cpu' (GGUF only). Servers before 2026-09-14 "
            "reported an unplanned split as 'all'."
        ),
    )
    reason: str = Field(
        ...,
        description=(
            "most_free_card_fits | requested_card | requested_all_cards | "
            "no_single_card_fits | size_unknown | no_gpu"
        ),
    )
    requested: int | str | None = Field(
        default=None, description="The card asked for ('all' for every card), if any"
    )
    required_mb: int = Field(0, description="Memory the placement was sized for")
    capacity_mb: int = Field(0, description="Free memory of the card(s) used, at decision time")
    devices: list[str] = Field(default_factory=list, description="Devices the model holds tensors on")
    gpu_indices: list[int] = Field(default_factory=list, description="CUDA indices the model uses")
    memory_by_device_mb: dict[str, int] = Field(
        default_factory=dict, description="Memory the load consumed on each card, in MB"
    )
    planned_mb_by_device: dict[str, int] = Field(
        default_factory=dict,
        description="A split's planned share on each card, in MB; empty for one card",
    )
    budget_mb_by_device: dict[str, int] = Field(
        default_factory=dict,
        description=(
            "What each card of a split could hold after its runtime reserve, in MB; "
            "empty for one card"
        ),
    )
    # 044 SH9 (FR-044.12): `gpu_placement` sends it (ml/gpu_placement.py:521) and the response model
    # dropped it. Placements recorded before it existed carry none, hence the empty default.
    working_mb_by_device: dict[str, int] = Field(
        default_factory=dict,
        description="Each card's working memory a request needs beside the KV cache, in MB",
    )


class ModelResponse(BaseModel):
    """Response schema for a single model."""

    id: int = Field(..., description="Unique model identifier")
    name: str = Field(..., description="Display name for the model")
    source: ModelSource = Field(..., description="Source of the model")
    repo_id: str | None = Field(
        default=None,
        description="HuggingFace repository ID",
    )
    local_path: str | None = Field(
        default=None,
        description="Path to local model directory",
    )
    params: str | None = Field(
        default=None,
        description="Parameter count (e.g., '2.5B')",
    )
    architecture: str | None = Field(
        default=None,
        description="Model architecture",
    )
    quantization: QuantizationType = Field(
        ...,
        description="Quantization level (coarse bucket)",
    )
    gguf_label: str | None = Field(
        default=None,
        description=(
            "The EXACT GGUF quantization (Q5_K_M, IQ4_XS), when this model is a "
            "single GGUF file. '' or null for an ordinary model. Prefer this "
            "over `quantization` for display: the coarse enum has five members "
            "and cannot tell Q4_K_M from Q4_0, so a card showing only the bucket "
            "reports a quantization that was never chosen."
        ),
    )
    revision: str | None = Field(
        default=None,
        description="The pinned commit this model was downloaded from",
    )
    disk_size_mb: int | None = Field(
        default=None,
        description="Size on disk in MB",
    )
    estimated_memory_mb: int | None = Field(
        default=None,
        description="Estimated VRAM requirement in MB",
    )
    status: ModelStatus = Field(..., description="Current model status")
    error_message: str | None = Field(
        default=None,
        description="Error message if status is ERROR",
    )
    locked: bool = Field(
        default=False,
        description="Whether the model is locked for steering (prevents auto-unload)",
    )
    download_progress: int | None = Field(
        default=None,
        description="Download progress percentage (0-100) when status is DOWNLOADING",
    )
    probe_capacity: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Per-model probe limits (single-model GET only): measured step time and probe cost "
            "lines, configured and effective limits, the limits they imply, and the armed set "
            "against each budget when this model is resident"
        ),
    )
    created_at: datetime = Field(..., description="When the model was added")
    updated_at: datetime = Field(..., description="When the model was last updated")
    loaded_at: datetime | None = Field(
        default=None,
        description="When the model was loaded into memory",
    )
    # Runtime properties (only populated when model is loaded)
    num_parameters: int | None = Field(
        default=None,
        description="Number of model parameters (only available when loaded)",
    )
    memory_footprint: int | None = Field(
        default=None,
        description="Actual memory usage in bytes (only available when loaded)",
    )
    device: str | None = Field(
        default=None,
        description="Device the model is loaded on (only available when loaded)",
    )
    dtype: str | None = Field(
        default=None,
        description="Data type of model weights (only available when loaded)",
    )
    placement: ModelPlacement | None = Field(
        default=None,
        description="Card(s) the model is on and per-card memory (only available when loaded)",
    )
    context_ceiling: int | None = Field(
        default=None,
        description=(
            "GGUF: this model's context ceiling in tokens (0 = max: as large as fits, up to the "
            "declared length); null = the server's GGUF_CONTEXT_LENGTH"
        ),
    )
    context_length: int | None = Field(
        default=None,
        description="The context window the loaded model was ACTUALLY created with (only when loaded)",
    )
    kv_cache_type: str | None = Field(
        default=None,
        description=(
            "GGUF: the KV-cache type the loaded context was created with (q8_0, f16, ...), which "
            "is f16 when the configured type was refused (only when loaded)"
        ),
    )
    supports_embeddings: bool | None = Field(
        default=None,
        description=(
            "Whether the loaded instance answers /v1/embeddings: false when a GGUF model was "
            "loaded without them (gguf_load.embeddings_reason says why) (only when loaded)"
        ),
    )
    gguf_load: dict[str, Any] | None = Field(
        default=None,
        description=(
            "GGUF: why the load got its cache type, embeddings and window — kv_cache_type and "
            "kv_cache_reason, embeddings and embeddings_reason, context {ceiling, ceiling_source, "
            "declared, predicted_fit, started_at, loaded}, kv_geometry, every attempt and any "
            "isolation probe, headroom {required_mb, free_mb_after_load per card, ok} and "
            "decode_check {mode, tokens, ok, step_downs, trials} (only when loaded)"
        ),
    )
    lease: LeaseSummary | None = Field(
        default=None,
        description=(
            "The live lease on this model (Feature 29): holder, reason, expiry. Never the "
            "lease ID. Null when the model is not leased."
        ),
    )

    model_config = {"from_attributes": True}

    @classmethod
    def from_model(cls, model: Any) -> "ModelResponse":
        """
        Create a response from an ORM model.

        Args:
            model: The Model ORM instance.

        Returns:
            ModelResponse populated from the ORM model.
        """
        return cls.model_validate(model)


class ModelListResponse(BaseModel):
    """Response schema for model list endpoint."""

    models: list[ModelResponse] = Field(
        ...,
        description="List of models",
    )
    total: int = Field(..., description="Total number of models")
    loaded_model_id: int | None = Field(
        default=None,
        description="ID of the currently loaded model (if any)",
    )

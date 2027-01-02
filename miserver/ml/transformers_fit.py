"""Transformers card fit: KV-cache spec, per-card fit, split layout and the load plan (moved from model_loader.py, A29; model_loader re-exports every name)."""

from __future__ import annotations

import importlib

import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Iterable, Optional
from miserver.core.errors import (
    InsufficientMemoryError,
    UnsupportedQuantizationError,
)
from miserver.ml.memory_utils import MEMORY_OVERHEAD_FACTOR
from miserver.ml.native_dtype import resolve_for_config, rule_quantization
from miserver.ml.working_memory import (
    ALLOCATOR_OVERHEAD_FRACTION,
    WorkingMemory,
    bnb_quantized_bytes_by_module,
    bnb_staging_mb,
)
from miserver.ml.gpu_placement import (
    ALL,
    BNB_MAX_MEMORY_FACTOR,
    MODE_SINGLE,
    REASON_MOST_FREE,
    REASON_NO_SINGLE_CARD,
    REASON_REQUESTED,
    REASON_REQUESTED_ALL,
    GpuInfo,
    GpuRequest,
    Placement,
    ShardRule,
    choose_gpu,
    find_gpu,
    parse_gpu_request,
    plan_shard,
    refuse_cards_left_out_of_all,
    shard_refusal,
    transformers_shard_rule,
)


class _Origin:
    """Reads `miserver.ml.model_loader` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.ml.model_loader"), name)


_ml = _Origin()


#: The KV cache of a transformers load holds tensors at the model's load dtype: 2 bytes an element
#: for a 16-bit load (bfloat16 or float16), 4 for an FP32 row, which now really loads float32
#: (`ml/native_dtype.py`). Nothing on the transformers path quantizes the cache: KV_CACHE_MODE is
#: "dynamic" or "static", and GGUF_KV_CACHE_TYPE (q8_0) applies to llama.cpp alone.
TRANSFORMERS_KV_BYTES = 2


def kv_bytes_for(load_dtype: str) -> int:
    """Bytes per KV element at a load dtype: 4 for float32, else 2."""
    return 4 if load_dtype == "float32" else 2


#: Layer types as transformers' DynamicCache reads them (transformers 5.15.1,
#: cache_utils.get_layer_types_and_kwargs and DYNAMIC_LAYER_TYPE_MAPPING), with
#: the legacy names configuration_utils remaps ("attention", "mamba"). A type
#: not listed here is not sized: the load falls back to the slack.
_KV_FULL_LAYERS = frozenset({"full_attention", "attention", "hybrid"})


#: Sliding and chunked layers keep only their window of tokens
#: (DynamicSlidingWindowLayer); the value names the config field holding it.
_KV_WINDOWED_LAYERS = {
    "sliding_attention": "sliding_window",
    "hybrid_sliding": "sliding_window",
    "chunked_attention": "attention_chunk_size",
}


#: Layers with no per-token cache. Their convolution or recurrent state is fixed
#: in size and NOT counted: it cannot be derived exactly from every config.
_KV_FREE_LAYERS = frozenset({"conv", "linear_attention", "mamba", "moe", "mlp"})


#: Config fields meaning a token's cache is not 2 x key-value heads x head_dim a
#: layer: multi-head latent attention, layers reusing another's cache (whose
#: donor layer also keeps a full-length copy outside the cache), and
#: cross-attention to an encoder.
#:
#: NOT `attention_k_eq_v` (Gemma 4's global layers use their keys as values). The
#: cache still stores keys and values as two tensors, shaped by the layer's own
#: override (per_layer_config), so the formula holds; listed here, every
#: checkpoint declaring it fell back to the slack. Measured against transformers
#: 5.15.1's DynamicCache by test_kv_spec_against_real_cache. Review round 5.
_KV_UNSIZED_FIELDS = (
    "kv_lora_rank",
    "num_kv_shared_layers",
    "cross_attention_layers",
)


def refuse_unsupported_quantization(
    quantization: str, is_pre_quantized: bool, estimated_memory_mb: int
) -> None:
    """Refuse Q2 on a transformers checkpoint that is not already quantized.

    bitsandbytes has no 2-bit mode, so ModelLoadContext.load gives it no
    quantization config and it loads unquantized at 16 bits. See decide_transformers_placement.
    """
    if quantization.upper() == "Q2" and not is_pre_quantized:
        raise UnsupportedQuantizationError(
            "Q2 cannot be loaded as a transformers model: bitsandbytes has no 2-bit "
            "mode, so this checkpoint would load unquantized at 16 bits, eight times "
            "the memory its Q2 estimate assumes. Load it as Q4, Q8 or FP16, or serve a "
            "Q2 GGUF of the model.",
            details={
                "quantization": quantization,
                "estimated_memory_mb": estimated_memory_mb,
                "loads_as": "16-bit (the checkpoint's own precision)",
            },
        )


def split_max_memory_factor(
    quantization: str, is_pre_quantized: bool, pre_quantized_factor: float
) -> float:
    """What transformers multiplies a split's `max_memory` by for this load.

    Only Q4 and Q8 get a BitsAndBytesConfig in ModelLoadContext.load, and only
    for a checkpoint that is not already quantized. A pre-quantized checkpoint
    gets the quantizer its own config names, with that quantizer's factor.
    """
    if is_pre_quantized:
        return pre_quantized_factor
    if quantization.upper() in ("Q4", "Q8"):
        return BNB_MAX_MEMORY_FACTOR
    return 1.0


def _architecture_name(config: Any) -> str:
    architectures = getattr(config, "architectures", None) or []
    if architectures and isinstance(architectures[0], str):
        return architectures[0]
    return str(getattr(config, "model_type", None) or type(config).__name__)


def _positive_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


@dataclass(frozen=True)
class KvCacheSpec:
    """What one token of KV cache costs each decoder layer, as transformers allocates it.

    `bytes_per_token[i]` is 2 x key-value heads x head_dim x TRANSFORMERS_KV_BYTES
    for a layer with a cache and 0 for one without; `token_cap[i]` is a sliding
    or chunked layer's window — all the tokens it keeps — or None.
    """

    architecture: str
    bytes_per_token: tuple[int, ...]
    token_cap: tuple[Optional[int], ...]
    #: The longest context the model serves: its text config's
    #: `max_position_embeddings`, which InferenceService._check_context_length
    #: enforces on every request. None when the config does not say.
    max_context: Optional[int] = None

    @property
    def num_layers(self) -> int:
        return len(self.bytes_per_token)

    def mb(self, layers: Iterable[int], tokens: int) -> int:
        """The cache of these decoder layers holding `tokens` tokens, in MB, rounded up."""
        total = 0
        for index in layers:
            cap = self.token_cap[index]
            total += self.bytes_per_token[index] * (min(tokens, cap) if cap else tokens)
        return math.ceil(total / (1024 * 1024))


def _layer_config(text: Any, index: int) -> Any:
    """Decoder layer `index`'s config with its own overrides (Gemma 4's global layers)."""
    if not getattr(text, "is_heterogeneous", False):
        return text
    return text.per_layer_config[index]


def kv_cache_spec(config: Any, kv_bytes: int = TRANSFORMERS_KV_BYTES) -> tuple[Optional[KvCacheSpec], str]:
    """The KV cache a model's config says transformers allocates; (None, why) when unsure.

    Mirrors DynamicCache: `layer_types` when the config has it, else every layer
    sliding when `sliding_window` is set, chunked when `attention_chunk_size` is,
    full otherwise. An attention layer costs 2 x key-value heads x head_dim x 2
    bytes a token (keys and values, bfloat16), read per layer so a layer with
    its own head_dim or key-value heads is sized as it is. A sliding or chunked
    layer keeps at most its window. A linear-attention, Mamba or convolution
    layer contributes nothing per token.

    Not derivable, so (None, reason) and the load keeps the 20% slack: an
    encoder-decoder, a config with a field that changes what a token costs
    (_KV_UNSIZED_FIELDS), a layer type transformers may cache in a way this does
    not model, or fields missing.
    """
    architecture = _architecture_name(config)
    if getattr(config, "is_encoder_decoder", False):
        return None, "it is an encoder-decoder model"
    get_text_config = getattr(config, "get_text_config", None)
    text = get_text_config(decoder=True) if callable(get_text_config) else config
    for field_name in _KV_UNSIZED_FIELDS:
        if getattr(text, field_name, None):
            return None, (
                f"its config sets {field_name}, so a token's cache is not "
                "2 x key-value heads x head_dim a layer"
            )
    num_layers = getattr(text, "num_hidden_layers", None)
    if not _positive_int(num_layers):
        return None, "its config has no num_hidden_layers"
    layer_types = getattr(text, "layer_types", None)
    if layer_types is None:
        if getattr(text, "sliding_window", None) is not None:
            layer_types = ["sliding_attention"] * num_layers
        elif getattr(text, "attention_chunk_size", None) is not None:
            layer_types = ["chunked_attention"] * num_layers
        else:
            layer_types = ["full_attention"] * num_layers
    layer_types = list(layer_types)
    if len(layer_types) != num_layers:
        return None, f"its layer_types names {len(layer_types)} layers of {num_layers}"

    bytes_per_token: list[int] = []
    token_cap: list[Optional[int]] = []
    for index, layer_type in enumerate(layer_types):
        if layer_type in _KV_FREE_LAYERS:
            bytes_per_token.append(0)
            token_cap.append(None)
            continue
        if layer_type not in _KV_FULL_LAYERS and layer_type not in _KV_WINDOWED_LAYERS:
            return None, f"layer {index} is a {layer_type!r} layer, which miServer does not size"
        layer = _layer_config(text, index)
        heads = getattr(layer, "num_attention_heads", None)
        kv_heads = getattr(layer, "num_key_value_heads", None) or heads
        head_dim = getattr(layer, "head_dim", None)
        if not _positive_int(head_dim):
            hidden = getattr(layer, "hidden_size", None)
            if not (_positive_int(hidden) and _positive_int(heads) and hidden % heads == 0):
                return None, (
                    f"layer {index} has no head_dim, and hidden_size is not a multiple "
                    "of num_attention_heads"
                )
            head_dim = hidden // heads
        if not _positive_int(kv_heads):
            return None, f"layer {index} has no num_key_value_heads or num_attention_heads"
        cap: Optional[int] = None
        if layer_type in _KV_WINDOWED_LAYERS:
            window_field = _KV_WINDOWED_LAYERS[layer_type]
            window = getattr(layer, window_field, None)
            if not _positive_int(window):
                return None, f"layer {index} is a {layer_type!r} layer with no {window_field}"
            cap = int(window)
        bytes_per_token.append(2 * int(kv_heads) * int(head_dim) * kv_bytes)
        token_cap.append(cap)
    max_context = getattr(text, "max_position_embeddings", None)
    return KvCacheSpec(
        architecture,
        tuple(bytes_per_token),
        tuple(token_cap),
        max_context=int(max_context) if _positive_int(max_context) else None,
    ), ""


def admitted_context(spec: KvCacheSpec, configured: int) -> int:
    """The context a load's KV cache is sized at: TRANSFORMERS_MIN_CONTEXT, or less.

    Never more than the model serves. Every request is refused past the text
    config's `max_position_embeddings` (InferenceService._check_context_length),
    so a cache sized beyond it holds tokens no request can send. Sized at the
    setting, OLMo-2-13B and Vicuna-13B (4,096 each) were refused at 8,192 for
    memory their 8k cache would need, on cards that serve everything they can
    take. Review round 5, 2026-09-14.
    """
    if spec.max_context is not None:
        return min(int(configured), spec.max_context)
    return int(configured)


@dataclass(frozen=True)
class CardFit:
    """One card of a transformers load: its free memory, and what it must hold."""

    index: int
    name: str
    free_mb: int
    weights_mb: int
    kv_mb: int
    context_mb: int
    layers: int
    #: A request's working memory here: its prefill's transient peak and the caching
    #: allocator's share (working_memory.WorkingMemory.card_mb). Hardware acceptance,
    #: 2026-09-14: without it OLMo-2-13B was admitted with 11 MiB to spare and ran out.
    working_mb: int = 0
    #: What a bitsandbytes on-the-fly quantization leaves stranded on this card
    #: (working_memory.bnb_staging_mb).
    staging_mb: int = 0

    @property
    def need_mb(self) -> int:
        return self.weights_mb + self.kv_mb + self.working_mb + self.staging_mb + self.context_mb

    @property
    def short_mb(self) -> int:
        return max(self.need_mb - self.free_mb, 0)

    @property
    def fits(self) -> bool:
        return self.need_mb <= self.free_mb

    def describe(self, tokens: int) -> str:
        verdict = (
            f"{self.short_mb} MiB short" if not self.fits
            else f"{self.free_mb - self.need_mb} MiB to spare"
        )
        staging = (
            f", {self.staging_mb} MiB left behind by quantizing its weights as they load"
            if self.staging_mb
            else ""
        )
        return (
            f"cuda:{self.index} ({self.name}) has {self.free_mb} MiB free for {self.weights_mb} "
            f"MiB of weights, {self.kv_mb} MiB of KV cache at {tokens} tokens over its "
            f"{self.layers} layers, {self.working_mb} MiB of working memory for a "
            f"{tokens}-token request{staging} and a {self.context_mb} MiB CUDA context — {verdict}"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "device": f"cuda:{self.index}",
            "name": self.name,
            "free_mb": self.free_mb,
            "weights_mb": self.weights_mb,
            "kv_mb": self.kv_mb,
            "working_mb": self.working_mb,
            "staging_mb": self.staging_mb,
            "context_mb": self.context_mb,
            "layers": self.layers,
            "need_mb": self.need_mb,
            "short_mb": self.short_mb,
        }


@dataclass(frozen=True)
class SplitLayout:
    """Where transformers' own device map puts a split: MB and decoder layers per device."""

    weights_mb: dict[str, int]
    layers: dict[str, tuple[int, ...]]
    off_gpu: tuple[str, ...] = ()
    #: bitsandbytes' own refusal of a map leaving the GPU, when it raised one.
    engine_message: Optional[str] = None
    #: The devices running what comes before the decoder layers (the embeddings, and
    #: generate's sampling on the input device) and after them (final norm, lm_head).
    input_devices: frozenset[str] = frozenset()
    output_devices: frozenset[str] = frozenset()
    #: The bfloat16 bytes of the weights bitsandbytes quantizes as they load, per device.
    quantized_bytes: dict[str, int] = field(default_factory=dict)


def _device_map_label(device: Any) -> str:
    return f"cuda:{device}" if isinstance(device, int) and not isinstance(device, bool) else str(device)


def _mapped_device(name: str, mapped: dict[str, Any]) -> Any:
    """The device a module lands on: its own map entry, or its nearest mapped ancestor's."""
    best, device = -1, None
    for key, value in mapped.items():
        if key == "" or name == key or name.startswith(key + "."):
            if len(key) > best:
                best, device = len(key), value
    return device


def _mb_by_device(mapped: dict[str, Any], sizes: dict[str, int]) -> dict[str, int]:
    """MiB per device of a device map: the bytes of the modules mapped there, rounded up once.

    Flooring each module's MiB and then summing lost up to a MiB a module: on
    gemma-3-12b-it's two-card map the cards summed to 23,248 MiB of a 23,274 MiB
    model, 26 MiB the fit asked of no card. Review round 5, 2026-09-14.
    """
    total_bytes: dict[str, int] = {}
    for name, device in mapped.items():
        label = _device_map_label(device)
        total_bytes[label] = total_bytes.get(label, 0) + int(sizes.get(name, 0))
    return {label: math.ceil(size / (1024 * 1024)) for label, size in total_bytes.items()}


def _layer_device_labels(name: str, mapped: dict[str, Any]) -> set[str]:
    """Every device holding part of the module `name`: its own entry or nearest ancestor's, else its children's.

    A class with no `_no_split_modules` (BioGPT) lets transformers put one decoder
    layer's submodules on two cards: then neither the layer nor an ancestor is in
    the map, only its children, and the layer resolved to no device — its KV
    cache was counted on no card. Keys and values follow their projections, so
    the layer's cache may sit on any card holding part of it, and it is counted
    on each. Review round 5, 2026-09-14.
    """
    device = _mapped_device(name, mapped)
    if device is not None:
        return {_device_map_label(device)}
    prefix = name + "."
    return {_device_map_label(value) for key, value in mapped.items() if key.startswith(prefix)}


def _decoder_layer_names(model: Any, num_layers: int) -> Optional[list[str]]:
    """The module names of a model's decoder layers, in order; None when they cannot be found."""
    names = {id(module): name for name, module in model.named_modules()}
    try:
        decoder = model.get_decoder()
    except Exception:  # noqa: BLE001 - fall back to the one "layers" list of that length
        decoder = None
    layers = getattr(decoder, "layers", None)
    if isinstance(layers, _ml.torch.nn.ModuleList) and len(layers) == num_layers and id(layers) in names:
        prefix = names[id(layers)]
    else:
        found = [
            name
            for name, module in model.named_modules()
            if isinstance(module, _ml.torch.nn.ModuleList)
            and name.rsplit(".", 1)[-1] == "layers"
            and len(module) == num_layers
        ]
        if len(found) != 1:
            return None
        prefix = found[0]
    return [f"{prefix}.{index}" for index in range(num_layers)]


@dataclass(frozen=True)
class TransformersFit:
    """A checkpoint sized for the per-card fit: its weights as loaded and its KV cache.

    `weights_mb` is what transformers materialises, measured on the meta device
    with the quantizer the load uses (bitsandbytes for Q4/Q8, the checkpoint's own
    for a pre-quantized one). `model`, `hf_quantizer` and `sizes` are kept to
    compute a split's layout the way from_pretrained does.
    """

    architecture: str
    weights_mb: int
    kv: KvCacheSpec
    min_context: int
    context_mb: int
    model: Any = field(repr=False, compare=False)
    hf_quantizer: Any = field(repr=False, compare=False)
    sizes: dict[str, int] = field(repr=False, compare=False)
    #: A request's transient peaks at `min_context` tokens (working_memory.size_working_memory).
    working: Optional[WorkingMemory] = field(default=None, repr=False, compare=False)
    #: The bfloat16 bytes of each weight bitsandbytes quantizes as it loads, by module name.
    quantized_bytes: dict[str, int] = field(default_factory=dict, repr=False, compare=False)

    def kv_mb(self, layers: Optional[Iterable[int]] = None) -> int:
        return self.kv.mb(range(self.kv.num_layers) if layers is None else layers, self.min_context)

    def working_mb(
        self, layers: Iterable[int], *, holds_input: bool = True, holds_output: bool = True
    ) -> int:
        """A request's working memory on a card holding these layers (WorkingMemory.card_mb)."""
        on_card = tuple(layers)
        if self.working is None:
            return 0
        return self.working.card_mb(
            on_card, holds_input=holds_input, holds_output=holds_output, kv_mb=self.kv_mb(on_card)
        )

    @property
    def single_card_mb(self) -> int:
        """What one card holding the whole model needs."""
        everything = range(self.kv.num_layers)
        return (
            self.weights_mb + self.kv_mb() + self.working_mb(everything)
            + bnb_staging_mb(self.quantized_bytes.values()) + self.context_mb
        )

    def card(
        self,
        gpu: GpuInfo,
        weights_mb: int,
        layers: Iterable[int],
        *,
        holds_input: bool = True,
        holds_output: bool = True,
        quantized_bytes: Optional[int] = None,
    ) -> CardFit:
        """One card's figures. By default it holds the whole model: its input, output and every quantized weight."""
        on_card = tuple(layers)
        staged = self.quantized_bytes.values() if quantized_bytes is None else [quantized_bytes]
        return CardFit(
            index=gpu.index,
            name=gpu.name,
            free_mb=gpu.free_mb,
            weights_mb=weights_mb,
            kv_mb=self.kv_mb(on_card),
            context_mb=self.context_mb,
            layers=len(on_card),
            working_mb=self.working_mb(on_card, holds_input=holds_input, holds_output=holds_output),
            staging_mb=bnb_staging_mb(staged),
        )

    def layout(self, placement: Placement) -> Optional[SplitLayout]:
        """transformers' own device map for this split; None when it cannot be computed here."""
        names = _decoder_layer_names(self.model, self.kv.num_layers)
        if names is None:
            _ml.logger.error(
                "transformers_fit_layers_not_found",
                architecture=self.architecture,
                num_layers=self.kv.num_layers,
            )
            return None
        try:
            from transformers.integrations.accelerate import _get_device_map

            max_memory = placement.transformers_max_memory()
            mapped = _get_device_map(
                self.model,
                placement.transformers_device_map(),
                dict(max_memory) if max_memory else None,
                self.hf_quantizer,
            )
        except ValueError as e:
            if _ml._is_offload_refusal(e):
                return SplitLayout({}, {}, ("cpu or disk",), engine_message=str(e))
            _ml._log_unverified(
                _ml._STAGE_ENGINE, e, unverifiable_event="transformers_fit_layout_unknown",
                engine_event="transformers_fit_engine_failed", architecture=self.architecture,
            )
            return None
        except Exception as e:  # noqa: BLE001 - judged by the slack instead
            _ml._log_unverified(
                _ml._STAGE_ENGINE, e, unverifiable_event="transformers_fit_layout_unknown",
                engine_event="transformers_fit_engine_failed", architecture=self.architecture,
            )
            return None
        weights = _mb_by_device(mapped, self.sizes)
        layers: dict[str, list[int]] = {}
        for index, name in enumerate(names):
            devices = _layer_device_labels(name, mapped)
            if not devices:
                _ml.logger.error(
                    "transformers_fit_layer_not_mapped", architecture=self.architecture, layer=name
                )
                return None
            for label in sorted(devices):
                layers.setdefault(label, []).append(index)
        allowed = set(placement.device_labels)
        module_names = {id(module): name for name, module in self.model.named_modules()}

        def devices_of(getter: str, fallback_layer: str) -> set[str]:
            try:
                module = getattr(self.model, getter)()
            except Exception:  # noqa: BLE001 - a model without it: the layer beside it
                module = None
            name = module_names.get(id(module)) if module is not None else None
            found = _layer_device_labels(name, mapped) if name is not None else set()
            return found or _layer_device_labels(fallback_layer, mapped)

        quantized: dict[str, int] = {}
        for module_name, nbytes in self.quantized_bytes.items():
            for label in _layer_device_labels(module_name, mapped):
                quantized[label] = quantized.get(label, 0) + nbytes
        return SplitLayout(
            weights_mb=weights,
            layers={label: tuple(indices) for label, indices in layers.items()},
            off_gpu=tuple(sorted(label for label in weights if label not in allowed)),
            input_devices=frozenset(devices_of("get_input_embeddings", names[0])),
            # The final norm runs beside the last layer; the lm_head wherever it is mapped.
            output_devices=frozenset(
                devices_of("get_output_embeddings", names[-1]) | _layer_device_labels(names[-1], mapped)
            ),
            quantized_bytes=quantized,
        )


def _fit_falls_back(
    architecture: str,
    reason: str,
    error: Optional[BaseException] = None,
    stage: Optional[str] = None,
) -> None:
    """Say that a transformers load is judged by the 20% slack instead of per card.

    The level says whether anything went WRONG. A checkpoint this sizer does not model (Gemma
    4's shared KV layers, an MLA cache, an encoder-decoder) is a PLANNED fallback: the slack is
    the designed judge for it, so it is a warning — at error it fired on every Gemma 4 load and
    taught operators to ignore the level. A fallback because transformers' own sizing RAISED
    (`error` given) is an error: that is the version-drift signal, not a design limit.
    """
    fields: dict[str, Any] = {
        "architecture": architecture,
        "reason": reason,
        "slack_factor": MEMORY_OVERHEAD_FACTOR,
    }
    if error is not None:
        fields.update(stage=stage, error_type=type(error).__name__, error=str(error)[:300])
        if stage == _ml._STAGE_ENGINE:
            fields["transformers_version"] = _ml._transformers_version()
    log = _ml.logger.error if error is not None else _ml.logger.warning
    log("transformers_fit_falls_back_to_slack", **fields)


def transformers_fit(
    cache_path: Optional[str],
    quantization: str,
    is_pre_quantized: bool,
    trust_remote_code: bool = False,
) -> Optional[TransformersFit]:
    """Size a checkpoint for the per-card fit; None (logged loudly) to keep the slack.

    Reads TRANSFORMERS_MIN_CONTEXT and TRANSFORMERS_CUDA_CONTEXT_MB when called,
    so both call sites of a load judge it with the settings in force.
    """
    from miserver.core.config import settings

    if not cache_path or _ml.AutoConfig is None:
        _fit_falls_back("unknown", "there is no checkpoint config to read")
        return None
    architecture = "unknown"
    stage = _ml._STAGE_ENGINE  # the imports are transformers' private API
    try:
        from transformers.integrations.accelerate import compute_module_sizes
        from transformers.quantizers.auto import get_hf_quantizer

        stage = _ml._STAGE_CHECKPOINT
        config = _ml.AutoConfig.from_pretrained(cache_path, trust_remote_code=trust_remote_code)
        architecture = _architecture_name(config)
        fit_dtype = resolve_for_config(rule_quantization(quantization, is_pre_quantized), config)
        kv, reason = _ml.kv_cache_spec(config, kv_bytes=_ml.kv_bytes_for(fit_dtype.name))
        if kv is None:
            _fit_falls_back(architecture, reason)
            return None
        quantization_config = (
            None if is_pre_quantized else _ml._bitsandbytes_config(quantization, fit_dtype.torch_dtype)
        )
        hf_quantizer, config, device_map = get_hf_quantizer(
            config, quantization_config, "sequential", True, {}
        )
        if is_pre_quantized and hf_quantizer is None:
            _fit_falls_back(architecture, "its quantization method has no transformers quantizer")
            return None
        model = _ml._meta_model(config, trust_remote_code, fit_dtype.torch_dtype)
        # Config, class and quantizer all built: from here a failure is transformers'.
        stage = _ml._STAGE_ENGINE
        if hf_quantizer is not None:
            hf_quantizer.preprocess_model(
                model=model,
                dtype=fit_dtype.torch_dtype,
                device_map=device_map,
                checkpoint_files=None,
                use_kernels=False,
            )
        sizes, _ = compute_module_sizes(model, hf_quantizer, only_modules=False)
    except Exception as e:  # noqa: BLE001 - unsized here; the slack judges it
        _fit_falls_back(
            architecture,
            "its model could not be built on the meta device here"
            if stage == _ml._STAGE_CHECKPOINT
            else "transformers' own sizing failed",
            error=e,
            stage=stage,
        )
        return None
    weights_mb = math.ceil(sizes.get("", 0) / (1024 * 1024))
    if weights_mb <= 0:
        _fit_falls_back(architecture, "its model sizes to no weights")
        return None
    min_context = admitted_context(kv, int(settings.TRANSFORMERS_MIN_CONTEXT))
    # What a request needs beside the weights and the KV cache: its prefill's
    # activations and the caching allocator's share, traced from this model
    # (miserver/ml/working_memory.py). Hardware acceptance, 2026-09-14: without it
    # OLMo-2-13B was admitted with 11 MiB to spare and a 3,879-token request ran
    # cuda:0 out of memory.
    try:
        working = _ml.size_working_memory(
            model,
            config,
            _decoder_layer_names(model, kv.num_layers),
            min_context,
            "FP16" if is_pre_quantized else quantization,
            architecture,
        )
    except Exception as e:  # noqa: BLE001 - not even an estimate: the slack judges it
        _fit_falls_back(architecture, "its working memory could not be sized", error=e, stage=_ml._STAGE_ENGINE)
        return None
    return _ml.TransformersFit(
        architecture=architecture,
        weights_mb=weights_mb,
        kv=kv,
        min_context=min_context,
        context_mb=int(settings.TRANSFORMERS_CUDA_CONTEXT_MB),
        model=model,
        hf_quantizer=hf_quantizer,
        sizes=dict(sizes),
        working=working,
        quantized_bytes=bnb_quantized_bytes_by_module(model, hf_quantizer),
    )


def per_card_fit_refusal(
    fit: TransformersFit,
    cards: list[CardFit],
    detail: str,
    requested: Any,
    gpus: Iterable[GpuInfo],
    placement: Optional[Placement] = None,
    off_gpu_mb: Optional[dict[str, int]] = None,
    mapped_mb_by_device: Optional[dict[str, int]] = None,
) -> InsufficientMemoryError:
    """The refusal of a transformers load that does not fit per card, naming every card."""
    off_gpu_mb = dict(sorted((off_gpu_mb or {}).items()))
    listing = "; ".join(card.describe(fit.min_context) for card in cards) or "no card takes any of it"
    details: dict[str, Any] = {
        "required_mb": sum(card.need_mb for card in cards) + sum(off_gpu_mb.values()),
        "available_mb": sum(card.free_mb for card in cards),
        "short_devices": [f"cuda:{card.index}" for card in cards if not card.fits],
        "per_card": [card.to_dict() for card in cards],
        "architecture": fit.architecture,
        "weights_mb": fit.weights_mb,
        "kv_mb": fit.kv_mb(),
        "min_context_tokens": fit.min_context,
        "model_max_context_tokens": fit.kv.max_context,
        "cuda_context_mb": fit.context_mb,
        "working_memory": fit.working.to_dict() if fit.working is not None else None,
        "requested": requested,
        "gpus": [gpu.to_dict() for gpu in gpus],
        "before_loading": True,
    }
    if off_gpu_mb:
        details["off_gpu"] = sorted(off_gpu_mb)
        details["off_gpu_mb_by_device"] = off_gpu_mb
    if placement is not None:
        details["placement"] = placement.to_dict()
    if mapped_mb_by_device is not None:
        details["mapped_mb_by_device"] = dict(sorted(mapped_mb_by_device.items()))
    return InsufficientMemoryError(
        f"Not enough GPU memory for this {fit.architecture} model with a "
        f"{fit.min_context}-token context on each card it uses: {listing}. {detail}",
        details=details,
    )


#: How many times a split may be re-planned around its KV cache before it is refused.
#: Each pass is one map inference on the meta model (milliseconds). A card's limit
#: only ever falls, so a map never repeats and the search ends on its own; this
#: bounds it anyway. Review round 5, 2026-09-14.
FIT_REBALANCE_MAX_PASSES = 32


def kv_aware_shard_rule(
    fit: TransformersFit, max_memory_factor: float, lowered_mb: Optional[dict[int, int]] = None
) -> ShardRule:
    """How the per-card fit sizes a split: weights, KV cache and a request's working memory against each card's free memory.

    `lowered_mb` holds the limits the rebalance has cut for cards that were
    short; every other card keeps its free memory less its CUDA context and the
    part of a request's working memory every card needs alike — the transient
    peak of the phases it may run and the allocator's share of it — so
    transformers' map does not pack weights into the room a prefill needs. The
    need includes the whole KV cache with the allocator's share of it, and what a
    bitsandbytes load leaves stranded, so Auto takes enough cards for all of it.
    The slack's rule (free less SHARD_RESERVE_MB, need = weights) is kept for
    checkpoints the fit cannot size.
    """
    lowered = dict(lowered_mb or {})
    everything = range(fit.kv.num_layers)
    transient = (
        fit.working.transient_mb(everything, holds_input=True, holds_output=True)
        if fit.working is not None
        else 0
    )
    every_card_mb = fit.context_mb + transient + math.ceil(ALLOCATOR_OVERHEAD_FRACTION * transient)
    kv_mb = fit.kv_mb()
    allocator_kv_mb = math.ceil(ALLOCATOR_OVERHEAD_FRACTION * kv_mb) if fit.working is not None else 0
    return ShardRule(
        need_mb=(
            fit.weights_mb + kv_mb + allocator_kv_mb + bnb_staging_mb(fit.quantized_bytes.values())
        ),
        limit_mb=lambda gpu: lowered.get(gpu.index, max(gpu.free_mb - every_card_mb, 0)),
        max_memory_factor=max_memory_factor,
        fill_in_index_order=True,
    )


def _check_split_fit(
    fit: TransformersFit,
    plan: Callable[[ShardRule], Placement],
    max_memory_factor: float = 1.0,
) -> Placement:
    """A split whose every card holds its weights, its layers' KV cache and its CUDA context — re-planned until it does.

    Each pass plans the split (`plan`, the Auto or "all" planner) under
    kv_aware_shard_rule and computes transformers' own map for it. When every
    card fits, that placement is the answer. When a card is short, its limit is
    cut by its shortfall — doubled while the map does not move on that card —
    and the split is planned again, so layers move to the cards with room.
    Review round 5, 2026-09-14: round 4 refused OLMo-2-13B-shaped splits with
    cuda:0 hundreds of MiB short while cuda:1 had gigabytes spare.

    Deterministic, bounded and never overcommitting: limits only fall, so the
    search cannot cycle; it stops after FIT_REBALANCE_MAX_PASSES; and a placement
    is returned only when transformers' map for exactly that placement fits every
    card. A split that moving layers cannot fix — the cards together are short, or
    a cut would leave a card nothing — is refused with the last on-GPU figures.
    """
    lowered: dict[int, int] = {}
    steps: dict[int, int] = {}
    seen_weights: dict[int, int] = {}
    last_on_gpu: Optional[tuple[Placement, list[CardFit]]] = None
    for attempt in range(1, _ml.FIT_REBALANCE_MAX_PASSES + 1):
        placement = plan(kv_aware_shard_rule(fit, max_memory_factor, lowered))
        if not placement.gpu_indices:
            raise shard_refusal(placement, fit.weights_mb, "No GPU has memory to spare for it.")
        layout = fit.layout(placement)
        if layout is None:
            # The map could not be computed here (logged by layout): this split is
            # judged by the slack Decision 7 replaced, and says so. By the slack's OWN
            # plan — each card's free memory less SHARD_RESERVE_MB, times the
            # quantizer's factor — not by this fit's budget (free less the CUDA
            # context), which admitted splits the slack refuses. Review round 5.
            _fit_falls_back(fit.architecture, "the layout of its split could not be worked out here")
            slack = plan(transformers_shard_rule(fit.weights_mb, max_memory_factor=max_memory_factor))
            need = int(fit.weights_mb * MEMORY_OVERHEAD_FACTOR)
            if slack.budget_mb < need:
                raise shard_refusal(
                    slack,
                    need,
                    "Its layout could not be worked out here, so it was judged by the 20% slack. "
                    "A transformers model is never offloaded to the CPU or disk.",
                )
            return slack
        if layout.engine_message is not None and last_on_gpu is None:
            raise _ml._off_gpu_refusal(
                fit.architecture, placement, list(layout.off_gpu), [],
                engine_message=layout.engine_message, before_loading=True,
            )
        if placement.reason == REASON_REQUESTED_ALL and not layout.off_gpu:
            # "all" is honoured or refused, never narrowed. A card the map leaves
            # empty — its budget holds no layer, or a cut left it none — is refused
            # here from the layout, rather than accepted and caught by the preflight.
            unused = [label for label in placement.device_labels if label not in layout.weights_mb]
            if unused:
                raise _ml._split_not_honoured(fit.architecture, placement, unused, layout.weights_mb)
        by_index = {gpu.index: gpu for gpu in placement.gpus}
        cards = [
            fit.card(
                by_index[index],
                layout.weights_mb[label],
                layout.layers.get(label, ()),
                holds_input=label in layout.input_devices,
                holds_output=label in layout.output_devices,
                quantized_bytes=layout.quantized_bytes.get(label, 0),
            )
            for index in placement.gpu_indices
            if (label := f"cuda:{index}") in layout.weights_mb
        ]
        off_gpu_mb = {label: layout.weights_mb.get(label, 0) for label in layout.off_gpu}
        off_gpu = bool(off_gpu_mb) or layout.engine_message is not None
        short = [card for card in cards if not card.fits]
        if not off_gpu and not short:
            _ml.logger.info(
                "transformers_fit_split_accepted",
                architecture=fit.architecture,
                per_card=[card.to_dict() for card in cards],
                min_context_tokens=fit.min_context,
                working_memory=fit.working.to_dict() if fit.working is not None else None,
                passes=attempt,
                lowered_limits_mb={f"cuda:{index}": mb for index, mb in sorted(lowered.items())},
            )
            # Each card's working memory travels with the placement to the loaded
            # model, so what attaches later leaves it free (sae_service).
            return replace(
                placement,
                working_mb_by_device=tuple((f"cuda:{card.index}", card.working_mb) for card in cards),
            )

        if off_gpu:
            if last_on_gpu is None:
                where = (
                    f"{sum(off_gpu_mb.values())} MiB would be placed on {', '.join(off_gpu_mb)}, "
                    "and a transformers model is never offloaded. "
                )
                raise per_card_fit_refusal(
                    fit, cards, where + _FIT_REFUSAL_ADVICE, requested=placement.requested,
                    gpus=placement.gpus, placement=placement, off_gpu_mb=off_gpu_mb,
                    mapped_mb_by_device=layout.weights_mb,
                )
            # Moving layers off a short card left the others no room: the cards
            # together are short. The figures are the last split that stayed on them.
            previous, previous_cards = last_on_gpu
            raise _rebalance_refusal(
                fit, previous, previous_cards, attempt,
                "Moving layers off the short card leaves the other cards without room for them.",
            )

        last_on_gpu = (placement, cards)
        limits = dict(placement.limits)
        progress = False
        for card in short:
            if seen_weights.get(card.index) == card.weights_mb:
                step = steps[card.index] * 2  # the map did not move on this card
            else:
                step = card.short_mb
            seen_weights[card.index] = card.weights_mb
            # Recorded whether or not the cut is taken. A card whose cut would leave
            # it nothing keeps its weights while another card is cut, so the next
            # pass doubles ITS step; recorded only on a cut, that read raised
            # KeyError and a load due a refusal with figures failed as a bare 500
            # (Llama-2-7B-32K Q8 at 32,768 tokens on 3,000 / 16,000 MB). Review
            # round 6, 2026-09-14.
            steps[card.index] = step
            cut = limits[card.index] - step
            if cut > 0:
                lowered[card.index] = cut
                progress = True
        if not progress:
            raise _rebalance_refusal(
                fit, placement, cards, attempt,
                "A short card cannot give up any more of the model.",
            )
    previous, previous_cards = last_on_gpu  # type: ignore[misc]
    raise _rebalance_refusal(
        fit, previous, previous_cards, _ml.FIT_REBALANCE_MAX_PASSES,
        f"The split did not settle within {_ml.FIT_REBALANCE_MAX_PASSES} re-plans.",
    )


_FIT_REFUSAL_ADVICE = (
    "Free memory on the cards, lower TRANSFORMERS_MIN_CONTEXT, choose a smaller "
    "quantization, or serve it as GGUF."
)


def _rebalance_refusal(
    fit: TransformersFit, placement: Placement, cards: list[CardFit], passes: int, why: str
) -> InsufficientMemoryError:
    """The refusal of a split no re-plan fits, with the figures of the last split that stayed on the GPUs."""
    refusal = per_card_fit_refusal(
        fit, cards, f"{why} {_FIT_REFUSAL_ADVICE}", requested=placement.requested,
        gpus=placement.gpus, placement=placement,
    )
    refusal.details["rebalance_passes"] = passes
    return refusal


def decide_transformers_fit(
    fit: TransformersFit,
    requested: GpuRequest,
    gpus: list[GpuInfo],
    max_memory_factor: float = 1.0,
) -> Placement:
    """Where a transformers load goes when every card can be judged on its own.

    Decision 7 (user, 2026-09-14) replaced the 20% slack on the weight estimate
    here. A load is accepted only when each card it uses has room, beside its
    weights, for its CUDA context (TRANSFORMERS_CUDA_CONTEXT_MB) and the KV cache
    of the layers it holds at TRANSFORMERS_MIN_CONTEXT tokens:

      * one card (Auto's choice or a named card): the whole model on that card;
      * a split (Auto's, when no card holds it, or "all"): the layout
        transformers' own device map computes from the plan's `max_memory`.

    The slack grew with the weights, not with what a card needs. On 11,500 and
    23,500 MB free it refused Qwen2.5-14B at FP16, whose map leaves both cards
    room for about 8k tokens, and accepted OLMo-2-13B, whose cuda:0 cannot hold
    an 8k cache — and it split models one card holds (a 7B at FP16 on a card with
    17 GB free: weights 14.5 GB x 1.2 > 17 GB). A split with a short card is
    re-planned with that card's limit cut, so layers move to cards with room
    (review round 5; _check_split_fit); a split no re-plan fits is refused naming
    the short card and its figures.
    """
    inventory = list(gpus)
    wanted = parse_gpu_request(requested)
    if not inventory:
        raise InsufficientMemoryError(
            "No GPU is visible to miServer.",
            details={"required_mb": fit.single_card_mb, "available_mb": 0, "gpus": []},
        )
    everything = range(fit.kv.num_layers)

    if wanted == ALL:

        def plan_all(rule: ShardRule) -> Placement:
            placement = plan_shard(
                inventory, rule, REASON_REQUESTED_ALL, fit.single_card_mb, requested=ALL,
                every_card=True,
            )
            refuse_cards_left_out_of_all(placement, inventory, rule)
            return placement

        return _ml._check_split_fit(fit, plan_all, max_memory_factor)

    if wanted is not None:
        card = find_gpu(inventory, wanted)
        judged = fit.card(card, fit.weights_mb, everything)
        if not judged.fits:
            raise per_card_fit_refusal(
                fit,
                [judged],
                "The requested card is not swapped for another one; choose a different "
                "card or Auto.",
                requested=wanted,
                gpus=inventory,
            )
        return Placement(
            mode=MODE_SINGLE,
            reason=REASON_REQUESTED,
            required_mb=judged.need_mb,
            gpus=tuple(inventory),
            index=card.index,
            requested=wanted,
            working_mb_by_device=((f"cuda:{card.index}", judged.working_mb),),
        )

    # Most free first; on a tie the lower index, so the choice is stable.
    best = max(inventory, key=lambda gpu: (gpu.free_mb, -gpu.index))
    judged = fit.card(best, fit.weights_mb, everything)
    if judged.fits:
        return Placement(
            mode=MODE_SINGLE,
            reason=REASON_MOST_FREE,
            required_mb=judged.need_mb,
            gpus=tuple(inventory),
            index=best.index,
            working_mb_by_device=((f"cuda:{best.index}", judged.working_mb),),
        )
    return _ml._check_split_fit(
        fit,
        lambda rule: plan_shard(inventory, rule, REASON_NO_SINGLE_CARD, fit.single_card_mb),
        max_memory_factor,
    )


def decide_transformers_placement(
    estimated_memory_mb: int,
    quantization: str,
    requested: GpuRequest,
    gpus: list[GpuInfo],
    is_pre_quantized: bool = False,
    pre_quantized_max_memory_factor: float = 1.0,
) -> Placement:
    """Where a transformers load goes, or why it cannot go anywhere.

    Call sites that plan a real load go through `plan_transformers_load`, which
    reads every checkpoint-dependent argument here from the checkpoint itself.

    ONE decision for both checks that run it: the pre-unload check in
    ModelService (against a projection of the cards with the resident model's
    memory given back) and the authoritative check in ModelLoader.load (against
    live memory, after the unload). Two copies of this rule could disagree, and
    the pre-check would then refuse loads the loader accepts or wave through
    loads it refuses.

    A model that fits one card goes on the most-free such card (or the
    requested card, which choose_gpu refuses if it does not fit), so it fits by
    construction. A split is checked against its planned budgets — each card's
    free memory less SHARD_RESERVE_MB, and for bitsandbytes less the 0.9
    transformers applies itself — which are exactly the `max_memory` the load
    passes, so the check and the load cannot disagree about what a card holds.

    EVERY quantization is checked. Q4, Q2 and pre-quantized models used to skip
    the check because bitsandbytes could offload to the CPU; offload is gone
    (operator decision 3), so a skipped check only moved the refusal into the
    load, after the resident model had been unloaded.

    `is_pre_quantized` must be `checkpoint_is_pre_quantized(<the checkpoint>)` at
    BOTH call sites — the reading ModelLoadContext.load acts on — and
    `pre_quantized_max_memory_factor` what that checkpoint's own quantizer
    applies: 1.0 for GPTQ or AWQ, but 0.9 for a checkpoint quantized by
    bitsandbytes or BitNet, which meets the same quantizer class miServer's own Q4/Q8
    load does (review round 2, 2026-09-14). `plan_transformers_load` reads both.

    Q2 on a checkpoint that is not already quantized is REFUSED (review round 1,
    2026-09-14). bitsandbytes has no 2-bit mode, so ModelLoadContext.load gives
    it no quantization config and it loads in bfloat16: 2 bytes a parameter
    against the 0.25 its estimate (memory_utils.BYTES_PER_PARAM) was sized for.
    Planned at 0.25 it went whole onto a card with an eighth of the room it
    needs and ran out of memory mid-load, after the unload. Planned at bf16 it
    would load — under a row label, a size estimate and a UI badge that all say
    2-bit. Neither is honest, so it stops here, before the unload. A
    pre-quantized checkpoint on a Q2 row (BitNet and the like) loads at its own
    precision and is not refused.

    Raises:
        GpuNotFoundError: the requested card is not visible.
        InsufficientMemoryError: the requested card lacks room, no GPU is
            visible, or no split across the cards holds the model.
        UnsupportedQuantizationError: Q2 on a checkpoint that is not pre-quantized.
    """
    refuse_unsupported_quantization(quantization, is_pre_quantized, estimated_memory_mb)
    max_memory_factor = split_max_memory_factor(
        quantization, is_pre_quantized, pre_quantized_max_memory_factor
    )
    placement = choose_gpu(
        estimated_memory_mb,
        requested=requested,
        gpus=gpus,
        shard=transformers_shard_rule(estimated_memory_mb, max_memory_factor=max_memory_factor),
    )
    if placement.is_shard and placement.required_mb > 0 and placement.budget_mb < estimated_memory_mb:
        raise shard_refusal(
            placement,
            estimated_memory_mb,
            "No single GPU holds it either. A transformers model is never "
            "offloaded to the CPU or disk: free memory on the cards, choose a "
            "smaller quantization, or serve it as GGUF.",
        )
    if placement.is_shard and not placement.gpu_indices:
        raise shard_refusal(
            placement,
            estimated_memory_mb,
            "No GPU has memory to spare for a model of unknown size.",
        )
    return placement


def plan_transformers_load(
    estimated_memory_mb: int,
    quantization: str,
    requested: GpuRequest,
    gpus: list[GpuInfo],
    cache_path: Optional[str],
    is_pre_quantized: bool = False,
    trust_remote_code: bool = False,
) -> Placement:
    """`decide_transformers_placement` for a real checkpoint, with what it needs read from it.

    THE entry point for both checks that plan a transformers load — the
    pre-unload check in ModelService and the authoritative one in
    ModelLoader.load — so they read the checkpoint the same way. Three readings
    go into the decision: whether it ships its own quantization
    (`checkpoint_is_pre_quantized`), the `max_memory` factor that quantization's
    transformers quantizer applies (`pre_quantized_max_memory_factor`), and the
    memory it is sized at (`transformers_estimate_mb`). Round 1 made the two
    call sites share the first; the other two would otherwise have needed that
    care twice more.

    `cache_path` must be the resolved path the load opens
    (ModelService.resolve_cache_path). `is_pre_quantized` lets a caller that
    already knows say so; the checkpoint is read either way.

    Fit is judged PER CARD (Decision 7, 2026-09-14; decide_transformers_fit):
    the checkpoint is sized as it loads and each card must hold its weights, its
    CUDA context and its layers' KV cache at TRANSFORMERS_MIN_CONTEXT. Only a
    checkpoint that cannot be sized that way — its KV cache not derivable from
    its config, or its model not buildable on the meta device — is judged by the
    20% slack (decide_transformers_placement), and that is logged naming the
    architecture (transformers_fit_falls_back_to_slack): a warning for a design
    limit, an error when transformers' sizing raised.
    """
    pre_quantization = _ml.checkpoint_quantization_config(cache_path)
    pre_quantized = is_pre_quantized or pre_quantization is not None
    refuse_unsupported_quantization(quantization, pre_quantized, estimated_memory_mb)
    fit = _ml.transformers_fit(
        cache_path, quantization, pre_quantized, trust_remote_code=trust_remote_code
    )
    if fit is not None:
        return _ml.decide_transformers_fit(
            fit,
            requested=requested,
            gpus=gpus,
            max_memory_factor=split_max_memory_factor(
                quantization, pre_quantized, _ml.pre_quantized_max_memory_factor(pre_quantization)
            ),
        )
    return _ml.decide_transformers_placement(
        _ml.transformers_estimate_mb(
            estimated_memory_mb, cache_path, pre_quantization, trust_remote_code=trust_remote_code
        ),
        quantization,
        requested=requested,
        gpus=gpus,
        is_pre_quantized=pre_quantized,
        pre_quantized_max_memory_factor=_ml.pre_quantized_max_memory_factor(pre_quantization),
    )


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "CardFit",
    "FIT_REBALANCE_MAX_PASSES",
    "KvCacheSpec",
    "SplitLayout",
    "TRANSFORMERS_KV_BYTES",
    "TransformersFit",
    "admitted_context",
    "decide_transformers_fit",
    "decide_transformers_placement",
    "kv_aware_shard_rule",
    "kv_bytes_for",
    "kv_cache_spec",
    "per_card_fit_refusal",
    "plan_transformers_load",
    "refuse_unsupported_quantization",
    "split_max_memory_factor",
    "transformers_fit",
]

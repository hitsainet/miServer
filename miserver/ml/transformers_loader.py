"""The transformers load: model-class selection, the Granite patch, the attachable allocator, ModelLoadContext (moved from model_loader.py, A29; model_loader re-exports every name)."""

from __future__ import annotations

import importlib

# ruff: noqa: E501
import contextlib
import gc
import os
from datetime import datetime
from typing import Any, Iterable, Optional
from miserver.core.errors import (
    ModelLoadError,
)
from miserver.ml.task_heads import TASK_HEADS
from miserver.ml.native_dtype import resolve_for_config, rule_quantization
from miserver.ml.gpu_placement import (
    MODE_CPU,
    OFF_GPU_LABELS,
    REASON_REQUESTED_ALL,
    Placement,
    choose_gpu,
    cpu_placement,
    free_mb_by_index,
    gpu_indices_of,
    memory_used_by_device,
    model_device_labels,
    model_input_device,
)
from miserver.ml.loaded_model import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    LoadedModel,
    _release_cuda_memory,
)
from miserver.ml.checkpoint_inspect import (  # noqa: E402  (A29: re-exported; tests patch these names here)
    _attn_implementation_for,
    _from_pretrained_with_attn_fallback,
    _served_attn_implementation,
    _is_offload_refusal,
    _read_config_json,
)


class _Origin:
    """Reads `miserver.ml.model_loader` at call time, so a patch on that module reaches this code."""

    def __getattr__(self, name: str):
        return getattr(importlib.import_module("miserver.ml.model_loader"), name)


_ml = _Origin()


def _registry_class_for_seq2seq_named(config: Any) -> Any:
    """The class the load would SETTLE on for a seq2seq-named architecture, or None to keep Seq2Seq.

    `AutoModelForSeq2SeqLM.from_pretrained` accepts a config only when its type is in
    transformers' seq-to-seq mapping (or remote code maps the Auto class); anything else raises
    "Unrecognized configuration class", and `ModelLoadContext.load` then tried
    AutoModelForCausalLM, then AutoModel. This answers that chain from the same registries
    without the failed attempts, so the class a model ends up with is unchanged:

      * in the seq-to-seq mapping (T5, mT5, BART, Pegasus, ...)  -> None (Seq2Seq loads)
      * else in the causal-LM mapping (Gemma 3/4, Mllama, ...)  -> AutoModelForCausalLM
      * else (LLaVA, PaliGemma, Qwen2-VL, SmolVLM, ...)         -> AutoModel

    `config.is_encoder_decoder` alone is not the test: BART is encoder-decoder AND in the
    causal mapping, and what decides acceptance is the mapping. A model_type transformers does
    not know (custom code), or remote code that maps either Auto class, keeps the old choice —
    the registry cannot speak for it.
    """
    from transformers import AutoModel, AutoModelForCausalLM
    from transformers.models.auto.configuration_auto import CONFIG_MAPPING_NAMES
    from transformers.models.auto.modeling_auto import (
        MODEL_FOR_CAUSAL_LM_MAPPING_NAMES,
        MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES,
    )

    model_type = getattr(config, "model_type", None)
    if not isinstance(model_type, str) or model_type not in CONFIG_MAPPING_NAMES:
        return None
    auto_map = getattr(config, "auto_map", None)
    if isinstance(auto_map, dict) and (
        "AutoModelForSeq2SeqLM" in auto_map or "AutoModelForCausalLM" in auto_map
    ):
        return None
    if model_type in MODEL_FOR_SEQ_TO_SEQ_CAUSAL_LM_MAPPING_NAMES:
        return None
    if model_type in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES:
        return AutoModelForCausalLM
    return AutoModel


# Architecture-name suffix of a task head -> the Auto class that builds THAT head.
#
# Encoder classifiers (NLI, zero-shot, sentiment) first: without a branch for them they fell
# through to AutoModelForCausalLM and the load died with "Unrecognized configuration class ...
# for this kind of AutoModel: AutoModelForCausalLM" and a 200-line dump of every config
# transformers knows (p-christ/ModernBERT-large-nli: ModernBertForSequenceClassification,
# num_labels=3). Each head gets its own class: the head's weights load only into the class
# that declares them, and any other class drops them and initialises its own at random.
#
# These models DO NOT GENERATE. Loading them correctly is necessary but not sufficient — the
# generation endpoints refuse them separately (`openai.errors.non_generative_task`: the row's tag, else its config.json),
# and the load skips the compile soak and continuous batching for them (`can_generate`).
#
# The table itself lives in `miserver.ml.task_heads` (torch-free), because the generation endpoints
# derive the SAME refusal from it for rows with no Hub pipeline tag (a local folder).
_TASK_HEAD_AUTO_CLASSES: tuple[tuple[str, str], ...] = tuple(
    (suffix, auto_class_name) for suffix, auto_class_name, _tag in TASK_HEADS
)


def model_can_generate(model: Any) -> bool:
    """False only when transformers says this model cannot generate (a task-head model).

    `PreTrainedModel.can_generate()` is False for every class that is not a GenerationMixin —
    BartForSequenceClassification, ModernBertForSequenceClassification, *ForTokenClassification,
    *ForQuestionAnswering. Anything that does not answer (a stand-in, a llama.cpp handle) is
    treated as generative, which is what every caller assumed before this check existed.
    """
    probe = getattr(model, "can_generate", None)
    if not callable(probe):
        return True
    try:
        return probe() is not False
    except Exception:  # noqa: BLE001 - an unanswerable probe changes nothing
        return True


def _get_auto_model_class(config: Any) -> Any:
    """
    Determine the appropriate Auto model class based on model config.

    Inspects the config's architectures field to pick the right class.
    Falls back to AutoModelForCausalLM -> AutoModel.

    Args:
        config: HuggingFace model config object

    Returns:
        The appropriate Auto model class.
    """
    import transformers
    from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM

    architectures = getattr(config, "architectures", []) or []
    model_type = getattr(config, "model_type", "") or ""

    # TASK HEADS FIRST: the architecture names the head the checkpoint was saved with, and the
    # head is what makes the model the thing it is. These checks used to run AFTER the seq-to-seq
    # model_type rule, so facebook/bart-large-mnli (architectures
    # ["BartForSequenceClassification"], model_type "bart") loaded as AutoModelForSeq2SeqLM: the
    # load SUCCEEDED, the classification head's weights were dropped as unused, and an LM head
    # tied to the embeddings stood in its place — a model that loads and is not the model. The
    # same held for T5/mT5/MBart/PLBart classifiers and BART/T5/MBart QA heads. Token
    # classification, multiple choice and QA had no class of their own (token and multiple
    # choice went to AutoModelForSequenceClassification, a different and randomly initialised
    # head; QA fell through to AutoModelForCausalLM).
    for arch in architectures:
        for suffix, auto_class_name in _TASK_HEAD_AUTO_CLASSES:
            if isinstance(arch, str) and arch.endswith(suffix):
                _ml.logger.info("auto_model_class_task_head", architecture=arch,
                            model_class=auto_class_name)
                return getattr(transformers, auto_class_name)

    seq2seq_indicators = [
        "ConditionalGeneration",
        "Seq2Seq",
        "EncoderDecoder",
        "ForConditionalGeneration",
    ]
    seq2seq_model_types = {"t5", "bart", "mbart", "pegasus", "marian", "blenderbot"}

    for arch in architectures:
        if any(indicator in arch for indicator in seq2seq_indicators):
            # The name suffix is NOT the class: Gemma 3/4, LLaVA, PaliGemma, Qwen2-VL are all
            # `*ForConditionalGeneration` and decoder-only. Seq2Seq was tried, refused with
            # "Unrecognized configuration class", and the load fell back with a misleading
            # `model_class_fallback_to_causal_lm` warning. Go straight to where it landed.
            settled = _registry_class_for_seq2seq_named(config)
            if settled is not None:
                _ml.logger.info("auto_model_class_by_registry", architecture=arch,
                            model_class=settled.__name__)
                return settled
            _ml.logger.info("auto_model_class_seq2seq", architecture=arch)
            return AutoModelForSeq2SeqLM

    if model_type.lower() in seq2seq_model_types:
        _ml.logger.info("auto_model_class_seq2seq_by_type", model_type=model_type)
        return AutoModelForSeq2SeqLM

    # Default: causal LM (GPT-style)
    return AutoModelForCausalLM


def _patch_granite_hybrid_mamba_mask(model: Any) -> None:
    """
    Patch GraniteMoEHybrid models so _update_mamba_mask tolerates attention-only caches.

    The model class unconditionally calls has_previous_state() on the cache, which
    raises ValueError when no LinearAttention layers exist. Some granite-4.0-micro
    configs have layers_block_type empty and layer_types all "attention", yet still
    route through GraniteMoeHybridForCausalLM — making this path unreachable-but-taken.

    We wrap _update_mamba_mask to catch the ValueError and fall back to the
    attention_mask, which is the correct behavior when the model has no mamba layers.
    """
    model_type = getattr(getattr(model, "config", None), "model_type", "") or ""
    if "granitemoehybrid" not in model_type.lower():
        return

    inner = getattr(model, "model", None)
    if inner is None or not hasattr(inner, "_update_mamba_mask"):
        return

    original = inner._update_mamba_mask

    def _safe_update_mamba_mask(attention_mask, past_key_values):
        try:
            return original(attention_mask, past_key_values)
        except ValueError:
            # No LinearAttention layers in cache — this model instance has no mamba
            # layers despite the hybrid class. Return the attention_mask unmodified.
            return attention_mask

    inner._update_mamba_mask = _safe_update_mamba_mask
    _ml.logger.info("patched_granite_hybrid_mamba_mask", model_type=model_type)


# --- Attachable load (Feature 31, addendum D-03) ---------------------------------------------
#
# miServer runs the CUDA allocator with expandable segments (`miserver/__init__.py`; an unload otherwise
# left the whole model RESERVED), and an expandable segment cannot be shared with another process
# here. (Older torch refused the export: "Tensors allocated with expandable_segments:True cannot
# be shared between processes". torch 2.14 exports it, and the CONSUMER's rebuild then fails with
# "pidfd_getfd: Operation not permitted" in the pod, which has no ptrace capability: measured on
# the node 2026-10-16.) So a trainer can attach only to parameters allocated with them OFF. The setting is
# process-wide and has no getter, so it is turned off around the parameter allocation and put back
# to what the environment configured. The parameters also go into a `torch.cuda.MemPool` of their
# own on each card: a legacy IPC handle maps the WHOLE segment, so a segment shared with
# activations or KV blocks would expose user requests to the consumer (031 review D2).
#
# `use_mem_pool` routes only the CURRENT thread's allocations. transformers 5 materialises the
# weights on a thread pool of its own (`core_model_loading`, four workers) unless
# `HF_DEACTIVATE_ASYNC_LOAD` is true, so on the node (2026-10-16, transformers 5.19, torch 2.14)
# every parameter of LFM2.5-1.2B landed in the DEFAULT pool, interleaved with whatever else that
# pool holds, while the MemPool kept a 2,234 MB segment reserved and empty: no isolation, and
# twice the parameters' memory on the card for as long as the model stayed loaded. The block
# therefore turns transformers' async loading off as well (the loads are serialised by the load
# slot, so the process-wide variable is not raced) and puts the previous value back.
ASYNC_LOAD_ENV = "HF_DEACTIVATE_ASYNC_LOAD"


def configured_expandable_segments(environ: Any = None) -> str:
    """The `expandable_segments:<value>` the environment configured, for restoring after an
    attachable load. Reads the variable `cuda_allocator.allocator_env` edits (the newer name when
    set). With the option absent torch's default applies, which is off."""
    from miserver.core.cuda_allocator import NEW_NAME, OLD_NAME, OPTION

    env = os.environ if environ is None else environ
    name = NEW_NAME if env.get(NEW_NAME) else OLD_NAME
    for part in (env.get(name) or "").split(","):
        key, _, value = part.strip().partition(":")
        if key.strip() == OPTION and value.strip():
            return f"{OPTION}:{value.strip()}"
    return f"{OPTION}:False"


def _set_allocator_settings(value: str) -> None:
    """torch's process-wide allocator setter (the non-deprecated name in torch 2.10)."""
    _ml.torch._C._accelerator_setAllocatorSettings(value)


@contextlib.contextmanager
def attachable_allocation(gpu_indices: Iterable[int]) -> Any:
    """Allocate inside the block with expandable segments off, in a fresh `torch.cuda.MemPool`
    on each card in `gpu_indices`; yields the pools (keep them with the model). The configured
    setting is restored on exit, whether the block raised or not."""
    from miserver.core.cuda_allocator import OPTION

    restore = configured_expandable_segments()
    _ml._set_allocator_settings(f"{OPTION}:False")
    previous_async = os.environ.get(ASYNC_LOAD_ENV)
    os.environ[ASYNC_LOAD_ENV] = "1"
    pools: list[Any] = []
    try:
        with contextlib.ExitStack() as stack:
            if hasattr(_ml.torch.cuda, "MemPool"):
                for index in sorted(set(gpu_indices)):
                    pool = _ml.torch.cuda.MemPool()
                    stack.enter_context(_ml.torch.cuda.use_mem_pool(pool, device=index))
                    pools.append(pool)
            _ml.logger.info(
                "attachable_allocation_started",
                gpu_indices=sorted(set(gpu_indices)),
                mem_pools=len(pools),
            )
            yield pools
    finally:
        if previous_async is None:
            os.environ.pop(ASYNC_LOAD_ENV, None)
        else:
            os.environ[ASYNC_LOAD_ENV] = previous_async
        _ml._set_allocator_settings(restore)
        _ml.logger.info("attachable_allocation_restored", setting=restore)


class ModelLoadContext:
    """
    Context manager for safe model loading.

    Ensures cleanup on any failure during the loading process.
    """

    def __init__(self, model_id: int, model_name: str) -> None:
        self.model_id = model_id
        self.model_name = model_name
        self.model: Any = None
        self.tokenizer: Any = None
        #: The cards a failed load may have allocated on, for cleanup.
        self.gpu_indices: list[int] = []

    def __enter__(self) -> "ModelLoadContext":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        if exc_type is not None:
            _ml.logger.error(
                "model_load_failed",
                model_id=self.model_id,
                error=str(exc_val),
            )
            # Clean up on failure
            if self.model is not None:
                try:
                    self.model.to("cpu")
                except Exception:
                    pass
                del self.model
            if self.tokenizer is not None:
                del self.tokenizer

            try:
                if _ml.torch.cuda.is_available():
                    _release_cuda_memory(self.gpu_indices)
            except Exception:
                gc.collect()

        return False  # Don't suppress exception

    def load(
        self,
        cache_path: str,
        quantization: str,
        trust_remote_code: bool = False,
        placement: Optional[Placement] = None,
        torch_compile: bool = False,
        # "default", NOT "reduce-overhead". reduce-overhead enables CUDA Graphs,
        # which broke this generate path in production on 2026-07-27: every
        # request after the first failed with "accessing tensor output of
        # CUDAGraphs that has been overwritten by a subsequent run".
        torch_compile_mode: str = "default",
        attachable: bool = False,
    ) -> LoadedModel:
        """
        Load model with quantization config.

        Args:
            cache_path: Path to the cached model files
            quantization: Quantization type ("FP16", "Q8", "Q4")
            trust_remote_code: Whether to trust remote code
            placement: Where the model goes, from `choose_gpu`. None resolves
                it here (every card when CUDA is present, else the CPU), so no
                entry point can skip placement and land on GPU 0 by default.
            attachable: allocate the parameters with `attachable_allocation`
                (Feature 31, addendum D-03), so a trainer can attach to them.

        Returns:
            LoadedModel instance
        """
        if placement is None:
            placement = (
                choose_gpu(0) if _ml.torch.cuda.is_available() else cpu_placement()
            )
        self.gpu_indices = placement.gpu_indices
        # AutoConfig, AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig are
        # imported at module level so test patches on 'miserver.ml.model_loader.*'
        # apply correctly. If transformers is absent the module itself fails to load.
        if _ml.AutoTokenizer is None:
            raise ModelLoadError(
                "Required packages not installed. Install torch and transformers.",
                details={"missing_package": "transformers"},
            )

        _ml.logger.info(
            "model_load_started",
            model_id=self.model_id,
            cache_path=cache_path,
            quantization=quantization,
        )

        # Validate that quantization requiring CUDA actually has CUDA available
        if quantization.upper() in ("Q4", "Q8", "Q2") and not _ml.torch.cuda.is_available():
            raise ModelLoadError(
                f"Quantization type {quantization} requires CUDA, but no GPU is available.",
                details={"quantization": quantization},
            )

        # Detect best attention implementation
        attn_impl = "sdpa"  # PyTorch native SDPA (default in transformers 4.36+)
        try:
            import flash_attn  # noqa: F401
            attn_impl = "flash_attention_2"
            _ml.logger.info("flash_attention_available", version=getattr(flash_attn, "__version__", "unknown"))
        except ImportError:
            _ml.logger.info("flash_attention_not_available_using_sdpa")

        # Detect if model is already pre-quantized (GPTQ/AWQ/BitNet/etc.)
        quant_method = "none"
        is_pre_quantized = False
        config = None
        try:
            config = _ml.AutoConfig.from_pretrained(cache_path, trust_remote_code=trust_remote_code)
            pre_quant_config = getattr(config, "quantization_config", None)
            if pre_quant_config is not None:
                if isinstance(pre_quant_config, dict):
                    quant_method = pre_quant_config.get("quant_method", "unknown")
                else:
                    quant_method = getattr(pre_quant_config, "quant_method", "unknown")
                # Any model with a native quantization config should not have
                # bitsandbytes applied on top
                is_pre_quantized = True
                _ml.logger.info("pre_quantized_model_detected", quant_method=quant_method)
        except Exception as e:
            # Also check config.json directly as fallback
            import os, json as _json
            config_path = os.path.join(cache_path, "config.json")
            if os.path.exists(config_path):
                try:
                    with open(config_path) as f:
                        raw_config = _json.load(f)
                    if "quantization_config" in raw_config:
                        quant_method = raw_config["quantization_config"].get("quant_method", "unknown")
                        is_pre_quantized = True
                        _ml.logger.info("pre_quantized_detected_from_json", quant_method=quant_method)
                except Exception:
                    pass
            _ml.logger.warning("config_load_for_quant_detection_failed", error=str(e))

        # THE CHECKPOINT'S OWN PRECISION (`ml/native_dtype.py`, the rule miWorkbench shares).
        #
        # This was `torch.bfloat16` for every row — FP16- and FP32-labelled alike — on the
        # reasoning that bfloat16 checkpoints overflow float16. That reasoning stands for a
        # bfloat16 checkpoint, which the rule still loads at bfloat16. What it got wrong: a
        # checkpoint PUBLISHED in float16 was cast to bfloat16, an FP32 row was not float32, and
        # the precision was recorded nowhere — while miWorkbench, which fits every probe and SAE
        # served here, cast everything to float16. A probe then failed parity here by 0.251.
        resolved_dtype = resolve_for_config(
            rule_quantization(quantization, is_pre_quantized),
            config if config is not None else _read_config_json(cache_path),
        )
        quantization_config = None
        torch_dtype = resolved_dtype.torch_dtype

        if is_pre_quantized:
            # Model is already quantized (GPTQ/AWQ) — skip bitsandbytes
            _ml.logger.info("skipping_bnb_for_pre_quantized", quant_method=quant_method)
        else:
            # Shared with preflight_split, which must compute the device map
            # with the quantizer this load uses.
            quantization_config = _ml._bitsandbytes_config(quantization, torch_dtype)
            if quantization_config is not None:
                quant_method = "bitsandbytes"

        # Load tokenizer first (small, quick)
        _ml.logger.debug("loading_tokenizer", model_id=self.model_id)
        try:
            self.tokenizer = _ml.AutoTokenizer.from_pretrained(
                cache_path,
                trust_remote_code=trust_remote_code,
            )
        except (ImportError, ValueError, OSError) as e:
            # Fall back for models with custom tokenizer classes (e.g. LiquidAI
            # TokenizersBackend) — use PreTrainedTokenizerFast if tokenizer.json exists
            import os
            tokenizer_json = os.path.join(cache_path, "tokenizer.json")
            if os.path.exists(tokenizer_json):
                from transformers import PreTrainedTokenizerFast
                _ml.logger.warning(
                    "tokenizer_fallback_to_fast",
                    model_id=self.model_id,
                    error=str(e),
                )
                self.tokenizer = PreTrainedTokenizerFast(
                    tokenizer_file=tokenizer_json,
                )
                # Load special tokens from tokenizer_config.json if available
                import json as _json
                tokenizer_config_path = os.path.join(cache_path, "tokenizer_config.json")
                if os.path.exists(tokenizer_config_path):
                    try:
                        with open(tokenizer_config_path) as f:
                            tok_config = _json.load(f)
                        special_token_keys = [
                            "bos_token", "eos_token", "unk_token",
                            "pad_token", "sep_token", "cls_token",
                            "mask_token",
                        ]
                        special_tokens = {}
                        for key in special_token_keys:
                            val = tok_config.get(key)
                            if val is not None:
                                # Value can be a string or a dict with "content" key
                                if isinstance(val, dict):
                                    val = val.get("content", None)
                                if val is not None:
                                    special_tokens[key] = val
                        if special_tokens:
                            self.tokenizer.add_special_tokens(special_tokens)
                            _ml.logger.info(
                                "loaded_special_tokens_from_config",
                                tokens=list(special_tokens.keys()),
                            )
                    except Exception as tok_err:
                        _ml.logger.warning(
                            "failed_to_load_special_tokens",
                            error=str(tok_err),
                        )
            elif trust_remote_code:
                _ml.logger.warning(
                    "tokenizer_trust_remote_code_fallback",
                    model_id=self.model_id,
                    error=str(e),
                )
                self.tokenizer = _ml.AutoTokenizer.from_pretrained(
                    cache_path,
                    trust_remote_code=False,
                )
            else:
                raise

        # Validate eos_token is set (critical for generation)
        if self.tokenizer.eos_token is None:
            _ml.logger.warning(
                "tokenizer_missing_eos_token",
                model_id=self.model_id,
                msg="eos_token is None after loading — generation may not terminate properly",
            )

        # Ensure pad token is set
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load model (large, slow)
        _ml.logger.debug("loading_model_weights", model_id=self.model_id, attn_impl=attn_impl)

        # The device map comes from the placement decision, the same for every
        # quantization. A model that fits one card goes on that card whole
        # ({"": "cuda:N"}): device_map="auto" spread every model across both
        # cards, paying a cross-card copy on every forward pass for a model the
        # 3090 could hold alone.
        #
        # A split carries max_memory for EVERY quantization, GPU indices only.
        # Phase 1 passed "auto" with no max_memory for FP16, so accelerate took
        # every card and then the CPU; and bitsandbytes got a "cpu" entry,
        # which was never needed as staging (transformers 5.15.1 quantizes each
        # weight on its target device) and only let a model that did not fit
        # run from host RAM. See Placement.transformers_device_map.
        is_bitsandbytes = quantization_config is not None
        load_kwargs = {
            "quantization_config": quantization_config,
            "torch_dtype": torch_dtype,
            "device_map": placement.transformers_device_map(),
            "trust_remote_code": trust_remote_code,
            "low_cpu_mem_usage": True,
        }
        # Per sub-config for a composite (vision/audio + text) config: a plain
        # string is a hard requirement on every tower, and one tower without
        # SDPA (Gemma 4's audio) refused the whole checkpoint.
        requested_attn = _attn_implementation_for(config, attn_impl)
        if requested_attn != {}:
            load_kwargs["attn_implementation"] = requested_attn
        max_memory = placement.transformers_max_memory()
        if max_memory is not None:
            load_kwargs["max_memory"] = max_memory
            _ml.logger.info(
                "split_load_memory_map",
                model_id=self.model_id,
                device_map=load_kwargs["device_map"],
                max_memory={str(k): v for k, v in max_memory.items()},
                planned_mb_by_device=placement.to_dict()["planned_mb_by_device"],
                bitsandbytes=is_bitsandbytes,
            )

        free_before = free_mb_by_index(placement.gpu_indices)

        # Auto-detect the appropriate model class
        ModelClass = _ml.AutoModelForCausalLM  # default
        if config is not None:
            try:
                ModelClass = _ml._get_auto_model_class(config)
                if ModelClass is not _ml.AutoModelForCausalLM:
                    _ml.logger.info(
                        "using_auto_model_class",
                        model_class=ModelClass.__name__,
                    )
            except Exception as e:
                _ml.logger.warning("auto_model_class_detection_failed", error=str(e))

        # An ATTACHABLE load (Feature 31, addendum D-03) allocates the parameters with the
        # allocator's expandable segments off, in a pool of their own, so CUDA IPC can share
        # them and a shared segment holds nothing but parameters. Only `from_pretrained` runs
        # inside it: the compile warm-up below allocates activations, which must not land there.
        attachable_pools: Optional[list[Any]]
        allocation: Any = contextlib.nullcontext(None)
        if attachable:
            if placement.gpu_indices and _ml.torch.cuda.is_available():
                allocation = _ml.attachable_allocation(placement.gpu_indices)
            else:
                _ml.logger.warning(
                    "attachable_load_without_gpu",
                    model_id=self.model_id,
                    reason="no CUDA card in the placement; the load is not attachable",
                )
        with allocation as attachable_pools:
            try:
                try:
                    self.model = _from_pretrained_with_attn_fallback(
                        ModelClass, cache_path, load_kwargs, self.model_id
                    )
                except (ImportError, OSError) as e:
                    if trust_remote_code:
                        # Custom model code may reference missing .py files or removed
                        # transformers internals. Fall back to built-in implementation
                        # (e.g. BitNet auto_map references local .py but class is now
                        # built into transformers).
                        _ml.logger.warning(
                            "trust_remote_code_fallback",
                            model_id=self.model_id,
                            error=str(e),
                        )
                        load_kwargs["trust_remote_code"] = False
                        self.model = _from_pretrained_with_attn_fallback(
                            ModelClass, cache_path, load_kwargs, self.model_id
                        )
                    else:
                        raise
                except Exception as e:
                    if _is_offload_refusal(e):
                        # The placement did not hold the model. Another model class
                        # computes the same device map and is refused the same way,
                        # so the fallbacks below would only repeat it twice.
                        raise
                    # If the chosen ModelClass fails, try AutoModelForCausalLM as fallback,
                    # and then AutoModel as a last resort
                    if ModelClass is not _ml.AutoModelForCausalLM:
                        _ml.logger.warning(
                            "model_class_fallback_to_causal_lm",
                            original_class=ModelClass.__name__,
                            error=str(e),
                        )
                        try:
                            self.model = _from_pretrained_with_attn_fallback(
                                _ml.AutoModelForCausalLM, cache_path, load_kwargs, self.model_id
                            )
                        except Exception as causal_lm_error:
                            if _is_offload_refusal(causal_lm_error):
                                # The same refusal one class later: AutoModel would
                                # compute the same map. And when AutoModel fails for
                                # its own reason, that error replaced this one.
                                # Review round 1, 2026-09-14.
                                raise
                            from transformers import AutoModel
                            _ml.logger.warning(
                                "model_class_fallback_to_auto_model",
                                error=str(e),
                            )
                            self.model = _from_pretrained_with_attn_fallback(
                                AutoModel, cache_path, load_kwargs, self.model_id
                            )
                    else:
                        raise
            except ValueError as e:
                if _is_offload_refusal(e):
                    raise _ml._off_gpu_refusal(
                        self.model_name, placement, ["cpu or disk"], [], engine_message=str(e)
                    ) from e
                raise

        # Workaround for GraniteMoEHybrid models whose config has no mamba layers
        # (layers_block_type empty, all layer_types == "attention") but whose model
        # class still unconditionally calls _update_mamba_mask during forward().
        # This fails because has_previous_state() on the DynamicCache raises when
        # no LinearAttention layers exist. Patch _update_mamba_mask on the inner
        # model so it tolerates attention-only caches.
        _patch_granite_hybrid_mamba_mask(self.model)

        # What the text stack resolved to, not what was asked for: a refused
        # request was retried with transformers' default (see above).
        attn_impl = _served_attn_implementation(self.model, attn_impl)

        # Where the model ACTUALLY landed, from its device map and its tensors.
        # hf_device_map comes first because device_map="auto" models always
        # have model.device == "cpu" (the dispatch device), which is misleading.
        device_labels = model_device_labels(self.model)
        gpu_indices = gpu_indices_of(device_labels)

        # REFUSE a transformers model that did not land entirely on GPUs. A
        # GPU-only max_memory does not guarantee it: accelerate always adds
        # "disk" as a last device (`_init_infer_auto_device_map`), and
        # transformers 5.15.1 serves safetensors "disk" entries straight from
        # the checkpoint with no offload folder and no error. The model would
        # load and answer, hours slower, with nothing saying why. bitsandbytes
        # refuses such a map itself (handled above); FP16 only shows it here.
        # The context manager's exit releases what was loaded.
        off_gpu = [label for label in device_labels if label in OFF_GPU_LABELS]
        if off_gpu and placement.mode != MODE_CPU:
            raise _ml._off_gpu_refusal(self.model_name, placement, off_gpu, device_labels)

        # REFUSE an "all" that landed on fewer cards than it names. preflight_split
        # refuses that before any weight is read, but it SKIPS whenever it cannot
        # compute the map (no readable config, a class that will not build on the
        # meta device, a quantizer whose package is missing), and nothing here
        # checked for "all": such a load recorded "all" and ran on fewer cards.
        # Review round 4, 2026-09-14. Auto is not checked: it only promised to fit.
        if placement.reason == REASON_REQUESTED_ALL:
            unused = [label for label in placement.device_labels if label not in device_labels]
            if unused:
                raise _ml._split_not_honoured(
                    self.model_name, placement, unused, landed_on=device_labels
                )

        # Memory used, per card: the drop in free memory (mem_get_info sees
        # bitsandbytes allocations too) on every card the model now occupies.
        # This read "total minus free" on GPU 0 only — the wrong card for a
        # model on the 3090, and it charged the model for whatever else the
        # card was holding.
        measured = sorted(set(gpu_indices) | set(placement.gpu_indices))
        memory_by_device_mb: dict[str, int] = {}
        if _ml.torch.cuda.is_available() and measured:
            try:
                free_after = free_mb_by_index(measured)
                memory_by_device_mb = memory_used_by_device(
                    free_before, free_after, gpu_indices or placement.gpu_indices
                )
            except Exception:
                # Fallback to the torch allocator's count on each card.
                memory_by_device_mb = {
                    f"cuda:{index}": int(_ml.torch.cuda.memory_allocated(index) / (1024 * 1024))
                    for index in (gpu_indices or placement.gpu_indices)
                }
        memory_used_mb = sum(memory_by_device_mb.values())

        # Get model properties
        num_parameters = 0
        try:
            num_parameters = self.model.num_parameters()
        except Exception:
            pass

        device_str = ", ".join(device_labels) if device_labels else "unknown"

        # THE RESOLVED DTYPE, not `model.dtype`. On a bitsandbytes model `model.dtype` reports
        # whichever parameter transformers checks first — not the precision the activations
        # flow in — and this string is what the admin UI shows and what probe identity compares
        # against a definition's `model.load_dtype`.
        dtype_str = resolved_dtype.name

        # Apply torch.compile for faster decoding.
        # bitsandbytes quantization is incompatible with torch.compile (CUDA kernel
        # registration conflicts). The model_service auto-detection already avoids
        # passing torch_compile=True for bitsandbytes, but we guard here too.
        if torch_compile and not model_can_generate(self.model):
            # A classifier (any task head) has no `generate`: the soak below would fail on its
            # first call, log `torch_compile_soak_failed_reverted_to_eager` as an ERROR on every
            # load of a healthy classifier, and have compiled for nothing. Nothing here decodes.
            _ml.logger.info("torch_compile_skipped_not_generative",
                        model_class=type(self.model).__name__)
        elif torch_compile and quant_method == "bitsandbytes":
            _ml.logger.warning(
                "torch_compile_skipped_bitsandbytes_incompatible",
                quantization=quantization,
            )
        elif torch_compile and len(device_labels) > 1:
            # A model split across devices runs through accelerate's per-module
            # dispatch hooks, which move activations between cards inside the
            # forward pass. A compiled graph over that breaks at every hook and
            # gains nothing, and the split is only known here, after
            # from_pretrained — model_service resolves the setting before the
            # load and cannot see it. Single-card loads (the normal case now)
            # still compile.
            _ml.logger.warning(
                "torch_compile_skipped_model_split_across_devices",
                devices=device_labels,
                placement_mode=placement.mode,
            )
        elif torch_compile:
            try:
                # CRITICAL for SAE steering: TorchDynamo's default
                # skip_nnmodule_hook_guards=True means the compiled graph is NOT
                # re-guarded when a forward hook is later registered on a
                # submodule.  miServer registers the SAE steering/monitoring hook on
                # an inner decoder layer *after* the model is compiled (at SAE
                # attach time), so with the default the cached graph would keep
                # running the un-hooked path and steering would silently no-op.
                # Setting this to False makes hook registration invalidate the
                # relevant cached graph (one-time ~recompile on the first forward
                # after attach/detach), guaranteeing the hook actually fires.
                try:
                    import torch._dynamo as _dynamo

                    _dynamo.config.skip_nnmodule_hook_guards = False
                    _ml.logger.info("dynamo_hook_guards_enabled_for_sae_steering")
                except Exception as _e:  # pragma: no cover - version drift
                    _ml.logger.warning(
                        "dynamo_hook_guard_config_failed",
                        error=str(_e),
                        hint="SAE steering may not take effect under torch.compile",
                    )

                _ml.logger.info("torch_compile_starting", mode=torch_compile_mode)
                # Kept so the soak below can UNDO the compile. Without a way
                # back, a compiled path that fails at generate time leaves the
                # server returning 500 for every request.
                _uncompiled_forward = self.model.forward
                self.model.forward = _ml.torch.compile(
                    self.model.forward,
                    mode=torch_compile_mode,
                    fullgraph=False,  # Allow hooks and dynamic control flow (SAE hooks)
                )
                _ml.logger.info("torch_compile_complete", mode=torch_compile_mode)

                # Eagerly trigger JIT compilation with a dummy decode-shaped
                # forward pass so the first real inference request doesn't pay
                # the ~20 s warmup cost.  seq_len=1 covers the hot decode path
                # (one new token per step).  Failure never blocks model loading.
                try:
                    import time as _time
                    _ml.logger.info("torch_compile_warmup_starting")
                    _t0 = _time.monotonic()

                    # Where the input embeddings live — the same answer the
                    # inference path uses. This kept its own shorter key list,
                    # which named no nested multimodal layout, so the two could
                    # disagree about one model.
                    _input_device = model_input_device(self.model) or (
                        device_labels[0] if device_labels else "cpu"
                    )

                    # SOAK, not a single call.
                    #
                    # One warmup pass is what let the CUDA-Graphs breakage ship
                    # looking clean on 2026-07-27: compile succeeded, the single
                    # warmup succeeded, and then EVERY subsequent request failed
                    # because the graph's output tensor had been overwritten by
                    # the following run. That class of fault is invisible until
                    # the second pass, so run several and read the outputs.
                    _SOAK_PASSES = 3
                    # Exercise the path that ACTUALLY broke: cached, multi-token
                    # generation. The original warmup was a single uncached
                    # seq_len=1 forward, which does not resemble decoding and
                    # would not have reproduced the CUDA-Graphs fault even if it
                    # had been run twice. A safety net that misses the failing
                    # path is not a safety net.
                    with _ml.torch.no_grad():
                        _prompt = _ml.torch.zeros(
                            1, 8, dtype=_ml.torch.long, device=_input_device
                        )
                        _mask = _ml.torch.ones_like(_prompt)
                        for _pass in range(_SOAK_PASSES):
                            _gen = self.model.generate(
                                input_ids=_prompt,
                                attention_mask=_mask,
                                max_new_tokens=4,
                                do_sample=False,
                                use_cache=True,
                            )
                            # Read the result back. A CUDA-Graphs violation
                            # raises on ACCESS, not on the call, so a soak that
                            # never touches the output still passes.
                            _ = int(_gen[0, -1].item())

                    _ml.logger.info(
                        "torch_compile_warmup_complete",
                        elapsed_s=round(_time.monotonic() - _t0, 1),
                        soak_passes=_SOAK_PASSES,
                    )
                except Exception as e:
                    # Do NOT keep serving a compiled path that just failed its
                    # soak — that is the 500-for-every-request outcome. Fall
                    # back to eager, which is slower and correct.
                    self.model.forward = _uncompiled_forward
                    _ml.logger.error(
                        "torch_compile_soak_failed_reverted_to_eager",
                        error=str(e),
                        mode=torch_compile_mode,
                        hint="serving uncompiled; compile is disabled for this load",
                    )

            except Exception as e:
                _ml.logger.warning("torch_compile_failed_continuing_without", error=str(e))

        _ml.logger.info(
            "model_load_complete",
            model_id=self.model_id,
            memory_used_mb=memory_used_mb,
            num_parameters=num_parameters,
            device=device_str,
            dtype=dtype_str,
            attn_implementation=attn_impl,
            quantization_method=quant_method,
        )

        return LoadedModel(
            model_id=self.model_id,
            model_name=self.model_name,
            model=self.model,
            tokenizer=self.tokenizer,
            loaded_at=datetime.utcnow(),
            memory_used_mb=memory_used_mb,
            num_parameters=num_parameters,
            device=device_str,
            dtype=dtype_str,
            attn_implementation=attn_impl,
            quantization_method=quant_method,
            # The transformers path computes embeddings from hidden states at
            # request time, so there is no construction-time flag to refuse and
            # no architecture that can decline it.
            supports_embeddings=True,
            gpu_indices=gpu_indices,
            memory_by_device_mb=memory_by_device_mb,
            placement={**placement.to_dict(), "devices": device_labels, "gpu_indices": gpu_indices},
            attachable_allocation=attachable_pools is not None,
            attachable_mem_pools=list(attachable_pools or []),
        )


#: A29: this module's public surface (pinned by tests/unit/test_a29_module_all.py).
__all__ = [
    "ASYNC_LOAD_ENV",
    "ModelLoadContext",
    "attachable_allocation",
    "configured_expandable_segments",
    "model_can_generate",
]

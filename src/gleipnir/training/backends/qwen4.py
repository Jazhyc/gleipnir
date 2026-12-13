"""Qwen4-35B-A3B packed LoRA training on Transformers' own Qwen 4 implementation.

This is the bring-up recipe ``qwen4_transformers_qsa``. It differs from the
validated Qwen3.5/3.8 recipe in three ways:

- Qwen 4's full-attention layers are sparse (QSA): an indexer picks at most
  ``indexer_budget`` earlier tokens per query. The segmented dense SDPA router
  of the Qwen3.5 recipe would compute a different model above that budget, so
  this recipe never installs it. Transformers builds the packed selection from
  ``cu_seq_lens_q`` itself and passes a boolean mask to stock SDPA.
- Tied indexer scores are broken deterministically: the highest scores, ties
  to the earliest block. That keeps the same blocks as ``canonical_topk.py``,
  which scoring patches into vLLM (only their order differs, and the mask
  ignores order). Transformers' default ``torch.topk`` leaves ties open.
- The selection reaches the attention only as indices, so no gradient flows
  into the indexer, and the recipe never adapts ``index_qk_proj``.

Gated DeltaNet runs on pinned FLA, or on pinned FlashQLA behind the same
model canary against FLA as the Qwen3.5 recipe. Qwen 4's GDN calls one
module-level kernel, so :func:`expose_gated_delta_kernels` gives each layer the
``chunk_gated_delta_rule`` slot that the FlashQLA installer swaps. The other
speed work of the Qwen3.5 recipe (selective compile, final-layer trim, FP4 and
FA4 paths) is refused until it is validated on this model. Transformers needs
the GPU ``causal-conv1d`` and FLA kernels to keep packed sequences apart, and
fails closed without them.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from importlib.metadata import version
from typing import Any

TEXT_MODEL_TYPES = frozenset({"qwen4_moe_text"})
# The checkpoint says "full_attention"; Transformers renames it on load.
ATTENTION_LAYER_TYPES = frozenset({"full_attention", "indexed_attention"})
DEFAULT_PACKING_RECIPE = "qwen35_segmented_sdpa"
PACKING_RECIPE = "qwen4_transformers_qsa"
PACKING_RECIPES = frozenset({DEFAULT_PACKING_RECIPE, PACKING_RECIPE})
MINIMUM_VERSIONS = {"transformers": "5.26.0", "peft": "0.22.0"}
EXPERTS_IMPLEMENTATIONS = frozenset({"eager", "grouped_mm"})
GATED_DELTA_BACKENDS = frozenset({"fla", "flashqla"})
# Options that reach the GDN kernel call but that it never reads: packing
# metadata (the kernels take cu_seqlens) and the model's output flags.
IGNORED_GDN_KWARGS = frozenset(
    {"seq_idx", "cu_seq_lens_k", "max_length_q", "max_length_k", "position_ids"}
    | {"output_attentions", "output_hidden_states"}
)

_ACTIVE: ContextVar[bool] = ContextVar("gleipnir_qwen4_packing", default=False)


def text_config(model_or_config: Any) -> Any:
    """The text configuration of a model, a PEFT wrapper or a configuration."""
    config = getattr(model_or_config, "config", model_or_config)
    return getattr(config, "text_config", None) or config


def is_qwen4(model_or_config: Any) -> bool:
    return getattr(text_config(model_or_config), "model_type", None) in (
        TEXT_MODEL_TYPES
    )


def is_attention_layer_type(layer_type: str) -> bool:
    return layer_type in ATTENTION_LAYER_TYPES


def packing_recipe(training: Mapping[str, Any]) -> str:
    recipe = training.get("packing_recipe", DEFAULT_PACKING_RECIPE)
    if recipe not in PACKING_RECIPES:
        raise ValueError(f"unknown packing recipe: {recipe!r}")
    return recipe


def packing_active() -> bool:
    """True inside :func:`packing_runtime`; the packed readout requires it."""
    return _ACTIVE.get()


def _at_least(package: str, minimum: str) -> bool:
    from packaging.version import Version

    return Version(version(package)) >= Version(minimum)


def require_versions() -> dict[str, str]:
    """Fail closed on a Transformers or PEFT release without Qwen 4 support."""
    found = {package: version(package) for package in MINIMUM_VERSIONS}
    missing = [
        f"{package}>={minimum} (found {found[package]})"
        for package, minimum in MINIMUM_VERSIONS.items()
        if not _at_least(package, minimum)
    ]
    if missing:
        raise RuntimeError("Qwen 4 training requires " + ", ".join(missing))
    return found


def _failures(student: Mapping[str, Any]) -> list[str]:
    training = student["training"]
    quantization = student.get("quantization", {})
    lora = student.get("lora", {})
    expected = {
        "model_loader": (student.get("model_loader"), "causal_lm"),
        "finetuning_mode": (student.get("finetuning_mode"), "lora"),
        "attn_implementation": (student.get("attn_implementation"), "sdpa"),
        "quantization.enabled": (quantization.get("enabled", True), False),
        "quantization.full_bf16_lora": (quantization.get("full_bf16_lora"), True),
        "quantization.mlp_precision": (quantization.get("mlp_precision"), "bf16"),
        "lora.dropout": (lora.get("dropout"), 0),
        "lora.init": (lora.get("init", "default"), "default"),
        "training.adaptive_microbatching.enabled": (
            training.get("adaptive_microbatching", {}).get("enabled"),
            True,
        ),
        "training.torch_compile": (training.get("torch_compile", False), False),
        "training.selective_torch_compile_policy": (
            training.get("selective_torch_compile_policy", "none"),
            "none",
        ),
        "training.selective_torch_compile_canary_tokens": (
            training.get("selective_torch_compile_canary_tokens", 0),
            0,
        ),
        "training.last_layer_trim": (training.get("last_layer_trim", False), False),
        "training.eager_attention_interface": (
            training.get("eager_attention_interface", False),
            False,
        ),
        "training.packed_attention_backend": (
            training.get("packed_attention_backend", "sdpa"),
            "sdpa",
        ),
        "training.packed_attention_version": (
            training.get("packed_attention_version"),
            None,
        ),
        "training.startup_validation_reference": (
            training.get("startup_validation_reference"),
            None,
        ),
        "training.packing_timing_authority": (
            training.get("packing_timing_authority"),
            None,
        ),
        "training.decision_head_mode": (
            training.get("decision_head_mode", "token_logits"),
            "token_logits",
        ),
        "training.per_record_binary_task": (
            training.get("per_record_binary_task", False),
            False,
        ),
    }
    failures = [
        f"{name}={value!r} (needs {required!r})"
        for name, (value, required) in expected.items()
        # Booleans must be booleans; 0 and 0.0 are the same dropout.
        if (value is not required if isinstance(required, bool) else value != required)
    ]
    if student.get("init_adapter") is not None:
        failures.append("init_adapter (fresh adapters only)")
    for key in (
        "fp4_mlp_lora",
        "native_fp4_mlp",
        "native_fp4_mlp_profile",
        "native_fp4_mlp_resident",
    ):
        if quantization.get(key) or training.get(key):
            failures.append(f"{key} (dense-MLP FP4 does not apply to experts)")
    if training.get("precision_screen", {}).get("enabled"):
        failures.append("training.precision_screen.enabled")
    if training.get("gated_delta_backend") not in GATED_DELTA_BACKENDS:
        failures.append(
            f"training.gated_delta_backend={training.get('gated_delta_backend')!r}"
        )
    implementation = training.get("experts_implementation", "grouped_mm")
    if implementation not in EXPERTS_IMPLEMENTATIONS:
        failures.append(f"training.experts_implementation={implementation!r}")
    if student.get("tokenizer_loader") != "qwen4_reference":
        failures.append("tokenizer_loader (needs 'qwen4_reference')")
    targets = [str(name) for name in lora.get("target_modules", [])]
    if any("index" in name for name in targets):
        failures.append(
            "lora.target_modules adapts the indexer, which gets no gradient"
        )
    return failures


def validate_packed_config(student: Mapping[str, Any]) -> bool:
    """Reject anything outside the bring-up recipe before loading the model."""
    if failures := _failures(student):
        raise ValueError(
            "the Qwen 4 packing recipe does not support: " + "; ".join(failures)
        )
    return True


def check_model_matches_recipe(model: Any, training: Mapping[str, Any]) -> None:
    """A Qwen 4 model needs the Qwen 4 recipe, and the recipe needs Qwen 4.

    The Qwen3.5 recipe's dense router would silently compute a different model,
    and Qwen 4's padded (unpacked) path has not been checked.
    """
    selected = training.get("sequence_packing") is True and (
        packing_recipe(training) == PACKING_RECIPE
    )
    if is_qwen4(model) != selected:
        raise ValueError(
            "Qwen 4 models train only with sequence_packing and "
            f"packing_recipe={PACKING_RECIPE!r}, and that recipe only with Qwen 4"
        )


@contextmanager
def deterministic_qsa_selection() -> Iterator[dict[str, Any]]:
    """Break tied indexer scores by block order for the scope of training."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    original = module.select_topk_indices

    def select_topk_indices(scores, budget, deterministic=False):
        return original(scores, budget, deterministic=True)

    select_topk_indices.__wrapped__ = original
    module.select_topk_indices = select_topk_indices
    try:
        yield {"tie_break": "stable_descending_earliest_block"}
    finally:
        module.select_topk_indices = original


@contextmanager
def packing_runtime(student: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Scope deterministic selection and exact BF16 reductions to training."""
    import torch

    from gleipnir.training.bf16_lora import configure_bf16_reductions

    versions = require_versions()
    backend = torch.backends.cuda.matmul
    previous = (
        backend.allow_bf16_reduced_precision_reduction,
        backend.allow_bf16_reduced_precision_reduction_split_k,
        torch.backends.cuda.preferred_blas_library(),
    )
    token = _ACTIVE.set(True)
    try:
        # CPU runs (the bring-up checks) have no cuBLAS settings to constrain.
        bf16_matmul = (
            configure_bf16_reductions(
                allow_reduced_precision=False, allow_split_k=False
            )
            if torch.cuda.is_available()
            else {"device": "cpu", "constrained": False}
        )
        with deterministic_qsa_selection() as selection:
            yield {
                "enabled": True,
                "recipe": PACKING_RECIPE,
                "versions": versions,
                "bf16_matmul": bf16_matmul,
                "full_attention": "transformers_qsa_topk_mask_sdpa",
                "qsa_selection": selection,
                "convolution": "seq_idx",
                "recurrent_state": "cu_seq_lens",
                "positions": "reset_per_example",
                "experts_implementation": student["training"].get(
                    "experts_implementation", "grouped_mm"
                ),
                "max_packed_tokens": student["training"]["adaptive_microbatching"][
                    "max_padded_tokens"
                ],
            }
    finally:
        _ACTIVE.reset(token)
        if torch.cuda.is_available():
            backend.allow_bf16_reduced_precision_reduction = previous[:2]
            torch.backends.cuda.preferred_blas_library(previous[2])


_CURRENT_GDN: ContextVar[Any] = ContextVar("gleipnir_qwen4_gdn", default=None)


def _default_gated_delta_kernel(original: Any) -> Any:
    """Pinned FLA on GPU (what Transformers itself dispatches to), else the
    module's own function (CPU checks)."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except ImportError:
        return original
    return chunk_gated_delta_rule


def expose_gated_delta_kernels(model: Any) -> int:
    """Give every Qwen 4 GDN layer a swappable ``chunk_gated_delta_rule``.

    The module-level function dispatches to the slot of the layer whose forward
    is running, with the canonical FLA/FlashQLA arguments only; packing
    metadata is dropped and any other argument is refused.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    layers = [
        m for m in model.modules() if isinstance(m, module.Qwen4MoeTextGatedDeltaNet)
    ]
    original = module.torch_chunk_gated_delta_rule
    if not getattr(original, "_gleipnir_qwen4_slots", False):

        def dispatch(query, key, value, g, beta, *args, **kwargs):
            layer = _CURRENT_GDN.get()
            if layer is None:
                return original(query, key, value, g, beta, *args, **kwargs)
            if args:
                raise TypeError("Qwen 4 GDN slots take keyword options only")
            unknown = (
                set(kwargs)
                - IGNORED_GDN_KWARGS
                - {
                    "initial_state",
                    "output_final_state",
                    "use_qk_l2norm_in_kernel",
                    "cu_seqlens",
                }
            )
            if unknown:
                raise TypeError(f"unexpected Qwen 4 GDN kernel options: {unknown}")
            return layer.chunk_gated_delta_rule(
                query,
                key,
                value,
                g,
                beta,
                initial_state=kwargs.get("initial_state"),
                output_final_state=kwargs.get("output_final_state", False),
                use_qk_l2norm_in_kernel=kwargs.get("use_qk_l2norm_in_kernel", False),
                cu_seqlens=kwargs.get("cu_seqlens"),
            )

        dispatch._gleipnir_qwen4_slots = True
        dispatch.__wrapped__ = original
        module.torch_chunk_gated_delta_rule = dispatch
    # Without FLA, keep the function installed before the slots (Transformers'
    # wrapper): it refuses packed input rather than mixing sequences.
    before = module.torch_chunk_gated_delta_rule.__wrapped__
    kernel = _default_gated_delta_kernel(before)
    for layer in layers:
        if getattr(layer, "_gleipnir_gdn_slot", False):
            continue
        forward = layer.forward

        def scoped_forward(*args, _layer=layer, _forward=forward, **kwargs):
            token = _CURRENT_GDN.set(_layer)
            try:
                return _forward(*args, **kwargs)
            finally:
                _CURRENT_GDN.reset(token)

        layer.forward = scoped_forward
        layer.chunk_gated_delta_rule = kernel
        layer._gleipnir_gdn_slot = True
    return len(layers)


def configure_loaded_model(model: Any, training: Mapping[str, Any]) -> dict[str, Any]:
    """Select the expert kernel and record the architecture this run trained."""
    implementation = training.get("experts_implementation", "grouped_mm")
    model.set_experts_implementation(implementation)
    gated_delta_layers = expose_gated_delta_kernels(model)
    config = text_config(model)
    layer_types = list(config.layer_types)
    return {
        "experts_implementation": implementation,
        "attention_layer_indices": [
            index
            for index, kind in enumerate(layer_types)
            if is_attention_layer_type(kind)
        ],
        "linear_attention_layers": layer_types.count("linear_attention"),
        "indexer_budget": int(config.indexer_budget),
        "indexer_compress_ratio": int(config.indexer_compress_ratio),
        "num_experts": int(config.num_experts),
        "num_experts_per_tok": int(config.num_experts_per_tok),
        "hc_count": int(config.hc_count),
        "router_aux_loss": "not_applied",
        "gated_delta_slots": gated_delta_layers,
    }

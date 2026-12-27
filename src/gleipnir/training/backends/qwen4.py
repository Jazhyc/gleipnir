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

from gleipnir.training.backends import qwen4_memory, qwen4_speed

TEXT_MODEL_TYPES = frozenset({"qwen4_moe_text"})
# The checkpoint says "full_attention"; Transformers renames it on load.
ATTENTION_LAYER_TYPES = frozenset({"full_attention", "indexed_attention"})
DEFAULT_PACKING_RECIPE = "qwen35_segmented_sdpa"
PACKING_RECIPE = "qwen4_transformers_qsa"
PACKING_RECIPES = frozenset({DEFAULT_PACKING_RECIPE, PACKING_RECIPE})
MINIMUM_VERSIONS = {"transformers": "5.26.0", "peft": "0.22.0"}
EXPERTS_IMPLEMENTATIONS = frozenset({"eager", "grouped_mm"})
GATED_DELTA_BACKENDS = frozenset({"fla", "flashqla"})
QSA_ATTENTION_BACKENDS = frozenset(
    {"sdpa", "tilelang_qsa", "flex_tilelang", "flex_qblock", "fa4", "fa4_qblock"}
)
# ``fa4_qblock``: QSA calls over longer sequences (in the packed recipe, packs
# above the 16,384-token packing limit hold one row) run on the query-blocked
# kernel (gleipnir.kernels.qsa_qblock), shorter ones on FA4.
QBLOCK_MIN_TOKENS = 16385
# ``flex_qblock`` (Hopper): the kernel's portable version, and
# ``flex_tilelang`` below this many keys. On an H100 it beat TileLang on every
# real pack timed, from 6.4K to 28K tokens (tokengate_pilot, selections.json).
PORTABLE_QBLOCK_MIN_TOKENS = 4096
EXPERT_LORA_APPLICATIONS = frozenset(
    {"weight_delta", "activations", "fused_activations", "fused_concat"}
)
ACTIVATION_EXPERT_LORA = frozenset({"activations", "fused_activations", "fused_concat"})
EXPERT_PARAMETERS = ("gate_up_proj", "down_proj")
# cuDNN 9.24's masked SDPA backward returns NaN at head dim 256 below about 124
# tokens (measured on B200; is_causal and head dim 128 are unaffected).
CUDNN_SHORT_MASKED_TOKENS = 256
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
    authority = training.get("packing_timing_authority")
    if authority is not None and not (isinstance(authority, str) and authority.strip()):
        # A recorded authority waives only the canary's loss and gradient
        # parity; its isolation checks stay exact. MoE routing turns BF16
        # kernel noise into parity gaps (see the bring-up README).
        failures.append("training.packing_timing_authority (needs a recorded string)")
    if training.get("gated_delta_backend") not in GATED_DELTA_BACKENDS:
        failures.append(
            f"training.gated_delta_backend={training.get('gated_delta_backend')!r}"
        )
    if qsa_attention_backend(training) not in QSA_ATTENTION_BACKENDS:
        failures.append(
            f"training.qsa_attention_backend={qsa_attention_backend(training)!r}"
        )
    implementation = training.get("experts_implementation", "grouped_mm")
    if implementation not in EXPERTS_IMPLEMENTATIONS:
        failures.append(f"training.experts_implementation={implementation!r}")
    application = expert_lora_application(training)
    if application not in EXPERT_LORA_APPLICATIONS:
        failures.append(f"training.expert_lora_application={application!r}")
    elif application in ACTIVATION_EXPERT_LORA and implementation != "grouped_mm":
        failures.append(
            f"training.expert_lora_application={application!r} needs grouped_mm"
        )
    failures.extend(qwen4_speed.failures(training))
    failures.extend(qwen4_memory.failures(training))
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


def expert_lora_application(training: Mapping[str, Any]) -> str:
    return str(training.get("expert_lora_application", "weight_delta"))


def qsa_attention_backend(training: Mapping[str, Any]) -> str:
    return str(training.get("qsa_attention_backend", "sdpa"))


@contextmanager
def qsa_attention(backend: str) -> Iterator[dict[str, Any]]:
    """Run the QSA layers on masked SDPA or on ART's TileLang sparse kernel.

    ``sdpa`` keeps Transformers' dense boolean mask and stock SDPA, but sends
    masked calls shorter than :data:`CUDNN_SHORT_MASKED_TOKENS` past cuDNN.
    ``tilelang_qsa`` skips the mask and gathers only the selected keys; it
    accepts only BF16 CUDA inputs, so it never falls back to ART's reference.
    ``flex_tilelang`` runs each call on FlexAttention over a block-sparse
    selection mask or on that TileLang kernel, whichever a measured cost model
    says is faster (:func:`gleipnir.kernels.flex_qsa.hybrid_qsa`), and
    ``flex_qblock`` adds the query-blocked kernel above it. ``fa4``
    runs every call on FlashAttention 4 with a bit-packed selection mask
    (:func:`gleipnir.kernels.fa4_qsa.fa4_qsa`); each layer's mask is built once
    per step and reused by the checkpoint recompute and the backward.
    ``fa4_qblock`` runs calls of at least :data:`QBLOCK_MIN_TOKENS` keys on the
    query-blocked kernel (:func:`gleipnir.kernels.qsa_qblock.qblock_qsa`,
    1.5-1.9x FA4 on 20-29K-token rows) and the rest on FA4.
    Calls without QSA indices go to the original interface either way.
    """
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    if backend not in QSA_ATTENTION_BACKENDS:
        raise ValueError(f"unsupported QSA attention backend: {backend}")
    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    original_mask = module.build_attention_mask_from_topk
    receipt: dict[str, Any] = {"backend": backend}

    if backend == "sdpa":
        receipt["cudnn_short_masked_tokens"] = CUDNN_SHORT_MASKED_TOKENS

        def interface(attention, query, key, value, attention_mask, **kwargs):
            short = min(query.shape[-2], key.shape[-2]) < CUDNN_SHORT_MASKED_TOKENS
            if query.is_cuda and attention_mask is not None and short:
                with sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]):
                    return original(
                        attention, query, key, value, attention_mask, **kwargs
                    )
            return original(attention, query, key, value, attention_mask, **kwargs)

    elif backend in ("fa4", "fa4_qblock"):
        from importlib.metadata import version

        from gleipnir.kernels import fa4_qsa, qsa_qblock

        receipt["kernel"] = {
            "package": "flash-attn-4",
            "version": version("flash-attn-4"),
            "mask": "bit-packed selection, vectorized forward",
        }
        receipt["stats"] = fa4_stats = {"calls": 0, "masks_built": 0, "qblock_calls": 0}
        if backend == "fa4_qblock":
            receipt["qblock_min_tokens"] = QBLOCK_MIN_TOKENS
        prepared: dict[int, Any] = {}

        def interface(attention, query, key, value, attention_mask, **kwargs):
            indices = kwargs.get("indices")
            if indices is None:
                return original(attention, query, key, value, attention_mask, **kwargs)
            if attention_mask is not None or kwargs.get("dropout", 0.0):
                raise ValueError("FA4 QSA takes indices only, without dropout")
            if not (query.is_cuda and query.dtype is torch.bfloat16):
                raise ValueError(f"FA4 QSA needs BF16 CUDA inputs, got {query.dtype}")
            fa4_stats["calls"] += 1
            if "warm_up_s" not in fa4_stats:
                # Load FA4's configurations for every pack length before training
                # (the first call is in the startup checks); see fa4_qsa.warm_up.
                lengths = tuple(
                    n
                    for n in fa4_qsa.WARM_UP_LENGTHS
                    if backend == "fa4" or n < QBLOCK_MIN_TOKENS
                )
                fa4_stats["warm_up_s"] = round(
                    fa4_qsa.warm_up(
                        query.shape[1],
                        key.shape[1],
                        query.shape[-1],
                        indices.shape[-1],
                        lengths=lengths,
                        device=query.device,
                    ),
                    2,
                )
            if backend == "fa4_qblock" and key.shape[-2] >= QBLOCK_MIN_TOKENS:
                fa4_stats["qblock_calls"] += 1
                output = qsa_qblock.qblock_qsa(
                    query.transpose(1, 2),
                    key.transpose(1, 2),
                    value.transpose(1, 2),
                    indices,
                    kwargs["scaling"],
                )
                return output, None
            cached = prepared.get(id(indices))
            if cached is None or cached[0] is not indices:
                major = torch.cuda.get_device_capability(query.device)[0]
                # The checkpoint recompute gets the same indices tensor back
                # from the route replay; one entry per QSA layer of the pack.
                while len(prepared) >= 10:
                    prepared.pop(next(iter(prepared)))
                cached = (indices, fa4_qsa.prepare(indices, key.shape[-2], major))
                prepared[id(indices)] = cached
                fa4_stats["masks_built"] += 1
            output = fa4_qsa.fa4_qsa(
                query.transpose(1, 2),
                key.transpose(1, 2),
                value.transpose(1, 2),
                indices,
                kwargs["scaling"],
                prepared=cached[1],
            )
            return output, None

        def build_attention_mask_from_topk(
            config, topk_indices, query_states, kv_length
        ):
            return None

        build_attention_mask_from_topk.__wrapped__ = original_mask
        module.build_attention_mask_from_topk = build_attention_mask_from_topk

    else:
        from gleipnir.kernels import tilelang_qsa

        if not tilelang_qsa._TILELANG_AVAILABLE:
            # ART falls back to its gather reference without TileLang.
            raise RuntimeError("TileLang QSA needs an importable TileLang")
        receipt["kernel"] = tilelang_qsa.PROVENANCE
        hybrid = backend in ("flex_tilelang", "flex_qblock")
        if hybrid:
            from gleipnir.kernels import flex_qsa, qsa_qblock

            receipt["stats"] = stats = {}
            receipt["cost_model_us"] = {
                "flex_per_tile": flex_qsa.FLEX_US_PER_TILE,
                "tilelang_per_query": flex_qsa.TILELANG_US_PER_QUERY,
            }
            masks: dict[int, Any] = {}

        def interface(attention, query, key, value, attention_mask, **kwargs):
            indices = kwargs.get("indices")
            if indices is None:
                return original(attention, query, key, value, attention_mask, **kwargs)
            if attention_mask is not None or kwargs.get("dropout", 0.0):
                raise ValueError("TileLang QSA takes indices only, without dropout")
            if not (query.is_cuda and query.dtype is torch.bfloat16):
                raise ValueError(
                    f"TileLang QSA needs BF16 CUDA inputs, got {query.dtype}"
                )
            if backend == "flex_qblock":
                if key.shape[-2] >= PORTABLE_QBLOCK_MIN_TOKENS:
                    stats["qblock_calls"] = stats.get("qblock_calls", 0) + 1
                    output = qsa_qblock.portable_qblock_qsa(
                        query.transpose(1, 2),
                        key.transpose(1, 2),
                        value.transpose(1, 2),
                        indices,
                        kwargs["scaling"],
                    )
                    return output, None
            if hybrid:
                output = flex_qsa.hybrid_qsa(
                    query,
                    key,
                    value,
                    indices,
                    kwargs["scaling"],
                    stats=stats,
                    sparse_fn=tilelang_qsa.qsa_sparse_gqa,
                    cache=masks,
                )
                return output, None
            output = tilelang_qsa.qsa_sparse_gqa(
                query.transpose(1, 2).contiguous(),
                key.transpose(1, 2).contiguous(),
                value.transpose(1, 2).contiguous(),
                indices,
                scale=kwargs["scaling"],
            )
            return output, None

        def build_attention_mask_from_topk(
            config, topk_indices, query_states, kv_length
        ):
            return None

        build_attention_mask_from_topk.__wrapped__ = original_mask
        module.build_attention_mask_from_topk = build_attention_mask_from_topk

    interface.__wrapped__ = original
    ALL_ATTENTION_FUNCTIONS.register("sdpa", interface)
    try:
        yield receipt
    finally:
        ALL_ATTENTION_FUNCTIONS.register("sdpa", original)
        module.build_attention_mask_from_topk = original_mask
        if backend in ("flex_tilelang", "flex_qblock"):
            masks.clear()
        if backend in ("fa4", "fa4_qblock"):
            prepared.clear()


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
        with (
            deterministic_qsa_selection() as selection,
            qsa_attention(qsa_attention_backend(student["training"])) as attention,
            qwen4_speed.speed_options(student["training"]) as speed,
        ):
            yield {
                "enabled": True,
                "recipe": PACKING_RECIPE,
                "versions": versions,
                "bf16_matmul": bf16_matmul,
                "full_attention": attention,
                "qsa_selection": selection,
                "speed_options": speed,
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
# A kernel that replaces FLA in every FLA slot while set (speed options). A
# plain global, not a context variable: the checkpoint recompute runs on
# autograd's device thread.
_GDN_OVERRIDE: list[Any] = [None]


def set_gated_delta_override(kernel: Any) -> Any:
    """Route FLA-bound GDN slots to ``kernel`` (None restores); returns the
    previous override."""
    previous = _GDN_OVERRIDE[0]
    _GDN_OVERRIDE[0] = kernel
    return previous


def hub_kernel_closure(installed: Any) -> dict[str, Any]:
    """The closure of Transformers' kernel-dispatch wrapper around a Qwen 4
    module-level function: ``torch_function`` and the ``implementation`` it
    dispatches to on supported devices. Under the GDN slots, the wrapper they
    replaced. Raises if the wrapper layout is not the audited one."""
    import torch

    function = getattr(installed, "__wrapped__", installed)  # the GDN slots
    if isinstance(function, torch.nn.Module):  # kernels' Func module
        cells = type(function).forward.__closure__ or ()
        wrapped = [c.cell_contents for c in cells if callable(c.cell_contents)]
        wrapped = [f for f in wrapped if hasattr(f, "__wrapped__")]
        function = wrapped[0] if len(wrapped) == 1 else None
    names = getattr(getattr(function, "__code__", None), "co_freevars", ())
    if "implementation" not in names or "torch_function" not in names:
        raise RuntimeError("unexpected Transformers kernel wrapper layout")
    return dict(
        zip(names, (c.cell_contents for c in function.__closure__), strict=True)
    )


def bound_kernel_modules() -> dict[str, str]:
    """Modules of the kernels Transformers bound for Qwen 4's convolution and
    GDN on supported devices (``torch`` modules mean the reference fallback)."""
    import inspect

    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    def bound(name: str) -> str:
        installed = getattr(module, name)
        try:
            return hub_kernel_closure(installed)["implementation"].__module__
        except RuntimeError:
            # Replaced outright (the CPU bring-up's reference kernels).
            return inspect.unwrap(installed).__module__

    return {
        name: bound(name)
        for name in ("causal_conv1d_fn", "torch_chunk_gated_delta_rule")
    }


def _default_gated_delta_kernel(original: Any) -> Any:
    """Pinned FLA on GPU (what Transformers itself dispatches to), else the
    module's own function (CPU checks)."""
    import torch

    if not torch.cuda.is_available():
        return original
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
            kernel = layer.chunk_gated_delta_rule
            override = _GDN_OVERRIDE[0]
            if override is not None and kernel.__module__.startswith("fla.ops."):
                kernel = override
            return kernel(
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
        # An instance-level forward is kept; otherwise the class's is looked up
        # per call, so a later replacement of the class forward still applies.
        instance = layer.__dict__.get("forward")

        def scoped_forward(*args, _layer=layer, _instance=instance, **kwargs):
            token = _CURRENT_GDN.set(_layer)
            try:
                if _instance is not None:
                    return _instance(*args, **kwargs)
                return type(_layer).forward(_layer, *args, **kwargs)
            finally:
                _CURRENT_GDN.reset(token)

        layer.forward = scoped_forward
        layer.chunk_gated_delta_rule = kernel
        layer._gleipnir_gdn_slot = True
    return len(layers)


def packed_dilated_causal_conv1d(
    hidden_states: Any,
    weight: Any,
    bias: Any,
    activation: str | None,
    dilation: int,
    seq_idx: Any,
) -> Any:
    """Depthwise causal convolution over packed sequences, any dilation.

    Matches Transformers' torch ``causal_conv1d_fn`` run on each sequence alone
    (zero left padding): every tap is masked where it would reach into the
    previous sequence. ``hidden_states`` is ``[batch, channels, time]``,
    ``weight`` ``[channels, width]`` and ``seq_idx`` ``[batch, time]``.
    """
    import torch
    import torch.nn.functional as F
    from transformers.activations import ACT2FN

    x = hidden_states.to(weight.dtype)
    length = x.shape[-1]
    if seq_idx.shape != (x.shape[0], length):
        raise ValueError("seq_idx must be [batch, time]")
    positions = torch.arange(length, device=x.device).expand_as(seq_idx)
    is_start = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (1, 0), value=True)
    starts = torch.where(is_start, positions, torch.zeros_like(positions))
    position = positions - torch.cummax(starts, dim=-1).values
    width = weight.shape[-1]
    out = None
    for tap in range(width):
        offset = (width - 1 - tap) * dilation
        shifted = F.pad(x, (offset, 0))[..., :length] if offset else x
        term = shifted * weight[:, tap, None]
        if offset:
            term = term * (position >= offset).unsqueeze(1).to(term.dtype)
        out = term if out is None else out + term
    if bias is not None:
        out = out + bias[:, None]
    if activation is not None:
        out = ACT2FN[activation](out)
    return out.to(hidden_states.dtype)


def install_packed_dilated_convolution() -> None:
    """Route Qwen 4's dilated packed convolution (the per-layer-embedding
    block) to :func:`packed_dilated_causal_conv1d`. Dao's kernel has no
    dilation, so Transformers would fall back to torch, which refuses packing;
    undilated calls and unpacked calls keep Transformers' dispatch."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    original = module.causal_conv1d_fn
    if getattr(original, "_gleipnir_qwen4_conv", False):
        return

    def convolution(
        hidden_states, weight, bias=None, activation=None, dilation=1, **kwargs
    ):
        seq_idx = kwargs.get("seq_idx")
        if dilation != 1 and seq_idx is not None:
            return packed_dilated_causal_conv1d(
                hidden_states, weight, bias, activation, dilation, seq_idx
            )
        return original(
            hidden_states,
            weight,
            bias,
            activation=activation,
            dilation=dilation,
            **kwargs,
        )

    convolution._gleipnir_qwen4_conv = True
    convolution.__wrapped__ = original
    module.causal_conv1d_fn = convolution


def configure_loaded_model(model: Any, training: Mapping[str, Any]) -> dict[str, Any]:
    """Select the expert kernel and record the architecture this run trained."""
    implementation = training.get("experts_implementation", "grouped_mm")
    if getattr(model, "use_kernels", False):
        # Transformers >= 5.2x kernelizes on every train()/eval() switch,
        # replacing the pinned kernels with downloaded Hub builds.
        raise ValueError("Hub kernels are enabled; set USE_HUB_KERNELS=0")
    model.set_experts_implementation(implementation)
    gated_delta_layers = expose_gated_delta_kernels(model)
    install_packed_dilated_convolution()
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
        "bound_kernel_modules": bound_kernel_modules(),
        "dilated_packed_convolution": "gleipnir_masked_torch",
    }


def _expert_lora_factors(wrapper: Any, dtype: Any) -> tuple[Any, Any, float] | None:
    """``(A [E, in, r], B [E, r, out], scaling)`` of a ParamWrapper's adapter;
    ``dtype=None`` returns views of the parameters (no copy).

    PEFT stores ``lora_A`` rows expert-major (``expert * r + rank``) and
    ``lora_B`` columns rank-major (``rank * E + expert``); see
    ``ParamWrapper.get_delta_weight``.
    """
    if wrapper.disable_adapters:
        return None
    adapters = [name for name in wrapper.active_adapters if name in wrapper.lora_A]
    if len(adapters) != 1:
        raise ValueError(f"activation expert LoRA needs one adapter, got {adapters}")
    (adapter,) = adapters
    experts = wrapper.num_experts
    weight_a = wrapper.lora_A[adapter].weight
    weight_b = wrapper.lora_B[adapter].weight
    factor_a = weight_a.reshape(experts, -1, weight_a.shape[-1]).transpose(-2, -1)
    factor_b = weight_b.reshape(weight_b.shape[0], -1, experts).permute(2, 1, 0)
    if dtype is None:
        return factor_a, factor_b, float(wrapper.scaling[adapter])
    return (
        factor_a.to(dtype),
        factor_b.to(dtype).contiguous(),
        float(wrapper.scaling[adapter]),
    )


def lora_grouped_mm_experts_forward(
    experts: Any,
    gate_up: tuple[Any, Any, float] | None,
    down: tuple[Any, Any, float] | None,
    hidden_states: Any,
    top_k_index: Any,
    top_k_weights: Any,
) -> Any:
    """Transformers' grouped-mm experts forward, with LoRA on the activations.

    Each projection adds ``scaling * (x A_e^T) B_e^T`` through two rank-``r``
    grouped GEMMs instead of building ``W_e + B_e A_e`` for every expert.
    """
    import torch
    from transformers.integrations import moe

    num_top_k = top_k_index.size(-1)
    num_tokens, hidden_dim = hidden_states.shape
    sample_weights = top_k_weights.reshape(-1)
    expert_ids, permutation = torch.sort(top_k_index.reshape(-1))
    selected = hidden_states[permutation // num_top_k]
    counts_input = (
        expert_ids.float()
        if hidden_states.device.type in ("cpu", "mps")
        else expert_ids.int()
    )
    tokens_per_expert = torch.histc(
        counts_input, bins=experts.num_experts, min=0, max=experts.num_experts - 1
    )
    offsets = torch.cumsum(tokens_per_expert, dim=0, dtype=torch.int32)

    def project(
        inputs: Any, weight: Any, factors: tuple[Any, Any, float] | None
    ) -> Any:
        output = moe._grouped_linear(inputs, weight, offsets, is_transposed=False)
        if factors is None:
            return output
        factor_a, factor_b, scaling = factors
        low_rank = moe._grouped_mm(inputs, factor_a, offs=offsets)
        return output + scaling * moe._grouped_mm(low_rank, factor_b, offs=offsets)

    projected = experts._apply_gate(project(selected, experts.gate_up_proj, gate_up))
    projected = project(projected, experts.down_proj, down)
    projected = moe._unsort(projected, permutation)
    output = moe._weighted_sum(
        projected.view(num_tokens, num_top_k, hidden_dim),
        sample_weights.view(num_tokens, num_top_k),
    )
    return output.to(hidden_states.dtype)


def install_activation_expert_lora(
    model: Any, *, fused: bool = False, concat: bool = False
) -> int:
    """Route each PEFT-wrapped expert block through the activation-side forward.

    The PEFT parameters, initialization and saved adapter stay unchanged; only
    the forward of the outermost ``ParamWrapper`` is replaced. ``fused`` runs
    :func:`gleipnir.kernels.qwen4_experts.experts_forward` (one autograd
    function, no weight gradient for the frozen experts) instead of
    :func:`lora_grouped_mm_experts_forward`; ``concat`` runs
    :func:`gleipnir.kernels.qwen4_experts.experts_forward_concat`, which keeps
    the frozen expert weights in buffers that also hold the LoRA factors.
    """
    from peft.tuners.lora.layer import ParamWrapper
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    wrappers = [m for m in model.modules() if isinstance(m, ParamWrapper)]
    inner = {id(m.base_layer) for m in wrappers}
    installed = 0
    for outer in wrappers:
        if id(outer) in inner:
            continue
        chain, layer = [], outer
        while isinstance(layer, ParamWrapper):
            chain.append(layer)
            layer = layer.base_layer
        if not isinstance(layer, module.Qwen4MoeTextExperts):
            raise ValueError(
                f"unexpected target_parameters base {type(layer).__name__}"
            )
        by_name = {wrapper.parameter_name: wrapper for wrapper in chain}
        if sorted(by_name) != sorted(EXPERT_PARAMETERS) or len(chain) != 2:
            raise ValueError(
                f"expert LoRA must adapt {EXPERT_PARAMETERS}, got {sorted(by_name)}"
            )
        layout = (
            layer.has_gate,
            layer.has_bias,
            layer.is_transposed,
            layer.is_concatenated,
            layer.has_post_expert_norm,
            layer._is_expert_parallel,
            layer.config._experts_implementation,
        )
        if layout != (True, False, False, True, False, False, "grouped_mm"):
            raise ValueError(f"unexpected Qwen 4 experts layout {layout}")

        def forward(
            hidden_states, top_k_index, top_k_weights, _by_name=by_name, _experts=layer
        ):
            if any(wrapper.merged for wrapper in _by_name.values()):
                raise ValueError("activation expert LoRA does not run merged adapters")
            # The concatenated path keys its buffers on the parameters: views.
            dtype = None if concat else _experts.gate_up_proj.dtype
            gate_up = _expert_lora_factors(_by_name["gate_up_proj"], dtype)
            down = _expert_lora_factors(_by_name["down_proj"], dtype)
            if (fused or concat) and gate_up is not None and down is not None:
                from gleipnir.kernels import qwen4_experts

                if concat:
                    return qwen4_experts.experts_forward_concat(
                        _experts,
                        gate_up,
                        down,
                        hidden_states,
                        top_k_index,
                        top_k_weights,
                        lean=getattr(_experts, "_gleipnir_lean", False),
                    )
                return qwen4_experts.experts_forward(
                    _experts, gate_up, down, hidden_states, top_k_index, top_k_weights
                )
            return lora_grouped_mm_experts_forward(
                _experts, gate_up, down, hidden_states, top_k_index, top_k_weights
            )

        outer.forward = forward
        outer._gleipnir_activation_expert_lora = True
        installed += 1
    return installed


def configure_adapted_model(model: Any, training: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the selected expert LoRA forward once PEFT has wrapped the model."""
    application = expert_lora_application(training)
    receipt: dict[str, Any] = {"application": application}
    if application in ACTIVATION_EXPERT_LORA:
        receipt["expert_blocks"] = install_activation_expert_lora(
            model,
            fused=application == "fused_activations",
            concat=application == "fused_concat",
        )
        if receipt["expert_blocks"] == 0:
            raise ValueError("activation expert LoRA found no adapted expert blocks")
    if qwen4_speed.dense_lora(training) == "grouped":
        from gleipnir.kernels import lora_linear

        receipt["projection_groups"] = lora_linear.install_projection_groups(model)
    if qwen4_memory.ngram_table(training) == "host":
        receipt["host_ngram_tables"] = qwen4_memory.install_host_ngram_table(model)
    if (options := qwen4_memory.stored_layers(training)) is not None:
        receipt["stored_layers"] = {
            "options": options,
            "stats": qwen4_memory.install_stored_layer_planner(model, options),
        }
    return receipt

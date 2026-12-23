"""The shared expert as one more expert of the grouped NVFP4 MoE kernel.

vLLM runs the shared expert as two dense BF16 GEMMs beside the routed experts.
This quantizes its weights as the experts' were (training's NVFP4 quantizer)
and appends them as expert 256, chosen by every token with weight
``sigmoid(gate)``. Training saw the shared expert in BF16, so scores move.

Its FC1 input is the routed experts' own, already quantized; its FC2 input
needs a calibrated range: ``GLEIPNIR_SHARED_SCALES`` names the JSON written by
``calibrate_projections.py --shared``.

FlashInfer's routing sort wants a multiple of four experts: three empty ones
that no token chooses pad 257 to 260. The ``*_fold_shared`` patches call
``folded_moe`` (model) and ``append_shared`` (kernel call)."""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

from experiments.serving.qwen4_latency import expert_fp8

EMPTY = 3
SHARED_ID = 256


def scale_headroom(routed: float, shared: float) -> float:
    """The power of two by which to widen the routed experts' FC2 activation
    range (``max |x|``) so it also holds the shared expert's; 1 if it does. A
    power of two leaves the block scales' mantissas as they were."""
    return 2.0 ** max(0, math.ceil(math.log2(shared / routed)))


def _extend(stack: Any, extra: Any) -> Any:
    """``stack [256, ...]`` plus the shared entry and zeroed empty experts."""
    import torch

    empty = torch.zeros_like(stack[:1]).expand(EMPTY, *stack.shape[1:])
    return torch.cat((stack, extra.reshape(stack[:1].shape), empty))


@lru_cache(maxsize=1)
def _calibration() -> dict[str, float]:
    return json.loads(Path(os.environ["GLEIPNIR_SHARED_SCALES"]).read_text())["amax"]


def shared_amax(layer_name: str) -> float:
    """The calibrated FC2 input range of the MoE layer ``....layers.N.mlp...``."""
    layer = layer_name.split("layers.")[1].split(".")[0]
    suffix = f"layers.{layer}.mlp.shared_expert.down_proj"
    found = [v for k, v in _calibration().items() if k.endswith(suffix)]
    if len(found) != 1:
        raise KeyError(f"no single shared-expert calibration for {layer_name}")
    return found[0]


def fold(block: Any) -> None:
    """Append ``block.shared_expert`` to its routed experts."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.utils import (
        flashinfer_fp4_moe as layout,
    )
    from vllm.model_executor.layers.quantization.utils.nvfp4_utils import (
        swizzle_blockscale,
    )
    from vllm.model_executor.utils import replace_parameter

    from gleipnir.adapters.qwen4_nvfp4 import input_global_scale, quantize_projection

    layer = block.experts.routed_experts
    kernel = layer.quant_method.moe_kernel.fused_experts
    w13, w2 = layer.w13_weight, layer.w2_weight
    up, down = (
        p.weight.data
        for p in (block.shared_expert.gate_up_proj, block.shared_expert.down_proj)
    )
    if (
        type(kernel).__name__ != "FlashInferCuteDSLExperts"
        or kernel.per_token_activation
        or kernel._localized_kwargs
        or w13.shape[0] != SHARED_ID
        or not (up.is_floating_point() and down.is_floating_point())
        or (up.shape[0], up.shape[1] // 2) != tuple(w13.shape[1:])
        or (down.shape[0], down.shape[1] // 2) != tuple(w2.shape[1:])
    ):
        raise RuntimeError("shared_fold needs CuTe DSL NVFP4 experts, BF16 shared")
    up4, down4 = quantize_projection(up[None]), quantize_projection(down[None])

    # The routed experts' own path: [gate; up] -> [up; gate], interleaved by 64.
    weight, scale = layout.reorder_w13_to_w31_for_flashinfer_cutedsl(
        MoEActivation.SILU, up4["packed"], up4["scale"]
    )
    weight = layout.interleave_linear_and_gate(weight, group_size=64, dim=1)
    scale = layout.interleave_linear_and_gate(scale, group_size=64, dim=1)

    in13, in2 = layer.w13_input_scale[0], layer.w2_input_scale[0]
    shared_in2 = 1.0 / input_global_scale(shared_amax(block.experts.layer_name))
    wider = scale_headroom(float(in2), shared_in2)
    config = kernel.quant_config
    alpha1 = _extend(config.g1_alphas, in13 / up4["global"])
    alpha2 = _extend(config.g2_alphas, in2 / down4["global"]) * wider
    for name, extra in (
        ("w13_weight", weight),
        ("w2_weight", down4["packed"]),
        ("w13_weight_scale", swizzle_blockscale(scale.contiguous())),
        ("w2_weight_scale", swizzle_blockscale(down4["scale"].contiguous())),
    ):
        replace_parameter(layer, name, _extend(getattr(layer, name).data, extra))
    view = layout.nvfp4_swizzled_scale_to_cutedsl_mma_view
    config._w1.scale = view(layer.w13_weight_scale.data)
    config._w2.scale = view(layer.w2_weight_scale.data)
    config._w1.alpha_or_gscale, config._w2.alpha_or_gscale = alpha1, alpha2
    first = config.a2_gscale.reshape(-1)[:1] / wider
    config._a2.alpha_or_gscale = first.repeat(alpha2.shape[0])
    kernel.global_num_experts = kernel.local_num_experts = alpha2.shape[0]
    kernel.topk += 1
    expert_fp8.prepare(kernel, block.experts.layer_name, alpha2)


def folded_moe(block: Any, x: Any) -> Any | None:
    """The MoE block's output with the shared expert folded in. Folds at the
    first eager call; None (vLLM's path) only if a graph is captured before."""
    import torch

    if not getattr(block, "_gleipnir_folded", False):
        if torch.cuda.is_current_stream_capturing():
            return None
        fold(block)
        block._gleipnir_folded = True
    gate, _ = block.shared_expert.expert_gate(x)
    kernel = block.experts.routed_experts.quant_method.moe_kernel.fused_experts
    kernel._gleipnir_gate = torch.sigmoid(gate.float())
    return block.experts(hidden_states=x, router_logits=x)


def append_shared(kernel: Any, ids: Any, weights: Any) -> tuple[Any, Any]:
    """The routing with the shared expert as every token's ninth choice."""
    import torch

    if kernel.global_num_experts == SHARED_ID:
        expert_fp8.select(None)
        return ids, weights
    expert_fp8.select(kernel)
    gate = kernel._gleipnir_gate
    kernel._gleipnir_gate = None
    if gate is None or gate.shape[0] != ids.shape[0]:
        raise RuntimeError("a folded MoE ran without its shared expert's gate")
    shared = torch.full_like(ids[:, :1], SHARED_ID)
    return torch.cat((ids, shared), 1), torch.cat((weights.float(), gate), 1)

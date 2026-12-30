"""The shared expert as expert 257 of the H100's block-FP8 routed kernel.

vLLM runs the shared expert as two dense BF16 GEMMs beside the routed experts.
It has their shape, so this quantizes its weights as the export did theirs and
appends them; every token chooses it with weight ``sigmoid(gate)``. Works for
the Triton and DeepGEMM kernels, which take the expert count from the weights
and quantize activations per token, so nothing needs calibrating. Training saw
the shared expert in BF16: scores move.

The ``hopper_fold_shared`` patches call ``folded_moe``. The B300's version is
``qwen4_latency.shared_fold``.
"""

from __future__ import annotations

from typing import Any

SHARED_ID = 256


def append_shared(weights: Any, ids: Any, gate: Any) -> tuple[Any, Any]:
    """The routing with the shared expert as every token's last choice."""
    import torch

    if gate is None or gate.shape != (ids.shape[0], 1):
        raise RuntimeError("a folded MoE ran without its shared expert's gate")
    shared = torch.full_like(ids[:, :1], SHARED_ID)
    weights = torch.cat((weights, gate.to(weights.dtype)), 1)
    return weights, torch.cat((ids, shared), 1)


def use_tuned_settings() -> None:
    """vLLM looks tuned Triton settings up by the exact number of experts."""
    from vllm.model_executor.layers.fused_moe import fused_moe
    from vllm.model_executor.layers.fused_moe.experts import triton_moe

    stock = fused_moe.get_moe_configs
    if getattr(stock, "gleipnir_stock", None) is not None:
        return

    def lookup(experts: int, *args: Any, **kwargs: Any) -> Any:
        experts = SHARED_ID if experts == SHARED_ID + 1 else experts
        return stock(experts, *args, **kwargs)

    lookup.gleipnir_stock = stock
    fused_moe.get_moe_configs = triton_moe.get_moe_configs = lookup


def fold(block: Any) -> None:
    """Append ``block.shared_expert`` to its routed experts."""
    import torch
    from vllm.model_executor.utils import replace_parameter

    from gleipnir.adapters.qwen4_fp8 import quantize_blocks

    layer = block.experts.routed_experts
    method = layer.quant_method
    up, down = (
        p.weight.data  # up is [gate; up], the routed experts' own order
        for p in (block.shared_expert.gate_up_proj, block.shared_expert.down_proj)
    )
    if (
        getattr(method, "scale_block_size", None) != [128, 128]
        or type(method.moe_kernel.fused_experts).__name__
        not in ("TritonExperts", "TritonOrDeepGemmExperts", "DeepGemmExperts")
        or layer.w13_weight.shape != (SHARED_ID, *up.shape)
        or layer.w2_weight.shape != (SHARED_ID, *down.shape)
        or not (up.dtype == down.dtype == torch.bfloat16)
    ):
        raise RuntimeError("shared_fold needs block-FP8 experts and a BF16 shared one")
    for name, weight in (("w13", up), ("w2", down)):
        values, scale = quantize_blocks(weight)
        for key, extra in (
            (f"{name}_weight", values),
            (f"{name}_weight_scale_inv", scale),
        ):
            stack = getattr(layer, key).data
            joined = torch.cat((stack, extra[None].to(stack.dtype)))
            replace_parameter(layer, key, joined)
    layer.global_num_experts = SHARED_ID + 1
    use_tuned_settings()
    method._init_moe_kernel(layer)

    stock = layer.forward_modular

    def routed(x: Any, topk_weights: Any, topk_ids: Any, **kwargs: Any) -> Any:
        gate, block._gleipnir_gate = block._gleipnir_gate, None
        topk_weights, topk_ids = append_shared(topk_weights, topk_ids, gate)
        return stock(x=x, topk_weights=topk_weights, topk_ids=topk_ids, **kwargs)

    layer.forward_modular = routed


def folded_moe(block: Any, x: Any) -> Any:
    """The MoE block's output with the shared expert folded in. Folds at the
    first call, which must be eager."""
    import torch

    if not getattr(block, "_gleipnir_folded", False):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("the shared expert would be folded inside a graph")
        fold(block)
        block._gleipnir_folded = True
    gate, _ = block.shared_expert.expert_gate(x)
    block._gleipnir_gate = torch.sigmoid(gate.float())
    return block.experts(hidden_states=x, router_logits=x)

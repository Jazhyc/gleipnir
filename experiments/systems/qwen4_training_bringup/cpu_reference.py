"""CPU stand-ins for the packed Qwen 4 GPU kernels, and a tiny Qwen 4.

Transformers refuses packed Qwen 4 sequences on CPU, because its reference
convolution and gated-delta rule ignore sequence boundaries; only the GPU
``causal-conv1d`` and ``flash-linear-attention`` kernels honour them. These
stand-ins run each packed segment on its own through the same references, so
the rest of the stack (sparse attention, hyper-connections, experts, PEFT and
the trainer) is exercised unchanged. They are for checks only, never training;
on GPU they are the reference the kernels are compared with.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch

TINY_TEXT_CONFIG = {
    "vocab_size": 1024,
    "eos_token_id": 1023,
    "hidden_size": 8,
    "num_hidden_layers": 8,
    "layer_types": (["linear_attention"] * 3 + ["indexed_attention"]) * 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 16,
    "linear_num_key_heads": 2,
    "linear_num_value_heads": 4,
    "linear_key_head_dim": 8,
    "linear_value_head_dim": 8,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 16,
    "shared_expert_intermediate_size": 16,
    "hc_count": 4,
    "hc_lowrank": 4,
    "ple_layer_ids": [2],
    "ple_embed_dim": 16,
    "ngram_vocab_size_base": 512,
    "make_ngram_vocab_size_divisible_by": 512,
    "split_ngram_parts": 128,
    "indexer_n_heads": 2,
    "indexer_head_dim": 16,
    # Small enough that a few dozen tokens already exercise the sparse path.
    "indexer_budget": 16,
    "indexer_compress_ratio": 4,
    "output_gate_type": "sigmoid",
    "rope_parameters": {
        "rope_type": "default",
        "rope_theta": 10_000_000,
        "partial_rotary_factor": 0.25,
        "mrope_section": [3, 3, 2],
        "mrope_interleaved": True,
    },
    "num_mtp_layers": 0,
}


def tiny_model(seed: int = 0, **overrides: Any) -> Any:
    """A randomly initialised FP32 ``Qwen4MoeForCausalLM`` with no download."""
    from transformers.models.qwen4_moe.configuration_qwen4_moe import (
        Qwen4MoeTextConfig,
    )
    from transformers.models.qwen4_moe.modeling_qwen4_moe import Qwen4MoeForCausalLM

    torch.manual_seed(seed)
    config = Qwen4MoeTextConfig(**{**TINY_TEXT_CONFIG, **overrides})
    return Qwen4MoeForCausalLM(config).float().eval()


def _segments(boundaries: list[int]) -> list[tuple[int, int]]:
    return list(zip(boundaries[:-1], boundaries[1:], strict=True))


def torch_function(installed: Any) -> Any:
    """The plain torch function under the Qwen 4 GDN slots and Transformers'
    kernel dispatch, so that on GPU the reference never runs a CUDA kernel."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    from gleipnir.training.backends.qwen4 import hub_kernel_closure

    function = inspect.unwrap(hub_kernel_closure(installed)["torch_function"])
    if function.__module__ != module.__name__ or function.__name__ not in {
        "causal_conv1d_fn",
        "torch_chunk_gated_delta_rule",
    }:
        raise RuntimeError(f"not a Qwen 4 torch reference: {function!r}")
    return function


@contextmanager
def reference_kernels() -> Iterator[None]:
    """Replace the packed kernels with per-segment references, then restore."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    installed = module.causal_conv1d_fn, module.torch_chunk_gated_delta_rule
    convolution, chunk_rule = (torch_function(f) for f in installed)

    def packed_convolution(hidden_states, weight, *args, seq_idx=None, **kwargs):
        if seq_idx is None:
            return convolution(hidden_states, weight, *args, **kwargs)
        ids = seq_idx[0]
        changes = torch.nonzero(ids[1:] != ids[:-1]).flatten() + 1
        cuts = [0, *changes.tolist(), ids.numel()]
        return torch.cat(
            [
                convolution(hidden_states[:, :, start:end], weight, *args, **kwargs)
                for start, end in _segments(cuts)
            ],
            dim=-1,
        )

    def packed_chunk_rule(query, key, value, g, beta, *args, cu_seqlens=None, **kwargs):
        for name in (
            "seq_idx",
            "cu_seq_lens_k",
            "max_length_q",
            "max_length_k",
            "position_ids",
        ):
            kwargs.pop(name, None)
        if cu_seqlens is None:
            return chunk_rule(query, key, value, g, beta, *args, **kwargs)
        outputs = [
            chunk_rule(
                query[:, start:end],
                key[:, start:end],
                value[:, start:end],
                g[:, start:end],
                beta[:, start:end],
                *args,
                **kwargs,
            )[0]
            for start, end in _segments(cu_seqlens.tolist())
        ]
        return torch.cat(outputs, dim=1), None

    module.causal_conv1d_fn = packed_convolution
    module.torch_chunk_gated_delta_rule = packed_chunk_rule
    try:
        yield
    finally:
        module.causal_conv1d_fn, module.torch_chunk_gated_delta_rule = installed

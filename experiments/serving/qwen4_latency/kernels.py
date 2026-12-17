"""Replacements that audited patches (``patches.py``) call from the pinned
vLLM. Each keeps the stock arithmetic unless its docstring says otherwise."""

from __future__ import annotations

from typing import Any


def gated_norm_grouped(
    x: Any,
    z: Any,
    weight: Any,
    eps: float,
    group_size: int | None,
    norm_before_gate: bool,
    activation: str,
) -> Any:
    """The gated RMS norm of ``[T, H, D]`` heads without copying a strided
    gate: each token row is one kernel row of ``H`` groups of ``D`` sharing
    one weight, so ``z`` (a per-head view into the input projection's output,
    rows ``W`` apart) is read in place. Returns None where it does not apply
    (the stock path then runs)."""
    if (
        z is None
        or group_size is not None
        or x.dim() != 3
        or z.shape != x.shape
        or not x.is_contiguous()
        or z.stride(-1) != 1
        or z.stride(1) != z.shape[-1]
        or weight.dim() != 1
        or weight.shape[0] != x.shape[-1]
    ):
        return None
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        layer_norm_fwd,
    )

    tokens, heads, dim = x.shape
    out, _, _ = layer_norm_fwd(
        x.view(tokens, heads * dim),
        weight.contiguous().expand(heads, dim),
        None,
        eps,
        z=z.flatten(1),
        group_size=dim,
        norm_before_gate=norm_before_gate,
        is_rms_norm=True,
        activation=activation,
    )
    return out.view(tokens, heads, dim)

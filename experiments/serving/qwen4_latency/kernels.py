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


def qsa_last_rows(
    layer: Any,
    metadata: Any,
    indexer_metadata: Any,
    query: Any,
    gate: Any,
    selected: Any,
    positions: Any,
    output: Any,
    rows: Any,
) -> None:
    """Sparse attention of only ``rows`` (each request's last token) in the
    final layer, on the NVFP4 PrimTS path: the stock branch's tail clearing,
    then one route per row (``force_single_query``) with decode splits, over
    the same selected blocks. ``output`` gets only those rows."""
    from vllm.models.qwen4_exp.nvidia import qsa as stock

    kv_cache = layer.kv_cache
    key_cache, value_cache = kv_cache.transpose(1, 2).split(
        layer.impl.cache_head_size, dim=-1
    )
    stock._zero_partial_tail_kernel[(metadata.seq_lens.numel(),)](
        kv_cache,
        metadata.block_table,
        metadata.seq_lens,
        kv_cache.stride(0),
        kv_cache.stride(1),
        kv_cache.stride(2),
        metadata.block_table.stride(0),
        PAGE_SIZE=kv_cache.shape[2],
        NUM_KV_HEADS=kv_cache.shape[1],
        ROW=kv_cache.shape[-1],
        ROW_BLOCK=stock.triton.next_power_of_2(kv_cache.shape[-1]),
        KV_BLOCK=layer.indexer.compress_ratio,
        launch_pdl=stock.current_platform.is_arch_support_pdl(),
    )
    out_rows = output.new_empty((rows.shape[0], *output.shape[1:]))
    stock.qsa_nvfp4_primts_attention(
        query[rows],
        key_cache,
        value_cache,
        selected[rows],
        metadata.block_table,
        indexer_metadata.token_to_req[rows],
        positions[rows],
        metadata.nvfp4_primts,
        layer.indexer.compress_ratio,
        False,
        out_rows,
        gate[rows],
        force_single_query=True,
    )
    output[rows] = out_rows

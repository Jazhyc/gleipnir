"""QSA prefill of one request on FA4, as training runs it.

The indexer's selection (vLLM's expansion of the chosen 4-token blocks plus
the open group's causal tail) becomes the packed bitmask of
``gleipnir.kernels.fa4_qsa``; FA4 attends 128-query tiles over the key tiles
any of their queries selects and masks the rest bit by bit. K/V come back
from the NVFP4 paged cache as BF16 (exact: an E2M1 value times its E4M3
scale has at most 6 significant bits), so cached and uncached tokens see
the same values as on FlashInfer's path, which converts on chip. The output
gate is applied as there: ``attention * sigmoid(gate)``.
"""

from __future__ import annotations

import functools
import os
from typing import Any

import torch
import triton
import triton.language as tl


@functools.cache
def max_kv() -> int:
    """Longest request (keys) sent to FA4; longer ones stay on FlashInfer."""
    return int(os.environ.get("GLEIPNIR_QSA_FA4_MAX", "16384"))


@triton.jit
def _e2m1(code):
    mag = code & 7
    value = tl.where(
        mag < 4,
        mag.to(tl.float32) * 0.5,
        tl.where(mag < 6, (mag - 2).to(tl.float32), tl.where(mag == 6, 4.0, 6.0)),
    )
    return tl.where(code >= 8, -value, value)


@triton.jit
def _dequant_kernel(
    cache_ptr,
    table_ptr,
    out_ptr,
    kv_len,
    stride_block,
    stride_token,
    stride_head,
    stride_out_token,
    stride_out_head,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    BT: tl.constexpr,
):
    head = tl.program_id(1)
    tokens = tl.program_id(0) * BT + tl.arange(0, BT)
    valid = tokens < kv_len
    page = tl.load(table_ptr + tokens // PAGE, valid, other=0).to(tl.int64)
    base = (
        cache_ptr
        + page * stride_block
        + (tokens % PAGE).to(tl.int64) * stride_token
        + head * stride_head
    )
    packed = tl.load(
        base[:, None] + tl.arange(0, D // 2)[None, :], valid[:, None], other=0
    ).to(tl.int32)
    scale_bytes = tl.load(
        base[:, None] + D // 2 + tl.arange(0, D // 16)[None, :],
        valid[:, None],
        other=0,
    )
    scale = scale_bytes.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    values = tl.reshape(tl.join(_e2m1(packed & 15), _e2m1(packed >> 4)), (BT, D))
    values = tl.reshape(values, (BT, D // 16, 16)) * scale[:, :, None]
    tl.store(
        out_ptr
        + tokens.to(tl.int64)[:, None] * stride_out_token
        + head * stride_out_head
        + tl.arange(0, D)[None, :],
        tl.reshape(values, (BT, D)).to(out_ptr.dtype.element_ty),
        valid[:, None],
    )


def dequant_request(cache: torch.Tensor, table: torch.Tensor, kv_len: int) -> Any:
    """``cache [blocks, page, kv_heads, D/2 + D/16]`` uint8 (one of K or V),
    ``table`` the request's block-table row -> ``[kv_len, kv_heads, D]`` BF16."""
    _, page, heads, row = cache.shape
    dim = row * 16 // 9
    assert cache.stride(-1) == 1 and dim // 2 + dim // 16 == row
    out = torch.empty(kv_len, heads, dim, dtype=torch.bfloat16, device=cache.device)
    bt = 16
    _dequant_kernel[(triton.cdiv(kv_len, bt), heads)](
        cache,
        table,
        out,
        kv_len,
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        out.stride(0),
        out.stride(1),
        PAGE=page,
        D=dim,
        BT=bt,
    )
    return out


def attend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """``query [T, Hq, D]``, ``key/value [S, Hkv, D]`` BF16, ``indices
    [T, width]`` int32 key positions (-1 none) -> ``[T, Hq, D]`` BF16. Forward
    block lists only."""
    from gleipnir.kernels import fa4_qsa

    attention, block_lists, _, packed_mask_mod = fa4_qsa._load()
    major = torch.cuda.get_device_capability(query.device)[0]
    keys = fa4_qsa.BLOCK_KEYS[major][0]
    table = fa4_qsa.packed_table(indices[None], key.shape[0])
    forward = fa4_qsa.compact_blocks(fa4_qsa.packed_block_kinds(table, keys))
    output, _ = attention(
        query[None],
        key[None],
        value[None],
        softmax_scale=scale,
        pack_gqa=False,
        mask_mod=packed_mask_mod,
        aux_tensors=[table],
        block_sparse_tensors=block_lists(
            *forward, block_size=(fa4_qsa.QUERY_BLOCK, keys)
        ),
    )
    return output[0]


def qsa_fa4_prefill(
    layer: Any,
    metadata: Any,
    query: torch.Tensor,
    gate: torch.Tensor,
    selected: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
    num_tokens: int,
    kv_len: int,
) -> None:
    """vLLM QSA layer hook: the first ``num_tokens`` rows of ``output`` for one
    request whose keys are its first ``kv_len`` logical positions."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_selection_width
    from vllm.models.qwen4_exp.nvidia.qsa_hisparse import expand_qsa_block_indices

    ratio = layer.indexer.compress_ratio
    selected = selected[:num_tokens]
    indices = torch.empty(
        num_tokens,
        qsa_selection_width(selected.shape[1], ratio),
        dtype=torch.int32,
        device=query.device,
    )
    expand_qsa_block_indices(selected, positions[:num_tokens], ratio, indices)
    key_cache, value_cache = layer.kv_cache.transpose(1, 2).split(
        layer.impl.cache_head_size, dim=-1
    )
    table = metadata.block_table[0]
    key = dequant_request(key_cache, table, kv_len)
    value = dequant_request(value_cache, table, kv_len)
    attn = attend(query[:num_tokens], key, value, indices, layer.impl.scale)
    output[:num_tokens] = (attn.float() * torch.sigmoid(gate[:num_tokens].float())).to(
        output.dtype
    )

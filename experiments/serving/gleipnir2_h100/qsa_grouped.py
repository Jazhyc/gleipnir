"""Grouped sparse attention for Qwen 4 prefill on Hopper.

On SM80-90 vLLM attends with FlashInfer's generic paged kernel, which takes
one query row at a time: every row reads and decodes its own ~2,048 selected
keys. Neighbouring rows select mostly the same 4-token blocks, so this kernel
takes 16 rows x the 8 query heads of one KV head (128 rows, a full wgmma tile)
over the union of their blocks and masks each row to its own, as training's
``gleipnir.kernels.qsa_qblock`` and FlashInfer's Blackwell kernel do.

The lists are built per block, not per token. Each row's open block (its causal
tail) is one extra tile, masked by position. K/V are decoded exactly to BF16
once per request; decoding in the kernel (``decode=True``) reads less memory but
was 2-3 times slower on an H100. The output is rounded to BF16 and then gated in
FP32, as the stock kernel does.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

from experiments.serving.qwen4_latency.qsa_fa4 import _e2m1, dequant_request
from gleipnir.kernels import qsa_qblock

QUERIES = 16
RATIO = 4
MIN_ROWS = 1024  # shorter batches may run inside CUDA graphs, with fixed lengths
# 32,768 rows up to 512K tokens of context. Beyond, FlashInfer's kernel is faster
# than this one in slices (28.0 against 28.5 s at 1M tokens).
MAX_TABLE_BYTES = 512 << 20


@triton.jit
def _rows(
    ptr,
    table_ptr,
    tokens,
    valid,
    stride_block,
    stride_token,
    PAGE: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    DECODE: tl.constexpr,
):
    """``[D, BN]`` BF16: the K or V rows of ``tokens``."""
    if DECODE:
        page = tl.load(table_ptr + tokens // PAGE, valid, other=0).to(tl.int64)
        base = ptr + page * stride_block + (tokens % PAGE).to(tl.int64) * stride_token
        packed = tl.load(
            base[None, :] + tl.arange(0, D // 2)[:, None], valid[None, :], other=0
        ).to(tl.int32)
        scale = (
            tl.load(
                base[None, :] + D // 2 + tl.arange(0, D // 16)[:, None],
                valid[None, :],
                other=0,
            )
            .to(tl.float8e4nv, bitcast=True)
            .to(tl.float32)
        )
        pair = tl.join(_e2m1(packed & 15), _e2m1(packed >> 4))  # [D/2, BN, 2]
        values = tl.reshape(tl.permute(pair, (0, 2, 1)), (D // 16, 16, BN))
        return tl.reshape(values * scale[:, None, :], (D, BN)).to(tl.bfloat16)
    else:
        base = ptr + tokens.to(tl.int64) * stride_token
        return tl.load(
            base[None, :] + tl.arange(0, D)[:, None], valid[None, :], other=0.0
        )


@triton.jit
def _step(q, k, v, chosen, m, denom, acc, scale):
    s = tl.where(chosen, tl.dot(q, k) * scale, float("-inf"))
    m_new = tl.maximum(m, tl.max(s, 1))
    m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
    p = tl.exp2(s - m_safe[:, None])
    alpha = tl.exp2(m - m_safe)
    denom = denom * alpha + tl.sum(p, 1)
    acc = acc * alpha[:, None] + tl.dot(p.to(tl.bfloat16), tl.trans(v))
    return m_new, denom, acc


@triton.jit
def _grouped_kernel(
    q_ptr,
    gate_ptr,
    o_ptr,
    k_ptr,
    v_ptr,
    table_ptr,
    pos_ptr,
    blocks_ptr,
    masks_ptr,
    counts_ptr,
    scale,
    length,
    kv_len,
    width,
    stride_qs,
    stride_qh,
    stride_gs,
    stride_gh,
    stride_os,
    stride_oh,
    stride_block,
    stride_token,
    stride_kh,
    HEADS: tl.constexpr,
    QB: tl.constexpr,
    D: tl.constexpr,
    BN: tl.constexpr,
    R: tl.constexpr,
    PAGE: tl.constexpr,
    DECODE: tl.constexpr,
):
    group = tl.program_id(0)
    kv_head = tl.program_id(1)
    rows = tl.arange(0, QB * HEADS)
    query = rows // HEADS
    row = group * QB + query
    head = kv_head * HEADS + rows % HEADS
    valid = row < length
    dims = tl.arange(0, D)
    q = tl.load(
        q_ptr + row[:, None] * stride_qs + head[:, None] * stride_qh + dims[None, :],
        valid[:, None],
        other=0.0,
    )
    k_ptr += kv_head * stride_kh
    v_ptr += kv_head * stride_kh
    m = tl.full([QB * HEADS], float("-inf"), tl.float32)
    denom = tl.zeros([QB * HEADS], tl.float32)
    acc = tl.zeros([QB * HEADS, D], tl.float32)

    # The open blocks: at most QB + R - 1 consecutive tokens for the group.
    position = tl.load(pos_ptr + row, valid, other=0)
    opened = (position + 1) // R * R
    first = tl.load(pos_ptr + group * QB)
    open_tokens = (first + 1) // R * R + tl.arange(0, 32)
    open_inside = open_tokens < kv_len
    open_k = _rows(
        k_ptr,
        table_ptr,
        open_tokens,
        open_inside,
        stride_block,
        stride_token,
        PAGE,
        D,
        32,
        DECODE,
    )
    open_v = _rows(
        v_ptr,
        table_ptr,
        open_tokens,
        open_inside,
        stride_block,
        stride_token,
        PAGE,
        D,
        32,
        DECODE,
    )
    open_chosen = (
        (open_tokens[None, :] >= opened[:, None])
        & (open_tokens[None, :] <= position[:, None])
        & valid[:, None]
    )
    m, denom, acc = _step(q, open_k, open_v, open_chosen, m, denom, acc, scale)

    count = tl.load(counts_ptr + group)
    lists = group.to(tl.int64) * width
    for start in range(0, count, BN // R):
        cols = start + tl.arange(0, BN) // R
        inside = cols < count
        block = tl.load(blocks_ptr + lists + cols, inside, other=0)
        bits = tl.load(masks_ptr + lists + cols, inside, other=0)
        tokens = block * R + tl.arange(0, BN) % R
        k = _rows(
            k_ptr,
            table_ptr,
            tokens,
            inside,
            stride_block,
            stride_token,
            PAGE,
            D,
            BN,
            DECODE,
        )
        v = _rows(
            v_ptr,
            table_ptr,
            tokens,
            inside,
            stride_block,
            stride_token,
            PAGE,
            D,
            BN,
            DECODE,
        )
        chosen = ((bits[None, :] >> query[:, None]) & 1) != 0
        m, denom, acc = _step(q, k, v, chosen, m, denom, acc, scale)

    out = (acc / tl.where(denom > 0, denom, 1.0)[:, None]).to(tl.bfloat16)
    gate = tl.load(
        gate_ptr + row[:, None] * stride_gs + head[:, None] * stride_gh + dims[None, :],
        valid[:, None],
        other=0.0,
    ).to(tl.float32)
    tl.store(
        o_ptr + row[:, None] * stride_os + head[:, None] * stride_oh + dims[None, :],
        (out.to(tl.float32) / (1.0 + tl.exp(-gate))).to(tl.bfloat16),
        valid[:, None],
    )


def usable(rows: int, kv_len: int) -> bool:
    return rows >= MIN_ROWS and rows * (kv_len // RATIO) // 8 <= MAX_TABLE_BYTES


def attend(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    selected: torch.Tensor,
    table: torch.Tensor,
    positions: torch.Tensor,
    kv_len: int,
    out: torch.Tensor,
    gate: torch.Tensor,
    *,
    decode: bool | None = None,
    key_tile: int | None = None,
    num_warps: int | None = None,
    num_stages: int | None = None,
) -> None:
    """One request's rows ``query [T, Hq, D]`` at consecutive ``positions``;
    caches ``[blocks, page, kv_heads, D/2 + D/16]``, ``selected [T, topk]`` block
    ids (-1 none), ``table`` its block-table row. Writes the gated ``out``."""
    env = os.environ.get
    decode = env("GLEIPNIR_QSA_DECODE", "0") == "1" if decode is None else decode
    key_tile = key_tile or int(env("GLEIPNIR_QSA_TILE", "64"))
    num_warps = num_warps or int(env("GLEIPNIR_QSA_WARPS", "8"))
    num_stages = num_stages or int(env("GLEIPNIR_QSA_STAGES", "2"))
    rows, heads, dim = query.shape
    _, page, kv_heads, _ = key_cache.shape
    blocks = triton.cdiv(kv_len, RATIO)
    words = qsa_qblock.bit_table(selected[None], blocks)
    lists = qsa_qblock.build_lists(selected[None], blocks, QUERIES, table=words)
    if decode:
        key, value = key_cache, value_cache
        strides = key_cache.stride(0), key_cache.stride(1), key_cache.stride(2)
    else:
        key = dequant_request(key_cache, table, kv_len)
        value = dequant_request(value_cache, table, kv_len)
        strides = 0, key.stride(0), key.stride(1)
    gate = gate.view(rows, heads, dim)
    _grouped_kernel[(triton.cdiv(rows, QUERIES), kv_heads)](
        query,
        gate,
        out,
        key,
        value,
        table,
        positions,
        lists["keys"],
        lists["masks"],
        lists["counts"],
        dim**-0.5 * qsa_qblock.LOG2E,
        rows,
        kv_len,
        lists["keys"].shape[-1],
        query.stride(0),
        query.stride(1),
        gate.stride(0),
        gate.stride(1),
        out.stride(0),
        out.stride(1),
        *strides,
        HEADS=heads // kv_heads,
        QB=QUERIES,
        D=dim,
        BN=key_tile,
        R=RATIO,
        PAGE=page,
        DECODE=decode,
        num_warps=num_warps,
        num_stages=num_stages,
    )

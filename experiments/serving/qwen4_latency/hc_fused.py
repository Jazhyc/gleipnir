"""Fused hyper-connection kernels for Qwen4-35B-A3B prefill (Triton): the
combine, per-stream Gemma RMSNorm and down/inject projection of one sublayer
in a single pass, so the down projection never reads the normalized streams
back from HBM."""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl


@triton.jit
def _hc_combine_norm_down_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    shared_ptr,
    gate_ptr,
    norm_w_ptr,
    wd_ptr,
    out_ptr,
    xn_ptr,
    low_ptr,
    inj_out_ptr,
    num_tokens,
    stride_block,
    stride_res,
    stride_inj,
    stride_shared,
    stride_wd,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    RANK: tl.constexpr,
    NINJ: tl.constexpr,
    W_SHARED: tl.constexpr,
    HAS_INJ: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    WRITE_XN: tl.constexpr,
    EPS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < num_tokens
    rows = rows.to(tl.int64)
    m2 = rmask[:, None]
    kk = tl.arange(0, BK)
    nr = tl.arange(0, RANK)
    ni = tl.arange(0, NINJ)
    width = HC * HC_DIM
    acc = tl.zeros([BM, RANK], tl.float32)
    acc_inj = tl.zeros([BM, NINJ], tl.float32)
    if HAS_SHARED:
        gate = tl.sigmoid(tl.load(gate_ptr + rows, rmask, other=0.0).to(tl.float32))
    for s in tl.static_range(HC):
        if HAS_INJ:
            inj = tl.load(inj_ptr + rows * stride_inj + s, rmask, other=0.0)
            scale = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
        sumsq = tl.zeros([BM], tl.float32)
        for c in range(0, HC_DIM, BK):
            cols = c + kk
            res = tl.load(
                res_ptr + rows[:, None] * stride_res + s * HC_DIM + cols[None, :],
                m2,
                other=0.0,
            )
            blk = tl.load(
                block_ptr + rows[:, None] * stride_block + cols[None, :], m2, other=0.0
            )
            if HAS_SHARED:
                sh = tl.load(
                    shared_ptr + rows[:, None] * stride_shared + cols[None, :],
                    m2,
                    other=0.0,
                )
                blk = blk.to(tl.float32) + gate[:, None] * sh.to(tl.float32)
            if HAS_INJ:
                blk = blk.to(tl.float32) * scale[:, None]
            out = (res.to(tl.float32) + blk.to(tl.float32)).to(out_ptr.dtype.element_ty)
            tl.store(
                out_ptr + rows[:, None] * width + s * HC_DIM + cols[None, :], out, m2
            )
            o = out.to(tl.float32)
            sumsq += tl.sum(o * o, axis=1)
        rstd = tl.rsqrt(sumsq / HC_DIM + EPS)
        tl.debug_barrier()
        for c in range(0, HC_DIM, BK):
            cols = c + kk
            o = tl.load(
                out_ptr + rows[:, None] * width + s * HC_DIM + cols[None, :],
                m2,
                other=0.0,
            ).to(tl.float32)
            if W_SHARED:
                w = tl.load(norm_w_ptr + cols)
            else:
                w = tl.load(norm_w_ptr + s * HC_DIM + cols)
            y = o * rstd[:, None]
            y += y * w.to(tl.float32)[None, :]
            yb = y.to(xn_ptr.dtype.element_ty)
            if WRITE_XN:
                tl.store(
                    xn_ptr + rows[:, None] * width + s * HC_DIM + cols[None, :], yb, m2
                )
            k_idx = s * HC_DIM + cols
            wd = tl.load(wd_ptr + k_idx[:, None] * stride_wd + nr[None, :])
            acc = tl.dot(yb, wd, acc)
            wi = tl.load(wd_ptr + k_idx[:, None] * stride_wd + (RANK + ni)[None, :])
            acc_inj = tl.dot(yb, wi, acc_inj)
    low = acc / HC
    low = low * tl.sigmoid(low)
    tl.store(
        low_ptr + rows[:, None] * RANK + nr[None, :],
        low.to(low_ptr.dtype.element_ty),
        m2,
    )
    tl.store(
        inj_out_ptr + rows[:, None] * HC + ni[None, :],
        acc_inj.to(inj_out_ptr.dtype.element_ty),
        m2 & (ni[None, :] < HC),
    )


def hc_combine_norm_down(
    residual: Any,
    block_output: Any,
    injection: Any,
    norm_weight: Any,
    eps: float,
    hc_count: int,
    w_down: Any,
    rank: int,
    write_xn: bool = True,
    bm: int = 64,
    bk: int = 64,
    num_warps: int = 8,
    num_stages: int = 2,
) -> tuple[Any, Any, Any, Any]:
    """Hyper-connection combine, per-stream Gemma RMSNorm and the down/inject
    projection with SiLU in one pass: returns (combined residual, normalized
    streams or None, SiLU low rank, injection logits). Without PDL."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output

    block, shared, gate, stride_shared = _split_block_output(block_output)
    num_tokens, width = residual.shape
    hc_dim = width // hc_count
    # w_down_t is the down/inject weight transposed to [K, rank + 16],
    # contiguous, so each K tile loads whole rows.
    w_down_t = w_down
    ninj = w_down_t.shape[1] - rank
    assert ninj == 16 and residual.stride(1) == 1 and w_down_t.stride(1) == 1
    out = residual.new_empty(residual.shape)
    xn = residual.new_empty(residual.shape) if write_xn else out
    low = residual.new_empty(num_tokens, rank)
    inj_out = residual.new_empty(num_tokens, hc_count)
    _hc_combine_norm_down_kernel[(triton.cdiv(num_tokens, bm),)](
        block,
        residual,
        injection,
        shared,
        gate,
        norm_weight,
        w_down_t,
        out,
        xn,
        low,
        inj_out,
        num_tokens,
        block.stride(0),
        residual.stride(0),
        injection.stride(0) if injection is not None else 0,
        stride_shared,
        w_down_t.stride(0),
        HC_DIM=hc_dim,
        HC=hc_count,
        RANK=rank,
        NINJ=ninj,
        W_SHARED=norm_weight.numel() == hc_dim,
        HAS_INJ=injection is not None,
        HAS_SHARED=shared is not None,
        WRITE_XN=write_xn,
        EPS=eps,
        BM=bm,
        BK=bk,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, (xn if write_xn else None), low, inj_out


@triton.jit
def _hc_stream_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    shared_ptr,
    gate_ptr,
    norm_w_ptr,
    wd_ptr,
    out_ptr,
    xn_ptr,
    part_ptr,
    num_tokens,
    stride_block,
    stride_res,
    stride_inj,
    stride_shared,
    stride_wd,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    RANK: tl.constexpr,
    NINJ: tl.constexpr,
    W_SHARED: tl.constexpr,
    HAS_INJ: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    EPS: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
    DOT: tl.constexpr = True,
    STORE_XN: tl.constexpr = True,
):
    """One stream of one token block: combine, norm, and this stream's
    K slice of the down/inject GEMM into an fp32 partial."""
    s = tl.program_id(1)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < num_tokens
    rows = rows.to(tl.int64)
    m2 = rmask[:, None]
    kk = tl.arange(0, BK)
    nr = tl.arange(0, RANK)
    ni = tl.arange(0, NINJ)
    NOUT: tl.constexpr = RANK + NINJ
    width = HC * HC_DIM
    if HAS_SHARED:
        gate = tl.sigmoid(tl.load(gate_ptr + rows, rmask, other=0.0).to(tl.float32))
    if HAS_INJ:
        inj = tl.load(inj_ptr + rows * stride_inj + s, rmask, other=0.0)
        scale = 2.0 * tl.sigmoid(inj.to(tl.float32) / HC)
    sumsq = tl.zeros([BM], tl.float32)
    for c in range(0, HC_DIM, BK):
        cols = c + kk
        res = tl.load(
            res_ptr + rows[:, None] * stride_res + s * HC_DIM + cols[None, :],
            m2,
            other=0.0,
        )
        blk = tl.load(
            block_ptr + rows[:, None] * stride_block + cols[None, :], m2, other=0.0
        )
        if HAS_SHARED:
            sh = tl.load(
                shared_ptr + rows[:, None] * stride_shared + cols[None, :],
                m2,
                other=0.0,
            )
            blk = blk.to(tl.float32) + gate[:, None] * sh.to(tl.float32)
        if HAS_INJ:
            blk = blk.to(tl.float32) * scale[:, None]
        out = (res.to(tl.float32) + blk.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + rows[:, None] * width + s * HC_DIM + cols[None, :], out, m2)
        o = out.to(tl.float32)
        sumsq += tl.sum(o * o, axis=1)
    rstd = tl.rsqrt(sumsq / HC_DIM + EPS)
    tl.debug_barrier()
    acc = tl.zeros([BM, RANK], tl.float32)
    acc_inj = tl.zeros([BM, NINJ], tl.float32)
    for c in range(0, HC_DIM, BK):
        cols = c + kk
        o = tl.load(
            out_ptr + rows[:, None] * width + s * HC_DIM + cols[None, :],
            m2,
            other=0.0,
        ).to(tl.float32)
        if W_SHARED:
            w = tl.load(norm_w_ptr + cols)
        else:
            w = tl.load(norm_w_ptr + s * HC_DIM + cols)
        y = o * rstd[:, None]
        y += y * w.to(tl.float32)[None, :]
        yb = y.to(xn_ptr.dtype.element_ty)
        if STORE_XN:
            tl.store(
                xn_ptr + rows[:, None] * width + s * HC_DIM + cols[None, :], yb, m2
            )
        k_rows = (s * HC_DIM + cols)[:, None] * stride_wd
        if DOT:
            acc = tl.dot(yb, tl.load(wd_ptr + k_rows + nr[None, :]), acc)
            acc_inj = tl.dot(yb, tl.load(wd_ptr + k_rows + RANK + ni[None, :]), acc_inj)
    base = part_ptr + (s * num_tokens + rows[:, None]) * NOUT
    tl.store(base + nr[None, :], acc, m2)
    tl.store(base + RANK + ni[None, :], acc_inj, m2)


@triton.jit
def _hc_down_epilogue_kernel(
    part_ptr,
    low_ptr,
    inj_out_ptr,
    num_tokens,
    HC: tl.constexpr,
    RANK: tl.constexpr,
    NINJ: tl.constexpr,
    BM: tl.constexpr,
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    rmask = rows < num_tokens
    rows = rows.to(tl.int64)
    nr = tl.arange(0, RANK)
    ni = tl.arange(0, NINJ)
    NOUT: tl.constexpr = RANK + NINJ
    m2 = rmask[:, None]
    acc = tl.zeros([BM, RANK], tl.float32)
    acc_inj = tl.zeros([BM, NINJ], tl.float32)
    for s in tl.static_range(HC):
        base = part_ptr + (s * num_tokens + rows[:, None]) * NOUT
        acc += tl.load(base + nr[None, :], m2, other=0.0)
        acc_inj += tl.load(base + RANK + ni[None, :], m2, other=0.0)
    low = acc / HC
    low = low * tl.sigmoid(low)
    tl.store(
        low_ptr + rows[:, None] * RANK + nr[None, :],
        low.to(low_ptr.dtype.element_ty),
        m2,
    )
    tl.store(
        inj_out_ptr + rows[:, None] * HC + ni[None, :],
        acc_inj.to(inj_out_ptr.dtype.element_ty),
        m2 & (ni[None, :] < HC),
    )


def hc_combine_norm_down_split(
    residual: Any,
    block_output: Any,
    injection: Any,
    norm_weight: Any,
    eps: float,
    hc_count: int,
    w_down_t: Any,
    rank: int,
    bm: int = 64,
    bk: int = 64,
    num_warps: int = 4,
    num_stages: int = 2,
    dot: bool = True,
    store_xn: bool = True,
) -> tuple[Any, Any, Any, Any]:
    """As hc_combine_norm_down, one program per (token block, stream), the
    four fp32 partials summed in a fixed order by a small epilogue."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output

    block, shared, gate, stride_shared = _split_block_output(block_output)
    num_tokens, width = residual.shape
    hc_dim = width // hc_count
    nout = w_down_t.shape[1]
    assert nout == rank + 16 and w_down_t.stride(1) == 1
    out = residual.new_empty(residual.shape)
    xn = residual.new_empty(residual.shape)
    part = residual.new_empty((hc_count, num_tokens, nout), dtype=torch.float32)
    _hc_stream_kernel[(triton.cdiv(num_tokens, bm), hc_count)](
        block,
        residual,
        injection,
        shared,
        gate,
        norm_weight,
        w_down_t,
        out,
        xn,
        part,
        num_tokens,
        block.stride(0),
        residual.stride(0),
        injection.stride(0) if injection is not None else 0,
        stride_shared,
        w_down_t.stride(0),
        HC_DIM=hc_dim,
        HC=hc_count,
        RANK=rank,
        NINJ=nout - rank,
        W_SHARED=norm_weight.numel() == hc_dim,
        HAS_INJ=injection is not None,
        HAS_SHARED=shared is not None,
        EPS=eps,
        BM=bm,
        BK=bk,
        num_warps=num_warps,
        num_stages=num_stages,
        DOT=dot,
        STORE_XN=store_xn,
    )
    low = residual.new_empty(num_tokens, rank)
    inj_out = residual.new_empty(num_tokens, hc_count)
    _hc_down_epilogue_kernel[(triton.cdiv(num_tokens, 32),)](
        part, low, inj_out, num_tokens, HC=hc_count, RANK=rank, NINJ=nout - rank, BM=32
    )
    return out, xn, low, inj_out


@triton.jit
def _hc_combine_rstd_kernel(
    block_ptr,
    res_ptr,
    inj_ptr,
    shared_ptr,
    gate_ptr,
    out_ptr,
    rstd_ptr,
    stride_block,
    stride_res,
    stride_inj,
    stride_shared,
    HC_DIM: tl.constexpr,
    HC: tl.constexpr,
    EPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
):
    """vLLM's combine + norm with the normalized copy left out: writes the
    combined residual and each stream's RMS scale [rows, HC] fp32."""
    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    offs_inner = tl.arange(0, BLOCK_SIZE)
    mask_inner = offs_inner < HC_DIM
    offs = stream * HC_DIM + offs_inner
    res = tl.load(res_ptr + row * stride_res + offs, mask_inner, other=0.0)
    if inj_ptr is not None:
        inj = tl.load(inj_ptr + row * stride_inj + stream)
    block = tl.load(block_ptr + row * stride_block + offs_inner, mask_inner, other=0.0)
    if shared_ptr is not None:
        shared = tl.load(
            shared_ptr + row * stride_shared + offs_inner, mask_inner, other=0.0
        )
        gate = tl.sigmoid(tl.load(gate_ptr + row).to(tl.float32))
        block = block.to(tl.float32) + gate * shared.to(tl.float32)
    if inj_ptr is not None:
        block = block.to(tl.float32) * (2.0 * tl.sigmoid(inj.to(tl.float32) / HC))
    out = (res.to(tl.float32) + block.to(tl.float32)).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * HC * HC_DIM + offs, out, mask=mask_inner)
    out = out.to(tl.float32)
    tl.store(rstd_ptr + row * HC + stream, tl.rsqrt(tl.sum(out * out) / HC_DIM + EPS))


def hc_combine_rstd(
    residual: Any, block_output: Any, injection: Any, eps: float, hc_count: int
) -> tuple[Any, Any]:
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output

    block, shared, gate, stride_shared = _split_block_output(block_output)
    num_tokens, width = residual.shape
    hc_dim = width // hc_count
    out = residual.new_empty(residual.shape)
    rstd = residual.new_empty((num_tokens, hc_count), dtype=torch.float32)
    _hc_combine_rstd_kernel[(num_tokens * hc_count,)](
        block,
        residual,
        injection,
        shared,
        gate,
        out,
        rstd,
        block.stride(0),
        residual.stride(0),
        injection.stride(0) if injection is not None else 0,
        stride_shared,
        HC_DIM=hc_dim,
        HC=hc_count,
        EPS=eps,
        BLOCK_SIZE=triton.next_power_of_2(hc_dim),
        num_warps=4,
    )
    return out, rstd

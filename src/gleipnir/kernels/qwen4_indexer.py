"""Qwen 4 QSA indexer: fused FP32 scoring and exact tie-broken top-k.

Transformers computes the indexer scores as ``matmul(q.float(), k.float())``
over a ``[B, S, H, D] @ [B, 1, D, G]`` broadcast, then sums the ReLU over
heads. Under the BF16 autocast that training runs in, that matmul becomes a
batched BF16 GEMM with M = 4 per query: slow, and its per-head scores are
rounded to BF16 before the sum (on a captured 16K pack, 10% of rows then pick
a different block set than FP32 scores do). :func:`relu_head_sum_scores`
computes what the model code asks for: the BF16 ``q`` and ``k`` are exact in
FP32, products accumulate in FP32, and the ReLU and head sum stay in
registers.

:func:`select_topk_indices` matches ``select_topk_indices(...,
deterministic=True)`` bit for bit: the highest scores in descending order,
ties to the earliest index, ``-1`` where the score is ``-inf``. It ranks
order-preserving 64-bit keys (score bits, then reversed index) with
``torch.topk`` instead of a full stable sort.

Off CUDA (tests, CPU bring-up) the scores fall back to an FP32 einsum.
"""

from __future__ import annotations

import math

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU environments
    triton = None

if triton is not None:

    @triton.jit
    def _relu_head_sum_kernel(
        q_ptr,
        k_ptr,
        out_ptr,
        S,
        G,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_kb,
        stride_kg,
        stride_ob,
        stride_os,
        scale,
        HEADS: tl.constexpr,
        D: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_G: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_s = tl.program_id(0)
        pid_g = tl.program_id(1)
        b = tl.program_id(2)
        rs = pid_s * BLOCK_S + tl.arange(0, BLOCK_S)
        rg = pid_g * BLOCK_G + tl.arange(0, BLOCK_G)
        rd = tl.arange(0, BLOCK_D)
        total = tl.zeros((BLOCK_S, BLOCK_G), dtype=tl.float32)
        for h in tl.static_range(HEADS):
            acc = tl.zeros((BLOCK_S, BLOCK_G), dtype=tl.float32)
            for d0 in tl.static_range(0, D, BLOCK_D):
                q = tl.load(
                    q_ptr
                    + b * stride_qb
                    + rs[:, None] * stride_qs
                    + h * stride_qh
                    + (d0 + rd)[None, :],
                    mask=rs[:, None] < S,
                    other=0.0,
                )
                k = tl.load(
                    k_ptr
                    + b * stride_kb
                    + rg[:, None] * stride_kg
                    + (d0 + rd)[None, :],
                    mask=rg[:, None] < G,
                    other=0.0,
                )
                acc = tl.dot(q, tl.trans(k), acc, input_precision="ieee")
            total += tl.maximum(acc, 0.0)
        total = total * scale
        tl.store(
            out_ptr + b * stride_ob + rs[:, None] * stride_os + rg[None, :],
            total,
            mask=(rs[:, None] < S) & (rg[None, :] < G),
        )


def reference_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """FP32 ``relu(q_h · k_g).sum(h) / sqrt(D)``, the fused kernel's reference."""
    scores = torch.einsum("bshd,bgd->bshg", q.float(), k.float())
    return scores.relu().sum(dim=2) / math.sqrt(q.shape[-1])


def relu_head_sum_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """``relu(q_h · k_g).sum(h) / sqrt(D)`` in FP32 for BF16 ``q [B, S, H, D]``
    and ``k [B, G, D]``; returns ``[B, S, G]`` FP32."""
    if q.dtype is not torch.bfloat16 or k.dtype is not torch.bfloat16:
        raise TypeError(f"fused indexer scores take BF16, got {q.dtype}/{k.dtype}")
    if triton is None or not q.is_cuda:
        return reference_scores(q, k)
    batch, length, heads, dim = q.shape
    groups = k.shape[1]
    q = q.contiguous()
    k = k.contiguous()
    out = torch.empty(batch, length, groups, device=q.device, dtype=torch.float32)
    block_s, block_g, block_d = 64, 128, 64
    grid = (triton.cdiv(length, block_s), triton.cdiv(groups, block_g), batch)
    _relu_head_sum_kernel[grid](
        q,
        k,
        out,
        length,
        groups,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        out.stride(0),
        out.stride(1),
        1.0 / math.sqrt(dim),
        HEADS=heads,
        D=dim,
        BLOCK_S=block_s,
        BLOCK_G=block_g,
        BLOCK_D=block_d,
        num_warps=8,
        num_stages=2,
    )
    return out


def select_topk_indices(scores: torch.Tensor, budget: int) -> torch.Tensor:
    """Stable descending top-``budget`` indices, ties to the earliest index,
    ``-1`` where the selected score is ``-inf`` (as the deterministic path)."""
    if scores.dtype is not torch.float32:
        raise TypeError("exact top-k keys need FP32 scores")
    count = scores.shape[-1]
    k = min(budget, count)
    scores = scores + 0.0  # -0.0 -> +0.0, which the stable sort ties with 0.0
    bits = scores.view(torch.int32).to(torch.int64)
    ordered = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    reverse = count - 1 - torch.arange(count, device=scores.device, dtype=torch.int64)
    keys = (ordered << 32) | reverse
    _, indices = keys.topk(k, dim=-1, sorted=True)
    top_scores = scores.gather(-1, indices)
    return indices.masked_fill(top_scores == float("-inf"), -1)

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
import torch.nn.functional as F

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


if triton is not None:

    @triton.jit
    def _topk_keys(scores, offs, hi):
        value = tl.load(scores + offs, mask=offs < hi, other=float("-inf")) + 0.0
        bits = value.to(tl.int32, bitcast=True)
        # Order-preserving map of FP32 to unsigned (-0.0 was made +0.0, as
        # the stable sort ties them); lanes past the range below every score.
        key = tl.where(bits < 0, ~bits, bits | -0x80000000).to(tl.uint32, bitcast=True)
        return value, tl.where(offs < hi, key, 0)

    @triton.jit
    def _topk_set_kernel(scores, lo_ptr, hi_ptr, out, count, k, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        lo = tl.maximum(tl.load(lo_ptr + row), 0)
        hi = tl.minimum(tl.load(hi_ptr + row), count)
        base = scores + row * count
        dest = out + row * k
        lanes = tl.arange(0, BLOCK)
        if hi - lo <= k:
            for start in range(lo, hi, BLOCK):
                offs = start + lanes
                value, _ = _topk_keys(base, offs, hi)
                index = tl.where(value == float("-inf"), -1, offs).to(tl.int64)
                tl.store(dest + offs - lo, index, mask=offs < hi)
        else:
            # The k-th largest key in the range, one bit at a time from the top.
            threshold = tl.zeros((), dtype=tl.uint32)
            for b in tl.static_range(31, -1, -1):
                candidate = threshold | (tl.full((), 1, tl.uint32) << b)
                above = 0
                for start in range(lo, hi, BLOCK):
                    _, key = _topk_keys(base, start + lanes, hi)
                    above += tl.sum((key >= candidate).to(tl.int32), axis=0)
                threshold = tl.where(above >= k, candidate, threshold)
            greater_total = 0
            for start in range(lo, hi, BLOCK):
                _, key = _topk_keys(base, start + lanes, hi)
                greater_total += tl.sum((key > threshold).to(tl.int32), axis=0)
            need = k - greater_total
            written = 0
            ties = 0
            for start in range(lo, hi, BLOCK):
                offs = start + lanes
                value, key = _topk_keys(base, offs, hi)
                equal = key == threshold
                rank = ties + tl.cumsum(equal.to(tl.int32), axis=0)
                # Ties to the earliest index, as the stable sort.
                chosen = (key > threshold) | (equal & (rank <= need))
                position = written + tl.cumsum(chosen.to(tl.int32), axis=0) - 1
                index = tl.where(value == float("-inf"), -1, offs).to(tl.int64)
                tl.store(dest + position, index, mask=chosen)
                written += tl.sum(chosen.to(tl.int32), axis=0)
                ties += tl.sum(equal.to(tl.int32), axis=0)


def select_topk_set(
    scores: torch.Tensor,
    budget: int,
    lo: torch.Tensor | None = None,
    hi: torch.Tensor | None = None,
) -> torch.Tensor:
    """The set :func:`select_topk_indices` selects, in index order instead of
    score order (``-1`` entries last), for consumers that only need the set
    (the FA4 path's bit table). Scores outside ``[lo, hi)`` (per row,
    broadcast to ``scores.shape[:-1]``) count as ``-inf``. One program per row
    finds the ``budget``-th largest score in its range bit by bit, then takes
    ties by earliest index: no int64 keys, no sort and no work outside the
    range."""
    if scores.dtype is not torch.float32:
        raise TypeError("exact top-k needs FP32 scores")
    count = scores.shape[-1]
    k = min(budget, count)
    rows = scores.shape[:-1]
    lo = torch.zeros((), dtype=torch.int64) if lo is None else lo
    hi = torch.full((), count, dtype=torch.int64) if hi is None else hi
    lo = lo.to(scores.device).expand(*rows, 1)[..., 0]
    hi = hi.to(scores.device).expand(*rows, 1)[..., 0]
    if triton is None or not scores.is_cuda:
        candidates = torch.arange(count, device=scores.device)
        outside = (candidates < lo[..., None]) | (candidates >= hi[..., None])
        chosen = select_topk_indices(scores.masked_fill(outside, float("-inf")), k)
        ordered = torch.where(chosen < 0, count, chosen).sort(-1).values
        return torch.where(ordered < count, ordered, -1)
    flat = scores.reshape(-1, count).contiguous()
    out = torch.full((flat.shape[0], k), -1, dtype=torch.int64, device=scores.device)
    if flat.shape[0]:
        _topk_set_kernel[(flat.shape[0],)](
            flat,
            lo.reshape(-1).contiguous(),
            hi.reshape(-1).contiguous(),
            out,
            count,
            k,
            BLOCK=1024,
            num_warps=4,
        )
    return out.reshape(*rows, k)


def select_compression_indices(
    scores: torch.Tensor,
    attention_mask: torch.Tensor,
    budget: int,
    group_size: int,
    include_tail: bool = True,
    ordered: bool = True,
) -> torch.Tensor:
    """Transformers 5.27's ``select_compression_indices`` (Apache 2.0) with the
    packed-sequence starts scanned along a 2D view.

    ``cummax`` over Transformers' ``[B, T, 1]`` view runs PyTorch's outer-
    dimension scan, about 1 ms for 16K queries, once per QSA layer; the same
    scan over ``[B, T]`` is the inner-dimension kernel. The selection calls
    :func:`select_topk_indices` (exact, ties to the earliest group);
    ``ordered=False`` returns the same set in index order
    (:func:`select_topk_set`).
    """
    attention_mask = torch.atleast_2d(attention_mask)
    counts = attention_mask[:, -(scores.shape[-2] + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)

    starts = torch.where(increments > 1, query_counts - 1, 0)
    sequence_starts = starts.squeeze(-1).cummax(dim=1)[0].unsqueeze(-1)
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size

    if ordered:
        candidates = torch.arange(scores.shape[-1], device=scores.device)
        invalid = (candidates < first_group) | (candidates >= complete_groups)
        scores = scores.masked_fill(invalid, float("-inf"))
        groups = select_topk_indices(scores, budget // group_size)
    else:
        groups = select_topk_set(
            scores, budget // group_size, first_group, complete_groups
        )
    offsets = torch.arange(group_size, device=scores.device)
    indices = (groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    if indices.shape[-1] < budget:
        indices = F.pad(indices, (0, budget - indices.shape[-1]), value=-1)
    if include_tail:
        tail = complete_groups * group_size + offsets[:-1]
        indices = torch.cat(
            (indices, tail.masked_fill(tail >= query_counts, -1)), dim=-1
        )
    return count_positions(attention_mask, indices) - 1 + attention_mask[0, 0]


def count_positions(counts: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    """``searchsorted(counts, indices, right=True)`` per row, by a lookup.

    ``counts [B, L]`` is non-decreasing and integral, so each index from -1 to
    L maps to one position: the table of those ``L + 2`` answers is one small
    ``searchsorted``, and every query (``B`` rows of millions of indices for
    QSA) becomes a gather. Indices outside [-1, L] are clamped, which leaves
    their answers unchanged (0 below, ``L`` above, as no count exceeds L).
    """
    batch, length = counts.shape
    values = torch.arange(-1, length + 1, device=counts.device, dtype=counts.dtype)
    table = torch.searchsorted(
        counts, values.expand(batch, -1).contiguous(), right=True, out_int32=True
    )
    flat = indices.reshape(batch, -1).clamp(-1, length).long() + 1
    return torch.gather(table, 1, flat).reshape_as(indices)

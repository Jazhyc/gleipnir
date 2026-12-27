"""Qwen 4 QSA attention by blocks of queries over their combined key set.

Each QSA query attends to its own ~2,048 indexer-chosen keys. Neighbouring
queries choose mostly the same keys: on a 28.7K-token row, 16 adjacent
queries together select 2.35 times one query's set. This kernel takes 16
queries at a time with the 8 query heads of one KV head (128 rows, a full
tensor-core tile), gathers the block's distinct keys once, and masks each row
to its query's own keys with a 16-bit mask per key; the softmax runs over
exactly the selected keys, as in FA4's masked path and ART's gather kernel.
About 43% of the work it does is attention a query selected, against about
14% for FA4's 128 x 128 tiles on long rows
(``experiments/systems/qwen4_training_profile``, round 4).

Layout as :func:`gleipnir.kernels.fa4_qsa.fa4_qsa`: ``query [B, S, Hq, D]``,
``key/value [B, S_kv, Hkv, D]``, ``indices [B, S, topk]`` (negative or
out-of-range entries ignored, repeats select a key once).
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU environments
    triton = None

QUERIES = 16  # per forward block; with 8 heads per KV head, 128 rows
KEY_TILE = 64
LOG2E = 1.4426950408889634


def build_blocks(
    indices: torch.Tensor, kv_length: int, queries: int = QUERIES
) -> dict[str, torch.Tensor]:
    """Per block of ``queries`` queries: its distinct selected keys and masks.

    Returns ``keys [B, nb, L]`` (int32, ascending, padded with 0),
    ``masks [B, nb, L]`` (int32, bit ``q`` set when query ``q`` of the block
    selects the key) and ``counts [B, nb]`` (int32, keys per block); ``L`` is
    the largest count rounded up to :data:`KEY_TILE`.
    """
    batch, length, selected = indices.shape
    blocks = -(-length // queries)
    idx = indices.long()
    invalid = (idx < 0) | (idx >= kv_length)
    if blocks * queries != length:
        pad = blocks * queries - length
        idx = torch.nn.functional.pad(idx, (0, 0, 0, pad), value=-1)
        invalid = torch.nn.functional.pad(invalid, (0, 0, 0, pad), value=True)
    query = torch.arange(queries, device=idx.device).repeat_interleave(selected)
    big = kv_length * queries
    composite = torch.where(invalid, big, idx * queries).view(batch, blocks, -1)
    composite = composite + query
    if big + queries < 2**31:  # half the radix passes, same order
        composite = composite.int()
    composite = composite.sort(-1).values.long()
    keep = composite < big
    keep[..., 1:] &= composite[..., 1:] != composite[..., :-1]
    key = composite // queries
    first = keep.clone()
    first[..., 1:] &= key[..., 1:] != key[..., :-1]
    position = first.cumsum(-1) - 1
    counts = first.sum(-1)
    width = max(KEY_TILE, -(-int(counts.max()) // KEY_TILE) * KEY_TILE)
    dummy = width  # a spare column that collects the dropped entries
    keys = torch.zeros(batch, blocks, width + 1, dtype=torch.int64, device=idx.device)
    keys.scatter_(-1, torch.where(first, position, dummy), torch.where(first, key, 0))
    bits = torch.where(keep, torch.ones_like(key) << (composite % queries), 0)
    masks = torch.zeros_like(keys)
    masks.scatter_add_(-1, torch.where(keep, position, dummy), bits)
    return {
        "keys": keys[..., :width].to(torch.int32).contiguous(),
        "masks": masks[..., :width].to(torch.int32).contiguous(),
        "counts": counts.to(torch.int32).contiguous(),
        "queries": queries,
    }


def reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """FP32 softmax over each query's selected keys (small inputs; tests)."""
    batch, length, heads, dim = query.shape
    kv_heads = key.shape[2]
    group = heads // kv_heads
    kv_length = key.shape[1]
    allowed = torch.zeros(
        batch, length, kv_length + 1, dtype=torch.bool, device=query.device
    )
    idx = indices.long()
    idx = torch.where((idx < 0) | (idx >= kv_length), kv_length, idx)
    allowed.scatter_(-1, idx, True)
    allowed = allowed[..., :kv_length]
    k = key.float().repeat_interleave(group, dim=2)
    v = value.float().repeat_interleave(group, dim=2)
    scores = torch.einsum("bqhd,bkhd->bhqk", query.float(), k) * scale
    scores = scores.masked_fill(~allowed[:, None], float("-inf"))
    weights = torch.softmax(scores, dim=-1).nan_to_num(0.0)
    return torch.einsum("bhqk,bkhd->bqhd", weights, v).to(query.dtype)


if triton is not None:

    @triton.jit
    def _forward_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        o_ptr,
        lse_ptr,
        keys_ptr,
        masks_ptr,
        counts_ptr,
        scale_log2,
        length,
        width,
        blocks,
        stride_qs,
        stride_qh,
        stride_ks,
        stride_kh,
        stride_vs,
        stride_vh,
        stride_os,
        stride_oh,
        stride_lb,
        stride_ls,
        stride_qb,
        stride_kb,
        stride_vb,
        stride_ob,
        gain_ptr,
        score_ptr,
        kv_length,
        HEADS: tl.constexpr,
        QB: tl.constexpr,
        D: tl.constexpr,
        BN: tl.constexpr,
        GATED: tl.constexpr,
    ):
        block = tl.program_id(0)
        kv_head = tl.program_id(1)
        batch = tl.program_id(2)
        rows = tl.arange(0, QB * HEADS)
        q_in_block = rows // HEADS
        head = kv_head * HEADS + rows % HEADS
        position = block * QB + q_in_block
        valid = position < length
        dims = tl.arange(0, D)
        q_base = q_ptr + batch * stride_qb
        q = tl.load(
            q_base
            + position[:, None] * stride_qs
            + head[:, None] * stride_qh
            + dims[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        k_base = k_ptr + batch * stride_kb + kv_head * stride_kh
        v_base = v_ptr + batch * stride_vb + kv_head * stride_vh
        lists = (batch * blocks + block) * width
        count = tl.load(counts_ptr + batch * blocks + block)
        m = tl.full([QB * HEADS], float("-inf"), tl.float32)
        denom = tl.zeros([QB * HEADS], tl.float32)
        acc = tl.zeros([QB * HEADS, D], tl.float32)
        for start in range(0, count, BN):
            cols = start + tl.arange(0, BN)
            inside = cols < count
            kid = tl.load(keys_ptr + lists + cols, mask=inside, other=0).to(tl.int64)
            bits = tl.load(masks_ptr + lists + cols, mask=inside, other=0)
            kt = tl.load(k_base + kid[None, :] * stride_ks + dims[:, None])
            s = tl.dot(q, kt) * scale_log2
            if GATED:
                gain = tl.load(gain_ptr + head)
                score = tl.load(score_ptr + batch * kv_length + kid)
                s += gain[:, None] * score[None, :] * 1.4426950408889634
            chosen = ((bits[None, :] >> q_in_block[:, None]) & 1) != 0
            s = tl.where(chosen, s, float("-inf"))
            m_new = tl.maximum(m, tl.max(s, 1))
            m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
            p = tl.exp2(s - m_safe[:, None])
            alpha = tl.exp2(m - m_safe)
            denom = denom * alpha + tl.sum(p, 1)
            v = tl.load(v_base + kid[:, None] * stride_vs + dims[None, :])
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
            m = m_new
        out = acc / tl.where(denom > 0, denom, 1.0)[:, None]
        o_base = o_ptr + batch * stride_ob
        tl.store(
            o_base
            + position[:, None] * stride_os
            + head[:, None] * stride_oh
            + dims[None, :],
            out.to(o_ptr.dtype.element_ty),
            mask=valid[:, None],
        )
        m_safe = tl.where(m == float("-inf"), 0.0, m)
        lse = tl.where(
            denom > 0, m_safe + tl.log2(tl.where(denom > 0, denom, 1.0)), float("inf")
        )
        tl.store(
            lse_ptr + batch * stride_lb + position * stride_ls + head, lse, mask=valid
        )


def forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    blocks: dict[str, torch.Tensor],
    scale: float,
    *,
    key_tile: int = KEY_TILE,
    num_warps: int = 8,
    num_stages: int = 2,
    gate: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Output ``[B, S, Hq, D]`` and base-2 log-sum-exp ``[B, S, Hq]`` (FP32).
    ``gate = (gain [Hq], score [B, S_kv])``, FP32, adds ``gain * score`` to the
    logits (TokenGate)."""
    batch, length, heads, dim = query.shape
    kv_heads = key.shape[2]
    group = heads // kv_heads
    queries = blocks["queries"]
    if group * queries not in (64, 128) or dim % 16:
        raise ValueError(f"need {queries} queries x {group} heads = 64 or 128 rows")
    for t in (query, key, value):
        if t.stride(-1) != 1:
            raise ValueError("last dimension must be contiguous")
    # Contiguous, as FA4 returns it: the compiled code after attention guards
    # on strides, and a second layout made it recompile in training runs.
    out = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    lse = torch.empty(batch, length, heads, device=query.device, dtype=torch.float32)
    nb = blocks["counts"].shape[1]
    width = blocks["keys"].shape[-1]
    _forward_kernel[(nb, kv_heads, batch)](
        query,
        key,
        value,
        out,
        lse,
        blocks["keys"],
        blocks["masks"],
        blocks["counts"],
        scale * LOG2E,
        length,
        width,
        nb,
        query.stride(1),
        query.stride(2),
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        query.stride(0),
        key.stride(0),
        value.stride(0),
        out.stride(0),
        *(gate if gate is not None else (lse, lse)),
        key.shape[1],
        HEADS=group,
        QB=queries,
        D=dim,
        BN=key_tile,
        GATED=gate is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, lse


if triton is not None:

    @triton.jit
    def _backward_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        dk_ptr,
        dv_ptr,
        keys_ptr,
        masks_ptr,
        counts_ptr,
        scale,
        scale_log2,
        length,
        width,
        blocks,
        stride_qs,
        stride_qh,
        stride_ks,
        stride_kh,
        stride_vs,
        stride_vh,
        stride_os,
        stride_oh,
        stride_lb,
        stride_ls,
        stride_qb,
        stride_kb,
        stride_vb,
        stride_ob,
        stride_gb,
        stride_gs,
        stride_gh,
        gain_ptr,
        score_ptr,
        d_gain_ptr,
        d_score_ptr,
        kv_length,
        HEADS: tl.constexpr,
        QB: tl.constexpr,
        D: tl.constexpr,
        BN: tl.constexpr,
        KV_GRADS: tl.constexpr,
        GATED: tl.constexpr,
    ):
        block = tl.program_id(0)
        kv_head = tl.program_id(1)
        batch = tl.program_id(2)
        rows = tl.arange(0, QB * HEADS)
        q_in_block = rows // HEADS
        head = kv_head * HEADS + rows % HEADS
        position = block * QB + q_in_block
        valid = position < length
        dims = tl.arange(0, D)
        row_offset = (
            position[:, None] * stride_qs + head[:, None] * stride_qh + dims[None, :]
        )
        q = tl.load(
            q_ptr + batch * stride_qb + row_offset, mask=valid[:, None], other=0.0
        )
        out_offset = (
            position[:, None] * stride_os + head[:, None] * stride_oh + dims[None, :]
        )
        do = tl.load(
            do_ptr + batch * stride_ob + out_offset, mask=valid[:, None], other=0.0
        )
        stat = batch * stride_lb + position * stride_ls + head
        lse = tl.load(lse_ptr + stat, mask=valid, other=float("inf"))
        delta = tl.load(delta_ptr + stat, mask=valid, other=0.0)
        live = lse != float("inf")
        lse = tl.where(live, lse, 0.0)
        k_base = k_ptr + batch * stride_kb + kv_head * stride_kh
        v_base = v_ptr + batch * stride_vb + kv_head * stride_vh
        g_base = batch * stride_gb + kv_head * stride_gh
        lists = (batch * blocks + block) * width
        count = tl.load(counts_ptr + batch * blocks + block)
        dq = tl.zeros([QB * HEADS, D], tl.float32)
        d_gain = tl.zeros([QB * HEADS], tl.float32)
        for start in range(0, count, BN):
            cols = start + tl.arange(0, BN)
            inside = cols < count
            kid = tl.load(keys_ptr + lists + cols, mask=inside, other=0).to(tl.int64)
            bits = tl.load(masks_ptr + lists + cols, mask=inside, other=0)
            k = tl.load(k_base + kid[:, None] * stride_ks + dims[None, :])
            v = tl.load(v_base + kid[:, None] * stride_vs + dims[None, :])
            s = tl.dot(q, tl.trans(k)) * scale_log2
            if GATED:
                gain = tl.load(gain_ptr + head)
                score = tl.load(score_ptr + batch * kv_length + kid)
                s += gain[:, None] * score[None, :] * 1.4426950408889634
            chosen = (((bits[None, :] >> q_in_block[:, None]) & 1) != 0) & live[:, None]
            p = tl.where(chosen, tl.exp2(s - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            if GATED:
                d_gain += tl.sum(ds * score[None, :], 1)
                tl.atomic_add(
                    d_score_ptr + batch * kv_length + kid,
                    tl.sum(ds * gain[:, None], 0),
                    mask=inside,
                    sem="relaxed",
                )
            dq += tl.dot(ds.to(k.dtype), k)
            if KV_GRADS:
                dv_tile = tl.dot(tl.trans(p.to(do.dtype)), do)
                dk_tile = tl.dot(tl.trans(ds.to(q.dtype)), q) * scale
                grad_offset = g_base + kid[:, None] * stride_gs + dims[None, :]
                tl.atomic_add(
                    dv_ptr + grad_offset, dv_tile, mask=inside[:, None], sem="relaxed"
                )
                tl.atomic_add(
                    dk_ptr + grad_offset, dk_tile, mask=inside[:, None], sem="relaxed"
                )
        tl.store(
            dq_ptr + batch * stride_qb + row_offset,
            (dq * scale).to(dq_ptr.dtype.element_ty),
            mask=valid[:, None],
        )
        if GATED:
            tl.store(d_gain_ptr + stat, d_gain, mask=valid)


def backward(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    blocks: dict[str, torch.Tensor],
    scale: float,
    *,
    key_tile: int = 32,
    num_warps: int = 8,
    num_stages: int = 2,
    kv_grads: bool = True,
    key_blocks: dict[str, torch.Tensor] | None = None,
    gate: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Gradients for query, key and value. With ``key_blocks`` the key/value
    gradients come from :func:`key_grads` (no atomics); otherwise the query
    kernel accumulates them with FP32 atomics. With ``gate`` (see
    :func:`forward`) the gradients of the gains and scores follow."""
    batch, length, heads, dim = query.shape
    kv_heads = key.shape[2]
    group = heads // kv_heads
    grad_out = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
    if grad_out.stride() != out.stride():
        grad_out = grad_out.contiguous()
        out = out.contiguous()
    delta = (grad_out.float() * out.float()).sum(-1)
    lse = lse.contiguous()
    dq = (
        torch.empty_like(query)
        if query.is_contiguous()
        else torch.empty(query.shape, device=query.device, dtype=query.dtype)
    )
    if dq.stride() != query.stride():
        query = query.contiguous()
    atomics = kv_grads and key_blocks is None
    dk = torch.zeros(
        key.shape if atomics else (1, 1, 1, 1), device=key.device, dtype=torch.float32
    )
    dv = torch.zeros_like(dk)
    nb = blocks["counts"].shape[1]
    width = blocks["keys"].shape[-1]
    if gate is not None:
        gate = (*gate, torch.zeros_like(lse), torch.zeros_like(gate[1]))
    _backward_kernel[(nb, kv_heads, batch)](
        query,
        key,
        value,
        grad_out,
        lse,
        delta,
        dq,
        dk,
        dv,
        blocks["keys"],
        blocks["masks"],
        blocks["counts"],
        scale,
        scale * LOG2E,
        length,
        width,
        nb,
        query.stride(1),
        query.stride(2),
        key.stride(1),
        key.stride(2),
        value.stride(1),
        value.stride(2),
        grad_out.stride(1),
        grad_out.stride(2),
        lse.stride(0),
        lse.stride(1),
        query.stride(0),
        key.stride(0),
        value.stride(0),
        grad_out.stride(0),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        *(gate if gate is not None else (lse, lse, lse, lse)),
        key.shape[1],
        HEADS=group,
        QB=blocks["queries"],
        D=dim,
        BN=key_tile,
        KV_GRADS=atomics,
        GATED=gate is not None,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    if key_blocks is not None:
        dk, dv = key_grads(grad_out, query, key, value, lse, delta, key_blocks, scale)
        return dq, dk, dv
    gradients = dq, dk.to(key.dtype), dv.to(value.dtype)
    if gate is None:
        return gradients
    return *gradients, gate[2].sum((0, 1)), gate[3]


class _QBlockQSA(torch.autograd.Function):
    """Forward over 16-query blocks; backward as a 16-query kernel for the
    query gradient and a 64-key kernel for the key/value gradients, both with
    TMA gathers and warp-specialized pipelines (Blackwell). The lists are
    rebuilt in backward from the indices (about 1 ms) rather than kept."""

    @staticmethod
    def forward(ctx, query, key, value, indices, scale):  # type: ignore[override]
        query, key, value = (
            t if t.stride(-1) == 1 else t.contiguous() for t in (query, key, value)
        )
        blocks = build_lists(indices, key.shape[1])
        out, lse = forward(query, key, value, blocks, scale)
        ctx.save_for_backward(query, key, value, out, lse, indices)
        ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]

        query, key, value, out, lse, indices = ctx.saved_tensors
        table = bit_table(indices, key.shape[1])
        blocks = build_lists(indices, key.shape[1], table=table)
        key_blocks = build_key_lists(indices, key.shape[1], table=table)
        grad_out = grad_out if grad_out.stride(-1) == 1 else grad_out.contiguous()
        delta = (grad_out.float() * out.float()).sum(-1)
        dq = query_grad_tma(grad_out, query, key, value, lse, delta, blocks, ctx.scale)
        dk, dv = key_grads_tma(
            grad_out, query, key, value, lse, delta, key_blocks, ctx.scale
        )
        return dq, dk, dv, None, None


# Blackwell's block sizes need 344 KB of shared memory; Hopper has 227 KB.
PORTABLE = {
    "forward": {"queries": 16, "key_tile": 32, "num_stages": 2},
    "backward": {"queries": 8, "key_tile": 32, "num_stages": 2},
}


class _PortableQBlockQSA(torch.autograd.Function):
    """:class:`_QBlockQSA` without its Blackwell backward: the plain Triton
    query kernel, whose FP32 atomics give the key/value gradients. Runs on
    Hopper with the block sizes in ``options`` (see :data:`PORTABLE`)."""

    @staticmethod
    def forward(ctx, query, key, value, indices, scale, options, *gate):  # type: ignore[override]
        query, key, value = (
            t if t.stride(-1) == 1 else t.contiguous() for t in (query, key, value)
        )
        sizes = dict(options["forward"])
        blocks = build_blocks(indices, key.shape[1], sizes.pop("queries"))
        out, lse = forward(query, key, value, blocks, scale, gate=gate or None, **sizes)
        ctx.save_for_backward(query, key, value, out, lse, indices, *gate)
        ctx.scale, ctx.options = scale, options
        return out

    @staticmethod
    def backward(ctx, grad_out):  # type: ignore[override]
        query, key, value, out, lse, indices, *gate = ctx.saved_tensors
        sizes = dict(ctx.options["backward"])
        blocks = build_blocks(indices, key.shape[1], sizes.pop("queries"))
        dq, dk, dv, *d_gate = backward(
            grad_out,
            query,
            key,
            value,
            out,
            lse,
            blocks,
            ctx.scale,
            gate=tuple(gate) or None,
            **sizes,
        )
        return dq, dk, dv, None, None, None, *d_gate


def portable_qblock_qsa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    *,
    options: dict[str, dict[str, int]] = PORTABLE,
    gate: tuple[torch.Tensor, torch.Tensor] | None = None,
) -> torch.Tensor:
    """:func:`qblock_qsa` on kernels that also run before Blackwell, with an
    optional TokenGate bias (see :func:`forward`)."""
    if not query.is_cuda or triton is None:
        if gate is not None:
            raise ValueError("the gated kernel needs CUDA")
        return reference(query, key, value, indices, scale)
    return _PortableQBlockQSA.apply(
        query, key, value, indices, scale, options, *(gate or ())
    )


def qblock_qsa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """``query [B, S, Hq, D]``, ``key/value [B, S_kv, Hkv, D]`` -> like query.

    Off CUDA (tests) the FP32 :func:`reference` runs instead."""
    if not query.is_cuda or triton is None:
        return reference(query, key, value, indices, scale)
    return _QBlockQSA.apply(query, key, value, indices, scale)


KEY_BLOCK = 64  # keys per program of the key/value gradient kernel


def build_key_blocks(
    indices: torch.Tensor, kv_length: int, keys: int = KEY_BLOCK
) -> dict[str, torch.Tensor]:
    """Per block of ``keys`` consecutive keys: the queries selecting any of them.

    Returns ``queries [B, nkb, W]`` (int32, ascending, padded with 0),
    ``masks [B, nkb, W, keys // 64]`` (int64 words, bit ``j`` of word ``w``
    set when the query selects key ``block * keys + 64 * w + j``) and
    ``counts [B, nkb]``.
    """
    if keys % 64:
        raise ValueError("key blocks are whole 64-bit words")
    words = keys // 64
    batch, length, _ = indices.shape
    idx = indices.long()
    valid = (idx >= 0) & (idx < kv_length)
    query = torch.arange(length, device=idx.device)[None, :, None].expand_as(idx)
    nkb = -(-kv_length // keys)
    big = nkb * length * keys
    composite = torch.where(
        valid, ((idx // keys) * length + query) * keys + idx % keys, big
    )
    composite = composite.reshape(batch, -1).sort(-1).values
    keep = composite < big
    keep[..., 1:] &= composite[..., 1:] != composite[..., :-1]
    pair = composite // keys  # block * length + query
    first = keep.clone()
    first[..., 1:] &= pair[..., 1:] != pair[..., :-1]
    block = pair // length
    # Position within the block's list: rank among the block's first entries.
    ranks = first.cumsum(-1) - 1
    counts = torch.zeros(batch, nkb + 1, dtype=torch.int64, device=idx.device)
    counts.scatter_add_(-1, torch.where(first, block, nkb), first.long())
    counts = counts[..., :nkb]
    starts = torch.nn.functional.pad(counts.cumsum(-1), (1, 0))[..., :nkb]
    safe_block = torch.where(keep, block, 0)
    position = ranks - torch.gather(starts, -1, safe_block)
    width = max(8, -(-int(counts.max()) // 8) * 8)
    slot = torch.where(keep, safe_block * (width + 1) + position, nkb * (width + 1))
    flat_q = torch.zeros(
        batch, nkb * (width + 1) + 1, dtype=torch.int64, device=idx.device
    )
    flat_q.scatter_(
        -1,
        torch.where(first, slot, nkb * (width + 1)),
        torch.where(first, pair % length, 0),
    )
    within = composite % keys
    flat_m = torch.zeros(
        batch, (nkb * (width + 1) + 1) * words, dtype=torch.int64, device=idx.device
    )
    flat_m.scatter_add_(
        -1,
        slot * words + within // 64,
        torch.where(keep, torch.ones_like(composite) << (within % 64), 0),
    )
    shape = (batch, nkb, width + 1)
    masks = flat_m[..., :-words].view(*shape, words)[..., :width, :]
    return {
        "queries": flat_q[..., :-1]
        .view(shape)[..., :width]
        .to(torch.int32)
        .contiguous(),
        "masks": masks.contiguous(),
        "counts": counts.to(torch.int32).contiguous(),
        "keys": keys,
    }


if triton is not None:

    @triton.jit
    def _key_grad_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        do_ptr,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        queries_ptr,
        masks_ptr,
        counts_ptr,
        scale,
        scale_log2,
        kv_length,
        width,
        key_blocks,
        stride_qs,
        stride_qh,
        stride_ks,
        stride_kh,
        stride_vs,
        stride_vh,
        stride_os,
        stride_oh,
        stride_lb,
        stride_ls,
        stride_qb,
        stride_kb,
        stride_vb,
        stride_ob,
        stride_gb,
        stride_gs,
        stride_gh,
        kv_heads,
        HEADS: tl.constexpr,
        KB: tl.constexpr,
        BQ: tl.constexpr,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        WORDS: tl.constexpr,
        GRADS: tl.constexpr,  # 0: dK and dV, 1: dV only, 2: dK only
    ):
        kblock = tl.program_id(0)
        chunk = tl.program_id(1)
        kv_head = tl.program_id(2) % kv_heads
        batch = tl.program_id(2) // kv_heads
        count = tl.load(counts_ptr + batch * key_blocks + kblock)
        first = chunk * CHUNK
        if first >= count:
            return
        last = tl.minimum(count, first + CHUNK)
        keys = kblock * KB + tl.arange(0, KB)
        key_ok = keys < kv_length
        dims = tl.arange(0, D)
        k = tl.load(
            k_ptr
            + batch * stride_kb
            + kv_head * stride_kh
            + keys[:, None] * stride_ks
            + dims[None, :],
            mask=key_ok[:, None],
            other=0.0,
        )
        if GRADS != 1:
            v = tl.load(
                v_ptr
                + batch * stride_vb
                + kv_head * stride_vh
                + keys[:, None] * stride_vs
                + dims[None, :],
                mask=key_ok[:, None],
                other=0.0,
            )
        lists = (batch * key_blocks + kblock) * width
        cols = tl.arange(0, BQ * HEADS)
        col_head = kv_head * HEADS + cols % HEADS
        local = tl.arange(0, KB).to(tl.int64)
        dk = tl.zeros([KB, D], tl.float32)
        dv = tl.zeros([KB, D], tl.float32)
        for start in range(first, last, BQ):
            entry = start + cols // HEADS
            inside = entry < last
            query = tl.load(queries_ptr + lists + entry, mask=inside, other=0).to(
                tl.int64
            )
            word_lo = tl.load(masks_ptr + (lists + entry) * WORDS, mask=inside, other=0)
            if WORDS == 2:
                word_hi = tl.load(
                    masks_ptr + (lists + entry) * WORDS + 1, mask=inside, other=0
                )
            q_rows = tl.load(
                q_ptr
                + batch * stride_qb
                + query[:, None] * stride_qs
                + col_head[:, None] * stride_qh
                + dims[None, :]
            )
            do_rows = tl.load(
                do_ptr
                + batch * stride_ob
                + query[:, None] * stride_os
                + col_head[:, None] * stride_oh
                + dims[None, :]
            )
            stat = batch * stride_lb + query * stride_ls + col_head
            lse = tl.load(lse_ptr + stat, mask=inside, other=float("inf"))
            live = inside & (lse != float("inf"))
            lse = tl.where(live, lse, 0.0)
            s = tl.dot(k, tl.trans(q_rows)) * scale_log2  # [KB, columns]
            if WORDS == 2:
                bit = tl.where(
                    local[:, None] < 64,
                    (word_lo[None, :] >> (local[:, None] % 64)) & 1,
                    (word_hi[None, :] >> (local[:, None] % 64)) & 1,
                )
            else:
                bit = (word_lo[None, :] >> local[:, None]) & 1
            chosen = (bit != 0) & live[None, :]
            p = tl.where(chosen, tl.exp2(s - lse[None, :]), 0.0)
            if GRADS != 2:
                dv += tl.dot(p.to(do_rows.dtype), do_rows)
            if GRADS != 1:
                delta = tl.load(delta_ptr + stat, mask=inside, other=0.0)
                dp = tl.dot(v, tl.trans(do_rows))
                ds = p * (dp - delta[None, :])
                dk += tl.dot(ds.to(q_rows.dtype), q_rows)
        grad = (
            batch * stride_gb
            + kv_head * stride_gh
            + keys[:, None] * stride_gs
            + dims[None, :]
        )
        if GRADS != 1:
            tl.atomic_add(
                dk_ptr + grad, dk * scale, mask=key_ok[:, None], sem="relaxed"
            )
        if GRADS != 2:
            tl.atomic_add(dv_ptr + grad, dv, mask=key_ok[:, None], sem="relaxed")


def key_grads(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    key_blocks: dict[str, torch.Tensor],
    scale: float,
    *,
    query_tile: int = 16,
    num_warps: int = 8,
    num_stages: int = 1,
    chunk: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Key and value gradients by blocks of keys. Each program takes up to
    ``chunk`` of a block's queries (the first blocks are selected by every
    query) and adds its partial sums once."""
    batch, length, heads, dim = query.shape
    kv_heads = key.shape[2]
    group = heads // kv_heads
    dk = torch.zeros(key.shape, device=key.device, dtype=torch.float32)
    dv = torch.zeros_like(dk)
    nkb = key_blocks["counts"].shape[1]
    width = key_blocks["queries"].shape[-1]
    chunks = -(-width // chunk)
    # 128-key blocks need one accumulator per program (tensor memory).
    passes = (0,) if key_blocks["keys"] <= 64 else (1, 2)
    for grads in passes:
        _key_grad_kernel[(nkb, chunks, kv_heads * batch)](
            query,
            key,
            value,
            grad_out,
            lse,
            delta,
            dk,
            dv,
            key_blocks["queries"],
            key_blocks["masks"],
            key_blocks["counts"],
            scale,
            scale * LOG2E,
            key.shape[1],
            width,
            nkb,
            query.stride(1),
            query.stride(2),
            key.stride(1),
            key.stride(2),
            value.stride(1),
            value.stride(2),
            grad_out.stride(1),
            grad_out.stride(2),
            lse.stride(0),
            lse.stride(1),
            query.stride(0),
            key.stride(0),
            value.stride(0),
            grad_out.stride(0),
            dk.stride(0),
            dk.stride(1),
            dk.stride(2),
            kv_heads,
            HEADS=group,
            KB=key_blocks["keys"],
            BQ=query_tile,
            D=dim,
            CHUNK=chunk,
            WORDS=key_blocks["keys"] // 64,
            GRADS=grads,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return dk.to(key.dtype), dv.to(value.dtype)


if triton is not None:
    from triton.language.extra import libdevice

    @triton.jit
    def _or_combine(a, b):
        return a | b

    @triton.jit
    def _query_lists_kernel(
        words_ptr,
        keys_ptr,
        masks_ptr,
        counts_ptr,
        length,
        num_words,
        width,
        blocks,
        QB: tl.constexpr,
        CW: tl.constexpr,
    ):
        block = tl.program_id(0)
        batch = tl.program_id(1)
        rows = block * QB + tl.arange(0, QB)
        row_ok = rows < length
        bit = tl.arange(0, 32)
        base = 0
        out = (batch * blocks + block) * width
        for start in range(0, num_words, CW):
            w = start + tl.arange(0, CW)
            w_ok = w < num_words
            tile = tl.load(
                words_ptr
                + (batch * length + rows[:, None]).to(tl.int64) * num_words
                + w[None, :],
                mask=row_ok[:, None] & w_ok[None, :],
                other=0,
            )  # [QB, CW] int32
            union = tl.reduce(tile, 0, _or_combine)  # [CW]
            pop = libdevice.popc(union)
            before = tl.cumsum(pop, 0) - pop  # exclusive, within the chunk
            is_set = ((union[:, None] >> bit[None, :]) & 1) != 0  # [CW, 32]
            lower = union[:, None] & ((1 << bit[None, :]) - 1)
            rank = libdevice.popc(lower)
            pos = base + before[:, None] + rank
            key = w[:, None] * 32 + bit[None, :]
            mask = tl.zeros([CW, 32], tl.int32)
            for q in tl.static_range(QB):
                row = tl.load(
                    words_ptr
                    + (batch * length + block * QB + q).to(tl.int64) * num_words
                    + w,
                    mask=w_ok & (block * QB + q < length),
                    other=0,
                )
                mask |= ((row[:, None] >> bit[None, :]) & 1) << q
            tl.store(keys_ptr + out + pos, key, mask=is_set)
            tl.store(masks_ptr + out + pos, mask, mask=is_set)
            base += tl.sum(pop, 0)
        tl.store(counts_ptr + batch * blocks + block, base)

    @triton.jit
    def _key_lists_kernel(
        wt_ptr,
        queries_ptr,
        masks_ptr,
        counts_ptr,
        length,
        num_words,
        width,
        key_blocks,
        CQ: tl.constexpr,
    ):
        kblock = tl.program_id(0)
        batch = tl.program_id(1)
        lo_row = (batch * num_words + 2 * kblock).to(tl.int64) * length
        hi_ok = 2 * kblock + 1 < num_words
        base = 0
        out = (batch * key_blocks + kblock).to(tl.int64) * width
        for start in range(0, length, CQ):
            q = start + tl.arange(0, CQ)
            q_ok = q < length
            lo = tl.load(wt_ptr + lo_row + q, mask=q_ok, other=0)
            hi = tl.load(wt_ptr + lo_row + length + q, mask=q_ok & hi_ok, other=0)
            word = (hi.to(tl.int64) << 32) | (lo.to(tl.int64) & 0xFFFFFFFF)
            present = word != 0
            flag = present.to(tl.int32)
            pos = base + tl.cumsum(flag, 0) - flag
            tl.store(queries_ptr + out + pos, q, mask=present)
            tl.store(masks_ptr + out + pos, word, mask=present)
            base += tl.sum(flag, 0)
        tl.store(counts_ptr + batch * key_blocks + kblock, base)


# Grow-only buffers reused by every call: the lists, bit tables and gradient
# accumulators change size with every pack, and fresh allocations of about
# 1 GB per long-row call fragmented the caching allocator near the device's
# limit (multi-second stalls in ten-update runs). Calls run one after another
# on one stream and nothing returned aliases these buffers.
_WORKSPACE: dict[tuple[str, torch.dtype, torch.device], torch.Tensor] = {}


def _workspace(name: str, shape: tuple[int, ...], dtype, device) -> torch.Tensor:
    numel = 1
    for n in shape:
        numel *= n
    key = (name, dtype, torch.device(device))
    buffer = _WORKSPACE.get(key)
    if buffer is None or buffer.numel() < numel:
        _WORKSPACE.pop(key, None)
        buffer = torch.empty(max(numel + numel // 4, 1), dtype=dtype, device=device)
        _WORKSPACE[key] = buffer
    return buffer[:numel].view(shape)


def bit_table(indices: torch.Tensor, kv_length: int) -> torch.Tensor:
    """:func:`gleipnir.kernels.fa4_qsa.packed_table` in the workspace."""
    from gleipnir.kernels import fa4_qsa

    batch, queries, selected = indices.shape
    width = -(-kv_length // 128) * 4
    words = _workspace("table", (batch, queries, width), torch.int32, indices.device)
    words.zero_()
    block = 1024
    fa4_qsa._packed_bits_kernel[(batch * queries, triton.cdiv(selected, block))](
        indices.contiguous(), words, selected, width, kv_length, BLOCK=block
    )
    return words


def build_lists(
    indices: torch.Tensor, kv_length: int, queries: int = QUERIES, *, table=None
) -> dict[str, torch.Tensor]:
    """:func:`build_blocks` on CUDA from FA4's bit table (one pass, no sort).

    The lists are sized for the worst case, so nothing waits on the device;
    they live in the workspace until the next call."""
    words = bit_table(indices, kv_length) if table is None else table
    batch, length, num_words = words.shape
    blocks = -(-length // queries)
    width = -(-min(kv_length, queries * indices.shape[-1]) // KEY_TILE) * KEY_TILE
    device = words.device
    keys = _workspace(f"q{queries}_keys", (batch, blocks, width), torch.int32, device)
    masks = _workspace(f"q{queries}_masks", (batch, blocks, width), torch.int32, device)
    counts = _workspace(f"q{queries}_counts", (batch, blocks), torch.int32, device)
    _query_lists_kernel[(blocks, batch)](
        words,
        keys,
        masks,
        counts,
        length,
        num_words,
        width,
        blocks,
        QB=queries,
        CW=64,
        num_warps=4,
    )
    return {"keys": keys, "masks": masks, "counts": counts, "queries": queries}


def build_key_lists(
    indices: torch.Tensor, kv_length: int, *, table=None
) -> dict[str, torch.Tensor]:
    """:func:`build_key_blocks` (64-key blocks) on CUDA from FA4's bit table,
    in the workspace."""
    words = bit_table(indices, kv_length) if table is None else table
    batch, length, num_words = words.shape
    device = words.device
    wt = _workspace("table_t", (batch, num_words, length), torch.int32, device)
    wt.copy_(words.transpose(1, 2))  # [B, words, queries]
    key_blocks = -(-kv_length // KEY_BLOCK)
    width = length
    queries = _workspace("k_queries", (batch, key_blocks, width), torch.int32, device)
    masks = _workspace("k_masks", (batch, key_blocks, width, 1), torch.int64, device)
    counts = _workspace("k_counts", (batch, key_blocks), torch.int32, device)
    _key_lists_kernel[(key_blocks, batch)](
        wt,
        queries,
        masks,
        counts,
        length,
        num_words,
        width,
        key_blocks,
        CQ=1024,
        num_warps=4,
    )
    return {"queries": queries, "masks": masks, "counts": counts, "keys": KEY_BLOCK}


def _row_view(t: torch.Tensor, dim: int) -> tuple[torch.Tensor, tuple[int, ...]]:
    """``t [B, S, H, D]`` as rows of its storage (any layout whose strides are
    multiples of ``D``): the flat ``[rows, D]`` tensor and the row strides."""
    strides = t.stride()
    if strides[-1] != 1 or any(s % dim for s in strides[:-1]):
        t = t.contiguous()
        strides = t.stride()
    span = (
        1
        + sum((n - 1) * s for n, s in zip(t.shape[:-1], strides[:-1], strict=True))
        // dim
    )
    flat = torch.as_strided(t, (span, dim), (dim, 1))
    return flat, tuple(s // dim for s in strides[:-1])


if triton is not None:

    @triton.jit
    def _key_grad_tma_kernel(
        q_desc,
        k_desc,
        v_desc,
        do_desc,
        lse_ptr,
        delta_ptr,
        dk_ptr,
        dv_ptr,
        queries_ptr,
        masks_ptr,
        counts_ptr,
        scale,
        scale_log2,
        kv_length,
        width,
        key_blocks,
        kv_heads,
        q_rb,
        q_rs,
        q_rh,
        k_rb,
        k_rs,
        k_rh,
        v_rb,
        v_rs,
        v_rh,
        o_rb,
        o_rs,
        o_rh,
        stride_lb,
        stride_ls,
        stride_gb,
        stride_gs,
        stride_gh,
        HEADS: tl.constexpr,
        KB: tl.constexpr,
        BQ: tl.constexpr,
        D: tl.constexpr,
        CHUNK: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        STAGES: tl.constexpr,
    ):
        kblock = tl.program_id(0)
        chunk = tl.program_id(1)
        kv_head = tl.program_id(2) % kv_heads
        batch = tl.program_id(2) // kv_heads
        count = tl.load(counts_ptr + batch * key_blocks + kblock)
        first = chunk * CHUNK
        if first >= count:
            return
        last = tl.minimum(count, first + CHUNK)
        keys = kblock * KB + tl.arange(0, KB)
        key_ok = keys < kv_length
        safe_keys = tl.where(key_ok, keys, 0)
        k = k_desc.gather(batch * k_rb + safe_keys * k_rs + kv_head * k_rh, 0)
        v = v_desc.gather(batch * v_rb + safe_keys * v_rs + kv_head * v_rh, 0)
        lists = (batch * key_blocks + kblock) * width
        cols = tl.arange(0, BQ * HEADS)
        col_head = kv_head * HEADS + cols % HEADS
        local = tl.arange(0, KB).to(tl.int64)
        dk = tl.zeros([KB, D], tl.float32)
        dv = tl.zeros([KB, D], tl.float32)
        for start in tl.range(
            first, last, BQ, num_stages=STAGES, warp_specialize=WARP_SPECIALIZE
        ):
            entry = start + cols // HEADS
            inside = entry < last
            query = tl.load(queries_ptr + lists + entry, mask=inside, other=0)
            bits = tl.load(masks_ptr + lists + entry, mask=inside, other=0)
            q_rows = q_desc.gather(batch * q_rb + query * q_rs + col_head * q_rh, 0)
            do_rows = do_desc.gather(batch * o_rb + query * o_rs + col_head * o_rh, 0)
            stat = batch * stride_lb + query.to(tl.int64) * stride_ls + col_head
            lse = tl.load(lse_ptr + stat, mask=inside, other=float("inf"))
            delta = tl.load(delta_ptr + stat, mask=inside, other=0.0)
            live = inside & (lse != float("inf"))
            lse = tl.where(live, lse, 0.0)
            s = tl.dot(k, tl.trans(q_rows)) * scale_log2
            chosen = (((bits[None, :] >> local[:, None]) & 1) != 0) & live[None, :]
            p = tl.where(chosen, tl.exp2(s - lse[None, :]), 0.0)
            dv += tl.dot(p.to(do_rows.dtype), do_rows)
            dp = tl.dot(v, tl.trans(do_rows))
            ds = p * (dp - delta[None, :])
            dk += tl.dot(ds.to(q_rows.dtype), q_rows)
        dims = tl.arange(0, D)
        grad = (
            batch * stride_gb
            + kv_head * stride_gh
            + keys[:, None] * stride_gs
            + dims[None, :]
        )
        tl.atomic_add(dk_ptr + grad, dk * scale, mask=key_ok[:, None], sem="relaxed")
        tl.atomic_add(dv_ptr + grad, dv, mask=key_ok[:, None], sem="relaxed")


def key_grads_tma(
    grad_out: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    key_blocks: dict[str, torch.Tensor],
    scale: float,
    *,
    query_tile: int = 4,
    num_warps: int = 4,
    num_stages: int = 5,
    chunk: int = 2048,
    warp_specialize: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`key_grads` with TMA gathers of the key, value, query and
    output-gradient rows (Blackwell)."""
    from triton.tools.tensor_descriptor import TensorDescriptor

    if key_blocks["keys"] != 64:
        raise ValueError("TMA key gradients take 64-key blocks")
    batch, length, heads, dim = query.shape
    kv_heads = key.shape[2]
    group = heads // kv_heads
    descs, rows = [], []
    for t in (query, key, value, grad_out):
        flat, row_strides = _row_view(t, dim)
        descs.append(TensorDescriptor(flat, list(flat.shape), [dim, 1], [1, dim]))
        rows.append(row_strides)
    shape = tuple(key.shape)
    dk = _workspace("dk", shape, torch.float32, key.device)
    dv = _workspace("dv", shape, torch.float32, key.device)
    dk.zero_()
    dv.zero_()
    nkb = key_blocks["counts"].shape[1]
    width = key_blocks["queries"].shape[-1]
    chunks = -(-width // chunk)
    _key_grad_tma_kernel[(nkb, chunks, kv_heads * batch)](
        *descs,
        lse,
        delta,
        dk,
        dv,
        key_blocks["queries"],
        key_blocks["masks"],
        key_blocks["counts"],
        scale,
        scale * LOG2E,
        key.shape[1],
        width,
        nkb,
        kv_heads,
        *rows[0],
        *rows[1],
        *rows[2],
        *rows[3],
        lse.stride(0),
        lse.stride(1),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        HEADS=group,
        KB=64,
        BQ=query_tile,
        D=dim,
        CHUNK=chunk,
        WARP_SPECIALIZE=warp_specialize,
        STAGES=num_stages,
        num_warps=num_warps,
    )
    return dk.to(key.dtype), dv.to(value.dtype)


if triton is not None:

    @triton.jit
    def _query_tma_kernel(
        q_desc,
        k_desc,
        v_desc,
        do_desc,
        o_ptr,
        lse_ptr,
        delta_ptr,
        dq_ptr,
        keys_ptr,
        masks_ptr,
        counts_ptr,
        scale,
        scale_log2,
        length,
        width,
        blocks,
        kv_heads,
        q_rb,
        q_rs,
        q_rh,
        k_rb,
        k_rs,
        k_rh,
        v_rb,
        v_rs,
        v_rh,
        o_rb,
        o_rs,
        o_rh,
        stride_os,
        stride_oh,
        stride_ob,
        stride_lb,
        stride_ls,
        HEADS: tl.constexpr,
        QB: tl.constexpr,
        D: tl.constexpr,
        BN: tl.constexpr,
        BACKWARD: tl.constexpr,
        WARP_SPECIALIZE: tl.constexpr,
        STAGES: tl.constexpr,
    ):
        """Forward (output, log-sum-exp) or, with BACKWARD, the query gradient,
        over one block's key list with TMA gathers."""
        block = tl.program_id(0)
        kv_head = tl.program_id(1) % kv_heads
        batch = tl.program_id(1) // kv_heads
        rows = tl.arange(0, QB * HEADS)
        q_in_block = rows // HEADS
        head = kv_head * HEADS + rows % HEADS
        position = block * QB + q_in_block
        valid = position < length
        safe_pos = tl.where(valid, position, 0)
        q = q_desc.gather(batch * q_rb + safe_pos * q_rs + head * q_rh, 0)
        lists = (batch * blocks + block) * width
        count = tl.load(counts_ptr + batch * blocks + block)
        stat = batch * stride_lb + position.to(tl.int64) * stride_ls + head
        if BACKWARD:
            do = do_desc.gather(batch * o_rb + safe_pos * o_rs + head * o_rh, 0)
            lse = tl.load(lse_ptr + stat, mask=valid, other=float("inf"))
            delta = tl.load(delta_ptr + stat, mask=valid, other=0.0)
            live = lse != float("inf")
            lse = tl.where(live, lse, 0.0)
            acc = tl.zeros([QB * HEADS, D], tl.float32)
        else:
            m = tl.full([QB * HEADS], float("-inf"), tl.float32)
            denom = tl.zeros([QB * HEADS], tl.float32)
            acc = tl.zeros([QB * HEADS, D], tl.float32)
        for start in tl.range(
            0, count, BN, num_stages=STAGES, warp_specialize=WARP_SPECIALIZE
        ):
            cols = start + tl.arange(0, BN)
            inside = cols < count
            kid = tl.load(keys_ptr + lists + cols, mask=inside, other=0)
            bits = tl.load(masks_ptr + lists + cols, mask=inside, other=0)
            k = k_desc.gather(batch * k_rb + kid * k_rs + kv_head * k_rh, 0)
            v = v_desc.gather(batch * v_rb + kid * v_rs + kv_head * v_rh, 0)
            s = tl.dot(q, tl.trans(k)) * scale_log2
            chosen = ((bits[None, :] >> q_in_block[:, None]) & 1) != 0
            if BACKWARD:
                chosen = chosen & live[:, None]
                p = tl.where(chosen, tl.exp2(s - lse[:, None]), 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                acc += tl.dot(ds.to(k.dtype), k)
            else:
                s = tl.where(chosen, s, float("-inf"))
                m_new = tl.maximum(m, tl.max(s, 1))
                m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
                p = tl.exp2(s - m_safe[:, None])
                alpha = tl.exp2(m - m_safe)
                denom = denom * alpha + tl.sum(p, 1)
                acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
                m = m_new
        dims = tl.arange(0, D)
        offset = (
            batch * stride_ob
            + position[:, None] * stride_os
            + head[:, None] * stride_oh
            + dims[None, :]
        )
        if BACKWARD:
            tl.store(
                dq_ptr + offset,
                (acc * scale).to(dq_ptr.dtype.element_ty),
                mask=valid[:, None],
            )
        else:
            out = acc / tl.where(denom > 0, denom, 1.0)[:, None]
            tl.store(
                o_ptr + offset, out.to(o_ptr.dtype.element_ty), mask=valid[:, None]
            )
            m_safe = tl.where(m == float("-inf"), 0.0, m)
            lse_out = tl.where(
                denom > 0,
                m_safe + tl.log2(tl.where(denom > 0, denom, 1.0)),
                float("inf"),
            )
            tl.store(lse_ptr + stat, lse_out, mask=valid)


def _query_tma(
    query,
    key,
    value,
    grad_out,
    out,
    lse,
    delta,
    blocks,
    scale,
    *,
    backward,
    key_tile,
    num_warps,
    num_stages,
    warp_specialize,
):
    from triton.tools.tensor_descriptor import TensorDescriptor

    batch, length, heads, dim = query.shape
    kv_heads = key.shape[2]
    group = heads // kv_heads
    descs, rows = [], []
    for t in (query, key, value, grad_out):
        flat, row_strides = _row_view(t, dim)
        descs.append(TensorDescriptor(flat, list(flat.shape), [dim, 1], [1, dim]))
        rows.append(row_strides)
    target = torch.empty_like(query) if backward else out
    nb = blocks["counts"].shape[1]
    width = blocks["keys"].shape[-1]
    _query_tma_kernel[(nb, kv_heads * batch)](
        *descs,
        out,
        lse,
        delta,
        target,
        blocks["keys"],
        blocks["masks"],
        blocks["counts"],
        scale,
        scale * LOG2E,
        length,
        width,
        nb,
        kv_heads,
        *rows[0],
        *rows[1],
        *rows[2],
        *rows[3],
        target.stride(1),
        target.stride(2),
        target.stride(0),
        lse.stride(0),
        lse.stride(1),
        HEADS=group,
        QB=blocks["queries"],
        D=dim,
        BN=key_tile,
        BACKWARD=backward,
        WARP_SPECIALIZE=warp_specialize,
        STAGES=num_stages,
        num_warps=num_warps,
    )
    return target


def forward_tma(
    query,
    key,
    value,
    blocks,
    scale,
    *,
    key_tile=32,
    num_warps=4,
    num_stages=3,
    warp_specialize=True,
):
    """:func:`forward` with TMA gathers and a warp-specialized pipeline."""
    out = torch.empty_like(query)
    batch, length, heads, _ = query.shape
    lse = torch.empty(batch, length, heads, device=query.device, dtype=torch.float32)
    _query_tma(
        query,
        key,
        value,
        query,
        out,
        lse,
        lse,
        blocks,
        scale,
        backward=False,
        key_tile=key_tile,
        num_warps=num_warps,
        num_stages=num_stages,
        warp_specialize=warp_specialize,
    )
    return out, lse


def query_grad_tma(
    grad_out,
    query,
    key,
    value,
    lse,
    delta,
    blocks,
    scale,
    *,
    key_tile=32,
    num_warps=4,
    num_stages=2,
    warp_specialize=True,
):
    """The query gradient with TMA gathers and a warp-specialized pipeline."""
    return _query_tma(
        query,
        key,
        value,
        grad_out,
        grad_out,
        lse,
        delta,
        blocks,
        scale,
        backward=True,
        key_tile=key_tile,
        num_warps=num_warps,
        num_stages=num_stages,
        warp_specialize=warp_specialize,
    )

# ruff: noqa: E501
# Both kernels are adapted from OpenPipe/ART (Apache License 2.0); see
# gleipnir.kernels.tilelang_qsa for the source, commit and vendored original.
"""Sparse grouped-query attention with a TokenGate bias on the logits.

Query ``i`` of head ``h`` sees key ``j`` at ``q_i.k_j scale + gain[h] score[j]``.
The ungated kernel starts each logit at zero (or minus infinity) and adds
``q.k``; this one starts it at the bias, so the head width, and with it the
kernel's tiling, stays 256. Carrying the bias in extra head channels instead
(:func:`gleipnir.training.token_gate.gate_channels`) made it 288 and cost 2.5x.
The backward adds the gradients of the gains and the scores.
"""

# No `from __future__ import annotations`: TileLang reads the annotations.
from typing import Any

import torch

from gleipnir.kernels import tilelang_qsa as base

T = base.T
tilelang = base.tilelang
_LOG2_E, _LN_2 = base._LOG2_E, base._LN_2
_GROUP_BLOCK = base._GROUP_BLOCK
_FWD_BLOCK_I, _BWD_BLOCK_I = base._FWD_BLOCK_I, base._BWD_BLOCK_I
_OPT_DKV_SPLITS = 1
QBLOCK_MIN_TOKENS = 4096  # longer calls run on the query-blocked kernel
_KERNELS: dict[str, tuple[Any, Any]] = {}


def build_forward(target: Any):
    @tilelang.jit(
        target=target,
        out_idx=[-2, -1],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def gated_forward(
        group_heads,
        head_dim,
        topk,
        scale,
        block_i=_FWD_BLOCK_I,
        num_stages=1,
        threads=128,
    ):
        assert topk % block_i == 0
        assert group_heads % _GROUP_BLOCK == 0
        batch = T.dynamic("batch")
        q_tokens = T.dynamic("q_tokens")
        kv_tokens = T.dynamic("kv_tokens")
        kv_heads = T.dynamic("kv_heads")
        scale_log2 = scale * _LOG2_E

        @T.prim_func
        def main(
            Q: T.Tensor([batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16),
            K: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),
            V: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),
            Indices: T.Tensor([batch, q_tokens, topk], T.int32),
            RowBlocks: T.Tensor([batch, q_tokens], T.int32),
            Gain: T.Tensor([kv_heads, group_heads], T.float32),
            KeyScore: T.Tensor([batch, kv_tokens], T.float32),
            Output: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),
            Lse: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),
        ):
            with T.Kernel(q_tokens, kv_heads, batch, threads=threads) as (
                q_i,
                kv_h,
                b_i,
            ):
                q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                v_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                scores_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                out_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                gain_shared = T.alloc_shared([group_heads], T.float32)
                valid = T.alloc_fragment([block_i], "bool")
                key_score = T.alloc_fragment([block_i], T.float32)
                scores = T.alloc_fragment([group_heads, block_i], T.float32)
                output = T.alloc_fragment([group_heads, head_dim], T.float32)
                row_sum = T.alloc_fragment([group_heads], T.float32)
                block_sum = T.alloc_fragment([group_heads], T.float32)
                row_max = T.alloc_fragment([group_heads], T.float32)
                previous_max = T.alloc_fragment([group_heads], T.float32)
                alpha = T.alloc_fragment([group_heads], T.float32)

                T.copy(Q[b_i, q_i, kv_h, :, :], q_shared)
                T.copy(Gain[kv_h, :], gain_shared)
                T.fill(output, 0)
                T.fill(row_sum, 0)
                T.fill(row_max, -(2**30))

                for block in T.Pipelined(RowBlocks[b_i, q_i], num_stages=num_stages):
                    for i in T.Parallel(block_i):
                        index = Indices[b_i, q_i, block * block_i + i]
                        valid[i] = (index >= 0) & (index < kv_tokens - 1)
                        key_score[i] = KeyScore[b_i, index] / scale
                    for i, d in T.Parallel(block_i, head_dim):
                        idx = Indices[b_i, q_i, block * block_i + i]
                        k_shared[i, d] = K[b_i, idx, kv_h, d]
                        v_shared[i, d] = V[b_i, idx, kv_h, d]
                    for h, i in T.Parallel(group_heads, block_i):
                        scores[h, i] = T.if_then_else(
                            valid[i],
                            gain_shared[h] * key_score[i],
                            -T.infinity(T.float32),
                        )
                    T.gemm(
                        q_shared,
                        k_shared,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                    T.copy(row_max, previous_max)
                    T.reduce_max(scores, row_max, dim=1, clear=False)
                    for h in T.Parallel(group_heads):
                        row_max[h] = T.max(row_max[h], previous_max[h])
                        alpha[h] = T.exp2((previous_max[h] - row_max[h]) * scale_log2)
                    for h, i in T.Parallel(group_heads, block_i):
                        scores[h, i] = T.if_then_else(
                            valid[i],
                            T.exp2((scores[h, i] - row_max[h]) * scale_log2),
                            0,
                        )
                    T.reduce_sum(scores, block_sum, dim=1)
                    for h in T.Parallel(group_heads):
                        row_sum[h] = row_sum[h] * alpha[h] + block_sum[h]
                    for h, d in T.Parallel(group_heads, head_dim):
                        output[h, d] *= alpha[h]
                    T.copy(scores, scores_shared)
                    T.gemm(
                        scores_shared,
                        v_shared,
                        output,
                        policy=T.GemmWarpPolicy.FullRow,
                    )

                for h, d in T.Parallel(group_heads, head_dim):
                    output[h, d] = T.if_then_else(
                        row_sum[h] > 0,
                        output[h, d] / T.max(row_sum[h], 1e-20),
                        0,
                    )
                for h in T.Parallel(group_heads):
                    row_sum[h] = T.if_then_else(
                        row_sum[h] > 0,
                        (T.log2(row_sum[h]) + row_max[h] * scale_log2) * _LN_2,
                        -T.infinity(T.float32),
                    )
                T.copy(output, out_shared)
                T.copy(out_shared, Output[b_i, q_i, kv_h, :, :])
                T.copy(row_sum, Lse[b_i, q_i, kv_h, :])

        return main

    return gated_forward


def build_backward(target: Any):
    @tilelang.jit(
        target=target,
        out_idx=[-5],
        pass_configs={
            tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
            tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        },
    )
    def gated_backward(
        group_heads,
        head_dim,
        topk,
        scale,
        dkv_splits=_OPT_DKV_SPLITS,
        block_i=_BWD_BLOCK_I,
        num_stages=1,
        threads=128,
    ):
        assert topk % block_i == 0
        assert group_heads % _GROUP_BLOCK == 0
        batch = T.dynamic("batch")
        q_tokens = T.dynamic("q_tokens")
        kv_tokens = T.dynamic("kv_tokens")
        kv_heads = T.dynamic("kv_heads")
        split_store = 4

        @T.prim_func
        def main(
            Q: T.Tensor([batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16),
            K: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),
            V: T.Tensor([batch, kv_tokens, kv_heads, head_dim], T.bfloat16),
            GradOutput: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),
            Indices: T.Tensor([batch, q_tokens, topk], T.int32),
            RowBlocks: T.Tensor([batch, q_tokens], T.int32),
            Lse: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),
            Delta: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),
            Gain: T.Tensor([kv_heads, group_heads], T.float32),
            KeyScore: T.Tensor([batch, kv_tokens], T.float32),
            GradQ: T.Tensor(
                [batch, q_tokens, kv_heads, group_heads, head_dim], T.bfloat16
            ),
            GradK: T.Tensor(
                [batch, dkv_splits, kv_tokens, kv_heads, head_dim], T.float32
            ),
            GradV: T.Tensor(
                [batch, dkv_splits, kv_tokens, kv_heads, head_dim], T.float32
            ),
            GradScore: T.Tensor([batch, kv_tokens], T.float32),
            GradGain: T.Tensor([batch, q_tokens, kv_heads, group_heads], T.float32),
        ):
            with T.Kernel(q_tokens, kv_heads, batch, threads=threads) as (
                q_i,
                kv_h,
                b_i,
            ):
                q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                k_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                v_shared = T.alloc_shared([block_i, head_dim], T.bfloat16)
                grad_out_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                prob_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                grad_scores_shared = T.alloc_shared([group_heads, block_i], T.bfloat16)
                grad_q_shared = T.alloc_shared([group_heads, head_dim], T.bfloat16)
                grad_kv_shared = T.alloc_shared(
                    [block_i // split_store, head_dim], T.float32
                )
                lse_shared = T.alloc_shared([group_heads], T.float32)
                delta_shared = T.alloc_shared([group_heads], T.float32)

                gain_shared = T.alloc_shared([group_heads], T.float32)
                grad_gain_shared = T.alloc_shared([group_heads, block_i], T.float32)

                valid = T.alloc_fragment([block_i], "bool")
                key_score = T.alloc_fragment([block_i], T.float32)
                weighted = T.alloc_fragment([group_heads, block_i], T.float32)
                grad_score = T.alloc_fragment([block_i], T.float32)
                grad_gain = T.alloc_fragment([group_heads, block_i], T.float32)
                gain_sum = T.alloc_fragment([group_heads], T.float32)
                probabilities = T.alloc_fragment([group_heads, block_i], T.float32)
                grad_probabilities = T.alloc_fragment([group_heads, block_i], T.float32)
                grad_q = T.alloc_fragment([group_heads, head_dim], T.float32)
                grad_kv = T.alloc_fragment([block_i, head_dim], T.float32)

                T.copy(Q[b_i, q_i, kv_h, :, :], q_shared)
                T.copy(GradOutput[b_i, q_i, kv_h, :, :], grad_out_shared)
                T.copy(Lse[b_i, q_i, kv_h, :], lse_shared)
                T.copy(Delta[b_i, q_i, kv_h, :], delta_shared)
                T.copy(Gain[kv_h, :], gain_shared)
                T.clear(grad_q)
                T.clear(grad_gain)

                for block in T.Pipelined(RowBlocks[b_i, q_i], num_stages=num_stages):
                    for i in T.Parallel(block_i):
                        index = Indices[b_i, q_i, block * block_i + i]
                        valid[i] = (index >= 0) & (index < kv_tokens - 1)
                        key_score[i] = KeyScore[b_i, index] / scale
                    for i, d in T.Parallel(block_i, head_dim):
                        idx = Indices[b_i, q_i, block * block_i + i]
                        k_shared[i, d] = K[b_i, idx, kv_h, d]
                        v_shared[i, d] = V[b_i, idx, kv_h, d]
                    for h, i in T.Parallel(group_heads, block_i):
                        probabilities[h, i] = T.if_then_else(
                            valid[i],
                            gain_shared[h] * key_score[i],
                            -T.infinity(T.float32),
                        )
                    T.gemm(
                        q_shared,
                        k_shared,
                        probabilities,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    for h, i in T.Parallel(group_heads, block_i):
                        probabilities[h, i] = T.if_then_else(
                            valid[i] & (lse_shared[h] > -1e30),
                            T.exp2(
                                (probabilities[h, i] * scale - lse_shared[h]) * _LOG2_E
                            ),
                            0,
                        )
                    T.copy(probabilities, prob_shared)
                    T.gemm(
                        grad_out_shared,
                        v_shared,
                        grad_probabilities,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    for h, i in T.Parallel(group_heads, block_i):
                        grad_probabilities[h, i] = (
                            probabilities[h, i]
                            * (grad_probabilities[h, i] - delta_shared[h])
                            * scale
                        )
                    T.copy(grad_probabilities, grad_scores_shared)
                    # The bias gain[h] * score[key] / scale: its two gradients.
                    for h, i in T.Parallel(group_heads, block_i):
                        weighted[h, i] = grad_probabilities[h, i] * gain_shared[h]
                        grad_gain[h, i] += grad_probabilities[h, i] * key_score[i]
                    T.reduce_sum(weighted, grad_score, dim=0)
                    for i in T.Parallel(block_i):
                        idx = Indices[b_i, q_i, block * block_i + i]
                        if (idx >= 0) & (idx < kv_tokens - 1):
                            T.atomic_add(GradScore[b_i, idx], grad_score[i] / scale)

                    # dQ += dS @ K
                    T.gemm(
                        grad_scores_shared,
                        k_shared,
                        grad_q,
                        policy=T.GemmWarpPolicy.FullCol,
                    )
                    # dK = dS^T @ Q -> scatter immediately before reusing `grad_kv` for dV
                    T.gemm(
                        grad_scores_shared,
                        q_shared,
                        grad_kv,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    for split in range(split_store):
                        for i, d in T.Parallel(block_i, head_dim):
                            if i < block_i // split_store:
                                grad_kv_shared[i, d] = grad_kv[
                                    i + split * (block_i // split_store), d
                                ]
                        for i, d in T.Parallel(block_i // split_store, head_dim):
                            source = i + split * (block_i // split_store)
                            idx = Indices[b_i, q_i, block * block_i + source]
                            if (idx >= 0) & (idx < kv_tokens - 1):
                                T.atomic_add(
                                    GradK[b_i, q_i % dkv_splits, idx, kv_h, d],
                                    grad_kv_shared[i, d],
                                )
                    # dV = P^T @ dO reusing `grad_kv` fragment
                    T.gemm(
                        prob_shared,
                        grad_out_shared,
                        grad_kv,
                        transpose_A=True,
                        policy=T.GemmWarpPolicy.FullCol,
                        clear_accum=True,
                    )
                    for split in range(split_store):
                        for i, d in T.Parallel(block_i, head_dim):
                            if i < block_i // split_store:
                                grad_kv_shared[i, d] = grad_kv[
                                    i + split * (block_i // split_store), d
                                ]
                        for i, d in T.Parallel(block_i // split_store, head_dim):
                            source = i + split * (block_i // split_store)
                            idx = Indices[b_i, q_i, block * block_i + source]
                            if (idx >= 0) & (idx < kv_tokens - 1):
                                T.atomic_add(
                                    GradV[b_i, q_i % dkv_splits, idx, kv_h, d],
                                    grad_kv_shared[i, d],
                                )

                T.copy(grad_gain, grad_gain_shared)
                for h in T.Parallel(group_heads):
                    gain_sum[h] = 0
                    for i in range(block_i):
                        gain_sum[h] += grad_gain_shared[h, i]
                T.copy(gain_sum, GradGain[b_i, q_i, kv_h, :])
                T.copy(grad_q, grad_q_shared)
                T.copy(grad_q_shared, GradQ[b_i, q_i, kv_h, :, :])

        return main

    return gated_backward


def _kernels(device: torch.device) -> tuple[Any, Any]:
    target = base._tilelang_target(device)
    if (key := repr(target)) not in _KERNELS:
        with base._preserve_env():
            _KERNELS[key] = (build_forward(target), build_backward(target))
    return _KERNELS[key]


def _with_sentinel(x: torch.Tensor) -> torch.Tensor:
    """One zero row after the last key, where unused index slots point."""
    return torch.cat((x, x.new_zeros(x.shape[0], 1, *x.shape[2:])), 1).contiguous()


class _GatedAttention(torch.autograd.Function):
    """``q [B, S, H, D]``, ``k/v [B, S, KV, D]``, ``gain [H]``, ``scores [B, S]``."""

    @staticmethod
    def forward(ctx: Any, q, k, v, indices, scale, gain, scores):  # type: ignore[override]
        batch, queries, heads, dim = q.shape
        keys, groups = k.shape[1:3]
        shape = (batch, queries, groups, heads // groups)
        q_pad, group = base._pad_group_heads(q.view(*shape, dim))
        gain_pad = gain.new_zeros(groups, q_pad.shape[-2])
        gain_pad[:, :group] = gain.view(groups, group)
        safe = base._prepare_indices(indices, kv_len=keys)
        blocks = base._compute_row_blocks(safe, kv_len=keys, block_i=_FWD_BLOCK_I)
        inputs = (q_pad, _with_sentinel(k), _with_sentinel(v), safe)
        gate = (gain_pad, _with_sentinel(scores))
        with base._preserve_env():
            kernel = _kernels(q.device)[0](q_pad.shape[-2], dim, safe.shape[-1], scale)
            out, lse = kernel(*inputs, blocks, *gate)
        out = out[..., :group, :].reshape(q.shape).contiguous()
        ctx.save_for_backward(q, k, v, safe, out, lse, *gate)
        ctx.scale, ctx.group, ctx.gain_shape = scale, group, gain.shape
        return out

    @staticmethod
    def backward(ctx: Any, d_out):  # type: ignore[override]
        q, k, v, safe, out, lse, gain, scores = ctx.saved_tensors
        batch, queries, _, dim = q.shape
        keys, groups = k.shape[1:3]
        shape = (batch, queries, groups, ctx.group, dim)
        q_pad, _ = base._pad_group_heads(q.view(shape))
        d_pad, _ = base._pad_group_heads(d_out.contiguous().view(shape))
        delta = torch.zeros_like(lse)
        delta[..., : ctx.group] = (out.float() * d_out.float()).sum(-1).view(shape[:-1])
        blocks = base._compute_row_blocks(safe, kv_len=keys, block_i=_BWD_BLOCK_I)
        d_k, d_v = (
            torch.zeros(batch, 1, keys + 1, groups, dim, device=q.device)
            for _ in range(2)
        )
        d_scores = torch.zeros_like(scores)
        d_gain = torch.empty_like(lse)
        with base._preserve_env():
            kernel = _kernels(q.device)[1](
                q_pad.shape[-2], dim, safe.shape[-1], ctx.scale
            )
            d_q = kernel(
                q_pad,
                _with_sentinel(k),
                _with_sentinel(v),
                d_pad,
                safe,
                blocks,
                lse,
                delta,
                gain,
                scores,
                d_k,
                d_v,
                d_scores,
                d_gain,
            )
        return (
            d_q[..., : ctx.group, :].reshape(q.shape).contiguous(),
            d_k[:, 0, :-1].to(k.dtype),
            d_v[:, 0, :-1].to(v.dtype),
            None,
            None,
            d_gain[..., : ctx.group].sum((0, 1)).reshape(ctx.gain_shape),
            d_scores[:, :-1],
        )


@torch.compiler.disable
def gated_qsa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    gain: torch.Tensor,
    scores: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """The GPU kernel for ``gated_attention``, with the interface of
    :func:`gleipnir.training.token_gate.reference_gated_attention`."""
    with torch.autocast(query.device.type, enabled=False):
        query = (query.float() * temperature[None, ..., None]).to(query.dtype)
        # A common shift changes no attention weight; see `gate_channels`.
        centred = (scores - scores.detach().max()).float()[None]
        moved = [x.transpose(1, 2).contiguous() for x in (query, key, value)]
        if key.shape[-2] >= QBLOCK_MIN_TOKENS:
            from gleipnir.kernels.qsa_qblock import portable_qblock_qsa

            gate = (gain.float(), centred)
            return portable_qblock_qsa(*moved, indices, float(scale), gate=gate)
        return _GatedAttention.apply(
            *moved, indices, float(scale), gain.float(), centred
        )

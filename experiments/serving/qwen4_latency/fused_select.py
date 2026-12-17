"""Long-context QSA prefill block selection without a full logits matrix
(``GLEIPNIR_FUSED_INDEXER=1``; installed by the ``fused_indexer_select``
patch).

The stock path writes an FP32 score for every (query, compressed block) pair,
then runs a top-k and our canonical tie settling over it: at 1M tokens about
4 s of the prompt's 11 s. Here, for wide rows:

1. ``group_max``: the stock logits kernel's arithmetic, tile for tile, but it
   stores only the maximum of each group of ``GROUP`` blocks (16x fewer
   stores).
2. vLLM's gvr_2 top-k picks the 512 groups with the highest maxima; ``T``,
   the smallest of their maxima, is at most the row's true 512th score ``S``.
3. ``prepare``, ``score_chosen``, ``select``: per row, recompute the scores
   of the chosen groups' blocks (every block scoring above ``T`` is in one of
   them) and select exactly:
   all scores above ``S``, ties at ``S`` to the earliest blocks, indices
   ascending, ``-1`` padding (canonical_topk's answer). Ties at ``S`` can lie
   outside the chosen groups only when ``S == T`` and another group's maximum
   equals ``T``; then that row scans every such group in order.

The answer equals the canonical selection over the stock logits bitwise as
long as both kernels compute each score with the stock arithmetic
(``bench_fused.py`` checks this on the GPU).
"""

from __future__ import annotations

import os
from typing import Any

GROUP = 16  # blocks per group maximum
MIN_WIDTH = int(os.environ.get("GLEIPNIR_FUSED_MIN_WIDTH", 16384))  # blocks
BUDGET_BYTES = 512 << 20  # scratch per chunk, as the stock logits budget
RESCORE_KEYS = 128  # blocks per rescoring step (8 groups)
SELECT_WARPS = 8

_KERNELS: Any = None


def select_prefill(stock_fn: Any) -> Any:
    """``stock_fn`` (vLLM's ``qsa_select_paged_prefill``) with the fused path
    for wide rows when ``GLEIPNIR_FUSED_INDEXER=1``."""
    if os.environ.get("GLEIPNIR_FUSED_INDEXER") != "1":
        return stock_fn

    def run(*args: Any, **kwargs: Any) -> None:
        if not fused_prefill(*args, **kwargs):
            stock_fn(*args, **kwargs)

    return run


def fused_prefill(
    q: Any,
    k_cache: Any,
    page_table: Any,
    query_start_loc: Any,
    visible_blocks: Any,
    token_topk: int,
    compress_ratio: int,
    max_query_len: int,
    block_indices: Any,
    max_seq_len: int,
    topk_backend: str = "auto",
) -> bool:
    """Fill ``block_indices`` as the stock function plus canonical settling
    would; False (nothing done) where the fused path does not apply."""
    import torch
    import triton
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as stock

    global _KERNELS
    keep = token_topk // compress_ratio
    num_columns = page_table.shape[1] * k_cache.shape[1]
    width = stock.qsa_prefill_logits_width(max_seq_len, compress_ratio, num_columns)
    groups = triton.cdiv(triton.cdiv(width, GROUP), 64) * 64
    rows = q.shape[0]
    starts = getattr(stock, "_gvr2_prefill_zero_starts", None)
    if (
        width < MIN_WIDTH
        or rows == 0
        or q.dtype != torch.float8_e4m3fn
        or k_cache.dtype != torch.float8_e4m3fn
        or q.shape[1] != 4
        or q.shape[2] != 128
        or keep != 512
        or k_cache.shape[1] % GROUP
        or starts is None
        or starts.numel() < rows
        or not stock.use_gvr2_topk(topk_backend, keep, groups)
    ):
        return False
    if _KERNELS is None:
        _KERNELS = _kernels()
    group_max, prepare, score_chosen, select = _KERNELS

    base = query_start_loc[:1]
    ends = (query_start_loc[1:] - base).contiguous()
    row_ids = torch.arange(rows, device=q.device, dtype=ends.dtype)
    row_request = torch.searchsorted(ends, row_ids, right=True).to(torch.int32)
    per_row = groups * 4 + keep * GROUP * 4 + keep * 4
    chunk = max(1, min(rows, BUDGET_BYTES // per_row))
    gmax = torch.empty(chunk * groups, dtype=torch.float32, device=q.device)
    chosen = torch.empty(chunk * keep, dtype=torch.int32, device=q.device)
    cand = torch.empty(chunk * keep * GROUP, dtype=torch.float32, device=q.device)
    bound = torch.empty(chunk, dtype=torch.float32, device=q.device)
    lengths = torch.div(visible_blocks + (GROUP - 1), GROUP, rounding_mode="floor")
    lengths = lengths.to(torch.int32)
    tile_r, block_n, k_tiles = 32, 64, 16  # the stock kernel's FP8 tile
    for start in range(0, rows, chunk):
        n = min(chunk, rows - start)
        g = gmax[: n * groups].view(n, groups)
        sel = chosen[: n * keep].view(n, keep)
        c = cand[: n * keep * GROUP].view(n, keep * GROUP)
        grid = (
            page_table.shape[0],
            triton.cdiv(min(n, max_query_len), tile_r),
            triton.cdiv(width, block_n * k_tiles),
        )
        group_max[grid](
            q, k_cache, page_table, query_start_loc, visible_blocks, g,
            *q.stride()[:-1], *k_cache.stride()[:2], *page_table.stride()[:-1],
            g.stride(0), n, start, page_table.shape[1],
            PAGE_SIZE=k_cache.shape[1], NUM_HEADS=4, HEAD_DIM=128,
            TILE_R=tile_r, BLOCK_N=block_n, K_TILES=k_tiles, STAGES=2,
            GROUP=GROUP, num_warps=8,
        )  # fmt: skip
        stock._gvr2_topk(g, lengths[start : start + n], keep, sel, True)
        out = block_indices[start : start + n]
        prepare[(n,)](g, sel, bound, g.stride(0), sel.stride(0), KEEP=keep, num_warps=4)
        steps = keep * GROUP // RESCORE_KEYS
        score_chosen[(n, steps)](
            q, k_cache, page_table, row_request, visible_blocks, sel, c,
            *q.stride()[:-1], *k_cache.stride()[:2], *page_table.stride()[:-1],
            sel.stride(0), c.stride(0), start, page_table.shape[1],
            PAGE_SIZE=k_cache.shape[1], NUM_HEADS=4, HEAD_DIM=128, GROUP=GROUP,
            KEYS=RESCORE_KEYS, num_warps=4,
        )  # fmt: skip
        out = block_indices[start : start + n]
        select[(n,)](
            q, k_cache, page_table, row_request, visible_blocks, g, sel, c,
            bound, out, *q.stride()[:-1], *k_cache.stride()[:2],
            *page_table.stride()[:-1], g.stride(0), sel.stride(0), c.stride(0),
            out.stride(0), start, page_table.shape[1],
            PAGE_SIZE=k_cache.shape[1], NUM_HEADS=4, HEAD_DIM=128, GROUP=GROUP,
            KEEP=keep, KEYS=RESCORE_KEYS, num_warps=SELECT_WARPS,
        )  # fmt: skip
    return True


def _kernels() -> Any:
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["num_rows", "query_offset"])
    def group_max(
        q_ptr, k_cache_ptr, page_table_ptr, query_start_loc_ptr,
        visible_blocks_ptr, gmax_ptr, stride_q_row, stride_q_head,
        stride_cache_block, stride_cache_token, stride_table_req, stride_gmax,
        num_rows, query_offset, page_table_width,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        TILE_R: tl.constexpr, BLOCK_N: tl.constexpr, K_TILES: tl.constexpr,
        STAGES: tl.constexpr, GROUP: tl.constexpr,
    ):  # fmt: skip
        # Lines up to the score are vLLM's _qsa_mqa_paged_prefill_kernel.
        num_columns = page_table_width * PAGE_SIZE
        NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
        BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
        request = tl.program_id(0)
        query_base = tl.load(query_start_loc_ptr)
        query_end = query_offset + num_rows
        request_start = tl.maximum(
            tl.load(query_start_loc_ptr + request) - query_base, query_offset
        )
        request_end = tl.minimum(
            tl.load(query_start_loc_ptr + request + 1) - query_base, query_end
        )
        absolute_row_start = request_start + tl.program_id(1) * TILE_R
        if absolute_row_start >= request_end:
            return
        lanes = tl.arange(0, TILE_R)
        absolute_rows = absolute_row_start + lanes
        rows = absolute_rows - query_offset
        valid_rows = absolute_rows < request_end
        visible = tl.load(visible_blocks_ptr + absolute_rows, mask=valid_rows, other=0)
        max_visible = tl.max(visible, axis=0)
        k_tile_start = tl.program_id(2) * K_TILES
        if k_tile_start * BLOCK_N >= max_visible:
            return
        k_tile_end = tl.minimum(k_tile_start + K_TILES, tl.cdiv(max_visible, BLOCK_N))
        k_tile_end = tl.minimum(k_tile_end, tl.cdiv(num_columns, BLOCK_N))
        dims = tl.arange(0, BLOCK_D)
        m = tl.arange(0, TILE_R * NUM_HEADS_PADDED)
        q_row_offsets = m // NUM_HEADS_PADDED
        q_rows = absolute_row_start + q_row_offsets
        heads = m % NUM_HEADS_PADDED
        query = tl.load(
            q_ptr + q_rows[None, :] * stride_q_row + heads[None, :] * stride_q_head
            + dims[:, None],
            mask=(heads[None, :] < NUM_HEADS)
            & (absolute_row_start + q_row_offsets[None, :] < request_end)
            & (dims[:, None] < HEAD_DIM),
            other=0.0,
        )  # fmt: skip
        column_offsets = tl.arange(0, BLOCK_N)
        group_offsets = tl.arange(0, BLOCK_N // GROUP)
        for tile in tl.range(k_tile_start, k_tile_end, num_stages=STAGES):
            columns = tile * BLOCK_N + column_offsets
            live = columns < max_visible
            logical_page = tl.minimum(columns // PAGE_SIZE, page_table_width - 1)
            page_offset = columns % PAGE_SIZE
            physical_page = tl.load(
                page_table_ptr + request * stride_table_req + logical_page,
                mask=live,
                other=0,
            )
            keys = tl.load(
                k_cache_ptr
                + physical_page[:, None].to(tl.int64) * stride_cache_block
                + page_offset[:, None] * stride_cache_token
                + dims[None, :],
                mask=live[:, None] & (dims[None, :] < HEAD_DIM),
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(keys, query, out_dtype=tl.float32)
            scores = tl.reshape(scores, (BLOCK_N, TILE_R, NUM_HEADS_PADDED))
            score = tl.sum(tl.maximum(scores, 0.0), axis=2)
            inside = (
                valid_rows[None, :]
                & (columns[:, None] < visible[None, :])
                & (columns[:, None] < num_columns)
            )
            score = tl.where(inside, score, -1.0)
            best = tl.max(tl.reshape(score, (BLOCK_N // GROUP, GROUP, TILE_R)), axis=1)
            group = tile * (BLOCK_N // GROUP) + group_offsets
            tl.store(
                gmax_ptr + rows[None, :].to(tl.int64) * stride_gmax + group[:, None],
                best,
                mask=valid_rows[None, :] & (group[:, None] * GROUP < visible[None, :]),
            )

    @triton.jit
    def scores_of(
        q_ptr, k_cache_ptr, page_table_ptr, request, row, blocks, live,
        stride_q_row, stride_q_head, stride_cache_block, stride_cache_token,
        stride_table_req, page_table_width,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        KEYS: tl.constexpr,
    ):  # fmt: skip
        """The stock score of ``blocks`` for one query row: the same dot
        (FP8 in, FP32 out, reduction over HEAD_DIM) and head sum, with the
        row's heads repeated across the 16 columns the dot needs."""
        dims = tl.arange(0, HEAD_DIM)
        m = tl.arange(0, 16)
        query = tl.load(
            q_ptr + row.to(tl.int64) * stride_q_row
            + (m[None, :] % NUM_HEADS) * stride_q_head + dims[:, None]
        )  # fmt: skip
        page = tl.load(
            page_table_ptr + request * stride_table_req
            + tl.minimum(blocks // PAGE_SIZE, page_table_width - 1),
            mask=live,
            other=0,
        )  # fmt: skip
        keys = tl.load(
            k_cache_ptr + page[:, None].to(tl.int64) * stride_cache_block
            + (blocks % PAGE_SIZE)[:, None] * stride_cache_token + dims[None, :],
            mask=live[:, None],
            other=0.0,
        )  # fmt: skip
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.reshape(scores, (KEYS, 16 // NUM_HEADS, NUM_HEADS))
        score = tl.max(tl.sum(tl.maximum(scores, 0.0), axis=2), axis=1)
        return tl.where(live, score, -1.0)

    @triton.jit
    def prepare(
        gmax_ptr, sel_ptr, bound_ptr, stride_gmax, stride_sel, KEEP: tl.constexpr
    ):
        """T (-2 when fewer than KEEP groups are visible), and the chosen
        groups ascending with padding last, over gvr_2's output."""
        local = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, KEEP)
        sel = tl.load(sel_ptr + local * stride_sel + k)
        chosen = sel >= 0
        full = tl.sum(chosen.to(tl.int32), 0) == KEEP
        maxima = tl.load(
            gmax_ptr + local * stride_gmax + tl.where(chosen, sel, 0),
            mask=chosen,
            other=float("inf"),
        )
        tl.store(bound_ptr + local, tl.where(full, tl.min(maxima, 0), -2.0))
        tl.store(
            sel_ptr + local * stride_sel + k,
            tl.sort(tl.where(chosen, sel, 2147483647), 0),
        )

    @triton.jit
    def score_chosen(
        q_ptr, k_cache_ptr, page_table_ptr, row_request_ptr, visible_blocks_ptr,
        sel_ptr, cand_ptr, stride_q_row, stride_q_head, stride_cache_block,
        stride_cache_token, stride_table_req, stride_sel, stride_cand,
        query_offset, page_table_width,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        GROUP: tl.constexpr, KEYS: tl.constexpr,
    ):  # fmt: skip
        """Scores of KEYS blocks of the chosen groups (block order) of one row."""
        local = tl.program_id(0)
        step = tl.program_id(1)
        row = query_offset + local
        request = tl.load(row_request_ptr + row)
        visible = tl.minimum(
            tl.load(visible_blocks_ptr + row), page_table_width * PAGE_SIZE
        )
        j = tl.arange(0, KEYS)
        sel_row = sel_ptr + local.to(tl.int64) * stride_sel
        group = tl.load(sel_row + step * (KEYS // GROUP) + j // GROUP)
        live = group != 2147483647
        blocks = tl.where(live, group, 0) * GROUP + j % GROUP
        live = live & (blocks < visible)
        score = scores_of(
            q_ptr, k_cache_ptr, page_table_ptr, request, row, blocks, live,
            stride_q_row, stride_q_head, stride_cache_block, stride_cache_token,
            stride_table_req, page_table_width, PAGE_SIZE, NUM_HEADS, HEAD_DIM,
            KEYS,
        )  # fmt: skip
        tl.store(cand_ptr + local.to(tl.int64) * stride_cand + step * KEYS + j, score)

    @triton.jit
    def select(
        q_ptr, k_cache_ptr, page_table_ptr, row_request_ptr, visible_blocks_ptr,
        gmax_ptr, sel_ptr, cand_ptr, bound_ptr, out_ptr, stride_q_row,
        stride_q_head, stride_cache_block, stride_cache_token, stride_table_req,
        stride_gmax, stride_sel, stride_cand, stride_out, query_offset,
        page_table_width,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        GROUP: tl.constexpr, KEEP: tl.constexpr, KEYS: tl.constexpr,
    ):  # fmt: skip
        local = tl.program_id(0)
        row = query_offset + local
        gmax_row = gmax_ptr + local.to(tl.int64) * stride_gmax
        sel_row = sel_ptr + local.to(tl.int64) * stride_sel
        cand_row = cand_ptr + local.to(tl.int64) * stride_cand
        out_row = out_ptr + local.to(tl.int64) * stride_out
        bound = tl.load(bound_ptr + local)
        k = tl.arange(0, KEEP)

        # The exact 512th score S: the largest bit pattern with at least KEEP
        # candidates at or above it (scores are >= 0, padding is -1).
        c = tl.arange(0, KEEP * GROUP)
        x = tl.load(cand_row + c)
        ok = x >= 0.0
        bits = tl.where(x == 0.0, 0, x.to(tl.int32, bitcast=True))
        bits = tl.where(ok, bits, -1)
        many = tl.sum(ok.to(tl.int32), 0) > KEEP
        kth = tl.sum(tl.zeros((1,), tl.int32), 0)
        for b in tl.static_range(30, -1, -1):
            trial = kth | (1 << b)
            enough = tl.sum((bits >= trial).to(tl.int32), 0) >= KEEP
            kth = tl.where(enough, trial, kth)
        above = bits > kth
        tie = bits == kth
        need = KEEP - tl.sum(above.to(tl.int32), 0)
        ranked = tl.cumsum(tie.to(tl.int32), 0) <= need
        pick = tl.where(many, above | (tie & ranked), ok)
        group_of = tl.load(sel_row + c // GROUP)
        block_of = tl.where(group_of != 2147483647, group_of, 0) * GROUP + c % GROUP
        count = tl.sum(pick.to(tl.int32), 0)
        slot = tl.cumsum(pick.to(tl.int32), 0) - 1
        tl.store(out_row + slot, block_of, mask=pick)
        tl.store(out_row + k, tl.full((KEEP,), -1, tl.int32), mask=k >= count)

        # Ties at S outside the chosen groups: only if S == T and some
        # unchosen group's maximum is T. Rescan every group whose maximum
        # is T, in block order, and redo the tie choice.
        s = kth.to(tl.float32, bitcast=True)
        if many & (s == bound):
            request = tl.load(row_request_ptr + row)
            visible = tl.minimum(
                tl.load(visible_blocks_ptr + row), page_table_width * PAGE_SIZE
            )
            sel = tl.load(sel_row + k)
            chosen = sel != 2147483647
            maxima = tl.load(
                gmax_row + tl.where(chosen, sel, 0), mask=chosen, other=-1.0
            )
            chosen_ties = tl.sum((maxima == bound).to(tl.int32), 0)
            num_groups = tl.cdiv(visible, GROUP)
            g = tl.arange(0, KEYS // GROUP)
            all_ties = chosen_ties * 0
            for first in range(0, num_groups, KEYS // GROUP):
                inside = first + g < num_groups
                value = tl.load(gmax_row + first + g, mask=inside, other=-1.0)
                all_ties += tl.sum((value == bound).to(tl.int32), 0)
            if all_ties > chosen_ties:
                n_above = tl.sum(above.to(tl.int32), 0)
                slot = tl.cumsum(above.to(tl.int32), 0) - 1
                tl.store(out_row + slot, block_of, mask=above)
                j = tl.arange(0, KEYS)
                taken = n_above * 0
                for first in range(0, num_groups, KEYS // GROUP):
                    inside = first + g < num_groups
                    value = tl.load(gmax_row + first + g, mask=inside, other=-1.0)
                    hits = tl.sum((value == bound).to(tl.int32), 0)
                    if (hits > 0) & (taken < need):
                        blocks = first * GROUP + j
                        live = blocks < visible
                        score = scores_of(
                            q_ptr, k_cache_ptr, page_table_ptr, request, row,
                            blocks, live, stride_q_row, stride_q_head,
                            stride_cache_block, stride_cache_token,
                            stride_table_req, page_table_width,
                            PAGE_SIZE, NUM_HEADS, HEAD_DIM, KEYS,
                        )  # fmt: skip
                        hit = live & (score == s)
                        rank = taken + tl.cumsum(hit.to(tl.int32), 0)
                        take = hit & (rank <= need)
                        tl.store(out_row + n_above + rank - 1, blocks, mask=take)
                        taken += tl.sum(take.to(tl.int32), 0)
                tl.debug_barrier()
                ordered = tl.sort(tl.load(out_row + k), 0)
                tl.store(out_row + k, ordered)

    return group_max, prepare, score_chosen, select

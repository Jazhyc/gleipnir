"""Block selection for long contexts that reads few scores back.

For each new token vLLM scores every earlier 4-token block (262,144 at 1M
tokens) into a matrix, reads all of it for the top 512 and, with our canonical
ties, reads it again. In real text the best blocks of a token sit in 3-20% of
the 64-block tiles, so:

1. ``_score``: vLLM's scores, plus each tile's maximum per token.
2. ``_tiles``: a cutoff that about ``TARGET`` of the token's blocks reach,
   estimated from every ``stride``-th score, and the tiles whose maximum
   reaches it.
3. ``_pick``: the blocks of those tiles at or above the cutoff.
4. ``_finish``: the top 512 of them, ties to the earliest block, ascending, -1
   padded: ``canonical_topk``'s answer.

The cutoff is an estimate but the answer is exact: a list of at least 512
blocks holds the whole top 512. Rows with a shorter list, or one that
overflowed, are selected again by the stock path. Called by the
``qsa_threshold_select`` patch for one request's prefill.
"""

from __future__ import annotations

import os
from typing import Any

import torch
import triton
import triton.language as tl

KEEP, CAP, TARGET = 512, 4096, 1024
# Blocks; below 262,144 tokens the stock path is as fast or faster.
MIN_WIDTH = int(os.environ.get("GLEIPNIR_THRESHOLD_MIN_WIDTH", "65536"))
MAX_SAMPLE = int(os.environ.get("GLEIPNIR_THRESHOLD_SAMPLE", "8192"))
SCORE_BYTES = 512 << 20  # vLLM's own budget for its scores
N, TILES, TILE_R = 64, 16, 32  # vLLM's tile: 64 blocks, 32 rows


@triton.jit(do_not_specialize=["row0", "rows", "width"])
def _score_kernel(
    q_ptr, k_ptr, table_ptr, visible_ptr, score_ptr, most_ptr, row0, rows, width,
    score_stride, tile_stride, stride_qr, stride_qh, stride_page, stride_token,
    PAGE: tl.constexpr, TILE_R: tl.constexpr, N: tl.constexpr, TILES: tl.constexpr,
):  # fmt: skip
    lanes = tl.program_id(0) * TILE_R + tl.arange(0, TILE_R)
    inside = lanes < rows
    visible = tl.load(visible_ptr + row0 + lanes, mask=inside, other=0)
    last_column = tl.minimum(tl.max(visible, 0), width)
    first = tl.program_id(1) * TILES
    last = tl.minimum(first + TILES, tl.cdiv(last_column, N))
    if first >= last:
        return
    dims = tl.arange(0, 128)
    m = tl.arange(0, TILE_R * 4)
    q_rows = tl.program_id(0) * TILE_R + m // 4
    query = tl.load(
        q_ptr
        + (row0 + q_rows)[None, :] * stride_qr
        + (m % 4)[None, :] * stride_qh
        + dims[:, None],
        mask=q_rows[None, :] < rows,
        other=0.0,
    )
    scores_at = score_ptr + lanes[None, :].to(tl.int64) * score_stride
    most_at = most_ptr + lanes.to(tl.int64) * tile_stride
    for tile in tl.range(first, last, num_stages=2):
        columns = tile * N + tl.arange(0, N)
        live = columns < last_column
        page = tl.load(table_ptr + columns // PAGE, mask=live, other=0).to(tl.int64)
        keys = tl.load(
            k_ptr
            + page[:, None] * stride_page
            + (columns % PAGE)[:, None] * stride_token
            + dims[None, :],
            mask=live[:, None],
            other=0.0,
            eviction_policy="evict_first",
        )
        dots = tl.reshape(tl.dot(keys, query, out_dtype=tl.float32), (N, TILE_R, 4))
        score = tl.sum(tl.maximum(dots, 0.0), axis=2)
        seen = columns[:, None] < visible[None, :]
        tl.store(scores_at + columns[:, None], score, mask=seen)
        most = tl.max(tl.where(seen, score, -1.0), 0)
        tl.store(most_at + tile, most, mask=inside)


@triton.jit(do_not_specialize=["row0", "stride", "rank"])
def _tiles_kernel(
    score_ptr, most_ptr, visible_ptr, cutoff_ptr, tile_ptr, held_ptr, row0, stride,
    rank, score_stride, tile_stride,
    SAMPLE: tl.constexpr, SLOTS: tl.constexpr, N: tl.constexpr, CAP: tl.constexpr,
):  # fmt: skip
    """Scores are never negative, so their bits order as integers."""
    row = tl.program_id(0)
    visible = tl.load(visible_ptr + row0 + row)
    columns = tl.arange(0, SAMPLE) * stride + stride // 2
    x = tl.load(
        score_ptr + row.to(tl.int64) * score_stride + columns,
        mask=columns < visible,
        other=-1.0,
    ).to(tl.int32, bitcast=True)
    low = 0  # the rank-th largest sampled score, rounded down a little
    for step in range(0, 16):
        candidate = low + (1 << (30 - step))
        reached = tl.sum((x >= candidate).to(tl.int32), 0) >= rank
        low = tl.where(reached, candidate, low)
    low = tl.where(visible <= CAP, 0, low)  # a list can hold the whole row
    cutoff = low.to(tl.float32, bitcast=True)
    tl.store(cutoff_ptr + row, cutoff)
    tiles = tl.arange(0, SLOTS)
    at = row.to(tl.int64) * tile_stride + tiles
    hit = tl.load(most_ptr + at, mask=tiles * N < visible, other=-1.0) >= cutoff
    ones = hit.to(tl.int32)
    slot = tl.cumsum(ones, 0) - 1
    tl.store(tile_ptr + row.to(tl.int64) * tile_stride + slot, tiles, mask=hit)
    tl.store(held_ptr + row, tl.sum(ones, 0))


@triton.jit(do_not_specialize=["row0"])
def _pick_kernel(
    score_ptr, visible_ptr, cutoff_ptr, tile_ptr, held_ptr, count_ptr,
    list_score_ptr, list_index_ptr, row0, score_stride, tile_stride,
    STEP: tl.constexpr, N: tl.constexpr, CAP: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0)
    visible = tl.load(visible_ptr + row0 + row)
    cutoff = tl.load(cutoff_ptr + row)
    held = tl.load(held_ptr + row)
    lanes = tl.arange(0, STEP * N)
    line = row.to(tl.int64) * score_stride
    out = row.to(tl.int64) * CAP
    count = 0
    for start in range(0, held, STEP):
        place = start + lanes // N
        tile = tl.load(
            tile_ptr + row.to(tl.int64) * tile_stride + place, place < held, other=0
        )
        columns = tile * N + lanes % N
        x = tl.load(
            score_ptr + line + columns,
            mask=(place < held) & (columns < visible),
            other=-1.0,
        )
        hit = x >= cutoff
        ones = hit.to(tl.int32)
        slot = count + tl.cumsum(ones, 0) - 1
        keep = hit & (slot < CAP)
        tl.store(list_score_ptr + out + slot, x, mask=keep)
        tl.store(list_index_ptr + out + slot, columns, mask=keep)
        count += tl.sum(ones, 0)
    tl.store(count_ptr + row, count)


@triton.jit(do_not_specialize=["row0"])
def _finish_kernel(
    count_ptr, index_ptr, score_ptr, visible_ptr, out_ptr, failed_ptr, row0,
    KEEP: tl.constexpr, CAP: tl.constexpr,
):  # fmt: skip
    row = tl.program_id(0)
    count = tl.load(count_ptr + row)
    wanted = tl.minimum(tl.load(visible_ptr + row0 + row).to(tl.int32), KEEP)
    if (count < wanted) | (count > CAP):
        tl.store(failed_ptr + row, 1)
    else:
        slots = tl.arange(0, CAP)
        entry = row.to(tl.int64) * CAP + slots
        x = tl.load(score_ptr + entry, mask=slots < count, other=-1.0)
        x = x.to(tl.int32, bitcast=True)
        kth = 0  # the KEEP-th largest score's bits; 0 if the row has fewer
        for step in range(0, 31):
            candidate = kth + (1 << (30 - step))
            reached = tl.sum((x >= candidate).to(tl.int32), 0) >= KEEP
            kth = tl.where(reached, candidate, kth)
        need = KEEP - tl.sum((x > kth).to(tl.int32), 0)
        # The list is in block order, so the earliest ties come first.
        tie = (x == kth).to(tl.int32)
        chosen = (x > kth) | ((tie == 1) & (tl.cumsum(tie, 0) <= need))
        slot = tl.cumsum(chosen.to(tl.int32), 0) - 1
        index = tl.load(index_ptr + entry, mask=chosen, other=-1)
        out = out_ptr + row.to(tl.int64) * KEEP
        tl.store(out + slots, -1, mask=(slots >= wanted) & (slots < KEEP))
        tl.store(out + slot, index, mask=chosen)


def applies(
    q: Any, keys: Any, metadata: Any, visible: Any, out: Any, width: int
) -> bool:
    fp8 = torch.float8_e4m3fn
    return (
        width >= MIN_WIDTH
        and metadata.num_decode_tokens == 0
        and metadata.block_table.shape[0] == 1
        and q.dtype == keys.dtype == fp8
        and tuple(q.shape[1:]) == (4, 128)
        and tuple(keys.shape[2:]) == (1, 128)
        and keys.stride(3) == 1
        and tuple(out.shape) == (q.shape[0], KEEP)
        and out.dtype == visible.dtype == torch.int32
        and out.is_contiguous()
        and visible.is_contiguous()
        and not torch.cuda.is_current_stream_capturing()  # reads a count back
    )


def select(
    q: Any, keys: Any, metadata: Any, visible: Any, out: Any, stock: Any
) -> int | None:
    """Fill ``out [T, 512]`` for one request's rows; ``stock(q, visible, start,
    out)`` selects the rows this could not. Returns their number, or None where
    this does not apply (nothing written)."""
    table = metadata.block_table
    blocks = triton.cdiv(metadata.max_seq_len, metadata.compress_ratio)
    width = min(blocks, table.shape[1] * keys.shape[1])
    if not applies(q, keys, metadata, visible, out, width):
        return None
    tokens, device = q.shape[0], q.device
    tiles = triton.cdiv(width, N)
    slots = triton.next_power_of_2(tiles)
    stride = 4
    while triton.cdiv(width, stride) > MAX_SAMPLE:
        stride *= 2
    sampled = triton.next_power_of_2(triton.cdiv(width, stride))
    step = min(max(1, SCORE_BYTES // (4 * tiles * N) // TILE_R) * TILE_R, tokens)

    def empty(*shape: int, dtype: Any = torch.int32) -> Any:
        return torch.empty(*shape, dtype=dtype, device=device)

    scores = empty(step, tiles * N, dtype=torch.float32)
    most = empty(step, tiles, dtype=torch.float32)
    cutoff = empty(step, dtype=torch.float32)
    chosen, held, count = empty(step, tiles), empty(step), empty(step)
    listed = empty(step, CAP, dtype=torch.float32)
    listed_index = empty(step, CAP)
    failed = torch.zeros(tokens, dtype=torch.int32, device=device)
    for row0 in range(0, tokens, step):
        rows = min(step, tokens - row0)
        _score_kernel[(triton.cdiv(rows, TILE_R), triton.cdiv(tiles, TILES))](
            q, keys, table, visible, scores, most, row0, rows, width,
            tiles * N, tiles, *q.stride()[:2], *keys.stride()[:2],
            PAGE=keys.shape[1], TILE_R=TILE_R, N=N, TILES=TILES, num_warps=8,
        )  # fmt: skip
        _tiles_kernel[(rows,)](
            scores, most, visible, cutoff, chosen, held, row0, stride,
            max(1, TARGET // stride), tiles * N, tiles,
            SAMPLE=sampled, SLOTS=slots, N=N, CAP=CAP, num_warps=8,
        )  # fmt: skip
        _pick_kernel[(rows,)](
            scores, visible, cutoff, chosen, held, count, listed, listed_index,
            row0, tiles * N, tiles, STEP=16, N=N, CAP=CAP, num_warps=4,
        )  # fmt: skip
        _finish_kernel[(rows,)](
            count, listed_index, listed, visible, out[row0:], failed[row0:], row0,
            KEEP=KEEP, CAP=CAP, num_warps=8,
        )  # fmt: skip
    again = failed.nonzero()[:, 0]
    if again.numel():
        part = empty(again.numel(), KEEP)
        start = torch.tensor([0, again.numel()], dtype=torch.int32, device=device)
        stock(q[again], visible[again], start, part)
        out[again] = part
    return again.numel()


def select_prefill(
    indexer: Any, q: Any, keys: Any, metadata: Any, visible: Any, out: Any
) -> bool:
    """The patch's entry: True when ``out`` was filled."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_prefill

    def stock(q: Any, visible: Any, start: Any, out: Any) -> None:
        qsa_select_paged_prefill(
            q, keys, metadata.block_table, start, visible, indexer.token_topk,
            indexer.compress_ratio, q.shape[0], out, metadata.max_seq_len,
            indexer.topk_backend,
        )  # fmt: skip

    again = select(q, keys, metadata, visible, out, stock)
    if again is not None and (folder := os.environ.get("GLEIPNIR_SELECT_DUMP")):
        dump(folder, q, keys, metadata, visible)
    return again is not None


_DUMPED: dict[tuple[int, int], int] = {}


def dump(folder: str, q: Any, keys: Any, metadata: Any, visible: Any) -> None:
    """Real inputs for ``check_select``: the first three layers' first 8,192
    rows where a chunk ends at a multiple of 262,144 tokens."""
    key = (metadata.max_seq_len, q.shape[0])
    number = _DUMPED[key] = _DUMPED.get(key, 0) + 1
    if number > 3 or q.shape[0] < 16384 or metadata.max_seq_len % 262144:
        return
    pages = triton.cdiv(triton.cdiv(metadata.max_seq_len, 4), keys.shape[1])
    order = metadata.block_table[0, :pages].long()
    saved = {"q": q[:8192], "keys": keys[order], "visible": visible[:8192]}
    saved = {name: value.cpu() for name, value in saved.items()}
    saved["tokens"] = metadata.max_seq_len
    torch.save(saved, f"{folder}/{metadata.max_seq_len}_{number}.pt")

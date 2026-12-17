"""Tile sweep of vLLM's QSA indexer prefill logits kernel
(`_qsa_mqa_paged_prefill_kernel`, Triton, FP8) at long-context shapes.

One request; rows are the last queries of a context of N tokens (visible
compressed blocks = (position + 1) // 4), as many as one call takes under
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=512. Keys: a paged FP8 cache of 528
compressed keys per page (2,112-token pages), pages shuffled. Each config's
logits must equal the stock config's bitwise on every visible cell.

    python -m experiments.serving.qwen4_latency.bench_indexer
"""

from __future__ import annotations

import itertools
import json

PAGE = 528
HEADS, DIM = 4, 128
MAX_LOGITS_BYTES = 512 << 20
STOCK = {"TILE_R": 32, "BLOCK_N": 64, "K_TILES": 16, "STAGES": 2, "num_warps": 8}


def _row_major_kernel():
    """The stock kernel with its tile computed as (query rows x heads) x keys,
    so each output row's columns are contiguous in the store; otherwise the
    same loads, masks and arithmetic."""
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["num_rows", "query_offset"])
    def kernel(
        q_ptr, k_cache_ptr, page_table_ptr, query_start_loc_ptr,
        visible_blocks_ptr, logits_ptr, stride_q_row, stride_q_head,
        stride_cache_block, stride_cache_token, stride_table_req,
        stride_logits_row, num_rows, query_offset, page_table_width,
        PAGE_SIZE: tl.constexpr, NUM_HEADS: tl.constexpr, HEAD_DIM: tl.constexpr,
        TILE_R: tl.constexpr, BLOCK_N: tl.constexpr, K_TILES: tl.constexpr,
        STAGES: tl.constexpr,
    ):  # fmt: skip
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
            q_ptr + q_rows[:, None] * stride_q_row + heads[:, None] * stride_q_head
            + dims[None, :],
            mask=(heads[:, None] < NUM_HEADS)
            & (absolute_row_start + q_row_offsets[:, None] < request_end)
            & (dims[None, :] < HEAD_DIM),
            other=0.0,
        )  # fmt: skip
        column_offsets = tl.arange(0, BLOCK_N)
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
                + physical_page[None, :].to(tl.int64) * stride_cache_block
                + page_offset[None, :] * stride_cache_token
                + dims[:, None],
                mask=live[None, :] & (dims[:, None] < HEAD_DIM),
                other=0.0,
                eviction_policy="evict_first",
            )
            scores = tl.dot(query, keys, out_dtype=tl.float32)
            scores = tl.reshape(scores, (TILE_R, NUM_HEADS_PADDED, BLOCK_N))
            score = tl.sum(tl.maximum(scores, 0.0), axis=1)
            store_mask = (
                valid_rows[:, None]
                & (columns[None, :] < visible[:, None])
                & (columns[None, :] < num_columns)
            )
            tl.store(
                logits_ptr + rows[:, None] * stride_logits_row + columns[None, :],
                score,
                mask=store_mask,
            )

    return kernel


def main() -> None:
    import torch
    import triton
    from triton.testing import do_bench
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import (
        _qsa_mqa_paged_prefill_kernel as stock_kernel,
    )

    kernels = {"stock": stock_kernel, "row_major": _row_major_kernel()}

    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(0)
    for tokens in (262_144, 1_048_576):
        width = tokens // 4
        rows = max(1, MAX_LOGITS_BYTES // (width * 4))
        pages = triton.cdiv(width, PAGE)
        k_cache = torch.randn(pages, PAGE, DIM, device=device, generator=gen).to(
            torch.float8_e4m3fn
        )
        page_table = torch.randperm(pages, device=device).to(torch.int32)[None, :]
        q = torch.randn(rows, HEADS, DIM, device=device, generator=gen)
        q = (q * 0.5).to(torch.float8_e4m3fn)
        positions = torch.arange(tokens - rows, tokens, device=device)
        visible = ((positions + 1) // 4).to(torch.int32)
        query_start_loc = torch.tensor([0, rows], dtype=torch.int32, device=device)
        mask = torch.arange(width, device=device)[None, :] < visible[:, None]

        def launch(
            cfg: dict,
            out: torch.Tensor,
            name: str = "stock",
            q=q, k_cache=k_cache, page_table=page_table, visible=visible,
            query_start_loc=query_start_loc, rows=rows, width=width,
        ) -> None:  # fmt: skip
            kernel = kernels[name]
            grid = (
                1,
                triton.cdiv(rows, cfg["TILE_R"]),
                triton.cdiv(width, cfg["BLOCK_N"] * cfg["K_TILES"]),
            )
            kernel[grid](
                q, k_cache, page_table, query_start_loc, visible, out,
                *q.stride()[:-1], *k_cache.stride()[:2], *page_table.stride()[:-1],
                *out.stride()[:-1], rows, 0, page_table.shape[1],
                PAGE_SIZE=PAGE, NUM_HEADS=HEADS, HEAD_DIM=DIM,
                TILE_R=cfg["TILE_R"], BLOCK_N=cfg["BLOCK_N"],
                K_TILES=cfg["K_TILES"], STAGES=cfg["STAGES"],
                num_warps=cfg["num_warps"],
            )  # fmt: skip

        reference = torch.zeros(rows, width, device=device)
        launch(STOCK, reference)
        pairs = float(mask.sum())
        results = []
        space = itertools.product(
            ("stock", "row_major"), (32, 64), (64, 128, 256), (16, 64), (2, 3), (4, 8)
        )
        for name, tile_r, block_n, k_tiles, stages, warps in space:
            cfg = {
                "kernel": name,
                "TILE_R": tile_r, "BLOCK_N": block_n, "K_TILES": k_tiles,
                "STAGES": stages, "num_warps": warps,
            }  # fmt: skip
            out = torch.zeros_like(reference)
            try:
                launch(cfg, out, name)
                torch.cuda.synchronize()
            except Exception as error:  # out of shared memory or registers
                results.append({**cfg, "error": type(error).__name__})
                continue
            equal = bool(torch.equal(out[mask], reference[mask]))
            ms = do_bench(
                lambda c=cfg, o=out, n=name: launch(c, o, n), warmup=5, rep=40
            )
            tflops = pairs * HEADS * DIM * 2 / ms / 1e9
            results.append({**cfg, "equal": equal, "us": 1000 * ms, "tflops": tflops})
        good = sorted((r for r in results if r.get("equal")), key=lambda r: r["us"])
        stock_us = next(
            r["us"]
            for r in results
            if r["kernel"] == "stock" and all(r[k] == v for k, v in STOCK.items())
        )
        summary = {
            "tokens": tokens,
            "rows": rows,
            "width": width,
            "stock_us": stock_us,
            "best": good[:4],
            "best_row_major": [r for r in good if r["kernel"] == "row_major"][:3],
            "unequal": [r["kernel"] for r in results if r.get("equal") is False],
            "failed": sum(1 for r in results if "error" in r),
        }
        print(json.dumps(summary), flush=True)
        del k_cache, reference
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

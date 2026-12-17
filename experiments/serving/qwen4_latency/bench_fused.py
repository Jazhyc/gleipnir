"""Check and time fused_select against the adopted block selection (vLLM's
``qsa_select_paged_prefill`` with gvr_2 and split tie settling), on the GPU.

Cases: random FP8 keys and queries (rows are the last of an N-token context),
heavy ties (keys drawn from 8 distinct vectors), zero queries (every score 0),
and two requests with mixed visible widths. Every case must match the adopted
path's indices exactly.

    python -m experiments.serving.qwen4_latency.bench_fused
"""

from __future__ import annotations

import json
import os

PAGE = 528
HEADS, DIM, KEEP = 4, 128, 512


def main() -> None:
    os.environ["GLEIPNIR_CANONICAL_TOPK"] = "stock"
    os.environ["GLEIPNIR_CANONICAL_SETTLE"] = "split"
    import torch
    import triton
    from triton.testing import do_bench
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as stock

    from experiments.serving.qwen4_latency.fused_select import fused_prefill

    stock.init_gvr2(16384)
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(0)

    def case(tokens: int, rows: int, kind: str, requests: int = 1) -> dict:
        width = tokens // 4
        pages = triton.cdiv(width, PAGE)
        if kind == "ties":
            table = torch.randn(8, DIM, device=device, generator=gen)
            pick = torch.randint(0, 8, (pages * PAGE,), device=device, generator=gen)
            keys = table[pick].view(pages, PAGE, 1, DIM)
        else:
            keys = torch.randn(pages, PAGE, 1, DIM, device=device, generator=gen)
        k_cache = keys.to(torch.float8_e4m3fn)
        q = torch.randn(rows, HEADS, DIM, device=device, generator=gen) * 0.5
        if kind == "zero":
            q[: rows // 2] = 0
        q = q.to(torch.float8_e4m3fn)
        table = torch.stack(
            [
                torch.randperm(pages, device=device, generator=gen)
                for _ in range(requests)
            ]
        ).to(torch.int32)
        per = rows // requests
        starts = [i * per for i in range(requests)] + [rows]
        query_start_loc = torch.tensor(starts, dtype=torch.int32, device=device)
        positions = torch.cat(
            [
                torch.arange(
                    tokens - (starts[i + 1] - starts[i]), tokens, device=device
                )
                // (1 if i == 0 else 4**i)
                for i in range(requests)
            ]
        )
        visible = ((positions + 1) // 4).to(torch.int32)
        args = (
            q,
            k_cache,
            table,
            query_start_loc,
            visible,
            KEEP * 4,
            4,
            per + rows % requests,
        )
        ref = torch.empty(rows, KEEP, dtype=torch.int32, device=device)
        out = torch.empty_like(ref)

        def run_stock() -> None:
            stock.qsa_select_paged_prefill(*args, ref, tokens)

        def run_fused() -> None:
            assert fused_prefill(*args, out, tokens)

        run_stock()
        run_fused()
        torch.cuda.synchronize()
        bad = (ref != out).any(1)
        row = {
            "tokens": tokens, "rows": rows, "kind": kind, "requests": requests,
            "equal": bool(torch.equal(ref, out)), "rows_differ": int(bad.sum()),
        }  # fmt: skip
        if kind == "random":
            row["stock_us"] = 1000 * do_bench(run_stock, warmup=3, rep=30)
            row["fused_us"] = 1000 * do_bench(run_fused, warmup=3, rep=30)
        return row

    plan = [
        (65_536, 2048, "random", 1),
        (262_144, 2048, "random", 1),
        (1_048_576, 2048, "random", 1),
        (1_048_576, 8192, "random", 1),
        (262_144, 1024, "ties", 1),
        (262_144, 1024, "zero", 1),
        (262_144, 2048, "random", 2),
    ]
    for tokens, rows, kind, requests in plan:
        print(json.dumps(case(tokens, rows, kind, requests)), flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

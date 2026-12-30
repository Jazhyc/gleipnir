#!/usr/bin/env python3
"""Grouped sparse attention against the stock kernel and FP32 attention, with
timings. The synthetic selections drift slowly so 16 adjacent rows share blocks
about as real prompts do (the union size is printed)."""

# ruff: noqa: B023 (the closures run inside their own iteration)
from __future__ import annotations

import statistics
from itertools import product

import torch

from experiments.serving.gleipnir2_h100 import qsa_grouped
from experiments.serving.qwen4_latency.check_qsa_fa4 import torch_decode


def selections(rows: int, topk: int, device) -> torch.Tensor:
    """Per row, the ``topk`` best closed blocks under a slowly drifting score."""
    blocks = rows // 4
    picks = torch.full((rows, topk), -1, dtype=torch.int32, device=device)
    fixed = torch.randn(blocks, device=device)
    for start in range(0, rows, 64):
        n = min(64, rows - start)
        score = fixed + 0.5 * torch.randn(blocks, device=device)
        score = score + 0.35 * torch.randn(n, blocks, device=device)
        visible = (torch.arange(start, start + n, device=device) + 1) // 4
        closed = torch.arange(blocks, device=device) < visible[:, None]
        best = score.masked_fill(~closed, float("-inf")).topk(min(topk, blocks), -1)
        ids = torch.where(best.values.isfinite(), best.indices, -1)
        ids = ids.sort(-1, descending=True).values
        picks[start : start + n, : ids.shape[1]] = ids.int()
    return picks


def reference(q, k, v, picks, gate, sample) -> torch.Tensor:
    out = []
    for t in sample.tolist():
        ids = picks[t][picks[t] >= 0].long()
        keys = (ids[:, None] * 4 + torch.arange(4, device=q.device)).flatten()
        tail = torch.arange((t + 1) // 4 * 4, t + 1, device=q.device)
        keys = torch.cat([keys, tail])
        kk = k[keys].float().repeat_interleave(8, 1)
        vv = v[keys].float().repeat_interleave(8, 1)
        p = (torch.einsum("hd,khd->hk", q[t].float(), kk) / 16).softmax(-1)
        out.append(torch.einsum("hk,khd->hd", p, vv) * torch.sigmoid(gate[t].float()))
    return torch.stack(out)


def timed(run, repeats: int = 9) -> float:
    run()
    times = []
    for _ in range(repeats):
        a, b = (torch.cuda.Event(enable_timing=True) for _ in "ab")
        a.record(), run(), b.record(), b.synchronize()
        times.append(a.elapsed_time(b))
    return statistics.median(times)


def main() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import (
        qsa_nvfp4_paged_attention,
        qsa_store_nvfp4_cache,
    )

    dev = torch.device("cuda")
    torch.manual_seed(0)
    for n in (3000, 8000, 16000, 28700):
        page, bf16 = 64, torch.bfloat16
        pages = n // page + 1
        table = torch.randperm(pages + 3, device=dev)[:pages].int()
        at = torch.arange(n, device=dev)
        slots = table[at // page].long() * page + at % page
        caches = []
        for _ in "kv":
            cache = torch.zeros(pages + 3, page, 2, 144, dtype=torch.uint8, device=dev)
            qsa_store_nvfp4_cache(
                cache, slots, torch.randn(n, 2, 256, device=dev).to(bf16)
            )
            caches.append(cache)
        q, gate = (torch.randn(n, 16, 256, device=dev).to(bf16) for _ in "qg")
        q = q * 3
        picks = selections(n, 512, dev)
        stock, ours = torch.empty_like(q), torch.empty_like(q)
        requests = torch.zeros(n, dtype=torch.int32, device=dev)

        def run_stock():
            qsa_nvfp4_paged_attention(
                q, *caches, picks, table[None], requests, at, 4, True, stock, gate
            )

        sample = torch.randint(0, n, (48,), device=dev)
        sample[:4] = torch.tensor([0, 1, 3, n - 1], device=dev)
        k, v = (torch_decode(c, table, n) for c in caches)
        ref = reference(q, k, v, picks, gate, sample)
        base = timed(run_stock)
        lists = qsa_grouped.qsa_qblock.build_lists(picks[None], n // 4 + 1)
        union = (
            lists["counts"].float().mean().item() / (picks >= 0).sum(1).float().mean()
        )

        def error(x):
            return (x[sample].float() - ref).norm().item() / ref.norm().item()

        print(f"rows {n}: union {union:.2f}x, stock {base:.2f} ms", end=", ")
        print(f"error {error(stock):.2e}")
        for decode, tile, warps, stages in product((False,), (64, 128), (8,), (1, 2)):
            options = {
                "decode": decode,
                "key_tile": tile,
                "num_warps": warps,
                "num_stages": stages,
            }

            def run():
                qsa_grouped.attend(
                    q, *caches, picks, table, at, n, ours, gate, **options
                )

            try:
                ms = timed(run)
            except Exception as failure:  # noqa: BLE001 (e.g. out of shared memory)
                print("  skip", options, str(failure)[:120])
                continue
            first = ours.clone()
            run()
            print(
                f"  {ms:.2f} ms ({base / ms:.2f}x) error {error(ours):.2e} "
                f"repeat {torch.equal(first, ours)} {options}",
                flush=True,
            )


if __name__ == "__main__":
    main()

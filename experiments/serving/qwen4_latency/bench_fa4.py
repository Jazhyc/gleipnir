"""Bound FA4 for QSA prefill: dense causal FA4 (BF16, 16 query and 2 KV
heads of 256) at prompt lengths, against the per-layer time of FlashInfer's
NVFP4 sparse kernel in the adopted stack's profile. Selection masking can
only skip tiles, so dense causal is FA4's worst case; up to 2,051 tokens it
is exactly QSA (every key is selected)."""

from __future__ import annotations

import argparse
from functools import partial

import torch

from experiments.serving.qwen4_latency.bench_hc import timed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[1716, 4096, 7104, 12000, 16329, 28744]
    )
    args = parser.parse_args()
    from flash_attn.cute import flash_attn_func

    dev, bf = torch.device("cuda"), torch.bfloat16
    for n in args.tokens:
        q = torch.randn(1, n, 16, 256, device=dev, dtype=bf)
        k = torch.randn(1, n, 2, 256, device=dev, dtype=bf)
        v = torch.randn(1, n, 2, 256, device=dev, dtype=bf)
        us = timed(partial(flash_attn_func, q, k, v, causal=True), iters=20)
        selected = sum(min(p + 1, 2051) for p in range(n))
        dense = n * (n + 1) // 2
        print(
            f"{n:6d} tokens: dense causal FA4 {us:8.1f} us, "
            f"{4 * 16 * 256 * dense / us / 1e6:6.0f} TFLOPS dense; "
            f"QSA-equivalent {4 * 16 * 256 * selected / us / 1e6:6.0f} TFLOPS"
        )


if __name__ == "__main__":
    main()

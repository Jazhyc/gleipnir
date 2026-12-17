"""Time FlashInfer's GDN prefill variants on one Qwen4-35B-A3B sequence
(16 Q/K heads, 32 V heads, head dim 128, float32 state): vLLM's call (state
pool row by index, CP from 8,192 tokens), CP forced on or off, a packed
initial state instead of the pool, and FlashInfer's cuDNN backend; outputs
are compared with vLLM's call."""

from __future__ import annotations

import argparse
from functools import partial

import torch

from experiments.serving.qwen4_latency.bench_hc import timed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens", type=int, nargs="+", default=[3000, 7104, 16329, 28744]
    )
    args = parser.parse_args()
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as gdn

    dev, bf = torch.device("cuda"), torch.bfloat16
    torch.manual_seed(0)
    for n in args.tokens:

        def norm(x):
            return (x.float() / x.float().norm(dim=-1, keepdim=True)).to(bf)

        q = norm(torch.randn(n, 16, 128, device=dev))
        k = norm(torch.randn(n, 16, 128, device=dev))
        v = torch.randn(n, 32, 128, device=dev, dtype=bf)
        g = torch.sigmoid(torch.randn(n, 32, device=dev) + 4)  # decay near 1
        beta = torch.sigmoid(torch.randn(n, 32, device=dev))
        pool = torch.randn(4, 32, 128, 128, device=dev) * 0.01
        cu = torch.tensor([0, n], device=dev, dtype=torch.int32)
        idx = torch.tensor([2], device=dev, dtype=torch.int32)
        common = dict(
            q=q, k=k, v=v, g=g, beta=beta, cu_seqlens=cu, output_final_state=True
        )

        def pooled(use_cp, backend="flashinfer", pool=pool, common=common, idx=idx):
            p = pool.clone()
            return partial(
                gdn,
                **common,
                initial_state=p,
                output_state=p,
                state_indices=idx,
                use_cp=use_cp,
                backend=backend,
            )

        packed_state = pool[2:3].clone()
        variants = {
            "vllm (pool, CP>=8192)": pooled(n >= 8192),
            "pool, CP on": pooled(True),
            "pool, CP off": pooled(False),
            "packed state, auto": partial(
                gdn, **common, initial_state=packed_state, use_cp="auto"
            ),
            "cudnn, pool": pooled(False, "cudnn"),
            "cudnn, packed": partial(
                gdn, **common, initial_state=packed_state, backend="cudnn"
            ),
        }
        ref = variants["vllm (pool, CP>=8192)"]()[0].float()
        line = f"{n:6d}:"
        for name, fn in variants.items():
            try:
                out = fn()[0].float()
                err = (out - ref).abs().max().item()
                line += f" | {name} {timed(fn, iters=10):7.1f} us (d {err:.3f})"
            except Exception as error:  # noqa: BLE001
                line += f" | {name} {type(error).__name__}: {str(error)[:60]}"
        print(line, flush=True)


if __name__ == "__main__":
    main()

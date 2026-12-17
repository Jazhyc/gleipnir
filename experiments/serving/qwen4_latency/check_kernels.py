"""GPU check of each replacement against the stock path: bitwise equality on
the serving shapes and the time per call."""

from __future__ import annotations

import json

import torch


def time_ms(fn, repeats: int = 20) -> float:
    fn()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def gated_norm() -> list[dict]:
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import rmsnorm_fn

    from experiments.serving.qwen4_latency.kernels import gated_norm_grouped

    heads, dim, qk = 32, 128, 2 * 16 * 128
    results = []
    for tokens in (1, 7, 1000, 11395, 32768):
        g = torch.Generator(device="cuda").manual_seed(tokens)
        qkvz = torch.randn(tokens, qk + 2 * heads * dim, device="cuda", generator=g)
        qkvz = qkvz.to(torch.bfloat16)
        z = qkvz[:, qk + heads * dim :].reshape(tokens, heads, dim)
        x = torch.randn(tokens, heads, dim, device="cuda", generator=g).bfloat16()
        w = torch.randn(dim, device="cuda", generator=g).bfloat16()

        def stock(x=x, z=z, w=w):
            return rmsnorm_fn(
                x, w, None, z=z, eps=1e-6, norm_before_gate=True, activation="silu"
            )

        def grouped(x=x, z=z, w=w):
            return gated_norm_grouped(x, z, w, 1e-6, None, True, "silu")

        a, b = stock(), grouped()
        results.append(
            {
                "tokens": tokens,
                "identical": bool(torch.equal(a, b)),
                "max_abs_diff": float((a.float() - b.float()).abs().max()),
                "stock_ms": time_ms(stock),
                "grouped_ms": time_ms(grouped),
            }
        )
    return results


if __name__ == "__main__":
    for row in gated_norm():
        print(json.dumps(row), flush=True)

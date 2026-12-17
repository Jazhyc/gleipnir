"""What lower-precision dense projections would save, before deciding on
them: BF16 against FP8 (dynamic per-token or static per-tensor activations,
per-channel weights) and NVFP4 (block-16 activations), activation
quantization included, at one request's token count on the GPU.

    python -m experiments.serving.qwen4_latency.bench_projections [TOKENS]
"""

from __future__ import annotations

import json
import sys

import torch

# (name, in features, out features, layers): Qwen4-35B-A3B's dense projections.
SHAPES = [
    ("gdn_in_qkvz", 2048, 12288, 30),
    ("gdn_out", 4096, 2048, 30),
    ("attn_qkv", 2048, 9216, 10),
    ("attn_o", 4096, 2048, 10),
    ("shared_gate_up", 2048, 1024, 40),
    ("shared_down", 512, 2048, 40),
]


def time_ms(fn, repeats: int = 50) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def main() -> None:
    from vllm import _custom_ops as ops

    tokens = int(sys.argv[1]) if len(sys.argv) > 1 else 12000
    total = {"bf16": 0.0, "fp8_dynamic": 0.0, "fp8_static": 0.0, "nvfp4": 0.0}
    for name, k, n, layers in SHAPES:
        x = torch.randn(tokens, k, device="cuda").bfloat16()
        w = (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()
        w8, w8_scale = ops.scaled_fp8_quant(w, use_per_token_if_dynamic=True)
        static = torch.tensor([x.abs().max().item() / 448.0], device="cuda")
        w_global = (448 * 6 / w.abs().max().float()).reshape(1)
        x_global = (448 * 6 / x.abs().max().float()).reshape(1)
        w4, w4_scale = ops.scaled_fp4_quant(w, w_global)
        alpha = (1 / (w_global * x_global)).reshape(1)

        def bf16(x=x, w=w):
            return torch.mm(x, w.t())

        def fp8_dynamic(x=x, w8=w8, w8_scale=w8_scale):
            q, s = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            return ops.cutlass_scaled_mm(q, w8.t(), s, w8_scale, torch.bfloat16)

        def fp8_static(x=x, w8=w8, w8_scale=w8_scale, static=static):
            q, s = ops.scaled_fp8_quant(x, static)
            return ops.cutlass_scaled_mm(q, w8.t(), s, w8_scale, torch.bfloat16)

        def nvfp4(x=x, w4=w4, w4_scale=w4_scale, x_global=x_global, alpha=alpha):
            q, s = ops.scaled_fp4_quant(x, x_global)
            return ops.cutlass_scaled_fp4_mm(q, w4, s, w4_scale, alpha, torch.bfloat16)

        row = {"projection": name, "tokens": tokens, "layers": layers}
        for label, fn in (
            ("bf16", bf16),
            ("fp8_dynamic", fp8_dynamic),
            ("fp8_static", fp8_static),
            ("nvfp4", nvfp4),
        ):
            ms = time_ms(fn)
            row[f"{label}_us"] = round(1000 * ms, 1)
            total[label] += ms * layers
        print(json.dumps(row), flush=True)
    print(json.dumps({"per_request_ms": {k: round(v, 2) for k, v in total.items()}}))


if __name__ == "__main__":
    main()

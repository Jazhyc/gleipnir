"""The MoE with E4M3 expert outputs (`expert_fp8.py`) on a GPU.

1. The E4M3 sum against FlashInfer's BF16 one on the same values: equal bytes
   (E4M3 values are exact in BF16), for each number of tokens per block.
2. FlashInfer's whole MoE on random NVFP4 weights, stock, with the BF16 kernel
   of `moe_finalize.cu` (equal bytes) and with E4M3 rows (small error, equal
   bytes when repeated), and the time of each.

    python -m experiments.serving.qwen4_latency.check_expert_fp8
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch

from experiments.serving.qwen4_latency import expert_fp8
from experiments.serving.qwen4_latency.check_finalize import milliseconds
from experiments.serving.qwen4_latency.native import call

HIDDEN, K, EXPERTS, RANGE = 2048, 9, 260, 0.25
LENGTHS = (1716, 4867, 7665, 12297, 20055, 28744)


def equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def check_sum(tokens: int, stock) -> bool:
    g = torch.Generator(device="cuda").manual_seed(tokens)
    n = tokens * K
    values = torch.randn(n, HIDDEN, device="cuda", generator=g) * 40
    values[:, ::7] *= 1e-4  # E4M3 subnormals
    fp8 = values.to(torch.float8_e4m3fn)
    bf16 = fp8.to(torch.bfloat16) * RANGE
    mask = torch.arange(n, device="cuda").int().view(tokens, K)
    mask[::97, 3] = -1
    mask[5] = -1
    scale = torch.rand(tokens, K, device="cuda", generator=g)
    theirs, ours = (torch.empty(tokens, HIDDEN, device="cuda").bfloat16() for _ in "ab")

    def reference():
        stock(bf16, theirs, mask, scale, tokens, K, False, True)

    line = {"tokens": tokens, "stock_ms": round(milliseconds(reference), 4)}
    ok = True
    for block in (1, 2, 4, 8, 16):
        for name, rows, extra in (("bf16", bf16, ()), ("fp8", fp8, (RANGE,))):
            kernel = "gleipnir_moe_finalize" + ("_fp8" if extra else "")

            def mine(rows=rows, extra=extra, kernel=kernel, block=block):
                call(kernel, rows, ours, mask, scale, tokens, K, *extra, block, 0, 1)

            ours.fill_(7)
            line[f"{name}_{block}_ms"] = round(milliseconds(mine), 4)
            ok &= equal(ours, theirs)
    print(json.dumps(line | {"identical": ok}), flush=True)
    return ok


def check_moe(tokens: int) -> bool:
    from flashinfer.fused_moe.cute_dsl.fused_moe import cute_dsl_fused_moe_nvfp4

    g = torch.Generator(device="cuda").manual_seed(tokens)

    def packed(*shape):
        return torch.randint(0, 256, shape, device="cuda", generator=g).byte()

    def ones(*shape):
        return torch.ones(shape, device="cuda").to(torch.float8_e4m3fn)

    routes = torch.rand(tokens, 256, device="cuda", generator=g).topk(K - 1).indices
    ids = torch.cat((routes, torch.full_like(routes[:, :1], 256)), 1).int()
    alpha1 = torch.full((EXPERTS,), 1e-2, device="cuda")
    alpha2 = torch.full((EXPERTS,), 1e-2, device="cuda")
    inputs = {
        "x": packed(tokens, HIDDEN // 2),
        "x_sf": ones(tokens, HIDDEN // 16, 1),
        "token_selected_experts": ids,
        "token_final_scales": torch.rand(tokens, K, device="cuda", generator=g),
        "w1_weight": packed(EXPERTS, 1024, 1024),
        "w1_weight_sf": ones(32, 4, 8, 4, 32, EXPERTS),
        "w1_alpha": alpha1,
        "fc2_input_scale": torch.ones(EXPERTS, device="cuda"),
        "w2_weight": packed(EXPERTS, HIDDEN, 256),
        "w2_weight_sf": ones(32, 4, 16, 4, 8, EXPERTS),
        "w2_alpha": alpha2,
        "num_experts": EXPERTS,
        "top_k": K,
        "use_fused_finalize": False,
    }

    def run(out: torch.Tensor):
        cute_dsl_fused_moe_nvfp4(**inputs, moe_output=out)

    layer = SimpleNamespace(_gleipnir_layer="check", _gleipnir_range=None)
    outs, times = {}, {}
    for name in ("stock", "bf16", "fp8", "fp8_again"):
        os.environ["GLEIPNIR_EXPERT_FINALIZE"] = str(int(name == "bf16"))
        layer._gleipnir_range = None
        if name.startswith("fp8"):
            layer._gleipnir_range = expert_fp8.output_range(peak)  # noqa: F821
            layer._gleipnir_alpha = alpha2 / layer._gleipnir_range
        expert_fp8.select(layer)
        out = torch.full((tokens, HIDDEN), 7.0, device="cuda").bfloat16()
        if name == "stock":
            expert_fp8.observed = {}
            run(out)
            peak = (
                2.0 ** torch.ceil(torch.log2(expert_fp8.observed["check"] * 4)).item()
            )
            expert_fp8.observed = None
        times[name] = round(milliseconds(lambda out=out: run(out)), 4)
        outs[name] = out
    expert_fp8.select(None)
    base = outs["stock"].float()
    error = float((outs["fp8"].float() - base).norm() / base.norm())
    line = {
        "tokens": tokens,
        "ms": times,
        "amax": peak,
        "bf16_identical": equal(outs["bf16"], outs["stock"]),
        "fp8_repeats": equal(outs["fp8"], outs["fp8_again"]),
        "fp8_relative_error": round(error, 5),
        # Rounding alone gives about 0.03; a wrong scale or row far more.
        "fp8_close": 0 < error < 0.05,
    }
    print(json.dumps(line), flush=True)
    return line["bf16_identical"] and line["fp8_repeats"] and line["fp8_close"]


def main() -> None:
    from flashinfer.fused_moe.cute_dsl.blackwell import moe_finalize

    stock = moe_finalize.moe_unpermute
    results = [check_sum(tokens, stock) for tokens in LENGTHS]
    expert_fp8.install()
    results += [check_moe(tokens) for tokens in LENGTHS]
    print("ALL_OK" if all(results) else "FAILED")
    raise SystemExit(not all(results))


if __name__ == "__main__":
    main()

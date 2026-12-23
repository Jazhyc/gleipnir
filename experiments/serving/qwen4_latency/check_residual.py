"""The deferred residual against the two combines it replaces: equal bytes, and
the time of both, on a GPU.

    python -m experiments.serving.qwen4_latency.check_residual
"""

from __future__ import annotations

import json

import torch

from experiments.serving.qwen4_latency.check_finalize import milliseconds
from experiments.serving.qwen4_latency.hc_fp8 import (
    HC,
    HIDDEN,
    combine_deferred_fp8,
    combine_norm_fp8,
    defer_norm_fp8,
)


def main() -> None:
    ok = True
    for tokens in (1024, 4867, 12297, 28744):
        g = torch.Generator(device="cuda").manual_seed(tokens)

        def rand(*shape, scale=1.0, g=g):
            values = torch.randn(*shape, device="cuda", generator=g) * scale
            return values.bfloat16()

        residual = rand(tokens, HC * HIDDEN, scale=3.0)
        blocks = rand(tokens, HIDDEN), rand(tokens, HIDDEN, scale=0.3)
        injections = rand(tokens, HC, scale=4.0), rand(tokens, HC, scale=4.0)
        weights = rand(HC * HIDDEN, scale=0.1), rand(HC * HIDDEN, scale=0.1)

        def stock(
            residual=residual, blocks=blocks, injections=injections, weights=weights
        ):
            r, a = combine_norm_fp8(
                residual, blocks[0], injections[0], weights[0], 1e-6, 4.0
            )
            r, b = combine_norm_fp8(r, blocks[1], injections[1], weights[1], 1e-6, 4.0)
            return r, a, b

        def ours(
            residual=residual, blocks=blocks, injections=injections, weights=weights
        ):
            d, a = defer_norm_fp8(
                residual, blocks[0], injections[0], weights[0], 1e-6, 4.0
            )
            r, b = combine_deferred_fp8(
                d, blocks[1], injections[1], weights[1], 1e-6, 4.0
            )
            return r, a, b

        same = all(
            torch.equal(x.view(torch.uint8), y.view(torch.uint8))
            for x, y in zip(stock(), ours(), strict=True)
        )
        ok &= same
        line = {"tokens": tokens, "identical": same}
        line["stock_ms"] = round(milliseconds(stock), 4)
        line["ours_ms"] = round(milliseconds(ours), 4)
        print(json.dumps(line), flush=True)
    print("ALL_OK" if ok else "FAILED")


if __name__ == "__main__":
    main()

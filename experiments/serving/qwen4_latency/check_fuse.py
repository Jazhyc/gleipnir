"""The fused combine + norm + down kernel against the separate kernels: equal
bytes in every output, and the time of both, on a GPU.

    python -m experiments.serving.qwen4_latency.check_fuse
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import torch

from experiments.serving.qwen4_latency.check_finalize import milliseconds
from experiments.serving.qwen4_latency.hc_fp8 import (
    HC,
    HIDDEN,
    RANK,
    DeferredResidual,
    combine_step,
    down_fp8,
    fused_combine_down,
    prepare,
)

# Uneven row counts too: tiles are cut to give every CTA the same share.
TOKENS = (1024, 1717, 2048, 4096, 4867, 7665, 9473, 12297, 16384, 20055, 28744)
MODES = ("plain", "defer", "twice")


def tensors(result: tuple) -> list:
    """The outputs to compare; a deferred residual holds only inputs."""
    return [t for t in result if isinstance(t, torch.Tensor)]


def main() -> None:
    ok = True
    for tokens in TOKENS:
        g = torch.Generator(device="cuda").manual_seed(tokens)

        def rand(*shape, scale=1.0, g=g):
            values = torch.randn(*shape, device="cuda", generator=g) * scale
            return values.bfloat16()

        module = SimpleNamespace(
            hc_norm=SimpleNamespace(weight=rand(HC * HIDDEN, scale=0.1)),
            config=SimpleNamespace(rms_norm_eps=1e-6),
            input_mix_weight_down_block_inject=SimpleNamespace(
                weight=rand(RANK + HC, HC * HIDDEN, scale=0.02)
            ),
        )
        state = prepare(module)
        plain = rand(tokens, HC * HIDDEN, scale=3.0)
        block, inject = rand(tokens, HIDDEN), rand(tokens, HC, scale=4.0)
        deferred = DeferredResidual(
            plain, rand(tokens, HIDDEN, scale=0.3), rand(tokens, HC, scale=4.0)
        )
        for mode in MODES:
            module._gleipnir_defer = mode == "defer"
            residual = deferred if mode == "twice" else plain

            def separate(residual=residual, module=module, state=state):
                out, xn = combine_step(module, residual, block, inject, state[2])  # noqa: B023
                return (out, xn, *down_fp8(xn, *state[:2]))

            def fused(residual=residual, module=module, state=state):
                return fused_combine_down(module, residual, block, inject, state)  # noqa: B023

            a, b = tensors(separate()), tensors(fused())
            wrong = [
                int((x.view(torch.uint8) != y.view(torch.uint8)).sum())
                for x, y in zip(a, b, strict=True)
            ]
            ok &= not any(wrong)
            line = {"tokens": tokens, "mode": mode, "wrong_bytes": wrong}
            line["separate_ms"] = round(milliseconds(separate), 4)
            line["fused_ms"] = round(milliseconds(fused), 4)
            print(json.dumps(line), flush=True)
    print("ALL_OK" if ok else "FAILED")
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()

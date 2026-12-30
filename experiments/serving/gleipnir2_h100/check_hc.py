"""``hc_hopper`` against vLLM's own hyper-connection path on a GPU: equal bytes
in the exact mode, the error of the FP8 modes, and the time of each.

    python -m experiments.serving.gleipnir2_h100.check_hc
"""

from __future__ import annotations

import json
import os
import time
from types import SimpleNamespace

import torch

from experiments.serving.gleipnir2_h100 import hc_hopper as hopper

TOKENS = (512, 1717, 4867, 12297, 28744)


def milliseconds(call, repeats: int = 15) -> float:
    call()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        before = time.perf_counter()
        call()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - before)
    return round(1e3 * sorted(times)[repeats // 2], 3)


def relative(value: torch.Tensor, reference: torch.Tensor) -> float:
    reference = reference.float()
    return float((value.float() - reference).norm() / reference.norm())


def sublayer(weights: dict, name: str) -> SimpleNamespace:
    """A stand-in for ``GatedResidual`` with vLLM's kernels for long prompts."""
    from vllm.models.qwen4_exp.nvidia.ops import hc

    down, up, norm = (weights[f"{name}.{k}"].cuda() for k in ("down", "up", "norm"))

    def down_and_inject(xn):
        out = torch.nn.functional.linear(xn, down)
        return hc.hc_silu(out[:, :256], 4), out[:, 256:260]

    return SimpleNamespace(
        use_combine=True,
        hc_lowrank=256,
        config=SimpleNamespace(rms_norm_eps=1e-6),
        hc_norm=SimpleNamespace(weight=norm),
        input_mix_weight_down_block_inject=SimpleNamespace(weight=down),
        input_mix_weight_up=SimpleNamespace(weight=up),
        _down_and_inject=down_and_inject,
        _up_gate_mix=lambda low, xn: hc.hc_up_gate_mix_triton(low, xn, up),
    )


def random_weights() -> dict:
    g = torch.Generator().manual_seed(0)
    out = {}
    for name in ("attn", "mlp"):
        down = torch.randn(272, 8192, generator=g) * 0.02
        down[260:] = 0
        out[f"{name}.down"] = down.bfloat16()
        out[f"{name}.up"] = (torch.randn(8192, 256, generator=g) * 0.05).bfloat16()
        out[f"{name}.norm"] = (torch.randn(8192, generator=g) * 0.1).bfloat16()
    return out


def main() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        GatedSharedMoEOutput,
        hc_combine_norm,
    )

    weights, ok = random_weights(), True
    for tokens in TOKENS:
        g = torch.Generator(device="cuda").manual_seed(tokens)

        def rand(*shape, scale=1.0, g=g):
            return (torch.randn(*shape, device="cuda", generator=g) * scale).bfloat16()

        residual = rand(tokens, 8192, scale=3.0)
        moe = GatedSharedMoEOutput(
            routed=rand(tokens, 2048),
            shared=rand(tokens, 2048),
            shared_gate=rand(tokens, 1),
        )
        attention, first, second = (
            rand(tokens, 2048), rand(tokens, 4, scale=4.0), rand(tokens, 4, scale=4.0)
        )  # fmt: skip

        def stock(attn, mlp):
            x, xn = hc_combine_norm(residual, moe, first, attn.hc_norm.weight, 1e-6, 4)  # noqa: B023
            low, inject = attn._down_and_inject(xn)
            a = attn._up_gate_mix(low, xn)
            x, xn = hc_combine_norm(x, attention, second, mlp.hc_norm.weight, 1e-6, 4)  # noqa: B023
            low, inject2 = mlp._down_and_inject(xn)
            return a, inject, x, mlp._up_gate_mix(low, xn), inject2

        def ours(attn, mlp):
            x, a, inject = hopper.combine_and_mix(attn, residual, moe, first)  # noqa: B023
            x, b, inject2 = hopper.combine_and_mix(mlp, x, attention, second)  # noqa: B023
            return a, inject, x, b, inject2

        expected = stock(sublayer(weights, "attn"), sublayer(weights, "mlp"))
        pair = sublayer(weights, "attn"), sublayer(weights, "mlp")
        line = {"tokens": tokens, "stock_ms": milliseconds(lambda: stock(*pair))}  # noqa: B023
        for mode in hopper.MODES:
            for defer in (False, True):
                os.environ["GLEIPNIR_HC"] = mode
                pair = sublayer(weights, "attn"), sublayer(weights, "mlp")
                pair[0]._gleipnir_defer = defer
                got = ours(*pair)
                name = mode + ("_defer" if defer else "")
                if mode == "exact":
                    same = all(map(torch.equal, got, expected))
                    ok &= same
                    line[name + "_equal"] = same
                else:
                    line[name + "_error"] = [
                        round(relative(a, b), 5)
                        for a, b in zip(got, expected, strict=True)
                    ]
                line[name + "_ms"] = milliseconds(lambda: ours(*pair))  # noqa: B023
        print(json.dumps(line), flush=True)
    print("ALL_OK" if ok else "FAILED")
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()

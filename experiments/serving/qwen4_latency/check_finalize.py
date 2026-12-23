"""`csrc/moe_finalize.cu` against FlashInfer's deterministic finalize on a GPU:
equal bytes, and the time of both on their own.

    python -m experiments.serving.qwen4_latency.check_finalize
"""

from __future__ import annotations

import json

import torch

from experiments.serving.qwen4_latency.native import call

HIDDEN = 2048


def milliseconds(fn, repeats: int = 50) -> float:
    fn()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    start.record()
    for _ in range(repeats):
        fn()
    stop.record()
    torch.cuda.synchronize()
    return start.elapsed_time(stop) / repeats


def main() -> None:
    from flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize import moe_unpermute

    ok = True
    for k in (9, 8):
        for tokens in (1716, 4867, 7665, 12297, 20055, 28744):
            g = torch.Generator(device="cuda").manual_seed(tokens + k)
            n = tokens * k
            rows = torch.randn(n, HIDDEN, device="cuda", generator=g).bfloat16()
            order = torch.randperm(n, device="cuda", generator=g).int().view(tokens, k)
            order[::97, 3] = -1  # masked routes
            order[5] = -1
            scale = torch.rand(tokens, k, device="cuda", generator=g)
            theirs, ours = (
                torch.empty(tokens, HIDDEN, device="cuda").bfloat16() for _ in "ab"
            )

            def stock(
                rows=rows, out=theirs, order=order, scale=scale, tokens=tokens, k=k
            ):
                moe_unpermute(rows, out, order, scale, tokens, k)

            line = {"k": k, "tokens": tokens, "stock_ms": milliseconds(stock)}
            for per_block in (1, 2, 4, 8, 16, 32):

                def mine(rows=rows, out=ours, order=order, scale=scale, tokens=tokens,
                         k=k, per_block=per_block):  # fmt: skip
                    call(
                        "gleipnir_moe_finalize", rows, out, order, scale,
                        tokens, k, per_block, 0, 0,
                    )  # fmt: skip

                ours.fill_(7)
                line[f"ours_{per_block}_ms"] = milliseconds(mine)
                same = torch.equal(ours.view(torch.int16), theirs.view(torch.int16))
                ok &= same
                line["identical"] = line.get("identical", True) and same
            gigabytes = (n + tokens) * HIDDEN * 2 / 1e9
            line["bandwidth_bound_ms"] = gigabytes / 7.0
            rounded = {
                a: round(b, 4) if isinstance(b, float) else b for a, b in line.items()
            }
            print(json.dumps(rounded), flush=True)
    print("ALL_OK" if ok else "FAILED")


if __name__ == "__main__":
    main()

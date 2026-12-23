"""Time FlashInfer's Cake GDN prefill against the kernels vLLM runs, on one
Qwen4-35B-A3B sequence (16 Q/K heads, 32 V heads, BF16 q/k/v, FP32 gates and
state in a pool row), with and without the state checkpoints prefix caching
exports: one, at the last whole cache block. Each call is queued behind other
GPU work, which hides launch delays and leaves a cold L2, with a gap before it,
so that the power cap does not set the clock.

    python -m experiments.serving.qwen4_latency.bench_gdn_cake
"""

from __future__ import annotations

import argparse
import json
import statistics
import time

import torch

CP_FROM = 8192  # vLLM's _FI_GDN_PREFILL_CP_MIN_TOKENS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokens",
        type=int,
        nargs="+",
        default=[528, 1024, 1716, 2640, 4224, 6336, 7665, 9473, 12297, 20055, 28744],
    )
    parser.add_argument("--block", type=int, default=2112, help="cache block")
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    from flashinfer.gdn_prefill import chunk_gated_delta_rule as gdn

    device, bf = torch.device("cuda"), torch.bfloat16
    flush = torch.zeros(1 << 28, dtype=torch.uint8, device=device)
    for n in args.tokens:
        torch.manual_seed(n)

        def unit(*shape):
            x = torch.randn(*shape, device=device)
            return (x / x.norm(dim=-1, keepdim=True)).to(bf)

        inputs = dict(
            q=unit(n, 16, 128),
            k=unit(n, 16, 128),
            v=torch.randn(n, 32, 128, device=device, dtype=bf),
            g=torch.sigmoid(torch.randn(n, 32, device=device) + 4),
            beta=torch.sigmoid(torch.randn(n, 32, device=device)),
            cu_seqlens=torch.tensor([0, n], device=device, dtype=torch.int32),
            state_indices=torch.tensor([1], device=device, dtype=torch.int32),
            output_final_state=True,
        )
        start = torch.randn(2, 32, 128, 128, device=device) * 0.01
        every = n // args.block * args.block
        for count in sorted({0, int(every > 0)}):
            variants, results = {}, {}
            for backend, use_cp in (
                ("flashinfer", False), ("flashinfer", True),
                ("cake_gdn", False), ("cake_gdn", True),
            ):  # fmt: skip
                name = f"{backend.split('_')[0]}{'_cp' if use_cp else ''}"
                pool = start.clone()
                out = torch.empty(n, 32, 128, device=device, dtype=bf)
                extra = {}
                if count:
                    extra = dict(
                        state_checkpoints=torch.empty(
                            count, 32, 128, 128, device=device
                        ),
                        checkpoint_cu_starts=torch.tensor(
                            [0, count], device=device, dtype=torch.int32
                        ),
                        checkpoint_every_n_tokens=every,
                    )

                def call(
                    use_cp=use_cp, backend=backend, pool=pool, out=out, extra=extra
                ):
                    gdn(  # noqa: B023
                        **inputs, initial_state=pool, output_state=pool, output=out,  # noqa: B023
                        use_cp=use_cp, backend=backend, **extra,
                    )  # fmt: skip

                try:
                    call()
                except Exception as error:  # noqa: BLE001
                    text = f"{type(error).__name__}: {error}"[:200]
                    print(json.dumps({"tokens": n, "variant": name, "error": text}))
                    continue
                pool.copy_(start)
                call()
                results[name] = [out.clone(), pool[1].clone()]
                results[name] += [extra["state_checkpoints"].clone()] if count else []
                pool.copy_(start)
                call()
                again = [out, pool[1], *([extra["state_checkpoints"]] if count else [])]
                same = all(map(torch.equal, results[name], again))
                variants[name] = (call, same, pool, out, extra)
            times: dict[str, list[float]] = {name: [] for name in variants}
            for _ in range(args.repeats):
                for name, (call, *_rest) in variants.items():
                    torch.cuda.synchronize()
                    time.sleep(0.002)
                    for _ in range(4):
                        flush.add_(1)
                    a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    a.record()
                    call()
                    b.record()
                    b.synchronize()
                    times[name].append(a.elapsed_time(b) * 1e3)
            base = "flashinfer_cp" if n >= CP_FROM else "flashinfer"
            reference = results[base]
            line = {"tokens": n, "checkpoints": count, "now": base}
            for name in variants:
                error = max(
                    float((x.float() - y.float()).norm() / y.float().norm())
                    for x, y in zip(results[name], reference, strict=True)
                )
                line[name] = {
                    "us": round(statistics.median(times[name]), 1),
                    "relative_difference": float(f"{error:.2g}"),
                    "repeats_equal": variants[name][1],
                }
            print(json.dumps(line), flush=True)


if __name__ == "__main__":
    main()

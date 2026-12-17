"""Time the hyper-connection kernels of one sublayer at prefill sizes and
report their bandwidth against the bytes each must move (Qwen4-35B-A3B
shapes: 4 streams of 2048, low rank 256), then the whole combine, down and
up chain run over token chunks, so one chunk's normalized streams can stay
in L2 between the kernels that read them."""

from __future__ import annotations

import argparse
from functools import partial

import torch

HC, H, RANK = 4, 2048, 256


def timed(fn, iters: int = 50) -> float:
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters * 1e3  # microseconds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[3000, 12000, 26000])
    args = parser.parse_args()
    from vllm.models.qwen4_exp.nvidia.ops import hc

    dev = torch.device("cuda")
    bf = torch.bfloat16
    pad = (-(RANK + HC)) % 16
    w_down = torch.randn(RANK + HC + pad, HC * H, device=dev, dtype=bf) * 0.01
    w_up = torch.randn(HC * H, RANK, device=dev, dtype=bf) * 0.05
    norm_w = torch.randn(H, device=dev, dtype=bf) * 0.1
    print(f"{'tokens':>7} {'kernel':<18} {'us':>8} {'GB moved':>9} {'TB/s':>6}")
    for n in args.tokens:
        res = torch.randn(n, HC * H, device=dev, dtype=bf)
        block = torch.randn(n, H, device=dev, dtype=bf)
        inj = torch.randn(n, HC, device=dev, dtype=bf)
        out, xn = hc.hc_combine_norm(res, block, inj, norm_w, 1e-6, HC)
        lowrank, _ = hc.hc_down_silu_sm100(xn, w_down)
        rows = {
            "combine_norm": (
                partial(hc.hc_combine_norm, res, block, inj, norm_w, 1e-6, HC),
                n * (3 * HC * H + H) * 2,
            ),
            "down_silu": (
                partial(hc.hc_down_silu_sm100, xn, w_down),
                n * (HC * H + RANK + HC) * 2 + w_down.numel() * 2,
            ),
            "up_gate_mix": (
                partial(hc.hc_up_gate_mix_tcgen05, lowrank, xn, w_up),
                n * (HC * H + RANK + H) * 2 + w_up.numel() * 2,
            ),
        }
        for name, (fn, nbytes) in rows.items():
            us = timed(fn)
            gb = nbytes / 1e9
            print(f"{n:7d} {name:<18} {us:8.1f} {gb:9.3f} {nbytes / us / 1e6:6.2f}")
        for chunk in (n, 4096, 2048, 1024, 512):
            if chunk > n:
                continue
            fn = partial(chain, hc, res, block, inj, norm_w, w_down, w_up, chunk)
            fn()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fn()
            us = timed(graph.replay)
            print(f"{n:7d} {'chain/' + str(chunk) + ' (graph)':<18} {us:8.1f}")


def chain(hc, res, block, inj, norm_w, w_down, w_up, chunk: int) -> None:
    """One sublayer's hyper-connection work, ``chunk`` tokens at a time."""
    for start in range(0, res.shape[0], chunk):
        rows = slice(start, start + chunk)
        _, xn = hc.hc_combine_norm(res[rows], block[rows], inj[rows], norm_w, 1e-6, HC)
        lowrank, _ = hc.hc_down_silu_sm100(xn, w_down)
        hc.hc_up_gate_mix_tcgen05(lowrank, xn, w_up)


if __name__ == "__main__":
    main()

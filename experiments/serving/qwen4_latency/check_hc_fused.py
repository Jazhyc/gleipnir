"""Compare the fused combine-norm-down kernel with vLLM's three-kernel path
(combine + norm, then the SM100 down + SiLU) on random inputs at prefill
sizes, for each block-output form the model produces, and time both."""

from __future__ import annotations

import argparse
from functools import partial

import torch

from experiments.serving.qwen4_latency.bench_hc import HC, RANK, H, timed
from experiments.serving.qwen4_latency.hc_fused import (
    hc_combine_norm_down,
    hc_combine_norm_down_split,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, nargs="+", default=[3000, 12000, 26000])
    parser.add_argument("--configs", default="64,64,8,2")
    parser.add_argument("--split", action="store_true")
    args = parser.parse_args()
    from vllm.models.qwen4_exp.nvidia.ops import hc
    from vllm.models.qwen4_exp.nvidia.ops.hc import GatedSharedMoEOutput

    dev, bf = torch.device("cuda"), torch.bfloat16
    torch.manual_seed(0)
    w_down = torch.randn(RANK + 16, HC * H, device=dev, dtype=bf) * 0.02
    norm_w = torch.randn(H, device=dev, dtype=bf) * 0.1
    w_down_t = w_down.t().contiguous()
    configs = [tuple(int(v) for v in c.split(",")) for c in args.configs.split(";")]
    for n in args.tokens:
        res = torch.randn(n, HC * H, device=dev, dtype=bf)
        block = torch.randn(n, H, device=dev, dtype=bf)
        inj = torch.randn(n, HC, device=dev, dtype=bf)
        moe = GatedSharedMoEOutput(
            routed=block,
            shared=torch.randn(n, H, device=dev, dtype=bf),
            shared_gate=torch.randn(n, 1, device=dev, dtype=bf),
        )
        for label, blk, injection in (("attn", block, inj), ("moe", moe, inj)):
            out, xn = hc.hc_combine_norm(res, blk, injection, norm_w, 1e-6, HC)
            low, inj_out = hc.hc_down_silu_sm100(xn, w_down)
            kernel = hc_combine_norm_down_split if args.split else hc_combine_norm_down
            fused = kernel(res, blk, injection, norm_w, 1e-6, HC, w_down_t, RANK)
            diffs = [
                (fused[0] != out).sum().item(),
                (fused[1].float() - xn.float()).abs().max().item(),
                (fused[2].float() - low.float()).abs().max().item(),
                low.float().abs().max().item(),
                (fused[3].float() - inj_out.float()).abs().max().item(),
            ]
            print(
                f"{n:6d} {label}: residual mismatches {diffs[0]}, xn max diff "
                f"{diffs[1]:.4f}, low rank max diff {diffs[2]:.4f} (|max| "
                f"{diffs[3]:.2f}), injection max diff {diffs[4]:.4f}"
            )

            def stock(res=res, blk=blk, injection=injection) -> None:
                _, y = hc.hc_combine_norm(res, blk, injection, norm_w, 1e-6, HC)
                hc.hc_down_silu_sm100(y, w_down)

            line = f"{n:6d} {label}: stock {timed(stock):7.1f} us"
            for bm, bk, warps, stages in configs:
                if args.split:
                    fn = partial(
                        hc_combine_norm_down_split,
                        res,
                        blk,
                        injection,
                        norm_w,
                        1e-6,
                        HC,
                        w_down_t,
                        RANK,
                        bm,
                        bk,
                        warps,
                        stages,
                    )
                else:
                    fn = partial(
                        hc_combine_norm_down,
                        res,
                        blk,
                        injection,
                        norm_w,
                        1e-6,
                        HC,
                        w_down_t,
                        RANK,
                        True,
                        bm,
                        bk,
                        warps,
                        stages,
                    )
                try:
                    line += f" | {bm}/{bk}/{warps}/{stages} {timed(fn):7.1f}"
                except Exception as error:  # noqa: BLE001
                    line += f" | {bm}/{bk}/{warps}/{stages} {type(error).__name__}"
            print(line)


if __name__ == "__main__":
    main()

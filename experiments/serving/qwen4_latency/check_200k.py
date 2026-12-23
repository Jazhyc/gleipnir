"""GPU check of the 200K-tokens/s kernels against vLLM's own ops and torch
references on the serving shapes, with time per call. No checkpoint needed.

    python -m experiments.serving.qwen4_latency.check_200k [combine down_up select]
"""

from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import torch

from experiments.serving.qwen4_latency import hc_fp8, qsa_select
from experiments.serving.qwen4_latency.check_kernels import time_ms

LENGTHS = (1024, 1599, 1600, 3000, 7104, 12000, 16384, 28744)
CUDA, BF16 = torch.device("cuda"), torch.bfloat16


def relative(a: torch.Tensor, b: torch.Tensor) -> float:
    a, b = a.float(), b.float()
    return float((a - b).norm() / b.norm())


def inputs(tokens: int) -> SimpleNamespace:
    g = torch.Generator(device=CUDA).manual_seed(tokens)

    def randn(*shape: int, std: float = 1.0) -> torch.Tensor:
        return (torch.randn(*shape, device=CUDA, generator=g) * std).to(BF16)

    return SimpleNamespace(
        residual=randn(tokens, 8192), block=randn(tokens, 2048),
        injection=randn(tokens, 4), norm=randn(8192, std=0.5),
        down=randn(272, 8192, std=0.01), up=randn(8192, 256, std=0.05),
    )  # fmt: skip


def combine() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.hc import hc_combine_norm

    for tokens in LENGTHS:
        x = inputs(tokens)
        scale = hc_fp8.stream_scale(x.norm)

        def stock(x=x):
            return hc_combine_norm(x.residual, x.block, x.injection, x.norm, 1e-6, 4)

        def ours(x=x, scale=scale):
            return hc_fp8.combine_norm_fp8(
                x.residual, x.block, x.injection, x.norm, 1e-6, scale
            )

        (res, xn), (res8, xn8) = stock(), ours()
        same, error = torch.equal(res, res8), relative(xn8.float() / scale, xn)
        report("combine", tokens, stock, ours, {
            "residual_identical": same, "xn_relative_error": error,
        }, ok=same and error < 0.04)  # fmt: skip


def down_up() -> None:
    from vllm._custom_ops import scaled_fp4_quant
    from vllm.models.qwen4_exp.nvidia.ops.hc import (
        hc_combine_norm,
        hc_down_silu_sm100,
        hc_up_gate_mix_tcgen05,
    )

    gscale = torch.tensor([97.0], device=CUDA)
    for tokens in LENGTHS:
        x = inputs(tokens)
        scale = hc_fp8.stream_scale(x.norm)
        _, xn = hc_combine_norm(x.residual, x.block, x.injection, x.norm, 1e-6, 4)
        _, xn8 = hc_fp8.combine_norm_fp8(
            x.residual, x.block, x.injection, x.norm, 1e-6, scale
        )
        w8, w_scale = hc_fp8.quantize_down_weight(x.down)
        alpha = w_scale / scale
        acc = xn8.float() @ w8.float().T * alpha
        low_ref = torch.nn.functional.silu(acc[:, :256] / 4)

        def stock_down(xn=xn, x=x):
            return hc_down_silu_sm100(xn, x.down)

        def our_down(xn8=xn8, w8=w8, alpha=alpha):
            return hc_fp8.down_fp8(xn8, w8, alpha)

        low, inject = our_down()
        errors = relative(low, low_ref), relative(inject, acc[:, 256:260])
        report("down", tokens, stock_down, our_down, {
            "relative_error_vs_fp32": errors,
            "relative_error_vs_stock": relative(low, stock_down()[0]),
        }, ok=max(errors) < 0.004)  # fmt: skip

        gate = torch.sigmoid(low.float() @ x.up.float().T)
        mix = (gate * xn8.float() / scale).view(tokens, 4, 2048).mean(1)

        def stock_up(low=low, xn=xn, x=x):
            return hc_up_gate_mix_tcgen05(low, xn, x.up)

        def our_up(low=low, xn8=xn8, x=x, scale=scale):
            return hc_fp8.up_mix_fp8(low, xn8, x.up, scale)[0]

        out, error = our_up(), relative(our_up(), mix)
        report("up_mix", tokens, stock_up, our_up, {
            "relative_error_vs_fp32": error,
            "relative_error_vs_stock": relative(out, stock_up()),
        }, ok=error < 0.004)  # fmt: skip
        for layout in (hc_fp8.SWIZZLED, hc_fp8.LINEAR):
            swizzled = layout == hc_fp8.SWIZZLED

            def ours(low=low, xn8=xn8, x=x, scale=scale, layout=layout):
                return hc_fp8.up_mix_fp8(low, xn8, x.up, scale, (layout, 97.0))

            def stock_quant(out=out, swizzled=swizzled):
                return scaled_fp4_quant(out, gscale, swizzled)

            again, (packed, scales) = ours()
            want, want_scales = stock_quant()
            same = (
                torch.equal(again, out)
                and torch.equal(packed, want)
                and torch.equal(scales.view(torch.uint8), want_scales.view(torch.uint8))
            )
            report("up_mix_nvfp4", tokens, stock_quant, ours, {
                "layout": "swizzled" if swizzled else "linear", "identical": same,
            }, ok=same)  # fmt: skip


def reference_selection(q, keys, table, request, visible) -> torch.Tensor:
    """The top 512 visible blocks by FP32 score, ties to the lower block."""
    rows = []
    for start in range(0, q.shape[0], 1024):
        part = slice(start, start + 1024)
        r = int(request[start])
        assert bool((request[part] == r).all())
        blocks = keys[table[r].long()].view(-1, 128).float()
        scores = torch.einsum("thd,bd->thb", q[part].float(), blocks).relu().sum(1)
        ids = torch.arange(blocks.shape[0], device=CUDA)
        scores[ids[None] >= visible[part, None]] = -1.0
        order = scores.argsort(dim=1, descending=True, stable=True)[:, :512]
        order = torch.where(scores.gather(1, order) < 0, 1 << 30, order)
        order = order.sort(1).values
        rows.append(torch.where(order == 1 << 30, -1, order))
    out = torch.cat(rows).int()
    return torch.nn.functional.pad(out, (0, 512 - out.shape[1]), value=-1)


def select() -> None:
    """Full prefills, a cached prefix, an empty-request graph and two requests;
    row counts per request are multiples of 1,024 where the reference needs it."""
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_prefill

    # vLLM's cache here: 528 rows per page, other layers' pages in between.
    cases = [(f"full_{n}", [(0, n)], 0, n) for n in LENGTHS]
    cases += [
        ("cached_prefix", [(20000, 3072)], 0, 32768),
        ("graph_padding", [(0, 12000)], 63, 32768),
        ("cached_graph_padding", [(9000, 6000)], 63, 32768),
        ("two_requests", [(0, 8192), (5000, 4096)], 0, 16384),
    ]
    for name, requests, empty, max_len in cases:
        g = torch.Generator(device=CUDA).manual_seed(len(name) + max_len)
        pad = 512 if empty else 0  # rows past the prompt in a captured graph
        tokens = sum(n for _, n in requests) + pad
        fp8 = torch.float8_e4m3fn
        q = (torch.randn(tokens, 4, 128, device=CUDA, generator=g)).to(fp8)
        page_rows, pages, apart = 528, 16, 3
        count = len(requests) + empty
        store = torch.randn(
            (64 + 1) * apart, page_rows, 1, 128, device=CUDA, generator=g
        ).to(fp8)
        keys = store[1::apart]
        table = torch.zeros(count, pages, dtype=torch.int32, device=CUDA)
        for r in range(len(requests)):
            table[r] = torch.randperm(64, device=CUDA, generator=g)[:pages] + 1
        starts, pos, owner = [0], [], []
        for r, (first, n) in enumerate(requests):
            pos.append(torch.arange(first, first + n, device=CUDA))
            owner.append(torch.full((n,), r, device=CUDA))
            starts.append(starts[-1] + n)
        starts += [starts[-1]] * empty
        pos = torch.cat([*pos, torch.full((pad,), -1, device=CUDA)]).int()
        owner = torch.cat([*owner, torch.zeros(pad, device=CUDA)]).long()
        visible = ((pos + 1) // 4).int()
        cu = torch.tensor(starts, dtype=torch.int32, device=CUDA)
        metadata = SimpleNamespace(
            num_decode_tokens=0, compress_ratio=4, block_table=table,
            query_start_loc=cu, logical_positions=pos.long(), max_seq_len=max_len,
        )  # fmt: skip
        out = torch.full((tokens, 512), -7, dtype=torch.int32, device=CUDA)
        theirs = out.clone()

        def ours(q=q, keys=keys, metadata=metadata, visible=visible, out=out):
            if not qsa_select.select_fused(q, keys, metadata, visible, out):
                raise RuntimeError("select_fused declined a case it should take")

        def stock(q=q, keys=keys, table=table, cu=cu, visible=visible, m=max_len,
                  out=theirs):  # fmt: skip
            qsa_select_paged_prefill(q, keys, table, cu, visible, 2048, 4, m, out, m)

        ours()
        first = out.clone()
        ours()
        want = reference_selection(q, keys, table, owner, visible)
        wrong = int((first != want).any(1).sum())
        repeat = bool(torch.equal(first, out))
        report("select", tokens, stock, ours, {
            "case": name, "rows_wrong": wrong, "repeat_identical": repeat,
        }, ok=wrong == 0 and repeat)  # fmt: skip


FAILED: list[str] = []


def report(kernel: str, tokens: int, stock, ours, facts: dict, ok: bool) -> None:
    if not ok:
        FAILED.append(f"{kernel}:{tokens}")
    row = {"kernel": kernel, "tokens": tokens, "ok": bool(ok), **facts}
    row |= {"stock_ms": time_ms(stock), "ours_ms": time_ms(ours)}
    print(json.dumps(row), flush=True)


def main() -> None:
    checks = {"combine": combine, "down_up": down_up, "select": select}
    for name in sys.argv[1:] or checks:
        checks[name]()
    print("FAILED " + " ".join(FAILED) if FAILED else "ALL_OK")
    raise SystemExit(bool(FAILED))


if __name__ == "__main__":
    main()

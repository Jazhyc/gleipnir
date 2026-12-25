"""Check and time the Hopper kernels on one H100 before any training.

python -m experiments.training.tokengate_pilot.kernels --output FILE
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

HEADS, GROUPS, DIM = 16, 2, 256
SCALE = DIM**-0.5
LIMIT = 0.03


def relative(got: torch.Tensor, want: torch.Tensor) -> float:
    return float((got.float() - want.float()).norm() / want.float().norm())


def selection(tokens: int, budget: int = 2048) -> torch.Tensor:
    """Random causal 4-token blocks per query, as the indexer lays them out:
    ``[1, S, budget + 3]`` with -1 for unused slots."""
    blocks = tokens // 4 + 1
    order = torch.rand(tokens, blocks, device="cuda")
    complete = (torch.arange(tokens, device="cuda") + 1) // 4
    late = torch.arange(blocks, device="cuda")[None] >= complete[:, None]
    chosen = order.masked_fill(late, -1).topk(min(budget // 4, blocks), 1)
    first = chosen.indices.masked_fill(chosen.values < 0, -1)
    offsets = torch.arange(4, device="cuda")
    keys = torch.where(first[..., None] < 0, -1, first[..., None] * 4 + offsets)
    tail = complete[:, None] * 4 + offsets[:3]
    tail = tail.masked_fill(tail > torch.arange(tokens, device="cuda")[:, None], -1)
    return torch.cat((keys.flatten(1), tail), 1)[None].int()


def timed(function: Callable[..., Any], *args: Any, repeats: int = 5) -> float:
    function(*args)
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(repeats):
        function(*args)
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / repeats * 1e3


def step(kernel: Callable, inputs: list[torch.Tensor], weight: torch.Tensor) -> list:
    leaves = [x.detach().clone().requires_grad_() for x in inputs]
    out = kernel(*leaves)
    return [out.detach(), *torch.autograd.grad((out.float() * weight).sum(), leaves)]


def attend(kernel: Callable, indices: torch.Tensor) -> Callable:
    return lambda q, k, v, *gate: kernel(q, k, v, indices, SCALE, *gate)


def attention() -> dict[str, Any]:
    from gleipnir.kernels import flex_qsa, gated_qsa, tilelang_qsa
    from gleipnir.training.backends.qwen4_token_gate import channel_attention
    from gleipnir.training.token_gate import reference_gated_attention

    def tilelang(q, k, v, indices, scale):
        moved = (x.transpose(1, 2).contiguous() for x in (q, k, v))
        return tilelang_qsa.qsa_sparse_gqa(*moved, indices, scale=scale)

    def flex(q, k, v, indices, scale):
        options = flex_qsa.KERNEL_OPTIONS
        return flex_qsa.flex_qsa(q, k, v, indices, scale, options)

    kernels = {"tilelang": tilelang, "flex": flex}
    report: dict[str, Any] = {"errors": {}, "milliseconds": {}}

    def inputs(tokens: int) -> tuple[list[torch.Tensor], torch.Tensor]:
        shapes = (HEADS, GROUPS, GROUPS)
        qkv = [torch.randn(1, h, tokens, DIM, device="cuda").bfloat16() for h in shapes]
        return qkv, torch.randn(1, tokens, HEADS, DIM, device="cuda")

    torch.manual_seed(0)
    tokens = 3000
    qkv, weight = inputs(tokens)
    indices = selection(tokens)
    gate = [
        torch.rand(HEADS, device="cuda") * 5 + 0.5,
        torch.randn(tokens, device="cuda") * 2,
        torch.rand(HEADS, tokens, device="cuda") * 0.3 + 0.7,
    ]
    plain = [torch.zeros_like(gate[0]), gate[1], torch.ones_like(gate[2])]
    for gated, extra in ((False, plain), (True, gate)):
        want = step(attend(reference_gated_attention, indices), [*qkv, *extra], weight)
        names = ("output", "dq", "dk", "dv", "dgain", "dscores", "dtemperature")
        candidates = dict(kernels)
        if gated:
            candidates = {n: channel_attention(f) for n, f in kernels.items()}
            candidates["native"] = gated_qsa.gated_qsa
        for name, kernel in candidates.items():
            leaves = [*qkv, *extra] if gated else qkv
            got = step(attend(kernel, indices), leaves, weight)
            report["errors"][f"{name}{'-gated' if gated else ''}"] = {
                n: relative(a, b)
                for n, a, b in zip(names[: len(got)], got, want, strict=False)
            }
    del want
    for tokens in (2048, 8192, 16384, 29000):
        qkv, weight = inputs(tokens)
        indices = selection(tokens)
        scores = torch.randn(tokens, device="cuda")
        extra = [gate[0], scores, torch.ones(HEADS, tokens, device="cuda")]
        row: dict[str, float] = {}
        for name, sparse in kernels.items():
            if name == "flex" and tokens > 16384:
                continue  # random blocks touch every tile, Flex's worst case
            row[name] = timed(step, attend(sparse, indices), qkv, weight)
            gated = attend(channel_attention(sparse), indices)
            row[f"{name}-gated"] = timed(step, gated, [*qkv, *extra], weight)
        native = attend(gated_qsa.gated_qsa, indices)
        row["native-gated"] = timed(step, native, [*qkv, *extra], weight)
        with torch.no_grad():
            row["tilelang forward"] = timed(attend(tilelang, indices), *qkv)
            row["native-gated forward"] = timed(native, *qkv, *extra)
        mask, _ = flex_qsa.qsa_block_mask(indices, tokens)
        row["tiles"] = int(mask.kv_num_blocks.sum() + mask.full_kv_num_blocks.sum())
        report["milliseconds"][tokens] = row
        print(tokens, row, flush=True)
    return report


# Queries, key tile and pipeline stages of the forward, then the backward.
BLOCK_SIZES = (
    (16, 64, 1, 8, 64, 1),
    (16, 32, 2, 8, 32, 2),
    (8, 64, 2, 8, 32, 1),
    (16, 32, 1, 16, 32, 1),
)


def selections(path: Path) -> dict[str, Any]:
    """Time and compare the attention kernels on key selections of real packs."""
    from gleipnir.kernels import flex_qsa, gated_qsa, qsa_qblock, tilelang_qsa

    def tilelang(q, k, v, indices, scale):
        moved = (x.transpose(1, 2).contiguous() for x in (q, k, v))
        return tilelang_qsa.qsa_sparse_gqa(*moved, indices, scale=scale)

    def flex(q, k, v, indices, scale):
        options = flex_qsa.KERNEL_OPTIONS
        return flex_qsa.flex_qsa(q, k, v, indices, scale, options)

    def blocked(options: dict[str, Any]) -> Callable:
        def kernel(q, k, v, indices, scale):
            moved = (x.transpose(1, 2) for x in (q, k, v))
            return qsa_qblock.portable_qblock_qsa(
                *moved, indices, scale, options=options
            )

        return kernel

    kernels = {
        "tilelang": tilelang,
        "flex": flex,
    }
    for fq, ft, fs, bq, bt, bs in BLOCK_SIZES:
        options = {
            "forward": {"queries": fq, "key_tile": ft, "num_stages": fs},
            "backward": {"queries": bq, "key_tile": bt, "num_stages": bs},
        }
        kernels[f"qblock f{fq}/{ft}/{fs} b{bq}/{bt}/{bs}"] = blocked(options)
    report: dict[str, Any] = {"errors": {}, "milliseconds": {}}
    torch.manual_seed(0)
    found = torch.load(path)
    lengths = sorted(found)
    picked = sorted({lengths[len(lengths) * i // 6] for i in range(6)} | {lengths[-1]})
    for tokens in picked:
        indices = found[tokens].cuda()
        qkv = [
            torch.randn(1, h, tokens, DIM, device="cuda").bfloat16()
            for h in (HEADS, GROUPS, GROUPS)
        ]
        weight = torch.randn(1, tokens, HEADS, DIM, device="cuda")
        want = step(attend(tilelang, indices), qkv, weight)
        row: dict[str, Any] = {}
        for name, kernel in kernels.items():
            try:
                got = step(attend(kernel, indices), qkv, weight)
            except Exception as error:  # a block size that does not fit
                row[name] = repr(error)[:120]
                continue
            report["errors"][f"{name}@{tokens} against tilelang"] = {
                n: relative(a, b)
                for n, a, b in zip(("output", "dq", "dk", "dv"), got, want, strict=True)
            }
            del got
            row[name] = timed(step, attend(kernel, indices), qkv, weight, repeats=3)
            with torch.no_grad():
                row[f"{name} forward"] = timed(attend(kernel, indices), *qkv, repeats=3)
        gate = [
            torch.ones(HEADS, device="cuda"),
            torch.randn(tokens, device="cuda"),
            torch.ones(HEADS, tokens, device="cuda"),
        ]
        leaves, results = [*qkv, *gate], []
        default = gated_qsa.QBLOCK_MIN_TOKENS
        for name, minimum in (("native", tokens + 1), ("qblock", 0)):
            gated_qsa.QBLOCK_MIN_TOKENS = minimum
            native = attend(gated_qsa.gated_qsa, indices)
            results.append(step(native, leaves, weight))
            row[f"gated {name}"] = timed(step, native, leaves, weight)
        gated_qsa.QBLOCK_MIN_TOKENS = default
        names = ("output", "dq", "dk", "dv", "dgain", "dscores", "dtemperature")
        report["errors"][f"gated qblock@{tokens} against native"] = {
            n: relative(a, b) for n, a, b in zip(names, *results[::-1], strict=True)
        }
        del results
        report["milliseconds"][tokens] = row
        print(tokens, row, flush=True)
    return report


def gated_delta() -> dict[str, Any]:
    from cudnn import fla as cudnn_fla
    from cudnn.fla import gated_delta_rule as shim
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    fast = cudnn_fla.make_chunk_gated_delta_rule(chunk_gated_delta_rule)
    report: dict[str, Any] = {"errors": {}, "milliseconds": {}}

    def case(cuts: list[int]) -> tuple[list[torch.Tensor], torch.Tensor, torch.Tensor]:
        tokens, heads, dim = cuts[-1], 16, 128
        q, k, v = (
            torch.randn(1, tokens, heads, dim, device="cuda").bfloat16()
            for _ in range(3)
        )
        g = -torch.rand(1, tokens, heads, device="cuda") * 0.2
        beta = torch.rand(1, tokens, heads, device="cuda").bfloat16()
        weight = torch.randn(1, tokens, heads, dim, device="cuda")
        return [q, k, v, g, beta], weight, torch.tensor(cuts, device="cuda").int()

    def call(function: Callable, cumulative: torch.Tensor) -> Callable:
        return lambda q, k, v, g, b: function(
            q, k, v, g, b, use_qk_l2norm_in_kernel=True, cu_seqlens=cumulative
        )[0]

    def sequential(q, k, v, g, beta, cumulative):
        """The rule token by token in FP32, one row at a time."""
        outputs = []
        q, k = (torch.nn.functional.normalize(x.float(), dim=-1) for x in (q, k))
        scale = q.shape[-1] ** -0.5
        for start, end in zip(cumulative[:-1], cumulative[1:], strict=True):
            state = q.new_zeros(q.shape[2], q.shape[3], v.shape[3])
            for t in range(int(start), int(end)):
                state = state * g[0, t].float().exp()[:, None, None]
                key = k[0, t]
                error = v[0, t].float() - torch.einsum("hkv,hk->hv", state, key)
                error = error * beta[0, t].float()[:, None]
                state = state + key[..., None] * error[:, None]
                outputs.append(torch.einsum("hkv,hk->hv", state, q[0, t]) * scale)
        return torch.stack(outputs)[None]

    torch.manual_seed(0)
    inputs, weight, cumulative = case([0, 301, 312, 700])
    want = step(
        lambda *x: sequential(*x, cumulative.tolist()),
        inputs,
        weight,
    )
    names = ("output", "dq", "dk", "dv", "dg", "dbeta")
    for name, function in (("cudnn", fast), ("fla", chunk_gated_delta_rule)):
        got = step(call(function, cumulative), inputs, weight)
        report["errors"][name] = {
            n: relative(a, b) for n, a, b in zip(names, got, want, strict=True)
        }
    report["cudnn_path"] = str(shim.last_path())
    for tokens in (8192, 16384, 29000):
        inputs, weight, cumulative = case([0, tokens])
        report["milliseconds"][tokens] = {
            name: timed(step, call(function, cumulative), inputs, weight)
            for name, function in (("cudnn", fast), ("fla", chunk_gated_delta_rule))
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    checks = {"attention": attention, "gated_delta": gated_delta}
    parser.add_argument("--checks", nargs="+", choices=checks, default=list(checks))
    parser.add_argument("--selections", type=Path, help="saved by tune.py")
    args = parser.parse_args()
    if args.selections is not None:
        checks["selections"] = lambda: selections(args.selections)
        args.checks = ["selections"]
    report: dict[str, Any] = {"gpu": torch.cuda.get_device_name(), "limit": LIMIT}
    failed = []
    for name in args.checks:
        try:
            report[name] = checks[name]()
        except Exception as error:  # one broken kernel must not hide the others
            report[name] = {"failure": repr(error)}
            failed.append(name)
            continue
        for kernel, errors in report[name]["errors"].items():
            if not all(value <= LIMIT for value in errors.values()):
                failed.append(f"{name}/{kernel}")
    report["failed"] = failed
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()

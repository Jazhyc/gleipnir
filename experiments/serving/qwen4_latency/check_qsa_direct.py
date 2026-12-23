"""The direct sparse-attention kernel (`qsa_direct.py`) on a GPU, against an
FP32 reference and the kernel vLLM calls, on random caches and selections.

Passes when, for BF16 and for E4M3 queries, its error is at most 1.1 times that
of vLLM's kernel on the same query type; repeats, a cache interleaved with other
layers and a replayed CUDA graph give equal bytes; and the counters return to 0.

    python -m experiments.serving.qwen4_latency.check_qsa_direct
"""

from __future__ import annotations

import json
import os
from types import SimpleNamespace

import torch

from experiments.serving.qwen4_latency.check_finalize import milliseconds
from experiments.serving.qwen4_latency.qsa_direct import (
    DIM,
    GROUP,
    HEADS,
    KV_HEADS,
    PAIR,
    RATIO,
    ROW,
    TOPK,
    prefill_direct,
    prepare_direct,
    scratch,
)

PAGE = 2112
# (cached tokens, new tokens) of each request; the third and last hold two.
CASES = (
    ((0, 1717),),
    ((0, 7665),),
    ((0, 2005), (4224, 3001)),
    ((0, 28744),),
    ((57024, 4099),),
    ((2112, 9001), (0, 9002)),
)
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def selection(positions: torch.Tensor, g: torch.Generator) -> torch.Tensor:
    """512 ascending complete blocks per row, mostly shared by neighbours."""
    rows = []
    for part in positions.split(1024):
        blocks = int(part[-1] + 1) // RATIO
        width = max(blocks, TOPK)
        groups = (len(part) + GROUP - 1) // GROUP
        score = torch.rand(groups, width, device="cuda", generator=g)
        score = score.repeat_interleave(GROUP, 0)[: len(part)]
        score += 0.2 * torch.rand(len(part), width, device="cuda", generator=g)
        hidden = torch.arange(width, device="cuda") >= (part[:, None] + 1) // RATIO
        score.masked_fill_(hidden, -1)
        top = score.topk(TOPK, 1)
        ids = top.indices.masked_fill(top.values < 0, 1 << 30).sort(1).values
        rows.append(ids.masked_fill(ids == 1 << 30, -1).int())
    return torch.cat(rows)


def decoded(rows: torch.Tensor) -> torch.Tensor:
    """FP32 values of packed NVFP4 rows [..., 144]."""
    data, scales = rows[..., : DIM // 2], rows[..., DIM // 2 :]
    codes = torch.stack((data & 15, data >> 4), -1).flatten(-2).long()
    values = torch.tensor(E2M1, device="cuda")[codes & 7]
    values = torch.where(codes >= 8, -values, values)
    scales = scales.contiguous().view(torch.float8_e4m3fn).float()
    return values * scales.repeat_interleave(16, -1)


def make_case(requests: tuple, stride: int) -> SimpleNamespace:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_store_nvfp4_cache

    g = torch.Generator(device="cuda").manual_seed(sum(sum(r) for r in requests))

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    longest = max(cached + new for cached, new in requests)
    width = -(-longest // PAGE) + 1
    pages = len(requests) * width
    token, row = KV_HEADS * PAIR, ROW
    cache = torch.zeros(
        pages * PAGE * token * stride, dtype=torch.uint8, device="cuda"
    ).as_strided((pages, PAGE, KV_HEADS, PAIR), (stride * PAGE * token, token, PAIR, 1))
    k, v = cache[..., :row], cache[..., row:]
    table = torch.randperm(pages, generator=g, device="cuda").int().view(-1, width)
    gate_qkv = rand(sum(n for _, n in requests), 2 * (HEADS + KV_HEADS) * DIM)
    gate_qkv = gate_qkv.bfloat16()
    case = SimpleNamespace(k=k, v=v, table=table)
    queries, positions, owners, selected, offsets, start = [], [], [], [], [], 0
    for index, (cached, new) in enumerate(requests):
        length = cached + new
        slots = torch.arange(length, device="cuda")
        slots = table[index, slots // PAGE].long() * PAGE + slots % PAGE
        keys = rand(length, KV_HEADS, DIM)
        qsa_store_nvfp4_cache(k, slots, keys.bfloat16())
        qsa_store_nvfp4_cache(v, slots, rand(length, KV_HEADS, DIM).bfloat16())
        at = torch.arange(cached, length, device="cuda")
        ids = selection(at, g)
        # Point each query at one token it can see, so weights are uneven.
        block = ids.gather(1, ((ids >= 0).sum(1, keepdim=True) - 1).clamp(min=0) // 2)
        target = (block[:, 0].clamp(min=0) * RATIO).minimum(at)
        aimed = keys[target].repeat_interleave(HEADS // KV_HEADS, 1)
        strength = 0.5 * torch.rand(new, HEADS, 1, device="cuda", generator=g)
        queries.append(0.7 * rand(new, HEADS, DIM) + strength * aimed)
        positions.append(at)
        owners.append(torch.full_like(at, index))
        selected.append(ids)
        offsets += range(start, start + new, GROUP)
        start += new
    case.q = torch.cat(queries).bfloat16()
    case.positions = torch.cat(positions)
    case.owners = torch.cat(owners)
    case.ids = torch.cat(selected)
    case.gate = gate_qkv[:, : 2 * HEADS * DIM].view(start, HEADS, 2, DIM)[:, :, 1]
    case.lengths = [new for _, new in requests]
    case.max_len = width * PAGE
    case.metadata = SimpleNamespace(
        group=GROUP,
        routes=len(offsets),
        qo_indptr=torch.tensor([*offsets, start], dtype=torch.int32, device="cuda"),
        max_seq_len=case.max_len,
        device=case.q.device,
    )
    return case


def reference(case: SimpleNamespace, rows: torch.Tensor) -> torch.Tensor:
    ids, at = case.ids[rows], case.positions[rows]
    tail = torch.where((at + 1) % RATIO > 0, (at + 1) // RATIO, -1)
    blocks = torch.cat((ids, tail[:, None]), 1).long()
    tokens = blocks[..., None] * RATIO + torch.arange(RATIO, device="cuda")
    seen = ((blocks[..., None] >= 0) & (tokens <= at[:, None, None])).flatten(1)
    tokens = tokens.flatten(1).clamp(min=0)
    tokens = tokens.minimum(at[:, None])
    page = case.table[case.owners[rows][:, None], tokens // PAGE].long()
    k = decoded(case.k[page, tokens % PAGE])  # [rows, tokens, KV heads, dim]
    v = decoded(case.v[page, tokens % PAGE])
    q = case.q[rows].float().view(len(rows), KV_HEADS, -1, DIM)
    logits = torch.einsum("rhqd,rthd->rhqt", q, k) / DIM**0.5
    logits.masked_fill_(~seen[:, None, None], -torch.inf)
    out = torch.einsum("rhqt,rthd->rhqd", logits.softmax(-1), v).flatten(1, 2)
    return out * case.gate[rows].float().sigmoid()


def vllm_kernel(case: SimpleNamespace, q: torch.Tensor, out: torch.Tensor):
    """The kernel vLLM calls now, with its own copy of the gate."""
    from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4

    offsets = [0]
    for length in case.lengths:
        offsets.append(offsets[-1] + length)
    os.environ["GLEIPNIR_QSA_DIRECT"] = "0"
    arguments = (HEADS, KV_HEADS, DIM, PAGE, case.max_len, TOPK, RATIO, q.device)
    empty = torch.empty(0, dtype=torch.uint8, device="cuda")
    plan = qsa_nvfp4.build_qsa_nvfp4_primts_metadata(
        offsets, *arguments, True, 8, 8, workspace_buffer=empty
    )
    size = qsa_nvfp4.qsa_nvfp4_workspace_size(
        offsets[-1], plan.routes, plan.group, *arguments, False
    )
    plan.workspace_buffer = torch.zeros(size, dtype=torch.uint8, device="cuda")
    plan.cache_group = (str(q.dtype), str(id(case)))
    gate = case.gate.contiguous()

    def run() -> None:
        qsa_nvfp4.qsa_nvfp4_primts_attention(
            q, case.k, case.v, case.ids, case.table, case.owners.int(),
            case.positions, plan, RATIO, True, out, gate,
        )  # fmt: skip

    return run, plan.group


def main() -> None:
    ok = True
    for requests in CASES:
        case, spread = make_case(requests, 1), make_case(requests, 3)
        prepare_direct(case.metadata)
        rows = torch.linspace(0, len(case.q) - 1, 128, device="cuda").long()
        exact = reference(case, rows)
        line: dict = {"requests": requests}
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            name = "bf16" if dtype == torch.bfloat16 else "fp8"
            q = case.q.to(dtype)
            out = torch.empty_like(case.q)

            def direct(q=q, out=out, case=case):
                os.environ["GLEIPNIR_QSA_DIRECT"] = "1"
                done = prefill_direct(
                    q, case.k, case.v, case.ids, case.table, case.owners.int(),
                    case.positions, case.metadata, GROUP, RATIO, True, out, case.gate,
                )  # fmt: skip
                assert done, "declined"

            def error(out=out, exact=exact, rows=rows):
                return ((out[rows].float() - exact).norm() / exact.norm()).item()

            stock, group = vllm_kernel(case, q, out)
            stock()
            theirs = error()
            line |= {f"{name}_vllm_error": theirs, "vllm_group": group}
            line[f"{name}_vllm_ms"] = round(milliseconds(stock), 4)
            out.fill_(7)
            direct()
            mine, first = error(), out.clone()
            line[f"{name}_error"] = mine
            line[f"{name}_ms"] = round(milliseconds(direct), 4)

            same = True
            for _ in range(5):
                out.fill_(7)
                direct()
                same &= torch.equal(out, first)
            out.fill_(7)
            direct(case=spread)
            interleaved = torch.equal(out, first)

            buffer = torch.zeros_like(q)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                direct(q=buffer)
            buffer.copy_(q)
            replays = True
            for _ in range(2):
                out.fill_(7)
                graph.replay()
                replays &= torch.equal(out, first)
            zero = not any(int(t.any()) for t in scratch(q.device)[2:])
            checks = {
                "accurate": mine <= 1.1 * theirs,
                "repeats": same,
                "interleaved": interleaved,
                "graph": replays,
                "counters_zero": zero,
            }
            ok &= all(checks.values())
            line[name] = checks
        print(json.dumps(line), flush=True)
    print(json.dumps({"ok": ok}))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

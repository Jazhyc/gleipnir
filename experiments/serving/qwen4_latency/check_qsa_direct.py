"""The direct sparse-attention kernel (`qsa_direct.py`) on a GPU, against an
FP32 reference and the kernel vLLM calls, on random caches and selections.

Passes when, for BF16 queries and for each kernel variant of E4M3 queries, its
error is at most 1.1 times that of vLLM's kernel on the same query type;
repeats, a cache interleaved with other layers and a replayed CUDA graph give
equal bytes; the counters return to 0; and "packed" gives the bytes of "round3".

``--selections`` times the variants on block ids dumped from the server instead,
with random queries and K/V, so it cannot judge "defer": how often a row's
maximum grows depends on the real scores. "hot" points every page at one, so
that loads hit the L2 cache.

    python -m experiments.serving.qwen4_latency.check_qsa_direct
    python -m experiments.serving.qwen4_latency.check_qsa_direct \
        --selections results/qwen4_latency/r3_selections
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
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
    VARIANTS,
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
    """The kernel vLLM calls now, with its own copy of the gate, in the groups of
    16 that the server uses (patch ``qsa_nvfp4_g16``)."""
    from unittest.mock import patch

    from flashinfer.attention.prims_ts import decode
    from vllm.models.qwen4_exp.nvidia.ops import qsa_nvfp4

    offsets = [0]
    for length in case.lengths:
        offsets.append(offsets[-1] + length)
    os.environ["GLEIPNIR_QSA_DIRECT"] = "0"
    arguments = (HEADS, KV_HEADS, DIM, PAGE, case.max_len, TOPK, RATIO, q.device)
    empty = torch.empty(0, dtype=torch.uint8, device="cuda")
    policy = "suggest_q_token_kv_block_sparse_group_size"
    with patch.object(decode, policy, lambda *_, **__: GROUP):
        plan = qsa_nvfp4.build_qsa_nvfp4_primts_metadata(
            offsets, *arguments, True, 8, 8, workspace_buffer=empty
        )
    assert plan.group == GROUP, plan.group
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

    return run


def direct_kernel(case: SimpleNamespace, q: torch.Tensor, out: torch.Tensor, name: str):
    def run() -> None:
        os.environ |= {"GLEIPNIR_QSA_DIRECT": "1", "GLEIPNIR_QSA_KERNEL": name}
        done = prefill_direct(
            q, case.k, case.v, case.ids, case.table, case.owners.int(),
            case.positions, case.metadata, GROUP, RATIO, True, out, case.gate,
        )  # fmt: skip
        assert done, "declined"

    return run


def check_random() -> bool:
    ok = True
    for requests in CASES:
        case, spread = make_case(requests, 1), make_case(requests, 3)
        prepare_direct(case.metadata)
        rows = torch.linspace(0, len(case.q) - 1, 128, device="cuda").long()
        exact = reference(case, rows)
        line: dict = {"requests": requests}
        out = torch.empty_like(case.q)

        def error(out=out, exact=exact, rows=rows):
            return ((out[rows].float() - exact).norm() / exact.norm()).item()

        round3 = None
        for dtype, name in (
            (torch.bfloat16, "round3"),
            *((torch.float8_e4m3fn, name) for name in VARIANTS),
        ):
            q = case.q.to(dtype)
            label = name if dtype == torch.float8_e4m3fn else "bf16"
            if name == "round3":  # the first variant of each query type
                stock = vllm_kernel(case, q, out)
                stock()
                theirs, vllm_ms = error(), round(milliseconds(stock), 4)
            direct = direct_kernel(case, q, out, name)
            out.fill_(7)
            direct()
            mine, first = error(), out.clone()
            ms = round(milliseconds(direct), 4)

            same = True
            for _ in range(5):
                out.fill_(7)
                direct()
                same &= torch.equal(out, first)
            out.fill_(7)
            direct_kernel(spread, q, out, name)()
            interleaved = torch.equal(out, first)

            buffer = torch.zeros_like(q)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                direct_kernel(case, buffer, out, name)()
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
            if label == "round3":
                round3 = first
            elif label == "packed":
                checks["bytes_of_round3"] = torch.equal(first, round3)
            ok &= all(checks.values())
            line[label] = {
                "error": mine, "vllm_error": theirs, "ms": ms, "vllm_ms": vllm_ms,
                "failed": [check for check, passed in checks.items() if not passed],
            }  # fmt: skip
        print(json.dumps(line), flush=True)
    return ok


def time_selections(folder: Path) -> None:
    for path in sorted(folder.glob("*.pt")):
        dump = torch.load(path, map_location="cuda", weights_only=True)
        at = dump["positions"].long()
        case = make_case(((0, int(at[-1]) + 1),), 1)
        assert len(case.q) == len(at), "a dump of one uncached prompt is needed"
        case.ids, case.positions = dump["ids"].int().contiguous(), at
        prepare_direct(case.metadata)
        q, out = case.q.to(torch.float8_e4m3fn), torch.empty_like(case.q)
        pages = case.table.clone()
        for hot in (False, True):
            case.table.copy_(torch.zeros_like(pages) if hot else pages)
            runs = {"vllm": vllm_kernel(case, q, out)}
            runs |= {name: direct_kernel(case, q, out, name) for name in VARIANTS}
            times: dict[str, list[float]] = {name: [] for name in runs}
            for _ in range(3):  # interleaved, so that drift hits all alike
                for name, run in runs.items():
                    times[name].append(milliseconds(run, 20))
            line = {"file": path.name, "layer": dump["layer"], "hot": hot}
            line["ms"] = {name: round(min(t), 3) for name, t in times.items()}
            print(json.dumps(line), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--selections", type=Path)
    args = parser.parse_args()
    if args.selections:
        time_selections(args.selections)
        return
    ok = check_random()
    print(json.dumps({"ok": ok}))
    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

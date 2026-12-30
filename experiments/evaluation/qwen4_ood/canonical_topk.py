"""Make Qwen 4's sparse-attention block selection repeatable in the pinned vLLM.

The stock GPU top-k may keep different blocks, or order them differently, when
scores tie (vllm-project/vllm#67044). This edits the installed
``qsa_indexer.py`` so that ``_topk`` returns one canonical answer: the highest
scores, ties to the earliest block, indices ascending, ``-1`` padding. Any
result it returns is also a valid result of the stock kernel. The edit applies
only to the audited file and leaves a ``.stock`` copy beside it.

Usage: python -m experiments.evaluation.qwen4_ood.canonical_topk [--revert]"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from typing import Any

STOCK_SHA256 = "797514a28795df414cf9d7266c6156d6e36485a149445abf1462ac0f115a69d6"
ANCHOR = "    # gvr_2 where it can run, else the cooperative/persistent chain.\n"
CALL = (
    "    from experiments.evaluation.qwen4_ood.canonical_topk import canonical_topk\n"
    "\n"
    "    canonical_topk(\n"
    "        logits, visible_blocks, token_topk // compress_ratio, block_indices\n"
    "    )\n"
    "    return\n"
)
CHUNK_ELEMENTS = 1 << 27  # bounds the sort's temporary memory


def canonical_topk(
    logits: Any, visible_blocks: Any, block_topk: int, block_indices: Any
) -> None:
    """Fill ``block_indices`` (rows, block_topk) from ``logits`` (rows, width);
    only a row's first ``visible_blocks`` columns are candidates."""
    import torch

    rows, width = logits.shape
    columns = torch.arange(width, device=logits.device)
    keep = min(block_topk, width)
    step = max(1, CHUNK_ELEMENTS // width)
    mode = os.environ.get("GLEIPNIR_CANONICAL_TOPK", "sort")
    # "stock": vLLM's own prefill top-k picks a valid set, then ties at its
    # k-th score are settled canonically (the k-th score is the same for every
    # valid top-k). Falls back to the sort where the stock kernel cannot run.
    stock = mode == "stock" and stock_prefill_topk(
        logits, visible_blocks, block_topk, block_indices
    )
    settle = os.environ.get("GLEIPNIR_CANONICAL_SETTLE", "triton")
    if stock and settle in ("triton", "split"):
        (settle_split if settle == "split" else settle_ties)(
            logits, visible_blocks, keep, block_indices
        )
        record_last_row(logits, visible_blocks, block_indices, keep)
        return
    for start in range(0, rows, step):
        part = slice(start, start + step)
        hidden = columns >= visible_blocks[part, None]
        scores = logits[part].masked_fill(hidden, float("-inf"))
        if stock or mode == "threshold":
            kth = stock_kth(logits[part], block_indices[part], keep) if stock else None
            threshold_select(scores, hidden, keep, block_indices[part], columns, kth)
            continue
        order = torch.sort(scores, dim=1, descending=True, stable=True).indices
        chosen = order[:, :keep]
        # Hidden columns sort behind every block index, then become padding.
        chosen = chosen.masked_fill(chosen >= visible_blocks[part, None], width)
        chosen = torch.sort(chosen, dim=1).values
        out = block_indices[part]
        out.fill_(-1)
        out[:, :keep] = chosen.masked_fill(chosen == width, -1).to(out.dtype)
    record_last_row(logits, visible_blocks, block_indices, keep)


def stock_prefill_topk(
    logits: Any, visible_blocks: Any, block_topk: int, block_indices: Any
) -> bool:
    """Run vLLM's own prefill top-k into ``block_indices``: gvr_2 where it
    applies (as ``_topk`` would choose it), ``persistent_topk`` on an H100
    (SM90), which gvr_2 does not support; False otherwise."""
    try:
        from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as stock
    except ImportError:
        return False
    rows, width = logits.shape
    if width >= block_topk and stock.current_platform.is_device_capability(90):
        import torch

        workspace = torch.empty(
            stock._TOPK_WORKSPACE_BYTES, dtype=torch.uint8, device=logits.device
        )
        torch.ops._C.persistent_topk(
            logits, visible_blocks, block_indices, workspace, block_topk, width
        )
        return True
    starts = getattr(stock, "_gvr2_prefill_zero_starts", None)
    if (
        width < block_topk
        or starts is None
        or starts.numel() < rows
        or not stock.use_gvr2_topk("auto", block_topk, width)
    ):
        return False
    stock._gvr2_topk(logits, visible_blocks, block_topk, block_indices, True)
    return True


_SETTLE_KERNEL: Any = None


def settle_ties(
    logits: Any, visible_blocks: Any, keep: int, block_indices: Any
) -> None:
    """In place: turn ``block_indices`` (any valid top-``keep``, -1 padded)
    into the canonical answer in one pass per row (Triton): the k-th largest
    score comes from the given set, then every visible score above it and the
    earliest ties at it are written in ascending order, -1 after."""
    global _SETTLE_KERNEL
    if _SETTLE_KERNEL is None:
        _SETTLE_KERNEL = _settle_kernel()
    rows, width = logits.shape
    if rows == 0:
        return
    _SETTLE_KERNEL[(rows,)](
        logits,
        logits.stride(0),
        visible_blocks,
        block_indices,
        block_indices.stride(0),
        block_indices.shape[1],
        width,
        KEEP=keep,
        K_POW2=1 << (keep - 1).bit_length(),
        BLOCK=1024,
    )


_SPLIT_KERNELS: Any = None
SPLIT_COLUMNS = 8192  # columns per tie-counting program
SPLIT_MIN_WIDTH = 8192  # blocks (32K tokens); below, settle_ties is faster


def settle_split(
    logits: Any, visible_blocks: Any, keep: int, block_indices: Any
) -> None:
    """``settle_ties``'s answer with the row scan only where needed
    (``GLEIPNIR_CANONICAL_SETTLE=split``): a valid top-k holds every score
    above its k-th and some of the ties at it, so when a row has no tie at the
    k-th score outside the given set (or fewer blocks than k are visible), the
    canonical answer is the given set in ascending order. Parallel programs
    count each row's ties; rows that have extra ties run settle_ties' scan."""
    import torch

    global _SPLIT_KERNELS, _SETTLE_KERNEL
    if logits.shape[1] < SPLIT_MIN_WIDTH:  # one row pass is faster on short rows
        settle_ties(logits, visible_blocks, keep, block_indices)
        return
    if _SPLIT_KERNELS is None:
        _SPLIT_KERNELS = _split_kernels()
    if _SETTLE_KERNEL is None:
        _SETTLE_KERNEL = _settle_kernel()
    kth_kernel, count_kernel, finish_kernel = _SPLIT_KERNELS
    rows, width = logits.shape
    if rows == 0:
        return
    k_pow2 = 1 << (keep - 1).bit_length()
    kth = torch.empty(rows, dtype=torch.float32, device=logits.device)
    need = torch.empty(rows, dtype=torch.int32, device=logits.device)
    ties = torch.zeros(rows, dtype=torch.int32, device=logits.device)
    stride = block_indices.stride(0)
    kth_kernel[(rows,)](
        logits, logits.stride(0), block_indices, stride, kth, need,
        KEEP=keep, K_POW2=k_pow2,
    )  # fmt: skip
    splits = triton_cdiv(width, SPLIT_COLUMNS)
    count_kernel[(rows, splits)](
        logits, logits.stride(0), visible_blocks, kth, ties, width,
        COLUMNS=SPLIT_COLUMNS, BLOCK=1024,
    )  # fmt: skip
    finish_kernel[(rows,)](
        logits, logits.stride(0), visible_blocks, block_indices, stride,
        block_indices.shape[1], width, kth, need, ties,
        KEEP=keep, K_POW2=k_pow2, BLOCK=1024,
    )  # fmt: skip


def triton_cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _split_kernels() -> Any:
    import triton
    import triton.language as tl

    @triton.jit
    def kth_of_given(
        logits_ptr, logits_stride, index_ptr, index_stride, kth_ptr, need_ptr,
        KEEP: tl.constexpr, K_POW2: tl.constexpr,
    ):  # fmt: skip
        row = tl.program_id(0).to(tl.int64)
        k = tl.arange(0, K_POW2)
        given = tl.load(index_ptr + row * index_stride + k, mask=k < KEEP, other=-1)
        valid = given >= 0
        values = tl.load(
            logits_ptr + row * logits_stride + tl.where(valid, given, 0),
            mask=valid,
            other=float("inf"),
        )
        kth = tl.min(values, 0)
        full = tl.sum(valid.to(tl.int32), 0) == KEEP
        kth = tl.where(full, kth, float("-inf"))
        need = KEEP - tl.sum((valid & (values > kth)).to(tl.int32), 0)
        tl.store(kth_ptr + row, kth)
        tl.store(need_ptr + row, tl.where(full, need, -1))

    @triton.jit
    def count_ties(
        logits_ptr, logits_stride, visible_ptr, kth_ptr, ties_ptr, width,
        COLUMNS: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        row = tl.program_id(0).to(tl.int64)
        first = tl.program_id(1) * COLUMNS
        visible = tl.minimum(tl.load(visible_ptr + row).to(tl.int32), width)
        if first < visible:
            kth = tl.load(kth_ptr + row)
            count = tl.sum(tl.zeros((BLOCK,), tl.int32), 0)
            for offset in range(0, COLUMNS, BLOCK):
                columns = first + offset + tl.arange(0, BLOCK)
                inside = columns < visible
                x = tl.load(
                    logits_ptr + row * logits_stride + columns,
                    mask=inside,
                    other=float("-inf"),
                )
                count += tl.sum((inside & (x == kth)).to(tl.int32), 0)
            tl.atomic_add(ties_ptr + row, count)

    @triton.jit
    def finish(
        logits_ptr, logits_stride, visible_ptr, index_ptr, index_stride,
        index_width, width, kth_ptr, need_ptr, ties_ptr,
        KEEP: tl.constexpr, K_POW2: tl.constexpr, BLOCK: tl.constexpr,
    ):  # fmt: skip
        row = tl.program_id(0).to(tl.int64)
        need = tl.load(need_ptr + row)
        index = index_ptr + row * index_stride
        if (need < 0) | (tl.load(ties_ptr + row) == need):
            # The given set is canonical: ascending, -1 padding last.
            k = tl.arange(0, K_POW2)
            given = tl.load(index + k, mask=k < KEEP, other=-1)
            big = 2147483647
            ordered = tl.sort(tl.where(given >= 0, given, big), 0)
            tl.store(index + k, tl.where(ordered == big, -1, ordered), mask=k < KEEP)
            for start in range(KEEP, index_width, BLOCK):
                columns = start + tl.arange(0, BLOCK)
                pad = columns < index_width
                tl.store(index + columns, tl.full((BLOCK,), -1, tl.int32), mask=pad)
        else:
            # settle_ties' scan for this row.
            scores = logits_ptr + row * logits_stride
            visible = tl.minimum(tl.load(visible_ptr + row).to(tl.int32), width)
            kth = tl.load(kth_ptr + row)
            count = tl.sum(tl.zeros((1,), tl.int32), 0)
            tied = tl.sum(tl.zeros((1,), tl.int32), 0)
            for start in range(0, visible, BLOCK):
                columns = start + tl.arange(0, BLOCK)
                inside = columns < visible
                x = tl.load(scores + columns, mask=inside, other=float("-inf"))
                tie = (inside & (x == kth)).to(tl.int32)
                rank = tied + tl.cumsum(tie, 0)
                chosen = inside & ((x > kth) | ((tie == 1) & (rank <= need)))
                c = chosen.to(tl.int32)
                slot = count + tl.cumsum(c, 0) - 1
                tl.store(index + slot, columns, mask=chosen)
                count += tl.sum(c, 0)
                tied += tl.sum(tie, 0)
            for start in range(0, index_width, BLOCK):
                columns = start + tl.arange(0, BLOCK)
                pad = (columns >= count) & (columns < index_width)
                tl.store(index + columns, tl.full((BLOCK,), -1, tl.int32), mask=pad)

    return kth_of_given, count_ties, finish


def _settle_kernel() -> Any:
    import triton
    import triton.language as tl

    @triton.jit
    def settle(
        logits_ptr,
        logits_stride,
        visible_ptr,
        index_ptr,
        index_stride,
        index_width,
        width,
        KEEP: tl.constexpr,
        K_POW2: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        scores = logits_ptr + row * logits_stride
        index = index_ptr + row * index_stride
        visible = tl.minimum(tl.load(visible_ptr + row).to(tl.int32), width)
        k = tl.arange(0, K_POW2)
        given = tl.load(index + k, mask=k < KEEP, other=-1).to(tl.int32)
        valid = given >= 0
        values = tl.load(
            scores + tl.where(valid, given, 0), mask=valid, other=float("inf")
        )
        kth = tl.min(values, 0)
        full = tl.sum(valid.to(tl.int32), 0) == KEEP
        kth = tl.where(full, kth, float("-inf"))  # fewer visible: keep them all
        need = KEEP - tl.sum((valid & (values > kth)).to(tl.int32), 0)
        count = tl.sum(tl.zeros((1,), tl.int32), 0)
        ties = tl.sum(tl.zeros((1,), tl.int32), 0)
        # Every given index is read above, before any is overwritten below.
        tl.debug_barrier()
        for start in range(0, visible, BLOCK):
            columns = start + tl.arange(0, BLOCK)
            inside = columns < visible
            x = tl.load(scores + columns, mask=inside, other=float("-inf"))
            tie = (inside & (x == kth)).to(tl.int32)
            rank = ties + tl.cumsum(tie, 0)
            chosen = inside & ((x > kth) | ((tie == 1) & (rank <= need)))
            c = chosen.to(tl.int32)
            slot = count + tl.cumsum(c, 0) - 1
            tl.store(index + slot, columns, mask=chosen)
            count += tl.sum(c, 0)
            ties += tl.sum(tie, 0)
        for start in range(0, index_width, BLOCK):
            columns = start + tl.arange(0, BLOCK)
            pad = (columns >= count) & (columns < index_width)
            tl.store(index + columns, tl.full((BLOCK,), -1, tl.int32), mask=pad)

    return settle


def stock_kth(logits: Any, chosen: Any, keep: int) -> Any:
    """(rows, 1) k-th largest visible score from any valid top-k ``chosen``
    (-1 padded); -inf where fewer than ``keep`` blocks are visible, so that
    every visible block is kept."""
    import torch

    index = chosen[:, :keep].long()
    valid = index >= 0
    values = logits.gather(1, index.clamp(min=0)).float()
    kth = values.masked_fill(~valid, float("inf")).min(1, keepdim=True).values
    full = valid.sum(1, keepdim=True) == keep
    return torch.where(full, kth, torch.full_like(kth, float("-inf")))


def threshold_select(
    scores: Any, hidden: Any, keep: int, out: Any, columns: Any, kth: Any = None
) -> None:
    """The stable sort's selection without sorting (``GLEIPNIR_CANONICAL_TOPK=
    threshold``, or ``stock`` with ``kth`` from the stock kernel): every
    visible score above the k-th largest, then ties at the k-th largest in
    index order, written ascending with ``-1`` padding. ``scores`` has hidden
    columns at -inf; scores must not be NaN."""
    import torch

    if kth is None:
        kth = torch.topk(scores, keep, dim=1).values[:, -1:]
    above = scores > kth
    tied = (scores == kth) & ~hidden
    need = keep - above.sum(1, keepdim=True, dtype=torch.int32)
    chosen = above | (tied & (torch.cumsum(tied, 1, dtype=torch.int32) <= need))
    slot = torch.cumsum(chosen, 1, dtype=torch.int32) - 1
    # Unchosen columns go to a spare slot, discarded below (no host sync).
    target = torch.where(chosen, slot, keep).long()
    values = torch.where(chosen, columns, -1).to(out.dtype)
    spare = torch.full(
        (scores.shape[0], keep + 1), -1, dtype=out.dtype, device=out.device
    )
    spare.scatter_(1, target, values)
    out.fill_(-1)
    out[:, :keep] = spare[:, :keep]


def record_last_row(
    logits: Any, visible_blocks: Any, block_indices: Any, keep: int
) -> None:
    """Append the last row's selected blocks and their indexer scores to the
    file named by ``GLEIPNIR_QSA_RECORD`` while ``<file>.on`` exists (the
    token-slack diagnostic, experiments/serving/qwen4_token_slack). The last
    row of a request's final chunk is its decision token. No effect otherwise."""
    path = os.environ.get("GLEIPNIR_QSA_RECORD")
    if not path or not os.path.exists(path + ".on"):
        return
    last = logits.shape[0] - 1
    blocks = block_indices[last, :keep]
    blocks = blocks[blocks >= 0].long()
    row = {
        "rows": logits.shape[0],
        "visible": int(visible_blocks[last]),
        "blocks": blocks.tolist(),
        "scores": logits[last, blocks].float().tolist(),
    }
    with open(path, "a") as handle:
        handle.write(json.dumps(row) + "\n")


def patched_source(source: str) -> str:
    if source.count(ANCHOR) != 1:
        raise ValueError("the selection function differs from the audited build")
    return source.replace(ANCHOR, CALL + ANCHOR)


def main() -> None:
    root = Path(importlib.util.find_spec("vllm").origin).parent
    path = root / "models/qwen4_exp/nvidia/ops/qsa_indexer.py"
    stock = path.with_suffix(".py.stock")
    original = (stock if stock.is_file() else path).read_bytes()
    if hashlib.sha256(original).hexdigest() != STOCK_SHA256:
        raise ValueError("installed qsa_indexer.py is not the audited file")
    if "--revert" in sys.argv[1:]:
        path.write_bytes(original)
        print("stock block selection restored")
        return
    stock.write_bytes(original)
    path.write_text(patched_source(original.decode()))
    print("canonical block selection", hashlib.sha256(path.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()

"""Qwen 4 QSA attention on FlashAttention 4 with a selection mask.

QSA gives each query its own set of key positions (indexer-chosen groups plus
the unfinished group). This keeps that set exact: a byte table
``membership[b, q, kv]`` is read by a ``mask_mod`` compiled into FA4's
kernels, and FA4's block lists skip ``128 x block`` tiles that no query
selects and run tiles that every query selects unmasked. The softmax runs
over exactly the selected keys, as in ART's gather kernel.

The table is bit-packed by default (``words[b, q, kv // 32]``, bit
``kv % 32``): FA4's SM100 forward then calls the mask once per 32 adjacent
keys (``__vec_size__``) and applies the word through R2P, while the backward
reads one bit per score. The byte table (``packed=False``) is NeMo's form.

Adapted from NVIDIA NeMo AutoModel 0.7.0
(``nemo_automodel/components/models/qwen3_8_flash_next/fa4_qsa.py``,
Apache License 2.0), which targets SM90; the block widths here are chosen
for SM100 and measured in ``results/qwen4_training_profile/round2``.
"""

from __future__ import annotations

import functools
import os
from collections.abc import Callable
from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU environments
    triton = None

QUERY_BLOCK = 128
# Key-block widths of FA4's block lists (forward, backward) by major
# compute capability; each must be a multiple of the kernel's key tile.
BLOCK_KEYS = {9: (80, 64), 10: (128, 128)}


@functools.cache
def _load() -> tuple[Callable, type, Callable, Callable]:
    # FA4 picks its kernel configuration from the shape, so new pack lengths
    # can compile new variants (6-18 s each); keep them on disk, beside the
    # other compiler caches, so later runs start warm.
    os.environ.setdefault("FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED", "1")
    os.environ.setdefault(
        "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR",
        os.path.expanduser("~/.cache/flash_attention_cute_dsl"),
    )
    import cutlass
    from flash_attn.cute import block_sparsity, interface, utils

    cute = cutlass.cute
    const_expr = cutlass.const_expr

    @cute.jit
    def mask_mod(batch, head, query_idx, key_idx, seqlen_info, aux_tensors):
        membership = aux_tensors[0]
        qi = cutlass.min(query_idx[0], seqlen_info.seqlen_q - 1)
        ki = cutlass.min(key_idx[0], seqlen_info.seqlen_k - 1)
        selected = membership[batch[0], qi, ki] != 0
        valid = (
            selected
            & (query_idx[0] < seqlen_info.seqlen_q)
            & (key_idx[0] < seqlen_info.seqlen_k)
        )
        return utils.scalar_to_ssa(valid, cutlass.Boolean)

    @cute.jit
    def packed_mask_mod(batch, head, query_idx, key_idx, seqlen_info, aux_tensors):
        words = aux_tensors[0]
        qi = cutlass.min(query_idx[0], seqlen_info.seqlen_q - 1)
        ki = cutlass.min(key_idx[0], seqlen_info.seqlen_k - 1)
        word = cutlass.Uint32(words[batch[0], qi, ki // 32])
        if const_expr(cute.size(key_idx.shape) == 1):
            bit = utils.shr_u32(word, cutlass.Uint32(ki % 32)) & cutlass.Uint32(1)
            valid = (
                (bit != cutlass.Uint32(0))
                & (query_idx[0] < seqlen_info.seqlen_q)
                & (key_idx[0] < seqlen_info.seqlen_k)
            )
            return utils.scalar_to_ssa(valid, cutlass.Boolean)
        # 32 adjacent keys from an aligned start: their bits are this word;
        # FA4 masks keys past the sequence and queries past it itself.
        return utils.scalar_to_ssa(word, cutlass.Uint32)

    packed_mask_mod.__vec_size__ = 32
    # FA4 keys its compile cache on a hash of the mask that mixes in repr() of
    # every captured value; ``const_expr`` (a function) shows its address, so
    # the persistent cache never hit and each training process recompiled
    # every masked kernel (seconds each, inside the first updates). A stable
    # hash: the masks' source and the FA4 build they are compiled with.
    import hashlib
    import inspect
    from importlib.metadata import version

    for fn in (mask_mod, packed_mask_mod):
        source = inspect.getsource(getattr(fn, "__wrapped__", fn))
        fn.__cute_hash__ = hashlib.sha256(
            f"gleipnir.fa4_qsa|{version('flash-attn-4')}|{source}".encode()
        ).hexdigest()
    return (
        interface.flash_attn_func,
        block_sparsity.BlockSparseTensorsTorch,
        mask_mod,
        packed_mask_mod,
    )


def membership_table(indices: torch.Tensor, kv_length: int) -> torch.Tensor:
    """``[B, Q, kv_length]`` uint8 view (rows padded to 32 bytes), 1 where selected."""
    batch, queries, _ = indices.shape
    columns = indices.long()
    columns = torch.where((columns < 0) | (columns >= kv_length), kv_length, columns)
    width = -(-(kv_length + 1) // 32) * 32
    storage = torch.zeros(
        batch, queries, width, dtype=torch.uint8, device=indices.device
    )
    storage.scatter_(-1, columns, 1)
    return storage[..., :kv_length]


if triton is not None:

    @triton.jit
    def _packed_bits_kernel(
        indices_ptr,
        words_ptr,
        selected: tl.constexpr,
        width: tl.constexpr,
        kv_length,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        valid = cols < selected
        key = tl.load(indices_ptr + row * selected + cols, mask=valid, other=-1)
        key = key.to(tl.int64)
        valid &= (key >= 0) & (key < kv_length)
        key = tl.where(valid, key, 0)
        bit = tl.full([BLOCK], 1, tl.uint32) << (key % 32).to(tl.uint32)
        tl.atomic_or(
            words_ptr + row * width + key // 32,
            bit.to(tl.int32, bitcast=True),
            mask=valid,
            sem="relaxed",
        )


def packed_table(indices: torch.Tensor, kv_length: int) -> torch.Tensor:
    """``[B, Q, words]`` int32, bit ``kv % 32`` of word ``kv // 32`` set where
    selected; rows padded to whole 128-key tiles (zero bits past the end).
    Repeated and out-of-range indices are ignored. On CUDA one atomic OR per
    selected key; elsewhere a sort and a scatter."""
    if triton is not None and indices.is_cuda:
        batch, queries, selected = indices.shape
        width = -(-kv_length // 128) * 4
        words = torch.zeros(
            batch, queries, width, dtype=torch.int32, device=indices.device
        )
        block = 1024
        _packed_bits_kernel[(batch * queries, triton.cdiv(selected, block))](
            indices.contiguous(), words, selected, width, kv_length, BLOCK=block
        )
        return words
    return _packed_table_sorted(indices, kv_length)


def _packed_table_sorted(indices: torch.Tensor, kv_length: int) -> torch.Tensor:
    batch, queries, _ = indices.shape
    columns = indices.long()
    columns = torch.where((columns < 0) | (columns >= kv_length), kv_length, columns)
    columns = columns.sort(-1).values
    keep = columns < kv_length
    keep[..., 1:] &= columns[..., 1:] != columns[..., :-1]
    columns = torch.where(keep, columns, 0)
    bits = torch.where(keep, torch.ones_like(columns) << (columns % 32), 0)
    width = -(-kv_length // 128) * 4
    words = torch.zeros(batch, queries, width, dtype=torch.int64, device=indices.device)
    words.scatter_add_(-1, columns // 32, bits)  # distinct bits: the sum is the OR
    words = torch.where(words >= 2**31, words - 2**32, words)
    return words.to(torch.int32)


def packed_block_kinds(words: torch.Tensor, block_keys: int) -> torch.Tensor:
    """:func:`block_kinds` of a :func:`packed_table`."""
    if block_keys % 128:
        raise ValueError("packed block widths must be multiples of 128 keys")
    batch, queries, width = words.shape
    nq = -(-queries // QUERY_BLOCK)
    per_block = block_keys // 32
    nk = -(-width // per_block)
    padded = F.pad(words, (0, nk * per_block - width, 0, nq * QUERY_BLOCK - queries))
    tiles = padded.view(batch, nq, QUERY_BLOCK, nk, per_block)
    present = (tiles != 0).any(dim=4).any(dim=2)
    full = (tiles == -1).all(dim=4).all(dim=2)
    return present.to(torch.int32) + full.to(torch.int32)


def block_kinds(membership: torch.Tensor, block_keys: int) -> torch.Tensor:
    """``[B, ceil(Q/128), ceil(K/block_keys)]``: 0 absent, 1 partial, 2 full."""
    batch, queries, keys = membership.shape
    nq = -(-queries // QUERY_BLOCK)
    nk = -(-keys // block_keys)
    padded = F.pad(
        membership, (0, nk * block_keys - keys, 0, nq * QUERY_BLOCK - queries)
    )
    tiles = padded.view(batch, nq, QUERY_BLOCK, nk, block_keys)
    present = tiles.amax(dim=(2, 4)) != 0
    full = tiles.amin(dim=(2, 4)) != 0
    return present.to(torch.int32) + full.to(torch.int32)


def compact_blocks(kinds: torch.Tensor) -> tuple[torch.Tensor, ...]:
    """Partial counts, partial columns, full counts, full columns (FA4 layout)."""
    columns = torch.arange(kinds.shape[-1], device=kinds.device, dtype=torch.int32)
    partial, full = kinds == 1, kinds == 2
    sentinel = kinds.shape[-1]
    return tuple(
        t.contiguous()
        for t in (
            partial.sum(-1, dtype=torch.int32).unsqueeze(1),
            torch.where(partial, columns, sentinel).sort(-1).values.unsqueeze(1),
            full.sum(-1, dtype=torch.int32).unsqueeze(1),
            torch.where(full, columns, sentinel).sort(-1).values.unsqueeze(1),
        )
    )


def prepare(
    indices: torch.Tensor, kv_length: int, major: int, *, packed: bool = True
) -> tuple[Any, ...]:
    """Selection table plus forward and backward block lists."""
    block_lists = _load()[1]
    forward_keys, backward_keys = BLOCK_KEYS[major]
    if packed:
        table = packed_table(indices, kv_length)
        kinds = packed_block_kinds
    else:
        table = membership_table(indices, kv_length)
        kinds = block_kinds
    forward = compact_blocks(kinds(table, forward_keys))
    backward = compact_blocks(kinds(table, backward_keys).transpose(1, 2))
    return (
        table,
        block_lists(*forward, block_size=(QUERY_BLOCK, forward_keys)),
        block_lists(*backward, block_size=(QUERY_BLOCK, backward_keys)),
    )


def fa4_qsa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    *,
    prepared: tuple[Any, ...] | None = None,
    packed: bool = True,
) -> torch.Tensor:
    """``query [B, S, Hq, 256]``, ``key/value [B, S_kv, Hkv, 256]`` -> like query.

    ``indices [B, S, topk]`` holds each query's key positions; negative or
    out-of-range entries are ignored and duplicates select a key once.
    """
    major = torch.cuda.get_device_capability(query.device)[0]
    if major not in BLOCK_KEYS:
        raise RuntimeError(f"FA4 QSA has no block widths for SM{major}x")
    if torch.are_deterministic_algorithms_enabled():
        raise RuntimeError("FA4 QSA backward uses atomic reductions")
    attention, _, byte_mask_mod, packed_mask_mod = _load()
    mask_mod = packed_mask_mod if packed else byte_mask_mod
    if packed and BLOCK_KEYS[major][0] % 128:
        raise RuntimeError(f"packed FA4 QSA needs 128-key blocks on SM{major}x")
    table, forward, backward = prepared or prepare(
        indices, key.shape[1], major, packed=packed
    )
    output, _ = attention(
        *(t if t.stride(-1) == 1 else t.contiguous() for t in (query, key, value)),
        softmax_scale=scale,
        pack_gqa=False,
        mask_mod=mask_mod,
        aux_tensors=[table],
        block_sparse_tensors=forward,
        block_sparse_tensors_bwd=backward,
    )
    return output


WARM_UP_LENGTHS = (1024, 2048, 4096, 8192, 12288, 16384)


def warm_up(
    heads: int,
    kv_heads: int,
    dim: int,
    selected: int,
    *,
    lengths: tuple[int, ...] = WARM_UP_LENGTHS,
    device: Any = "cuda",
) -> float:
    """Run FA4 QSA forward and backward once at each length; returns seconds.

    FA4 picks its kernel configuration from host facts about each call (token
    totals, sequence bounds, SM count), and a process's first call to each
    configuration loads it, about 2 s even from the disk cache. Calling this
    before training moves those loads out of the first updates."""
    import time

    started = time.perf_counter()
    generator = torch.Generator(device=device).manual_seed(0)
    for length in lengths:
        shape_q = (1, length, heads, dim)
        shape_kv = (1, length, kv_heads, dim)
        q, k, v = (
            (torch.randn(s, device=device, generator=generator) * 0.1)
            .to(torch.bfloat16)
            .requires_grad_()
            for s in (shape_q, shape_kv, shape_kv)
        )
        position = torch.arange(length, device=device)[:, None]
        indices = (
            torch.rand(length, selected, device=device, generator=generator)
            * (position + 1)
        ).to(torch.int32)[None]
        # Identity saved-tensor hooks: the first QSA call may sit inside a
        # checkpointed layer, whose hooks must not see this separate graph.
        with (
            torch.enable_grad(),
            torch.autograd.graph.saved_tensors_hooks(lambda t: t, lambda t: t),
        ):
            out = fa4_qsa(q, k, v, indices, dim**-0.5)
            out.backward(torch.ones_like(out))
    torch.cuda.synchronize(device)
    return time.perf_counter() - started

"""Qwen 4 QSA attention on FlexAttention with a block-sparse selection mask.

QSA gives each query its own set of key positions (512 indexer-chosen groups
of 4 tokens plus the unfinished group). ART's TileLang kernel gathers that set
for one query token per CTA, so each key it loads serves 8 heads of one query.
Here the set becomes a boolean bitmap ``selected[b, q, kv]``; tiles of
``BLOCK x BLOCK`` that no query selects are skipped, tiles that every query
selects run unmasked, and the rest read the bitmap in ``mask_mod``. The
softmax runs over exactly the selected keys, as in the gather.
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn.attention.flex_attention import BlockMask, flex_attention

BLOCK = 128
_compiled: dict[Any, Any] = {}


def selection_bitmap(
    indices: torch.Tensor, kv_length: int, padded: int
) -> torch.Tensor:
    """``[B, padded, padded]`` bool, True where query ``q`` selected key ``kv``."""
    batch, queries, _ = indices.shape
    bitmap = torch.zeros(
        batch, padded, padded + 1, dtype=torch.bool, device=indices.device
    )
    columns = indices.long()
    columns = torch.where((columns < 0) | (columns >= kv_length), padded, columns)
    bitmap[:, :queries].scatter_(2, columns, True)
    return bitmap[..., :padded]


def _kv_blocks(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    counts = blocks.sum(-1, dtype=torch.int32)
    order = torch.argsort(blocks.to(torch.int8), dim=-1, descending=True, stable=True)
    return counts[:, None].contiguous(), order.to(torch.int32)[:, None].contiguous()


def qsa_block_mask(
    indices: torch.Tensor, kv_length: int
) -> tuple[BlockMask, torch.Tensor]:
    batch, queries, _ = indices.shape
    padded = -(-max(queries, kv_length) // BLOCK) * BLOCK
    bitmap = selection_bitmap(indices, kv_length, padded)
    tiles = bitmap.view(batch, padded // BLOCK, BLOCK, padded // BLOCK, BLOCK)
    any_selected = tiles.any(dim=4).any(dim=2)
    all_selected = tiles.all(dim=4).all(dim=2)
    partial = any_selected & ~all_selected

    def mask_mod(b, h, q_idx, kv_idx):
        return bitmap[b, q_idx, kv_idx]

    kv_num, kv_idx = _kv_blocks(partial)
    full_num, full_idx = _kv_blocks(all_selected)
    mask = BlockMask.from_kv_blocks(
        kv_num,
        kv_idx,
        full_num,
        full_idx,
        BLOCK_SIZE=BLOCK,
        mask_mod=mask_mod,
        seq_lengths=(queries, kv_length),
    )
    return mask, bitmap


def _flex(kernel_options: dict[str, Any] | None, dynamic: bool | None = None):
    """Compiled flex_attention. Each pack has its own length, so the default
    lets Dynamo make the sequence dimensions dynamic after the first change;
    an eager fallback would materialize the full score matrix."""
    key = (tuple(sorted((kernel_options or {}).items())), dynamic)
    if key not in _compiled:
        torch._dynamo.config.recompile_limit = max(
            torch._dynamo.config.recompile_limit, 64
        )
        _compiled[key] = torch.compile(flex_attention, dynamic=dynamic)
    return _compiled[key]


def flex_qsa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    kernel_options: dict[str, Any] | None = None,
) -> torch.Tensor:
    """``query [B, Hq, S, D]``, ``key/value [B, Hkv, S, D]`` -> ``[B, S, Hq, D]``."""
    mask, _ = qsa_block_mask(indices, key.shape[-2])
    out = _flex(kernel_options)(
        query,
        key,
        value,
        block_mask=mask,
        scale=scale,
        enable_gqa=True,
        kernel_options=kernel_options,
    )
    return out.transpose(1, 2)


# Measured on a B200 at head dim 256, forward plus backward of one layer
# (checks/flex_qsa.json): Flex costs about 13 us per computed 128 x 128 tile;
# TileLang about 3.2 us per query token, largely fixed per call, so a call is
# never split between them.
FLEX_US_PER_TILE = 13.0
TILELANG_US_PER_QUERY = 3.2
KERNEL_OPTIONS = {"BLOCK_M": 64, "BLOCK_N": 64}


def hybrid_qsa(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    *,
    kernel_options: dict[str, Any] | None = KERNEL_OPTIONS,
    dynamic: bool | None = None,
    stats: dict[str, int] | None = None,
    sparse_fn: Any = None,
    cache: dict[int, Any] | None = None,
    cache_size: int = 10,
) -> torch.Tensor:
    """Each call on Flex or on TileLang, whichever the cost model says is faster.

    ``query [1, Hq, S, D]``, ``key/value [1, Hkv, S, D]`` -> ``[1, S, Hq, D]``.
    """
    if sparse_fn is None:
        from gleipnir.kernels import tilelang_qsa

        sparse_fn = tilelang_qsa.qsa_sparse_gqa
    cached = None if cache is None else cache.get(id(indices))
    if cached is not None and cached[0] is indices:
        mask = cached[1]
    else:
        mask, _ = qsa_block_mask(indices, key.shape[-2])
        tiles = int(mask.kv_num_blocks.sum() + mask.full_kv_num_blocks.sum())
        queries = query.shape[-2] * query.shape[0]
        if FLEX_US_PER_TILE * tiles >= TILELANG_US_PER_QUERY * queries:
            mask = None
        if cache is not None:
            # The checkpoint recompute gets the same indices tensor back from
            # the route replay; one entry per QSA layer of the current pack.
            while len(cache) >= cache_size:
                cache.pop(next(iter(cache)))
            cache[id(indices)] = (indices, mask)
    use_flex = mask is not None
    if stats is not None:
        name = "flex_calls" if use_flex else "tilelang_calls"
        stats[name] = stats.get(name, 0) + 1
    if not use_flex:
        return sparse_fn(
            query.transpose(1, 2).contiguous(),
            key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(),
            indices,
            scale=scale,
        )
    out = _flex(kernel_options, dynamic)(
        query,
        key,
        value,
        block_mask=mask,
        scale=scale,
        enable_gqa=True,
        kernel_options=kernel_options,
    )
    return out.transpose(1, 2)

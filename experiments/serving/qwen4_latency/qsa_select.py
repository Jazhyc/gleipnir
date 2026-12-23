"""One fused kernel for QSA prefill selection (``csrc/qsa_select.cu``), in
place of vLLM's scores, top-k and tie settling. The ``qsa_fused_select`` patch
calls ``select_fused`` from ``QSAIndexer.forward``."""

from __future__ import annotations

import os
from typing import Any

from experiments.serving.qwen4_latency.native import call

BLOCKS, TILE, PACKED = 512, 64, 2052  # TILE: key rows per score tile
# Longer block tables keep vLLM's path: the kernel scores every visible block
# into a [rows, blocks] FP32 workspace, sized for prompts up to 32K tokens.
MAX_TILES = int(os.environ.get("GLEIPNIR_QSA_FUSED_MAX_TILES", "128"))
WORKSPACE_BYTES = 512 << 20  # vLLM's own VLLM_SPARSE_INDEXER_MAX_LOGITS_MB default


def tiles_needed(max_seq_len: int, table_rows: int, ratio: int) -> int:
    """64-row score tiles that cover ``max_seq_len`` tokens."""
    return max(1, -(-min(-(-max_seq_len // ratio), table_rows) // TILE))


def refusal(q: Any, keys: Any, metadata: Any, visible: Any, out: Any) -> str | None:
    """Why vLLM's path should run instead, or None."""
    import torch

    ints = (
        metadata.block_table, metadata.query_start_loc, metadata.logical_positions,
        visible, out,
    )  # fmt: skip
    fp8 = torch.float8_e4m3fn
    if metadata.num_decode_tokens:
        return "decode rows"
    if torch.cuda.get_device_capability(q.device) != (10, 3):
        return "not SM103"
    if q.dtype != fp8 or keys.dtype != fp8:
        return f"dtypes {q.dtype} {keys.dtype}"
    if tuple(q.shape[1:]) != (4, 128) or tuple(keys.shape[2:]) != (1, 128):
        return f"shapes {tuple(q.shape)} {tuple(keys.shape)}"
    if keys.stride(1) != 128 or keys.stride(3) != 1:
        return f"key strides {keys.stride()}"
    if metadata.compress_ratio != 4 or tuple(out.shape) != (q.shape[0], BLOCKS):
        return f"ratio {metadata.compress_ratio} output {tuple(out.shape)}"
    if any(t.dtype != torch.int32 for t in ints):
        return f"index dtypes {[t.dtype for t in ints]}"
    if not all(t.is_contiguous() for t in (q, visible, out)):
        return "strided rows"
    return None


_TOLD: set[str] = set()


def select_fused(
    q: Any, keys: Any, metadata: Any, visible: Any, out: Any
) -> bool:  # fmt: skip
    """Fill ``out [T, 512]`` for a prefill-only batch; False where vLLM's path
    should run. ``metadata`` is the compressed cache's QSAIndexerMetadata."""
    import torch

    tokens = q.shape[0]
    table = metadata.block_table
    page_rows = keys.shape[1]
    tiles = tiles_needed(metadata.max_seq_len, table.shape[1] * page_rows, 4)
    why = refusal(q, keys, metadata, visible, out)
    if why is None and tiles > MAX_TILES:
        why = f"over {MAX_TILES} tiles"
    if why is not None or not _TOLD:
        note = f"gleipnir: fused selection {'declined: ' + why if why else 'active'}"
        if note not in _TOLD:
            _TOLD.add(note)
            print(note, flush=True)
    if why is not None:
        return False
    rows = -(-tokens // 128) * 128
    workspace = min(WORKSPACE_BYTES, rows * tiles * TILE * 4)
    call(
        "gleipnir_qsa_select", q, keys, table.contiguous(),
        metadata.query_start_loc.contiguous(),
        metadata.logical_positions[:tokens].contiguous(), visible,
        torch.empty(tokens, PACKED, dtype=torch.int32, device=q.device),
        torch.empty(workspace, dtype=torch.uint8, device=q.device), workspace,
        out, tokens, table.shape[0], tiles,
        page_rows, keys.stride(0), table.shape[1],
    )  # fmt: skip
    return True

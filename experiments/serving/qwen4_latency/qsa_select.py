"""One fused kernel for QSA prefill selection (``csrc/qsa_select.cu``), in
place of vLLM's scores, top-k and tie settling. The ``qsa_fused_select`` patch
calls ``select_fused`` from ``QSAIndexer.forward``."""

from __future__ import annotations

import os
from typing import Any

from experiments.serving.qwen4_latency.native import call

BLOCKS, PAGE, PACKED = 512, 64, 2052
# Longer block tables keep vLLM's path: the kernel scores every visible block
# into a [rows, blocks] FP32 workspace, sized for prompts up to 32K tokens.
MAX_PAGES = int(os.environ.get("GLEIPNIR_QSA_FUSED_MAX_PAGES", "128"))
WORKSPACE_BYTES = 512 << 20  # vLLM's own VLLM_SPARSE_INDEXER_MAX_LOGITS_MB default


def pages_needed(max_seq_len: int, table_pages: int, ratio: int) -> int:
    """Block-table columns that cover ``max_seq_len`` tokens."""
    return min(max(1, -(-max_seq_len // (PAGE * ratio))), table_pages)


def select_fused(
    q: Any, keys: Any, metadata: Any, visible: Any, out: Any
) -> bool:  # fmt: skip
    """Fill ``out [T, 512]`` for a prefill-only batch; False where vLLM's path
    should run. ``metadata`` is the compressed cache's QSAIndexerMetadata."""
    import torch

    tokens = q.shape[0]
    if (
        metadata.num_decode_tokens
        or torch.cuda.get_device_capability(q.device) != (10, 3)
        or q.dtype != torch.float8_e4m3fn
        or keys.dtype != torch.float8_e4m3fn
        or tuple(q.shape[1:]) != (4, 128)
        or tuple(keys.shape[1:]) != (PAGE, 1, 128)
        or metadata.compress_ratio != 4
        or tuple(out.shape) != (tokens, BLOCKS)
        or any(
            t.dtype != torch.int32
            for t in (
                metadata.block_table, metadata.query_start_loc,
                metadata.logical_positions, visible, out,
            )
        )
        or not all(t.is_contiguous() for t in (q, keys, visible, out))
    ):  # fmt: skip
        return False
    table = metadata.block_table
    pages = pages_needed(metadata.max_seq_len, table.shape[1], 4)
    if pages > MAX_PAGES:
        return False
    rows = -(-tokens // 128) * 128
    workspace = min(WORKSPACE_BYTES, rows * pages * PAGE * 4)
    call(
        "gleipnir_qsa_select", q, keys, table[:, :pages].contiguous(),
        metadata.query_start_loc.contiguous(),
        metadata.logical_positions[:tokens].contiguous(), visible,
        torch.empty(tokens, PACKED, dtype=torch.int32, device=q.device),
        torch.empty(workspace, dtype=torch.uint8, device=q.device), workspace,
        out, tokens, table.shape[0], pages,
    )  # fmt: skip
    return True

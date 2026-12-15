"""Gather rows of a table in pinned host memory from a GPU kernel.

With unified addressing, pinned host memory is readable from the device at
its host address, so a kernel can fetch only the rows a batch needs over the
host link: no device copy of the table and no synchronizing lookup on the
host. Used for Qwen 4's 38 GiB n-gram embedding table.
"""

from __future__ import annotations

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU environments
    triton = None


if triton is not None:

    @triton.jit
    def _gather_kernel(
        table_ptr,
        index_ptr,
        out_ptr,
        rows,
        dim,
        BLOCK: tl.constexpr,
        ROWS: tl.constexpr,
    ):
        r = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
        live = r < rows
        i = tl.load(index_ptr + r, mask=live, other=0).to(tl.int64)
        c = tl.arange(0, BLOCK)
        mask = live[:, None] & (c[None, :] < dim)
        values = tl.load(table_ptr + i[:, None] * dim + c[None, :], mask=mask)
        tl.store(
            out_ptr + r.to(tl.int64)[:, None] * dim + c[None, :], values, mask=mask
        )


class _HostPointer:
    """What Triton needs of a tensor argument, for a pinned host tensor."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self.tensor = tensor
        self.dtype = tensor.dtype

    def data_ptr(self) -> int:
        return self.tensor.data_ptr()


def gather_rows(table: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """``table[index]`` on ``index``'s device; ``table`` is a 2D host tensor,
    pinned when ``index`` is on CUDA."""
    if not index.is_cuda:
        return table[index.to(table.device)]
    if triton is None or not table.is_pinned():
        raise ValueError("a CUDA gather needs Triton and a pinned host table")
    flat = index.reshape(-1).contiguous()
    rows, dim = flat.numel(), table.shape[1]
    out = torch.empty(rows, dim, device=index.device, dtype=table.dtype)
    block_rows = 32
    _gather_kernel[(triton.cdiv(rows, block_rows),)](
        _HostPointer(table),
        flat,
        out,
        rows,
        dim,
        BLOCK=triton.next_power_of_2(dim),
        ROWS=block_rows,
    )
    return out.view(*index.shape, dim)

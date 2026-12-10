"""vLLM 0.31's native CPU KV offloading with one crashing store skipped.

Load it with `--kv-transfer-config`, `kv_connector` set to
`GleipnirOffloadingConnector` and `kv_connector_module_path` to this module;
`connector_config` builds that JSON. It is vLLM's `OffloadingConnector`
(write-through of finished prompt blocks to pinned host memory, LRU eviction
there, asynchronous reload of host hits before a request runs) unchanged,
except for one guard.

vLLM 0.31.0 asserts `boundary <= max_boundary` when it stores a hybrid model's
partial-tail state snapshot, and the assertion kills the engine when a
retained snapshot lies beyond the request's offload window (vLLM issue 61970,
seen on resumed long conversations). The unmerged fix (PR 62012) skips that
store instead. This module does the same: before vLLM builds the partial-tail
store jobs, entries beyond the window are hidden from it for that call only,
so nothing else changes. Each skip is counted in the receipt at
`GLEIPNIR_OFFLOAD_RECEIPT`.

It also pre-faults the host tier in parallel. vLLM populates the `/dev/shm`
region with `MADV_POPULATE_WRITE` on one thread before `cudaHostRegister`,
about 60 s for 186 GiB on an H100 host; split over threads, about 24 s
(`h100tier01`). The ranges vLLM asks for are recorded during construction and
populated afterwards by `GLEIPNIR_OFFLOAD_POPULATE_THREADS` threads (default:
the CPU count, at most 24), before anything registers or uses the pages.
"""

from __future__ import annotations

import ctypes
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

CONNECTOR = "GleipnirOffloadingConnector"
RECEIPT = "GLEIPNIR_OFFLOAD_RECEIPT"
POPULATE_THREADS = "GLEIPNIR_OFFLOAD_POPULATE_THREADS"
MADV_POPULATE_WRITE = 23
PIECE_BYTES = 1 << 30


def connector_config(cpu_bytes: int) -> dict[str, Any]:
    """The `--kv-transfer-config` vLLM's `--kv-offloading-size` would build."""
    return {
        "kv_connector": CONNECTOR,
        "kv_connector_module_path": __name__,
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"cpu_bytes_to_use": cpu_bytes},
    }


def in_window(
    entries: list[tuple[Any, Any, int]], tail_block: int, limit: int
) -> list[tuple[Any, Any, int]]:
    """Drop partial-tail entries whose boundary lies beyond `limit` tokens.

    Entries are vLLM's `(group, block_id, boundary)` handoffs. Block-aligned
    boundaries go through vLLM's aligned path and are kept.
    """
    return [e for e in entries if e[2] % tail_block == 0 or e[2] <= limit]


def _write_receipt(receipt: dict[str, Any]) -> None:
    path = os.environ.get(RECEIPT)
    if path:
        Path(path).write_text(json.dumps(receipt, indent=2) + "\n")


def _guarded(original):
    receipt = {"connector": CONNECTOR, "skipped_tail_stores": 0}
    _write_receipt(receipt)

    def build(self, scheduler_output):
        state = scheduler_output.kv_connector_block_state
        handoffs = state.boundary_state_offloads if state else None
        if not handoffs or not self.config.supports_partial_tail:
            return original(self, scheduler_output)
        kept: dict[str, list] = {}
        skipped = 0
        for req_id, entries in handoffs.items():
            status = self._req_status.get(req_id)
            if status is None:
                kept[req_id] = entries
                continue
            prompt = status.req.num_prompt_tokens
            limit = min(prompt, status.max_offload_tokens or prompt)
            kept[req_id] = in_window(entries, self._partial_tail_block_size, limit)
            skipped += len(entries) - len(kept[req_id])
        if not skipped:
            return original(self, scheduler_output)
        receipt["skipped_tail_stores"] += skipped
        _write_receipt(receipt)
        state.boundary_state_offloads = kept
        try:
            return original(self, scheduler_output)
        finally:
            state.boundary_state_offloads = handoffs

    return build


def population_pieces(
    ranges: list[tuple[int, int]], piece: int = PIECE_BYTES
) -> list[tuple[int, int]]:
    """Merge `(offset, length)` ranges that touch, then cut them into pieces."""
    merged: list[list[int]] = []
    for offset, length in sorted(ranges):
        if merged and offset <= merged[-1][0] + merged[-1][1]:
            end = max(merged[-1][0] + merged[-1][1], offset + length)
            merged[-1][1] = end - merged[-1][0]
        else:
            merged.append([offset, length])
    return [
        (start, min(piece, offset + length - start))
        for offset, length in merged
        for start in range(offset, offset + length, piece)
    ]


def populate_threads() -> int:
    value = os.environ.get(POPULATE_THREADS)
    return max(1, int(value)) if value else min(os.cpu_count() or 1, 24)


def populate_parallel(base: int, pieces: list[tuple[int, int]], threads: int) -> None:
    """`MADV_POPULATE_WRITE` each piece; ctypes releases the GIL per call."""
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]

    def one(piece: tuple[int, int]) -> None:
        offset, length = piece
        if libc.madvise(base + offset, length, MADV_POPULATE_WRITE) != 0:
            error = ctypes.get_errno()
            raise OSError(error, f"madvise(MADV_POPULATE_WRITE): {os.strerror(error)}")

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(one, pieces))


def _parallel_population(module) -> None:
    """Defer the region's own population, then do it on several threads."""
    region_class = module.SharedOffloadRegion
    if getattr(region_class, "_gleipnir_parallel", False):
        return
    original_init = region_class.__init__
    original_fn = module._get_populate_write_fn

    def init(self, *args, **kwargs):
        if kwargs.get("populate_only_on_creator"):
            # Joiners rely on the creator populating before the barrier.
            return original_init(self, *args, **kwargs)
        ranges: list[tuple[int, int]] = []
        module._get_populate_write_fn = lambda _mmap: (
            lambda _m, offset, length: ranges.append((offset, length))
        )
        try:
            original_init(self, *args, **kwargs)
        finally:
            module._get_populate_write_fn = original_fn
        if not ranges:
            return
        try:
            populate_parallel(
                self._base.data_ptr(), population_pieces(ranges), populate_threads()
            )
        except OSError:
            # A kernel without MADV_POPULATE_WRITE: vLLM's own serial fallback.
            write = original_fn(self.mmap_obj)
            for offset, length in ranges:
                write(self.mmap_obj, offset, length)

    region_class.__init__ = init
    region_class._gleipnir_parallel = True


def _connector_class() -> type:
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading import scheduler
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )

    cls = scheduler.OffloadingConnectorScheduler
    if not getattr(cls, "_gleipnir_guarded", False):
        cls._build_partial_tail_store_jobs = _guarded(
            cls._build_partial_tail_store_jobs
        )
        cls._gleipnir_guarded = True
    from vllm.v1.kv_offload.cpu import shared_offload_region

    _parallel_population(shared_offload_region)
    return type(CONNECTOR, (OffloadingConnector,), {"__module__": __name__})


def __getattr__(name: str) -> Any:
    # vLLM looks the connector up by name; build it on first use so this
    # module imports without vLLM (tests, launch code).
    if name == CONNECTOR:
        cls = _connector_class()
        globals()[name] = cls
        return cls
    raise AttributeError(name)

"""vLLM 0.36's file tier for a local SSD, without two of its delays.

vLLM looks files up on a background thread, so a request whose next chunk is new
waits for a later step to learn that the SSD lacks it (2.2 s on average with 128
agent sessions on an H100), and it reads all of a request's chunks one after
another on one thread (1 GB/s there, of the 6.5 GB/s the SSD gives). On a local disk
a lookup takes microseconds, so this tier answers at once, and it reads
a request's chunks on many threads.

Selected by ``{"type": "SsdTier", "module_path": "gleipnir.serving.ssd_tier"}`` in
``secondary_tiers``; files and settings are those of vLLM's ``fs`` tier.
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from vllm.v1.kv_offload.tiering.fs import manager as fs

PIECE = 4  # chunks a thread reads before taking more


class DirectLookup:
    """Stands in for vLLM's background lookup; the answer is never "not yet"."""

    def __init__(self, file_name: Callable[[Any], str]) -> None:
        self.file_name = file_name
        self.failed: set[Any] = set()  # not read again until stored again

    def lookup(self, key: Any, req_context: Any) -> bool:
        return key not in self.failed and os.path.exists(self.file_name(key))

    def mark_miss(self, keys: Iterable[Any]) -> None:
        self.failed.update(keys)

    def mark_present(self, keys: Iterable[Any]) -> None:
        self.failed.difference_update(keys)

    def cleanup(self, req_id: str) -> None: ...

    def flush(self) -> None: ...

    def shutdown(self) -> None: ...


def parallel_load(load: Callable[..., None], pool: ThreadPoolExecutor):
    """``load`` (vLLM's ``batch_load_block``) with its files spread over ``pool``.

    A failure carries ``num_succeeded``, the chunks loaded before the first one
    that failed, as vLLM expects.
    """

    def run(paths, view, offsets, block_size, use_o_direct=True) -> None:
        starts = range(0, len(paths), PIECE)
        jobs = [
            pool.submit(
                load,
                paths[i : i + PIECE],
                view,
                offsets[i : i + PIECE],
                block_size,
                use_o_direct,
            )
            for i in starts
        ]
        errors = [job.exception() for job in jobs]  # waits for every piece
        for start, error in zip(starts, errors, strict=True):
            if error is not None:
                if isinstance(error, OSError):
                    error.num_succeeded = start + getattr(error, "num_succeeded", 0)
                raise error

    return run


class SsdTier(fs.FileSystemTierManager):
    def __init__(self, *args, n_read_threads: int = 32, **kwargs) -> None:
        super().__init__(*args, n_read_threads=n_read_threads, **kwargs)
        self._lookup_manager.shutdown()
        self._lookup_manager = DirectLookup(self.file_mapper.get_file_name)
        self._readers = ThreadPoolExecutor(n_read_threads, "gleipnir_ssd")
        # The base class's load task calls this module global.
        fs.batch_load_block = parallel_load(fs.batch_load_block, self._readers)

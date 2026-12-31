"""vLLM 0.36's host-memory KV cache in ordinary memory instead of `/dev/shm`.

`vllm serve` loads it through `--kv-transfer-config`; `connector_config` builds that
JSON. It is vLLM's own offloading connector and manager. Only the memory differs:
vLLM maps the cache from a `/dev/shm` file so that several GPU workers can share it,
and Docker gives a container 64 MB of that. With the image's single worker nothing is
shared, so this maps private memory in huge pages and fills it on many threads, with
the code of the image for Gleipnir 1 (`offload_connector`). More than one worker gets
vLLM's file.
"""

from __future__ import annotations

from typing import Any

from vllm.utils.host_memory import exclude_from_core_dump
from vllm.utils.math_utils import round_up
from vllm.v1.kv_offload.cpu.endpoints.local import LocalCPUEndpoint
from vllm.v1.kv_offload.cpu.shared_offload_region import SharedOffloadRegion
from vllm.v1.kv_offload.cpu.spec import CPUOffloadingSpec
from vllm.v1.kv_offload.cpu.worker import CPUOffloadingWorker

from gleipnir.serving import offload_connector


class PrivateRegion(SharedOffloadRegion):
    """The region's attributes over private memory, already populated."""

    def __init__(self, registrar: Any, **shape: Any) -> None:
        offload_connector._anonymous_init(self, **shape)
        self._registrar = registrar
        self.cpu_page_size = shape["cpu_page_size"]
        self._segments = [("", 0, self.total_size_bytes)]
        exclude_from_core_dump(self.mmap_obj)


class HostTierSpec(CPUOffloadingSpec):
    def create_worker(self, kv_caches: Any) -> CPUOffloadingWorker:
        if self.config.parallel.world_size > 1 or not self.num_chunks:
            return super().create_worker(kv_caches)
        region = PrivateRegion(
            self._runtime,
            engine_id=self.config.engine_id,
            num_chunks=self.num_chunks,
            rank=0,
            kv_bytes_per_chunk=round_up(
                self.cpu_page_size_per_worker, self.BLOCK_SIZE_ALIGNMENT
            ),
            cpu_page_size=self.cpu_page_size_per_worker,
        )
        endpoint = LocalCPUEndpoint(
            kv_caches=kv_caches,
            blocks_per_chunk=self.blocks_per_chunk,
            num_cpu_chunks=self.num_chunks,
            mmap_region=region,
            runtime=self._runtime,
        )
        return CPUOffloadingWorker(endpoint=endpoint)

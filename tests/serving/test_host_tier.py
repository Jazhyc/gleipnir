"""The host-memory cache on vLLM 0.36's own classes, with a stand-in for CUDA."""

import mmap
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("vllm.v1.kv_offload.cpu.endpoints")  # vLLM 0.36
import torch
from vllm.v1.kv_offload import base
from vllm.v1.kv_offload.cpu import spec as cpu_spec
from vllm.v1.kv_offload.cpu.platforms.base import DeviceRuntime, RuntimeCapabilities
from vllm.v1.kv_offload.factory import OffloadingSpecFactory

from experiments.release_serving.gleipnir2 import serve

PAGE = 3 * mmap.PAGESIZE + 512  # a cell that is not page aligned


class Runtime(DeviceRuntime):
    capabilities = RuntimeCapabilities(cpu_offload=True, shared_region=True)

    def __init__(self):
        self.pinned = {}

    def create_copy_engine(self, **_):
        return SimpleNamespace()

    def register_host(self, ptr, num_bytes):
        self.pinned[ptr] = num_bytes
        return True

    def unregister_host(self, ptr):
        del self.pinned[ptr]


@pytest.fixture
def spec(monkeypatch):
    runtime = Runtime()
    monkeypatch.setattr(cpu_spec, "get_device_runtime", lambda: runtime)
    monkeypatch.setattr(
        cpu_spec.CPUOffloadingInfo, "from_config", classmethod(lambda *_: None)
    )
    extra = dict(serve.host_tier(1)["kv_connector_extra_config"])
    extra["cpu_bytes_to_use"] = 64 << 20
    cls = OffloadingSpecFactory.get_spec_cls(extra)
    built = object.__new__(cls)

    def init(self, config):
        self.config, self.extra_config = config, config.extra_config
        self.blocks_per_chunk = 1

    monkeypatch.setattr(base.OffloadingSpec, "__init__", init)
    parallel = SimpleNamespace(world_size=1, local_world_size=1, rank=0)
    config = SimpleNamespace(
        extra_config=extra, parallel=parallel, engine_id="e", replicated_layout=False,
        worker_kv_bytes_per_block=2 * PAGE, default_num_blocks=None,
    )  # fmt: skip
    built.__init__(config)
    return built, runtime


def test_cache_is_private_memory_that_vllm_can_pin_and_release(spec, monkeypatch):
    built, runtime = spec
    assert type(built).__name__ == "HostTierSpec" and built.num_chunks > 1000

    def no_file(*_, **__):
        raise AssertionError("/dev/shm was checked")

    monkeypatch.setattr(cpu_spec, "check_shm_free_space", no_file)
    tensors = [
        base.CanonicalKVCacheTensor(torch.zeros(4, PAGE, dtype=torch.int8), PAGE)
        for _ in range(2)
    ]
    refs = [[base.CanonicalKVCacheRef(i, PAGE) for i in range(2)]]
    before = set(Path("/dev/shm").glob("vllm_offload_*"))
    monkeypatch.setattr(cpu_spec, "CPUOffloadingWorker", SimpleNamespace)
    monkeypatch.setattr(
        "gleipnir.serving.host_tier.CPUOffloadingWorker", SimpleNamespace
    )
    endpoint = built.create_worker(base.CanonicalKVCaches(tensors, refs)).endpoint
    assert set(Path("/dev/shm").glob("vllm_offload_*")) == before
    region = endpoint._mmap_region
    assert region.fd is None and region.is_pinned
    assert sum(runtime.pinned.values()) == region.total_size_bytes <= 64 << 20
    # Every cell is its own, writable to the last row.
    first, second = endpoint._cpu_tensors
    first.fill_(1)
    second.fill_(2)
    assert first.shape == (built.num_chunks, PAGE)
    assert bool((first == 1).all()) and bool((second == 2).all())
    assert endpoint.is_ready() and endpoint._host_memory_is_pinned
    del first, second
    endpoint.cleanup()
    assert not runtime.pinned and region.mmap_obj is None


def test_several_workers_keep_vllms_file(spec, monkeypatch):
    built, _ = spec
    built.config.parallel.world_size = 2
    monkeypatch.setattr(
        cpu_spec.CPUOffloadingSpec, "create_worker", lambda self, caches: "file"
    )
    assert built.create_worker(None) == "file"

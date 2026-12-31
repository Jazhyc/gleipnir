"""The SSD cache tier's lookups and parallel reads, without vLLM."""

import importlib
import sys
from concurrent.futures import ThreadPoolExecutor
from types import ModuleType

import pytest


@pytest.fixture
def ssd_tier(monkeypatch):
    package = "vllm.v1.kv_offload.tiering.fs"
    parts = package.split(".")
    for end in range(1, len(parts) + 1):
        monkeypatch.setitem(sys.modules, ".".join(parts[:end]), ModuleType("stub"))
    manager = ModuleType("manager")
    manager.FileSystemTierManager = object
    monkeypatch.setitem(sys.modules, f"{package}.manager", manager)
    sys.modules[package].manager = manager
    monkeypatch.delitem(sys.modules, "gleipnir.serving.ssd_tier", raising=False)
    yield importlib.import_module("gleipnir.serving.ssd_tier")
    sys.modules.pop("gleipnir.serving.ssd_tier", None)


def test_lookup_answers_at_once_and_skips_failed_chunks(ssd_tier, tmp_path):
    lookup = ssd_tier.DirectLookup(lambda key: str(tmp_path / key))
    assert lookup.lookup("a", None) is False
    (tmp_path / "a").touch()
    assert lookup.lookup("a", None) is True
    lookup.mark_miss(["a"])
    assert lookup.lookup("a", None) is False
    lookup.mark_present(["a"])
    assert lookup.lookup("a", None) is True


def test_every_chunk_is_read_and_failures_report_the_prefix(ssd_tier):
    def load(paths, view, offsets, size, direct):
        for i, (path, offset) in enumerate(zip(paths, offsets, strict=True)):
            if path == bad:
                error = OSError("gone")
                error.num_succeeded = i
                raise error
            view[offset : offset + size] = path.to_bytes(size, "little")

    with ThreadPoolExecutor(4) as pool:
        run = ssd_tier.parallel_load(load, pool)
        bad, view = None, bytearray(44)
        run(list(range(11)), view, [4 * i for i in range(10, -1, -1)], 4)
        assert [view[4 * i] for i in range(11)] == list(range(10, -1, -1))
        bad = 6
        with pytest.raises(OSError) as caught:
            run(list(range(11)), view, [4 * i for i in range(11)], 4)
    assert caught.value.num_succeeded == 6

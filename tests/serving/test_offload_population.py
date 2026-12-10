import ctypes
import mmap
import types

from gleipnir.serving import offload_connector as oc


def test_pieces_merge_touching_ranges_and_cut_them():
    ranges = [(8, 4), (0, 8), (20, 4), (12, 2)]
    assert oc.population_pieces(ranges, piece=5) == [(0, 5), (5, 5), (10, 4), (20, 4)]


def test_threads_default_and_override(monkeypatch):
    monkeypatch.setenv(oc.POPULATE_THREADS, "3")
    assert oc.populate_threads() == 3
    monkeypatch.delenv(oc.POPULATE_THREADS)
    assert 1 <= oc.populate_threads() <= 24


def test_populate_parallel_on_a_shared_mapping(tmp_path):
    path = tmp_path / "region"
    size = 4 * mmap.PAGESIZE * 16
    path.write_bytes(b"\0" * size)
    with open(path, "r+b") as handle:
        region = mmap.mmap(handle.fileno(), size, flags=mmap.MAP_SHARED)
        holder = ctypes.c_char.from_buffer(region)
        base = ctypes.addressof(holder)
        pieces = oc.population_pieces([(0, size)], piece=size // 4)
        oc.populate_parallel(base, pieces, 4)
        del holder
        region.close()


def _fake_module(calls):
    module = types.SimpleNamespace()

    def serial(_mmap):
        return lambda _m, offset, length: calls.append(("serial", offset, length))

    class Region:
        def __init__(self, ranges, populate_only_on_creator=False):
            self.mmap_obj = object()
            self._base = types.SimpleNamespace(data_ptr=lambda: 0)
            write = module._get_populate_write_fn(self.mmap_obj)
            for offset, length in ranges:
                write(self.mmap_obj, offset, length)

    module.SharedOffloadRegion = Region
    module._get_populate_write_fn = serial
    return module


def test_region_population_is_deferred_to_threads(monkeypatch):
    calls = []
    module = _fake_module(calls)
    seen = {}
    monkeypatch.setattr(
        oc, "populate_parallel", lambda _b, pieces, _t: seen.update(pieces=pieces)
    )
    oc._parallel_population(module)
    oc._parallel_population(module)  # idempotent
    module.SharedOffloadRegion([(0, 10), (10, 10)])
    assert calls == [] and seen["pieces"] == [(0, 20)]
    module.SharedOffloadRegion([(0, 4)], populate_only_on_creator=True)
    assert calls == [("serial", 0, 4)]


def test_region_falls_back_to_vllm_population(monkeypatch):
    calls = []
    module = _fake_module(calls)

    def fail(*_):
        raise OSError(22, "no MADV_POPULATE_WRITE")

    monkeypatch.setattr(oc, "populate_parallel", fail)
    oc._parallel_population(module)
    module.SharedOffloadRegion([(0, 3), (5, 2)])
    assert calls == [("serial", 0, 3), ("serial", 5, 2)]

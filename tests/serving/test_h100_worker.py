import sys
import types
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def h100_worker(monkeypatch):
    """Import the worker with vLLM's GPU worker stubbed (no vLLM on CPU CI)."""
    module = types.ModuleType("vllm.v1.worker.gpu_worker")
    module.Worker = type("Worker", (), {})
    for name in ("vllm", "vllm.v1", "vllm.v1.worker"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", module)
    monkeypatch.delitem(sys.modules, "gleipnir.serving.h100_worker", raising=False)
    import gleipnir.serving.h100_worker as worker

    return worker


def batch(query_lens, upper, decodes, prefills, spec=0):
    starts = torch.tensor([0, *query_lens]).cumsum(0)
    common = SimpleNamespace(
        query_start_loc_cpu=starts,
        seq_lens_cpu_upper_bound=None if upper is None else torch.tensor(upper),
    )
    metadata = SimpleNamespace(
        num_decodes=decodes, num_prefills=prefills, num_spec_decodes=spec
    )
    return common, metadata


def test_first_chunks_are_fresh(h100_worker):
    assert h100_worker.prefills_fresh(*batch([100, 50], [100, 50], 0, 2))


def test_a_resumed_chunk_is_not_fresh(h100_worker):
    assert not h100_worker.prefills_fresh(*batch([100, 50], [100, 80], 0, 2))


def test_decode_rows_are_ignored(h100_worker):
    # The decode row has history; the prefill rows after it do not.
    assert h100_worker.prefills_fresh(*batch([1, 100, 50], [900, 100, 50], 1, 2))


def test_trailing_padding_rows_are_ignored(h100_worker):
    assert h100_worker.prefills_fresh(*batch([100, 0], [100, 7], 0, 1))


@pytest.mark.parametrize(
    "case",
    [
        batch([100], None, 0, 1),
        batch([1], [5], 1, 0),
        batch([100], [100], 0, 1, spec=1),
    ],
)
def test_unknown_or_unsupported_batches_take_the_general_branch(h100_worker, case):
    assert not h100_worker.prefills_fresh(*case)

import sys
import types
from types import SimpleNamespace

import pytest


@pytest.fixture
def scheduler(monkeypatch):
    """Import the scheduler with vLLM's Scheduler stubbed (no vLLM on CPU CI)."""
    module = types.ModuleType("vllm.v1.core.sched.scheduler")
    module.Scheduler = type("Scheduler", (), {})
    for name in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", module)
    monkeypatch.delitem(
        sys.modules, "gleipnir.serving.prefill_scheduler", raising=False
    )
    import gleipnir.serving.prefill_scheduler as prefill

    return prefill


def request(name, tokens, arrival):
    return SimpleNamespace(name=name, num_tokens=tokens, arrival_time=arrival)


def names(requests):
    return [r.name for r in requests]


def test_calibrated_orders_by_uncached_tokens(scheduler):
    queue = [request("long", 50_000, 0.0), request("hit", 14_200, 1.0)]
    cached = {"long": 0, "hit": 14_000}
    order = scheduler.ordered(queue, lambda r: cached[r.name], 1.0, "calibrated", 0.0)
    assert names(order) == ["hit", "long"]


def test_calibrated_ages_waiting_requests(scheduler):
    # 500 tokens/s over 100 s offsets a 40,000-token difference.
    queue = [request("old", 50_000, 0.0), request("new", 10_000, 99.0)]
    order = scheduler.ordered(queue, lambda r: 0, 100.0, "calibrated", 500.0)
    assert names(order) == ["old", "new"]


def test_calibrated_recomputes_cache_hits_each_time(scheduler):
    queue = [request("a", 10_000, 0.0), request("b", 12_000, 0.0)]
    first = scheduler.ordered(queue, lambda r: 0, 0.0, "calibrated", 0.0)
    assert names(first) == ["a", "b"]
    hit = {"a": 0, "b": 11_800}
    second = scheduler.ordered(queue, lambda r: hit[r.name], 0.0, "calibrated", 0.0)
    assert names(second) == ["b", "a"]


def test_srjf_freezes_the_first_estimate_and_never_ages(scheduler):
    queue = [request("a", 10_000, 0.0), request("b", 12_000, 0.0)]
    scheduler.ordered(queue, lambda r: 0, 0.0, "srjf", 500.0)
    hit = {"a": 0, "b": 11_800}
    later = scheduler.ordered(queue, lambda r: hit[r.name], 1e6, "srjf", 500.0)
    assert names(later) == ["a", "b"]


def test_ties_keep_arrival_order(scheduler):
    queue = [request("second", 100, 2.0), request("first", 100, 1.0)]
    order = scheduler.ordered(queue, lambda r: 0, 3.0, "calibrated", 0.0)
    assert names(order) == ["first", "second"]


def test_settings_validate_policy_and_lambda(scheduler):
    assert scheduler.settings({}) == ("calibrated", 500.0)
    assert scheduler.settings(
        {"GLEIPNIR_SCHEDULER_POLICY": "srjf", "GLEIPNIR_SCHEDULER_LAMBDA": "0"}
    ) == ("srjf", 0.0)
    with pytest.raises(ValueError, match="POLICY"):
        scheduler.settings({"GLEIPNIR_SCHEDULER_POLICY": "fcfs"})
    with pytest.raises(ValueError, match="LAMBDA"):
        scheduler.settings({"GLEIPNIR_SCHEDULER_LAMBDA": "-1"})


def chunked(tokens, hashes):
    return SimpleNamespace(
        num_tokens=tokens, block_hashes=[bytes([i]) for i in range(hashes)]
    )


def test_host_hits_count_consecutive_offloaded_chunks(scheduler):
    # 10 chunks of 528 tokens; GPU holds 2, the host holds chunks 2-5.
    req = chunked(5_300, 10)
    host = {bytes([i]) for i in range(2, 6)}
    found = scheduler.host_hit_tokens(req, 1_056, host.__contains__, bytes, 528, 1)
    assert found == 4 * 528
    # A gap ends the run; nothing past the GPU hits means no host tokens.
    assert scheduler.host_hit_tokens(req, 0, host.__contains__, bytes, 528, 1) == 0
    # The last prompt token is always recomputed.
    full = chunked(5_280, 10)
    every = {bytes([i]) for i in range(10)}
    tail = scheduler.host_hit_tokens(full, 0, every.__contains__, bytes, 528, 1)
    assert tail == 5_279


def test_host_hits_discounted_in_the_calibrated_cost(scheduler):
    # A 400K host hit should outrank a 30K-token cold request at r = 0.05.
    queue = [request("cold", 30_000, 0.0), request("host", 400_000, 1.0)]
    saved = {"cold": 0, "host": 0.95 * 399_000}
    order = scheduler.ordered(queue, lambda r: saved[r.name], 1.0, "calibrated", 0.0)
    assert names(order) == ["host", "cold"]


def test_host_cost_is_a_fraction(scheduler):
    assert scheduler.host_cost({}) == scheduler.DEFAULT_HOST_COST
    assert scheduler.host_cost({"GLEIPNIR_SCHEDULER_HOST_COST": "0.1"}) == 0.1
    with pytest.raises(ValueError):
        scheduler.host_cost({"GLEIPNIR_SCHEDULER_HOST_COST": "2"})


def test_no_offload_connector_means_no_host_tier(scheduler):
    assert scheduler.host_lookup(None) is None
    assert scheduler.host_lookup(SimpleNamespace(connector_scheduler=None)) is None

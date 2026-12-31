import json
import os
import sys
import types
from itertools import pairwise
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


def test_reload_aware_policies_are_accepted(scheduler):
    for policy in ("protect", "displace", "displace_protect"):
        assert scheduler.settings({"GLEIPNIR_SCHEDULER_POLICY": policy})[0] == policy


def test_displacement_price_orders_only_the_displace_arms(scheduler):
    # Equal calibrated costs; "big" would evict 1,000 tokens of others' cache.
    queue = [request("big", 10_000, 0.0), request("small", 10_000, 0.0)]
    extra = {"big": 1_000.0, "small": 0.0}

    def order(policy):
        found = scheduler.ordered(
            queue, lambda r: 0, 0.0, policy, 0.0, lambda r: extra[r.name]
        )
        return names(found)

    assert order("calibrated") == ["big", "small"]
    assert order("protect") == ["big", "small"]
    assert order("displace") == ["small", "big"]
    assert order("displace_protect") == ["small", "big"]


def test_resumed_tokens_count_the_seen_prefix(scheduler):
    seen = {b"a", b"b", b"d"}
    assert scheduler.resumed_tokens([b"a", b"b", b"c", b"d"], seen, 528) == 1_056
    assert scheduler.resumed_tokens([b"x"], seen, 528) == 0


class Queue:
    """vLLM's free-block queue as a doubly linked list (head evicted first)."""

    def __init__(self, blocks):
        self.fake_free_list_head = SimpleNamespace(next_free_block=None)
        self.fake_free_list_tail = SimpleNamespace(prev_free_block=None)
        self.items = list(blocks)
        self._link()

    def _link(self):
        chain = [self.fake_free_list_head, *self.items, self.fake_free_list_tail]
        for left, right in pairwise(chain):
            left.next_free_block = right
            right.prev_free_block = left

    def remove(self, block):
        self.items.remove(block)
        self._link()

    def append(self, block):
        self.items.append(block)
        self._link()


def block(block_id):
    return SimpleNamespace(block_id=block_id, is_null=False, ref_cnt=0)


def view(scheduler, queue, hits, kind="CacheView"):
    """A one-group CacheView without a host tier; `hits` maps a request to blocks."""
    blocks = {b.block_id: b for b in queue.items}

    def computed(r):
        ids = hits.get(r.request_id, [])
        return SimpleNamespace(blocks=([blocks[i] for i in ids],)), 10 * len(ids), 0

    kvm = SimpleNamespace(
        get_computed_blocks=computed,
        num_kv_cache_groups=1,
        block_pool=SimpleNamespace(free_block_queue=queue),
    )
    host = SimpleNamespace(
        kv_cache_manager=kvm,
        gleipnir_host=None,
        gleipnir_host_cost=0.05,
        block_size=10,
    )
    waiting = [
        SimpleNamespace(request_id=rid, num_tokens=tokens, num_computed_tokens=0)
        for rid, tokens in (("w", 30), ("r", 40))
    ]
    return getattr(scheduler, kind)(host, waiting), waiting


def test_cache_view_prices_the_waiting_blocks_an_admission_evicts(scheduler):
    # Free queue 0..5; waiting "w" holds blocks 1 and 2 (no host copy: price 1).
    queue = Queue([block(i) for i in range(6)])
    found, (w, r) = view(scheduler, queue, {"w": [1, 2]})
    # "r" has no hits: 40 tokens = 4 new blocks, taking 0..3, so w's 1 and 2.
    assert found.gpu_evictions(r) == 4
    assert found.displacement(r) == (20.0, 0.0)
    # "w" reuses its own blocks; its 1 new block takes block 0.
    assert found.displacement(w) == (0.0, 0.0)


@pytest.mark.parametrize("kind", ["CacheView", "WaitingView"])
def test_protect_moves_waiting_blocks_behind_the_rest(scheduler, kind):
    queue = Queue([block(i) for i in range(6)])
    found, (w, r) = view(scheduler, queue, {"w": [1, 2]}, kind)
    assert found.protect(r) == (2, 0)
    assert [b.block_id for b in queue.items] == [0, 3, 4, 5, 1, 2]


def test_admission_record_uses_the_decision_before_a_host_load(scheduler, tmp_path):
    # "w" is decided in one step (stats, displacement) and admitted after its
    # host load; "x" was admitted without a decision and gets no cache fields.
    queue = Queue([block(i) for i in range(6)])
    found, (w, r) = view(scheduler, queue, {"w": [1, 2]})
    for item in (w, r):
        item.block_hashes = [b"a", b"b"]
        item.arrival_time = 0.0
    path = tmp_path / "admissions.jsonl"
    host = SimpleNamespace(
        gleipnir_receipt={"head_displacement_tokens": 0.0, "admissions": 0},
        gleipnir_decisions={},
        gleipnir_seen={b"a"},
        gleipnir_admissions=path,
        waiting=[r, w],
        hash_block_size=10,
        requests={
            "r": r,
            "x": SimpleNamespace(num_tokens=5, block_hashes=[], arrival_time=0.0),
        },
    )
    scheduler.PrefillScheduler._decide(host, found, r)
    assert host.gleipnir_receipt["head_displacement_tokens"] == 20.0
    queue.remove(queue.items[1])  # the cache changes before admission
    output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="r"), SimpleNamespace(req_id="x")]
    )
    scheduler.PrefillScheduler._record(host, output)
    first, second = (json.loads(line) for line in path.read_text().splitlines())
    assert first["displaced_gpu"] == 20.0 and first["queue"] == 2
    assert first["gpu"] == 0 and first["recomputed"] == 40 and first["resumed"] == 10
    assert first["copy_wait"] >= 0
    assert "gpu" not in second
    assert host.gleipnir_decisions == {} and host.gleipnir_receipt["admissions"] == 2


def test_chunks_only_on_disk_count_as_held(scheduler, tmp_path):
    tier = object.__new__(scheduler.HostTier)
    tier.scheduler = SimpleNamespace(_req_status={})
    tier.manager = SimpleNamespace(lookup=lambda key, context: key == "ram")
    tier._found = (True,)
    tier.files = [lambda key: str(tmp_path / key)]
    tier._on_disk = {}
    holds = tier.holds(SimpleNamespace(request_id="r"))
    assert holds("ram")
    assert not holds("ssd")
    (tmp_path / "ssd").touch()  # stored later
    assert holds("ssd")
    (tmp_path / "ssd").unlink()
    assert holds("ssd")  # remembered for a while: no second look at the disk
    tier._on_disk["ssd"] -= scheduler.DISK_MEMORY_SECONDS
    assert not holds("ssd")


def test_scheduled_requests_refresh_their_files(scheduler, tmp_path):
    tier = object.__new__(scheduler.HostTier)
    tier.files = [lambda key: str(tmp_path / key)]
    tier._make = lambda digest, group: f"{digest}_g{group}"
    tier._group_ids, tier.hashes_per_chunk = [0, 8], 2
    names = ["b_g0", "b_g8", "d_g8", "x_g8"]
    for name in names:
        (tmp_path / name).touch()
        os.utime(tmp_path / name, (1, 1))
    tier._refresh(["b", "d"])  # d_g0 does not exist
    assert [(tmp_path / n).stat().st_mtime > 1 for n in names] == [True] * 3 + [False]

    done = []
    tier._refresh = done.append
    tier._toucher = SimpleNamespace(submit=lambda call, ends: call(ends))
    tier.refresh_files(SimpleNamespace(block_hashes=list("abcde")))
    assert done == [["b", "d"]]  # each full chunk's last hash


def test_waiting_view_protects_host_chunks_as_the_full_view_does(scheduler):
    """Same chunks moved, from vLLM 0.36's sorted index instead of a full sort."""

    def moved(kind):
        touched = []
        order = ["old", "w0", "x", "w1", "y"]
        tier = object.__new__(scheduler.HostTier)
        tier.scheduler = SimpleNamespace(_req_status={})
        tier.files, tier._on_disk, tier._found = [], {}, (True,)
        tier.group_idx, tier._make = 0, lambda digest, group: digest
        tier.tokens_per_chunk, tier.hashes_per_chunk, tier.groups = 10, 1, 1
        tier.manager = SimpleNamespace(
            lookup=lambda key, context: key in order,
            touch=lambda keys, context: touched.extend(keys),
            _get_num_free_chunks=lambda: 1,
            _policy=SimpleNamespace(
                _ranks={k: i for i, k in enumerate(order)},
                _evictable=dict.fromkeys(order, False),
                _iter_evictable=lambda: iter(enumerate(order)),
            ),
        )
        queue = Queue([block(i) for i in range(6)])
        kvm = SimpleNamespace(
            get_computed_blocks=lambda r: (SimpleNamespace(blocks=([],)), 0, 0),
            num_kv_cache_groups=1,
            block_pool=SimpleNamespace(free_block_queue=queue),
        )
        owner = SimpleNamespace(
            kv_cache_manager=kvm, gleipnir_host=tier, gleipnir_host_cost=0.05,
            block_size=10,
        )  # fmt: skip
        w, r = (
            SimpleNamespace(
                request_id=name, num_tokens=30, num_computed_tokens=0, block_hashes=h
            )
            for name, h in (("w", ["w0", "w1"]), ("r", ["r0", "r1", "r2"]))
        )
        found = getattr(scheduler, kind)(owner, [w, r])
        assert found.stats["w"] == {"gpu": 0, "host": 20}
        return found.protect(r), touched

    # "r" stores 3 chunks and 1 is free: evicting 2 would reach past "w0".
    assert moved("WaitingView") == moved("CacheView") == ((0, 1), ["w0"])

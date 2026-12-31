"""Shortest-job-first admission for one-token prefill serving on vLLM 0.31 or 0.36.

Pass `--scheduler-cls gleipnir.serving.prefill_scheduler.PrefillScheduler`
with `--max-num-seqs 1`, so requests run one at a time and admission order is
the only scheduling decision. Before each admission the waiting queue is
reordered by a policy read from `GLEIPNIR_SCHEDULER_POLICY`:

- `calibrated`: PrefillOnly's continuous JCT calibration (Du et al., arXiv
  2505.07203, §6, Algorithm 1). A request's cost is its prompt tokens not in
  the prefix cache, looked up again before every admission, minus
  `λ · seconds waited` (`GLEIPNIR_SCHEDULER_LAMBDA`, default the paper's 500,
  in tokens per second) so long requests cannot starve.
- `srjf`: the same cost looked up once, when the scheduler first sees the
  request, and never updated; no aging (the paper's naive SRJF).
- `protect`, `displace`, `displace_protect`: the reload-aware arms
  (`experiments/serving/prefill_scheduling/README.md`, "Reload-aware
  scheduling"). `displace` adds to `calibrated`'s cost the waiting requests'
  cached work the admission would evict: their GPU blocks it would take from
  the head of vLLM's free-block queue (a token at the host price if the host
  tier also holds it, else 1) and their host chunks its new tokens would push
  out of the host tier's LRU (1 per token the GPU does not hold).
  `protect` orders as `calibrated`, then moves the waiting requests' entries
  that the next admission's evictions would take behind everything else in
  both tiers (`gleipnir.serving.cache_displacement`). `displace_protect` does
  both. These costs only order the queue; nothing a client sees changes.

On vLLM 0.36 with `--max-num-active-seqs 1`, `protect` also ranks prompts that
are already running and sessions whose cache has been loaded back, which vLLM
serves first, in the order their loads started. It then runs the best of all
three (`_interleave`). With `--max-num-seqs` above 1 a short request can
therefore run between two steps of a long prompt, which keeps its place and its
blocks; still one request runs at a time. `--max-num-inflight-kv-loads` bounds
the loads kept going meanwhile.

`GLEIPNIR_SCHEDULER_STRETCH` (above 0, only with that joint ranking) replaces
the cost: the request that has waited longest for its size runs first, by
`(seconds waited + s) / s^stretch` with `s` its estimated GPU seconds. 1 is the
response ratio, which favours long prompts most; larger values come closer to
shortest first. `GLEIPNIR_SCHEDULER_SPEED` is the GPU's tokens per second behind
that estimate (default an H100's).

Ties keep arrival order. Stock vLLM's FCFS scheduler is the baseline and needs
no custom class. The lookup is the one vLLM's own admission uses
(`KVCacheManager.get_computed_blocks`), which records no cache statistics.

With a host-memory offload tier (vLLM's `OffloadingConnector`, see
`gleipnir.serving.offload_connector`) a request's cost has three tiers: GPU
prefix-cache hits are free, tokens held in host memory beyond them cost
`GLEIPNIR_SCHEDULER_HOST_COST` (default 0.05) of a recomputed token, since
copying them back is about 20-50x cheaper than prefill at 100K-1M tokens,
and the rest cost one. The host lookup reads the offload tier's index
(`OffloadingManager.lookup`, a dictionary read for the CPU tier) and changes
no connector state. Without an offload tier the cost is as above.
Pooling models run vLLM's synchronous scheduler (async scheduling is off by
default for them), so this subclasses `Scheduler`.

A receipt goes to `GLEIPNIR_SCHEDULER_RECEIPT`: the policy, how many
admissions were reordered, the time spent ordering and the longest queue.
`GLEIPNIR_SCHEDULER_ADMISSIONS` names a JSON-lines file that gets one record
per admitted request (its GPU, host and recomputed tokens, the tokens it
recomputes although an earlier request had computed them, the predicted
displacement by tier, all as of the decision, and the wait between the
decision and admission, which covers a host load) and a `reset` line at each
prefix-cache reset.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler

from gleipnir.serving.cache_displacement import Frontier, protected

POLICIES = ("calibrated", "srjf", "protect", "displace", "displace_protect")
CALIBRATED = ("calibrated", "protect", "displace", "displace_protect")
DISPLACE = ("displace", "displace_protect")
RECEIPT_SECONDS = 1.0  # at most one receipt per second
PROTECT = ("protect", "displace_protect")
DEFAULT_LAMBDA = 500.0
DEFAULT_HOST_COST = 0.05
DEFAULT_SPEED = 55_000.0  # tokens a second, an H100's
FIXED_TOKENS = 1650  # a request's fixed time as tokens: 30 ms on an H100
STATIC = "_gleipnir_static_cost"


def ordered(
    requests: Iterable[Any],
    cached: Callable[[Any], float],
    now: float,
    policy: str,
    lam: float,
    extra: Callable[[Any], float] | None = None,
) -> list[Any]:
    """Waiting requests in admission order (stable on arrival for ties).

    ``extra`` is the displacement price the `displace` arms add to the
    calibrated cost.
    """
    keyed = []
    for position, request in enumerate(requests):
        if policy in CALIBRATED:
            cost = request.num_tokens - cached(request)
            cost -= lam * max(0.0, now - request.arrival_time)
            if policy in DISPLACE and extra is not None:
                cost += extra(request)
        elif policy == "srjf":
            cost = getattr(request, STATIC, None)
            if cost is None:
                cost = request.num_tokens - cached(request)
                setattr(request, STATIC, cost)
        else:
            raise ValueError(f"unknown scheduling policy {policy!r}")
        keyed.append((cost, request.arrival_time, position, request))
    keyed.sort(key=lambda item: item[:3])
    return [item[3] for item in keyed]


def service_seconds(uncached: float, speed: float = DEFAULT_SPEED) -> float:
    """GPU seconds of a request at ``speed`` tokens a second. The fixed part, 30 ms
    fitted to Gleipnir 2 on an H100, shrinks with a faster GPU."""
    return (FIXED_TOKENS + max(0.0, uncached)) / speed


def by_stretch(
    requests: Iterable[Any],
    cached: Callable[[Any], float],
    now: float,
    stretch: float,
    speed: float = DEFAULT_SPEED,
) -> list[Any]:
    """Requests by how long they have waited for their size, longest first."""
    keyed = []
    for position, request in enumerate(requests):
        seconds = service_seconds(request.num_tokens - cached(request), speed)
        waited = max(0.0, now - request.arrival_time)
        rank = (waited + seconds) / seconds**stretch
        keyed.append((-rank, request.arrival_time, position, request))
    keyed.sort(key=lambda item: item[:3])
    return [item[3] for item in keyed]


def host_cost(environ: dict[str, str]) -> float:
    value = float(environ.get("GLEIPNIR_SCHEDULER_HOST_COST", DEFAULT_HOST_COST))
    if not 0 <= value <= 1:
        raise ValueError("GLEIPNIR_SCHEDULER_HOST_COST must be in [0, 1]")
    return value


def host_hit_tokens(
    request: Any,
    local: int,
    lookup: Callable[[Any], bool],
    make_key: Callable[[bytes], Any],
    tokens_per_chunk: int,
    hashes_per_chunk: int,
) -> int:
    """Prompt tokens beyond the `local` GPU hits found in the offload tier.

    Counts consecutive offloaded chunks of one full-attention group from the
    first chunk past `local`; the last prompt token is always recomputed.
    """
    hashes = request.block_hashes
    chunk = local // tokens_per_chunk
    start = chunk
    while (chunk + 1) * hashes_per_chunk <= len(hashes) and lookup(
        make_key(hashes[(chunk + 1) * hashes_per_chunk - 1])
    ):
        chunk += 1
    if chunk == start:
        return 0
    return max(0, min(chunk * tokens_per_chunk, request.num_tokens - 1) - local)


def chunk_keys(
    request: Any, make_key: Callable[[bytes], Any], hashes_per_chunk: int
) -> list[Any]:
    """Offload keys of a request's full chunks, in prompt order."""
    hashes = request.block_hashes
    return [
        make_key(hashes[(chunk + 1) * hashes_per_chunk - 1])
        for chunk in range(len(hashes) // hashes_per_chunk)
    ]


DISK_MEMORY_SECONDS = 60.0


class HostTier:
    """Read access to vLLM's CPU offload tier through one full-attention group.

    Calling it gives a request's host hits past its GPU hits. The eviction
    order and `touch` reach into the CPU manager's LRU policy; where that is
    not vLLM's `LRUCachePolicy`, `evictable` returns None and the arms leave the
    host tier alone. With vLLM's file tier behind it (0.36), chunks that are only
    on disk count as held too: a request loads them instead of computing them.
    """

    def __init__(self, scheduler: Any, manager: Any, group: Any, groups: int) -> None:
        from vllm.v1.kv_offload.base import LookupResult, make_offload_key

        self.scheduler = scheduler
        # A tiered manager wraps the CPU one; its own lookup starts transfers.
        self.manager = getattr(manager, "primary_tier", manager)
        self.files = [
            tier.file_mapper.get_file_name
            for tier in getattr(manager, "secondary_tiers", [])
            if hasattr(tier, "file_mapper")
        ]
        self._on_disk: dict[Any, float] = {}  # chunk -> when its file was last seen
        self._group_ids = [g.group_idx for g in scheduler.config.kv_group_configs]
        self._toucher = ThreadPoolExecutor(1) if self.files else None
        self.group_idx = group.group_idx
        self.tokens_per_chunk = group.tokens_per_chunk
        self.hashes_per_chunk = group.hashes_per_chunk
        self.groups = groups
        self._found = (LookupResult.HIT, LookupResult.HIT_PENDING)
        self._make = make_offload_key

    def key(self, digest: bytes) -> Any:
        return self._make(digest, self.group_idx)

    def holds(self, request: Any) -> Callable[[Any], bool]:
        status = self.scheduler._req_status.get(request.request_id)
        # The CPU tier's lookup ignores it; vLLM 0.36 no longer keeps it here.
        context = getattr(status, "req_context", None)
        return lambda key: (
            self.manager.lookup(key, context) in self._found or self.on_disk(key)
        )

    def on_disk(self, key: Any) -> bool:
        """Whether the file tier has the chunk, looking again after a while:
        the image deletes old files when the disk fills."""
        now = time.monotonic()
        if now - self._on_disk.get(key, -math.inf) < DISK_MEMORY_SECONDS:
            return True
        if any(os.path.exists(name(key)) for name in self.files):
            self._on_disk[key] = now
            return True
        self._on_disk.pop(key, None)
        return False

    def refresh_files(self, request: Any) -> None:
        """Date a scheduled request's files now, so the oldest are the least used."""
        if self._toucher is None:
            return
        ends = list(request.block_hashes)[
            self.hashes_per_chunk - 1 :: self.hashes_per_chunk
        ]
        self._toucher.submit(self._refresh, ends)

    def _refresh(self, ends: list[bytes]) -> None:
        for digest in ends:
            for group in self._group_ids:
                for name in self.files:
                    with contextlib.suppress(FileNotFoundError):
                        os.utime(name(self._make(digest, group)))

    def __call__(self, request: Any, local: int) -> int:
        return host_hit_tokens(
            request,
            local,
            self.holds(request),
            self.key,
            self.tokens_per_chunk,
            self.hashes_per_chunk,
        )

    def keys(self, request: Any) -> list[Any]:
        return chunk_keys(request, self.key, self.hashes_per_chunk)

    def free_chunks(self) -> int:
        return int(self.manager._get_num_free_chunks())

    def evictable(self) -> list[Any] | None:
        """Evictable host keys, the next to be evicted first."""
        policy = getattr(self.manager, "_policy", None)
        ranks = getattr(policy, "_ranks", None)
        keys = getattr(policy, "_evictable", None)
        if ranks is None or keys is None:
            return None
        return sorted(keys, key=ranks.__getitem__)

    def eviction_order(self) -> Iterable[Any]:
        """The same, without sorting the whole tier where vLLM keeps it sorted."""
        policy = getattr(self.manager, "_policy", None)
        if hasattr(policy, "_iter_evictable"):  # vLLM 0.36
            return (key for _, key in policy._iter_evictable())
        return self.evictable() or []

    def touch(self, keys: list[Any]) -> None:
        if not keys:
            return
        if hasattr(self.manager, "touch"):
            self.manager.touch(keys, None)
        else:  # vLLM 0.36
            self.manager._policy._update_recency(keys)


def host_lookup(connector: Any) -> HostTier | None:
    """Host tier of vLLM's offloading connector, else None."""
    scheduler = getattr(connector, "connector_scheduler", None)
    manager = getattr(scheduler, "manager", None)
    if manager is None:
        return None
    groups = [
        g
        for g in scheduler.config.kv_group_configs
        if not getattr(g, "is_eagle_group", False)  # absent in vLLM 0.36
    ]
    attention = [g for g in groups if g.sliding_window_size_in_chunks is None]
    if not attention:
        return None
    return HostTier(scheduler, manager, attention[0], len(groups))


def settings(environ: dict[str, str]) -> tuple[str, float]:
    policy = environ.get("GLEIPNIR_SCHEDULER_POLICY", "calibrated")
    if policy not in POLICIES:
        raise ValueError(f"GLEIPNIR_SCHEDULER_POLICY must be one of {POLICIES}")
    lam = float(environ.get("GLEIPNIR_SCHEDULER_LAMBDA", DEFAULT_LAMBDA))
    if lam < 0:
        raise ValueError("GLEIPNIR_SCHEDULER_LAMBDA must be non-negative")
    return policy, lam


def move(source: Any, target: Any) -> None:
    """Put every request of one vLLM queue at the front of another."""
    requests = list(source)
    source.remove_requests(requests)
    for request in reversed(requests):
        target.prepend_request(request)


def free_blocks(queue: Any) -> Iterable[Any]:
    """vLLM's free-block queue from its head (the next block evicted)."""
    block = queue.fake_free_list_head.next_free_block
    tail = queue.fake_free_list_tail
    while block is not None and block is not tail:
        yield block
        block = block.next_free_block


def resumed_tokens(hashes: list[bytes], seen: set[bytes], block: int) -> int:
    """Prefix tokens of a request that earlier admitted requests had computed."""
    count = 0
    for digest in hashes:
        if digest not in seen:
            break
        count += 1
    return count * block


class CacheView:
    """Both tiers' state for the waiting requests, built once per decision."""

    def __init__(self, scheduler: Any, waiting: list[Any]) -> None:
        kvm = scheduler.kv_cache_manager
        host = scheduler.gleipnir_host
        price = scheduler.gleipnir_host_cost
        self.block = scheduler.block_size
        self.groups = kvm.num_kv_cache_groups
        self.host = host
        self.stats: dict[str, dict[str, int]] = {}
        self.gpu_owner: dict[int, set[str]] = {}
        self.host_owner: dict[Any, set[str]] = {}
        gpu_price: dict[int, float] = {}
        host_price: dict[Any, float] = {}
        chunk = host.tokens_per_chunk if host is not None else 1
        for request in waiting:
            rid = request.request_id
            blocks, computed = kvm.get_computed_blocks(request)[:2]
            local = max(computed, request.num_computed_tokens)
            keys: list[Any] = []
            held: set[int] = set()
            if host is not None:
                keys = host.keys(request)
                holds = host.holds(request)
                held = {index for index, key in enumerate(keys) if holds(key)}
            hit = host(request, local) if host is not None else 0
            self.stats[rid] = {"gpu": local, "host": hit}
            for group in blocks.blocks:
                for index, block in enumerate(group):
                    if block.is_null or block.ref_cnt > 0:
                        continue
                    backed = (index * self.block) // chunk in held
                    value = self.block * (price if backed else 1.0)
                    self.gpu_owner.setdefault(block.block_id, set()).add(rid)
                    gpu_price[block.block_id] = max(
                        gpu_price.get(block.block_id, 0.0), value
                    )
            for index in held:
                lost = 0.0 if (index + 1) * chunk <= local else float(chunk)
                self.host_owner.setdefault(keys[index], set()).add(rid)
                host_price[keys[index]] = max(host_price.get(keys[index], 0.0), lost)
        self.queue = kvm.block_pool.free_block_queue
        self.gpu = Frontier(
            (block.block_id for block in free_blocks(self.queue)),
            self.gpu_owner,
            gpu_price,
        )
        self.free_chunks = host.free_chunks() if host is not None else 0
        self.host_order: list[Any] | None = None
        if host is not None:
            # Sorting the tier's LRU is only needed once some admission would evict.
            needed = max(
                (self.host_evictions(r) for r in waiting if r.request_id in self.stats),
                default=0,
            )
            self.host_order = host.evictable() if needed else []
        self.host_frontier = (
            Frontier(self.host_order, self.host_owner, host_price)
            if self.host_order is not None
            else None
        )

    def gpu_evictions(self, request: Any) -> int:
        new = request.num_tokens - self.stats[request.request_id]["gpu"]
        return math.ceil(max(0, new) / self.block) * self.groups

    def host_evictions(self, request: Any) -> int:
        if self.host is None:
            return 0
        stats = self.stats[request.request_id]
        new = request.num_tokens - stats["gpu"] - stats["host"]
        chunks = math.ceil(max(0, new) / self.host.tokens_per_chunk)
        return max(0, chunks * self.host.groups - self.free_chunks)

    def displacement(self, request: Any) -> tuple[float, float]:
        """Waiting requests' work (tokens) its admission would evict, by tier."""
        rid = request.request_id
        gpu = self.gpu.cost(rid, self.gpu_evictions(request))
        host = 0.0
        if self.host_frontier is not None:
            host = self.host_frontier.cost(rid, self.host_evictions(request))
        return gpu, host

    def protect(self, request: Any) -> tuple[int, int]:
        """Move other waiting requests' entries out of `request`'s evictions."""
        rid = request.request_id
        blocks = protected(
            list(free_blocks(self.queue)),
            self.gpu_evictions(request),
            lambda block: bool(self.gpu_owner.get(block.block_id, set()) - {rid}),
        )
        for block in blocks:
            self.queue.remove(block)
            self.queue.append(block)
        chunks: list[Any] = []
        if self.host_order is not None:
            chunks = protected(
                self.host_order,
                self.host_evictions(request),
                lambda key: bool(self.host_owner.get(key, set()) - {rid}),
            )
            self.host.touch(chunks)
        return len(blocks), len(chunks)


class WaitingView:
    """What `protect` needs of `CacheView`, cheap enough for every step.

    It reads each waiting request's hits once and walks the eviction orders only
    as far as the next admissions evict. It prices no displacement.
    """

    def __init__(self, scheduler: Any, waiting: list[Any]) -> None:
        kvm = scheduler.kv_cache_manager
        self.host = scheduler.gleipnir_host
        self.block = scheduler.block_size
        self.groups = kvm.num_kv_cache_groups
        self.queue = kvm.block_pool.free_block_queue
        self.waiting = waiting
        self.stats: dict[str, dict[str, int]] = {}
        self._blocks: dict[str, Any] = {}
        for request in waiting:
            blocks, computed = kvm.get_computed_blocks(request)[:2]
            local = max(computed, request.num_computed_tokens)
            hit = self.host(request, local) if self.host is not None else 0
            self.stats[request.request_id] = {"gpu": local, "host": hit}
            self._blocks[request.request_id] = blocks

    def _chunks(self, request: Any) -> list[Any]:
        """The request's host keys, kept with it while it waits."""
        count = len(request.block_hashes)
        known = getattr(request, "_gleipnir_chunks", None)
        if known is None or known[0] != count:
            known = request._gleipnir_chunks = (count, self.host.keys(request))
        return known[1]

    def protect(self, *admitted: Any) -> tuple[int, int]:
        """Move the other waiting requests' entries out of these admissions' way."""
        blocks_needed = chunks_needed = 0
        for request in admitted:
            stats = self.stats[request.request_id]
            new = max(0, request.num_tokens - stats["gpu"])
            blocks_needed += math.ceil(new / self.block) * self.groups
            if self.host is not None:
                new = max(0, new - stats["host"])
                chunks_needed += (
                    math.ceil(new / self.host.tokens_per_chunk) * self.host.groups
                )
        names = {request.request_id for request in admitted}
        others = [r for r in self.waiting if r.request_id not in names]
        owned = {
            block.block_id
            for request in others
            for group in self._blocks[request.request_id].blocks
            for block in group
        }
        blocks = protected(
            free_blocks(self.queue), blocks_needed, lambda b: b.block_id in owned
        )
        for block in blocks:
            self.queue.remove(block)
            self.queue.append(block)
        chunks: list[Any] = []
        if self.host is not None:
            chunks_needed -= self.host.free_chunks()
            if chunks_needed > 0:
                keys = {key for request in others for key in self._chunks(request)}
                chunks = protected(
                    self.host.eviction_order(), chunks_needed, keys.__contains__
                )
                self.host.touch(chunks)
        return len(blocks), len(chunks)


class PrefillScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gleipnir_policy, self.gleipnir_lambda = settings(dict(os.environ))
        if self.policy.value != "fcfs":
            raise ValueError("PrefillScheduler reorders vLLM's FCFS waiting queue")
        self.gleipnir_host = host_lookup(getattr(self, "connector", None))
        self.gleipnir_host_cost = host_cost(dict(os.environ))
        admissions = os.environ.get("GLEIPNIR_SCHEDULER_ADMISSIONS")
        self.gleipnir_admissions = Path(admissions) if admissions else None
        self.gleipnir_seen: set[bytes] = set()
        self.gleipnir_decisions: dict[str, dict[str, Any]] = {}
        # vLLM 0.36 with `--max-num-active-seqs 1`; 0.31 has no such queue.
        self.gleipnir_interleaves = (
            self.gleipnir_policy == "protect"
            and hasattr(self, "async_kv_waiting")
            and getattr(self.scheduler_config, "max_num_active_seqs", None) == 1
        )
        self.gleipnir_stretch = float(os.environ.get("GLEIPNIR_SCHEDULER_STRETCH", 0))
        self.gleipnir_speed = float(
            os.environ.get("GLEIPNIR_SCHEDULER_SPEED", DEFAULT_SPEED)
        )
        if self.gleipnir_speed <= 0:
            raise ValueError("GLEIPNIR_SCHEDULER_SPEED must be positive")
        self.gleipnir_written = -math.inf
        self.gleipnir_plain = False  # the next step is left to vLLM's own order
        self.gleipnir_receipt = {
            "policy": self.gleipnir_policy,
            "lambda_tokens_per_second": self.gleipnir_lambda,
            "host_tier": self.gleipnir_host is not None,
            "host_cost": self.gleipnir_host_cost,
            "host_priced": 0,
            "max_num_seqs": self.scheduler_config.max_num_seqs,
            "orderings": 0,
            "ordering_seconds": 0.0,
            "longest_queue": 0,
            "views": 0,
            "view_seconds": 0.0,
            "host_order_unavailable": 0,
            "protected_blocks": 0,
            "protected_chunks": 0,
            "head_displacement_tokens": 0.0,
            "admissions": 0,
            "interleaves": self.gleipnir_interleaves,
            "stretch": self.gleipnir_stretch,
            "pauses": 0,
            "loads": 0,
            "plain_steps": 0,
        }
        self._write_receipt()

    def _hits(self, request: Any) -> tuple[int, int]:
        """A request's tokens cached on the GPU, and those a load would add."""
        if request.num_computed_tokens:  # running, or its load has its blocks
            return request.num_computed_tokens, 0
        local = self.kv_cache_manager.get_computed_blocks(request)[1]
        if self.gleipnir_host is None:
            return local, 0
        host = self.gleipnir_host(request, local)
        if host:
            self.gleipnir_receipt["host_priced"] += 1
        return local, host

    def _cached_tokens(self, request: Any) -> float:
        """Tokens a request need not recompute, host hits discounted."""
        local, host = self._hits(request)
        return local + (1.0 - self.gleipnir_host_cost) * host

    def _view(self) -> CacheView | WaitingView | None:
        """Both tiers' state, when an arm or the admission record needs it."""
        if (
            self.gleipnir_policy not in DISPLACE + PROTECT
            and self.gleipnir_admissions is None
        ):
            return None
        start = time.perf_counter()
        light = self.gleipnir_policy == "protect"
        view = (WaitingView if light else CacheView)(self, list(self.waiting))
        receipt = self.gleipnir_receipt
        receipt["views"] += 1
        receipt["view_seconds"] += time.perf_counter() - start
        if not light and view.host is not None and view.host_order is None:
            receipt["host_order_unavailable"] += 1
        return view

    def _interleave(self, *args, **kwargs):
        """One vLLM step that runs the cheapest request, whatever queue it is in.

        vLLM continues running prompts first, then admits requests that hold
        blocks (loaded sessions), then waiting ones. For the step, everything
        ranked behind the chosen request is taken out of its way, and the cheapest
        requests that need a load go to the queue vLLM starts loads from while
        another request runs.
        """
        receipt, running = self.gleipnir_receipt, list(self.running)
        move(self.async_kv_waiting, self.waiting)
        holding, waiting = list(self.kv_holding_waiting), list(self.waiting)
        ready = [r for r in holding if self._can_start_waiting(r)]
        view = self._view() if waiting else None
        start = time.perf_counter()
        needs_load = set()

        def cached(request: Any) -> float:
            known = view.stats.get(request.request_id) if view is not None else None
            local, host = known.values() if known else self._hits(request)
            if host:
                needs_load.add(request.request_id)
            return local + (1.0 - self.gleipnir_host_cost) * host

        everything = [*running, *ready, *waiting]
        if self.gleipnir_stretch:
            order = by_stretch(
                everything,
                cached,
                time.time(),
                self.gleipnir_stretch,
                self.gleipnir_speed,
            )
        else:
            order = ordered(
                everything,
                cached,
                time.time(),
                self.gleipnir_policy,
                self.gleipnir_lambda,
            )
        if len(running) >= self.max_num_running_reqs:  # no slot for another
            order = [r for r in order if r in running or r.request_id in needs_load]
        chosen = next((r for r in order if r.request_id not in needs_load), None)
        spare = (self.scheduler_config.max_num_inflight_kv_loads or 1) - len(holding)
        loads = [r for r in order if r.request_id in needs_load][: max(0, spare)]
        receipt["orderings"] += 1
        receipt["ordering_seconds"] += time.perf_counter() - start
        receipt["longest_queue"] = max(receipt["longest_queue"], len(waiting))
        receipt["pauses"] += bool(running) and chosen not in running
        receipt["loads"] += len(loads)
        if view is not None:
            admitted = [r for r in (*loads, chosen) if r is not None and r in waiting]
            for request in admitted:
                if request.request_id not in self.gleipnir_decisions:
                    self._decide(view, request)
            if admitted:
                start = time.perf_counter()
                blocks, chunks = view.protect(*admitted)
                receipt["protected_blocks"] += blocks
                receipt["protected_chunks"] += chunks
                receipt["view_seconds"] += time.perf_counter() - start
        self._write_receipt()

        rest = [r for r in order if r in waiting and r not in loads and r is not chosen]
        rest += [r for r in waiting if r not in order]
        self.waiting.remove_requests(waiting)
        for request in ([chosen] if chosen in waiting else []) + rest:
            self.waiting.add_request(request)
        for request in loads:
            self.async_kv_waiting.add_request(request)
        aside = [r for r in holding if r is not chosen]
        self.kv_holding_waiting.remove_requests(aside)
        paused = [r for r in running if r is not chosen]
        self.running = [r for r in running if r is chosen]
        try:
            output = Scheduler.schedule(self, *args, **kwargs)
        finally:
            self.running = self.running + paused
            for request in aside:
                self.kv_holding_waiting.add_request(request)
            move(self.async_kv_waiting, self.waiting)
        # Blocks held by what was set aside can keep the chosen request from
        # fitting; vLLM's own order, which can free them, then takes a step.
        self.gleipnir_plain = (
            chosen is not None
            and bool(paused or aside)
            and not output.total_num_scheduled_tokens
        )
        return output

    def _reorder(self) -> None:
        view = None
        if (
            self.waiting
            and not self.kv_holding_waiting
            and len(self.running) < self.max_num_active_reqs
        ):
            view = self._view()
            receipt = self.gleipnir_receipt
            if len(self.waiting) > 1:
                start = time.perf_counter()
                extra = None
                if view is not None and self.gleipnir_policy in DISPLACE:
                    extra = lambda request: sum(view.displacement(request))  # noqa: E731
                order = ordered(
                    self.waiting,
                    self._cached_tokens,
                    time.time(),
                    self.gleipnir_policy,
                    self.gleipnir_lambda,
                    extra,
                )
                self.waiting.clear()
                self.waiting.extend(order)
                receipt["orderings"] += 1
                receipt["ordering_seconds"] += time.perf_counter() - start
                receipt["longest_queue"] = max(receipt["longest_queue"], len(order))
            if view is not None:
                self._decide(view, next(iter(self.waiting)))
            if view is not None and self.gleipnir_policy in PROTECT:
                start = time.perf_counter()
                blocks, chunks = view.protect(next(iter(self.waiting)))
                receipt["protected_blocks"] += blocks
                receipt["protected_chunks"] += chunks
                receipt["view_seconds"] += time.perf_counter() - start
            self._write_receipt()

    def schedule(self, *args, **kwargs):
        if self.gleipnir_interleaves and not self.gleipnir_plain:
            output = self._interleave(*args, **kwargs)
        else:
            self.gleipnir_receipt["plain_steps"] += self.gleipnir_plain
            self.gleipnir_plain = False
            self._reorder()
            output = super().schedule(*args, **kwargs)
        if self.gleipnir_admissions is not None:
            self._record(output)
        if self.gleipnir_host is not None:
            for data in getattr(output, "scheduled_new_reqs", None) or []:
                if (request := self.requests.get(data.req_id)) is not None:
                    self.gleipnir_host.refresh_files(request)
        return output

    def _decide(self, view: CacheView | WaitingView, head: Any) -> None:
        """Note the next admission's cache state before protection moves anything.

        A request with host hits leaves the queue to load them and is admitted
        steps later, so its record is taken from this snapshot.
        """
        displaced = {}
        if isinstance(view, CacheView):
            gpu, host = view.displacement(head)
            self.gleipnir_receipt["head_displacement_tokens"] += gpu + host
            displaced = {"displaced_gpu": gpu, "displaced_host": host}
        self.gleipnir_decisions[head.request_id] = {
            **view.stats[head.request_id],
            **displaced,
            "decided": time.time(),
            "queue": len(self.waiting),
        }

    def _record(self, output: Any) -> None:
        """One admissions line per newly scheduled request."""
        new = getattr(output, "scheduled_new_reqs", None) or []
        lines = []
        for data in new:
            request = self.requests.get(data.req_id)
            if request is None:
                continue
            hashes = list(request.block_hashes)
            resumed = min(
                resumed_tokens(hashes, self.gleipnir_seen, self.hash_block_size),
                request.num_tokens - 1,
            )
            self.gleipnir_seen.update(hashes)
            now = time.time()
            line: dict[str, Any] = {
                "time": now,
                "request": data.req_id,
                "tokens": request.num_tokens,
                "waited": now - request.arrival_time,
                "resumed": resumed,
            }
            decision = self.gleipnir_decisions.pop(data.req_id, None)
            if decision is not None:
                reused = decision["gpu"] + decision["host"]
                line.update(
                    queue=decision["queue"],
                    gpu=decision["gpu"],
                    host=decision["host"],
                    recomputed=request.num_tokens - reused,
                    lost=max(0, resumed - reused),
                    copy_wait=now - decision["decided"],
                    **{k: v for k, v in decision.items() if k.startswith("displaced")},
                )
            lines.append(json.dumps(line))
        if lines:
            self.gleipnir_receipt["admissions"] += len(lines)
            with self.gleipnir_admissions.open("a") as handle:
                handle.write("".join(f"{line}\n" for line in lines))

    def reset_prefix_cache(self, *args, **kwargs):
        done = super().reset_prefix_cache(*args, **kwargs)
        if done:
            self.gleipnir_seen.clear()
            self.gleipnir_decisions.clear()
            if self.gleipnir_admissions is not None:
                with self.gleipnir_admissions.open("a") as handle:
                    handle.write(json.dumps({"reset": time.time()}) + "\n")
        return done

    def _write_receipt(self) -> None:
        path = os.environ.get("GLEIPNIR_SCHEDULER_RECEIPT")
        now = time.monotonic()
        if not path or now - self.gleipnir_written < RECEIPT_SECONDS:
            return
        self.gleipnir_written = now
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.gleipnir_receipt, indent=2) + "\n")
        temporary.replace(target)

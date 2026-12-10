"""Shortest-job-first admission for one-token prefill serving on vLLM 0.31.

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
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from vllm.v1.core.sched.scheduler import Scheduler

POLICIES = ("calibrated", "srjf")
DEFAULT_LAMBDA = 500.0
DEFAULT_HOST_COST = 0.05
STATIC = "_gleipnir_static_cost"


def ordered(
    requests: Iterable[Any],
    cached: Callable[[Any], float],
    now: float,
    policy: str,
    lam: float,
) -> list[Any]:
    """Waiting requests in admission order (stable on arrival for ties)."""
    keyed = []
    for position, request in enumerate(requests):
        if policy == "calibrated":
            cost = request.num_tokens - cached(request)
            cost -= lam * max(0.0, now - request.arrival_time)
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


def host_lookup(connector: Any) -> Callable[[Any, int], int] | None:
    """Host-tier hit counter for vLLM's offloading connector, else None."""
    scheduler = getattr(connector, "connector_scheduler", None)
    manager = getattr(scheduler, "manager", None)
    if manager is None:
        return None
    from vllm.v1.kv_offload.base import LookupResult, make_offload_key

    groups = [
        g
        for g in scheduler.config.kv_group_configs
        if g.sliding_window_size_in_chunks is None and not g.is_eagle_group
    ]
    if not groups:
        return None
    group = groups[0]
    found = (LookupResult.HIT, LookupResult.HIT_PENDING)

    def tokens(request: Any, local: int) -> int:
        status = scheduler._req_status.get(request.request_id)
        context = status.req_context if status is not None else None
        return host_hit_tokens(
            request,
            local,
            lambda key: manager.lookup(key, context) in found,
            lambda digest: make_offload_key(digest, group.group_idx),
            group.tokens_per_chunk,
            group.hashes_per_chunk,
        )

    return tokens


def settings(environ: dict[str, str]) -> tuple[str, float]:
    policy = environ.get("GLEIPNIR_SCHEDULER_POLICY", "calibrated")
    if policy not in POLICIES:
        raise ValueError(f"GLEIPNIR_SCHEDULER_POLICY must be one of {POLICIES}")
    lam = float(environ.get("GLEIPNIR_SCHEDULER_LAMBDA", DEFAULT_LAMBDA))
    if lam < 0:
        raise ValueError("GLEIPNIR_SCHEDULER_LAMBDA must be non-negative")
    return policy, lam


class PrefillScheduler(Scheduler):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.gleipnir_policy, self.gleipnir_lambda = settings(dict(os.environ))
        if self.policy.value != "fcfs":
            raise ValueError("PrefillScheduler reorders vLLM's FCFS waiting queue")
        self.gleipnir_host = host_lookup(getattr(self, "connector", None))
        self.gleipnir_host_cost = host_cost(dict(os.environ))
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
        }
        self._write_receipt()

    def _cached_tokens(self, request: Any) -> float:
        """Tokens a request need not recompute, host hits discounted."""
        computed = self.kv_cache_manager.get_computed_blocks(request)[1]
        local = max(computed, request.num_computed_tokens)
        if self.gleipnir_host is None:
            return local
        host = self.gleipnir_host(request, local)
        if host:
            self.gleipnir_receipt["host_priced"] += 1
        return local + (1.0 - self.gleipnir_host_cost) * host

    def schedule(self, *args, **kwargs):
        if (
            len(self.waiting) > 1
            and not self.kv_holding_waiting
            and len(self.running) < self.max_num_active_reqs
        ):
            start = time.perf_counter()
            order = ordered(
                self.waiting,
                self._cached_tokens,
                time.time(),
                self.gleipnir_policy,
                self.gleipnir_lambda,
            )
            self.waiting.clear()
            self.waiting.extend(order)
            receipt = self.gleipnir_receipt
            receipt["orderings"] += 1
            receipt["ordering_seconds"] += time.perf_counter() - start
            receipt["longest_queue"] = max(receipt["longest_queue"], len(order))
            self._write_receipt()
        return super().schedule(*args, **kwargs)

    def _write_receipt(self) -> None:
        path = os.environ.get("GLEIPNIR_SCHEDULER_RECEIPT")
        if not path:
            return
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.gleipnir_receipt, indent=2) + "\n")
        temporary.replace(target)

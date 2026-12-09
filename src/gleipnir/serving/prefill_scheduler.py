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
STATIC = "_gleipnir_static_cost"


def ordered(
    requests: Iterable[Any],
    cached: Callable[[Any], int],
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
        self.gleipnir_receipt = {
            "policy": self.gleipnir_policy,
            "lambda_tokens_per_second": self.gleipnir_lambda,
            "max_num_seqs": self.scheduler_config.max_num_seqs,
            "orderings": 0,
            "ordering_seconds": 0.0,
            "longest_queue": 0,
        }
        self._write_receipt()

    def _cached_tokens(self, request: Any) -> int:
        computed = self.kv_cache_manager.get_computed_blocks(request)[1]
        return max(computed, request.num_computed_tokens)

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

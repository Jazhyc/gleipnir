"""What admitting a request would evict from the cache of the requests waiting.

Pure helpers for the reload-aware arms of `gleipnir.serving.prefill_scheduler`
(contract: `experiments/serving/prefill_scheduling/README.md`, "Reload-aware
scheduling"). A cache tier evicts in a known order: vLLM's GPU free-block
queue from its head, the host tier's LRU from its oldest evictable chunk.
Admitting a request takes `n` evictions from the front of that order. Entries
the request reuses itself are not evicted (it takes them out of the order), so
the `n` evictions reach past them.

`Frontier` prices the waiting requests' entries in an order so that the price
of the first `n` evictions for any candidate is two binary searches.
`protected` lists the waiting requests' entries the next `n` evictions would
take, which the `protect` arms move behind everything else.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import defaultdict
from collections.abc import Callable, Hashable, Iterable, Mapping
from itertools import accumulate


class Frontier:
    """The waiting requests' entries in one tier's eviction order, priced.

    ``order`` yields entry keys from the next to be evicted onwards;
    ``owners`` maps a key to the waiting requests whose cached context it
    holds, ``price`` to the recomputation (in tokens) its loss would cost them.
    """

    def __init__(
        self,
        order: Iterable[Hashable],
        owners: Mapping[Hashable, Iterable[Hashable]],
        price: Mapping[Hashable, float],
    ) -> None:
        positions: list[int] = []
        prices: list[float] = []
        mine: dict[Hashable, tuple[list[int], list[float]]] = defaultdict(
            lambda: ([], [])
        )
        for position, key in enumerate(order):
            who = owners.get(key)
            if not who:
                continue
            value = float(price[key])
            positions.append(position)
            prices.append(value)
            for request in who:
                mine[request][0].append(position)
                mine[request][1].append(value)
        self.positions = positions
        self._total = list(accumulate(prices, initial=0.0))
        self._own = {
            request: (own, list(accumulate(values, initial=0.0)))
            for request, (own, values) in mine.items()
        }

    def cost(self, request: Hashable, evictions: int) -> float:
        """Price of the waiting entries `evictions` evictions take, ``request``'s aside.

        The request's own entries are reused, not evicted, so the evictions
        reach past them: `reach` positions hold `evictions` entries of others.
        """
        if evictions <= 0:
            return 0.0
        own_positions, own_prices = self._own.get(request, ([], [0.0]))
        reach = evictions
        while (wider := evictions + bisect_left(own_positions, reach)) != reach:
            reach = wider
        total = self._total[bisect_left(self.positions, reach)]
        return total - own_prices[bisect_left(own_positions, reach)]


def protected(
    order: Iterable[Hashable],
    evictions: int,
    waiting: Callable[[Hashable], bool],
) -> list[Hashable]:
    """Waiting entries met before `evictions` other ones, in eviction order.

    Moving these behind the rest of the order makes the next `evictions`
    evictions take entries no waiting request holds, where there are enough.
    """
    found: list[Hashable] = []
    passed = 0
    if evictions <= 0:
        return found
    for key in order:
        if waiting(key):
            found.append(key)
        else:
            passed += 1
            if passed >= evictions:
                break
    return found

from gleipnir.serving.cache_displacement import Frontier, protected


def test_frontier_prices_waiting_entries_among_the_first_evictions():
    # Eviction order a..f; b and d belong to waiting request "w", e to "v".
    order = list("abcdef")
    owners = {"b": {"w"}, "d": {"w"}, "e": {"v"}}
    price = {"b": 10.0, "d": 5.0, "e": 7.0}
    frontier = Frontier(order, owners, price)
    assert frontier.cost("x", 0) == 0.0
    assert frontier.cost("x", 2) == 10.0  # a, b
    assert frontier.cost("x", 5) == 22.0  # a..e
    assert frontier.cost("x", 99) == 22.0


def test_frontier_skips_the_candidates_own_entries():
    # "w" reuses b and d, so its 3 evictions take a, c and e.
    order = list("abcdef")
    owners = {"b": {"w"}, "d": {"w"}, "e": {"v"}}
    price = {"b": 10.0, "d": 5.0, "e": 7.0}
    frontier = Frontier(order, owners, price)
    assert frontier.cost("w", 3) == 7.0
    # A shared entry is not charged to either of its owners.
    shared = Frontier("ab", {"a": {"w", "v"}}, {"a": 4.0})
    assert shared.cost("w", 1) == 0.0
    assert shared.cost("u", 1) == 4.0


def test_protected_lists_waiting_entries_before_n_others():
    order = list("abcdefg")
    waiting = {"b", "c", "f"}.__contains__
    assert protected(order, 3, waiting) == ["b", "c"]  # a, d, e evicted
    assert protected(order, 0, waiting) == []
    assert protected(order, 99, waiting) == ["b", "c", "f"]

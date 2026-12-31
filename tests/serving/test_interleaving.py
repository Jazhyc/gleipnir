"""`PrefillScheduler._interleave` against a small model of vLLM 0.36's step."""

import random
import sys
import types
from collections import deque
from types import SimpleNamespace

import pytest

STEP = 100


class Queue(deque):
    add_request = deque.append
    prepend_request = deque.appendleft

    def remove_requests(self, requests):
        gone = {id(r) for r in requests}
        kept = [r for r in self if id(r) not in gone]
        self.clear()
        self.extend(kept)


class FakeVllm:
    """Running first, then holders of blocks, then waiting; loads take 2 steps."""

    def __init__(self, slots=4, loads=4):
        self.policy = SimpleNamespace(value="fcfs")
        self.scheduler_config = SimpleNamespace(
            max_num_seqs=slots, max_num_active_seqs=1, max_num_inflight_kv_loads=loads
        )
        self.max_num_running_reqs = slots
        self.running, self.requests, self.loading = [], {}, {}
        self.waiting, self.kv_holding_waiting = Queue(), Queue()
        self.async_kv_waiting = Queue()
        self.kv_cache_manager = SimpleNamespace(
            get_computed_blocks=lambda r: (None, r.gpu)
        )

    def _can_start_waiting(self, r):
        return self.loading.get(r.request_id, 0) <= 0

    def schedule(self):
        ran, budget, started = {}, STEP, []
        for r in self.running:
            ran[r.request_id] = min(budget, r.num_tokens - r.num_computed_tokens)
            budget -= ran[r.request_id]
        while True:
            full = len(self.running) >= 1 or budget <= 0
            ready = [r for r in self.kv_holding_waiting if self._can_start_waiting(r)]
            if full:
                queue = self.async_kv_waiting
            elif ready:
                queue = self.kv_holding_waiting
            else:
                queue = self.async_kv_waiting or self.waiting
            if not queue:
                break
            r = ready[0] if queue is self.kv_holding_waiting else queue[0]
            if r.host and not r.num_computed_tokens:
                held = len(self.kv_holding_waiting) + len(started)
                assert held < 4
                queue.remove_requests([r])
                r.num_computed_tokens = r.gpu + r.host
                self.loading[r.request_id] = 2
                started.append(r)
                continue
            assert not full
            queue.remove_requests([r])
            self.running.append(r)
            r.num_computed_tokens = r.num_computed_tokens or r.gpu
            ran[r.request_id] = min(budget, r.num_tokens - r.num_computed_tokens)
            budget -= ran[r.request_id]
        self.kv_holding_waiting.extend(started)
        assert len(self.running) <= self.max_num_running_reqs
        self.ran = ran
        return SimpleNamespace(
            total_num_scheduled_tokens=sum(ran.values()), scheduled_new_reqs=[]
        )


@pytest.fixture
def make(monkeypatch):
    module = types.ModuleType("vllm.v1.core.sched.scheduler")
    module.Scheduler = FakeVllm
    for name in ("vllm", "vllm.v1", "vllm.v1.core", "vllm.v1.core.sched"):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "vllm.v1.core.sched.scheduler", module)
    monkeypatch.delitem(
        sys.modules, "gleipnir.serving.prefill_scheduler", raising=False
    )
    monkeypatch.setenv("GLEIPNIR_SCHEDULER_POLICY", "protect")
    monkeypatch.setenv("GLEIPNIR_SCHEDULER_LAMBDA", "0")
    import gleipnir.serving.prefill_scheduler as prefill

    def build(**kwargs):
        scheduler = prefill.PrefillScheduler(**kwargs)
        scheduler.gleipnir_host = lambda r, local: r.host  # stands in for HostTier
        scheduler._view = lambda: None
        return scheduler

    yield build
    sys.modules.pop("gleipnir.serving.prefill_scheduler", None)


def add(s, name, tokens, gpu=0, host=0):
    r = SimpleNamespace(
        request_id=name, num_tokens=tokens, gpu=gpu, host=host,
        num_computed_tokens=0, arrival_time=len(s.requests),
    )  # fmt: skip
    s.requests[name] = r
    s.waiting.append(r)


def step(s):
    """One engine step; the names it ran and those that finished."""
    s.schedule()
    for name in s.loading:
        s.loading[name] -= 1
    done = []
    for name, tokens in s.ran.items():
        r = s.requests[name]
        r.num_computed_tokens += tokens
        if r.num_computed_tokens == r.num_tokens:
            s.running.remove(r)
            done.append(name)
    return list(s.ran), done


def test_a_short_request_runs_between_two_steps_of_a_long_prompt(make):
    s = make()
    add(s, "long", 350)
    assert step(s) == (["long"], [])
    add(s, "short", 1050, gpu=1000)
    assert step(s) == (["short"], ["short"])
    assert s.gleipnir_receipt["pauses"] == 1
    assert [step(s)[1] for _ in range(3)] == [[], [], ["long"]]


def test_loaded_sessions_are_served_by_cost_not_by_load_order(make):
    s = make()
    add(s, "big", 1090, host=1000)
    add(s, "small", 1010, host=1000)
    add(s, "resident", 1050, gpu=1000)
    assert step(s)[1] == ["resident"]  # both loads started, neither waited for
    assert len(s.kv_holding_waiting) == 2
    add(s, "late", 1005, gpu=1000)
    assert [step(s)[1] for _ in range(3)] == [["late"], ["small"], ["big"]]


def test_loads_start_while_a_long_prompt_runs(make):
    s = make()
    add(s, "long", 250)
    step(s)
    add(s, "back", 1020, host=1000)
    assert step(s)[0] == ["long"]
    assert [r.request_id for r in s.kv_holding_waiting] == ["back"]
    assert step(s)[0] == ["back"] or step(s)[1]


def test_without_a_free_slot_the_running_prompts_go_on(make):
    s = make(slots=1)
    add(s, "long", 250)
    step(s)
    add(s, "short", 1010, gpu=1000)
    assert [step(s) for _ in range(3)] == [
        (["long"], []), (["long"], ["long"]), (["short"], ["short"]),
    ]  # fmt: skip


def test_random_traffic_finishes_one_request_at_a_time(make):
    rng = random.Random(0)
    for _ in range(30):
        s, done = make(), []
        for i in range(60):
            if i < 40 and rng.random() < 0.7:
                gpu, host = rng.choice([(0, 0), (1000, 0), (0, 1000), (500, 700)])
                add(s, str(i), gpu + host + rng.choice([5, 40, 90, 700]), gpu, host)
            ran, finished = step(s)
            assert len(ran) <= 1
            done += finished
        for _ in range(400):
            done += step(s)[1]
        assert sorted(done) == sorted(s.requests)
        assert not (s.running or s.waiting or s.kv_holding_waiting)
        assert s.gleipnir_receipt["plain_steps"] == 0


def test_stretch_lets_a_long_prompt_run_once_it_waited_enough(make):
    from gleipnir.serving.prefill_scheduler import by_stretch

    long = SimpleNamespace(name="long", num_tokens=300_000, arrival_time=0.0)
    short = SimpleNamespace(name="short", num_tokens=3_000, arrival_time=0.0)

    def first(now, stretch):
        short.arrival_time = now - 0.1  # always a fresh short request
        return by_stretch([long, short], lambda r: 0, now, stretch)[0].name

    assert [first(now, 1) for now in (1, 60)] == ["short", "long"]
    assert [first(now, 2) for now in (60, 2_000)] == ["short", "long"]

    # On a GPU twice as fast everything happens in half the time.
    def order(now, speed):
        short.arrival_time = now - 5_500 / speed
        return by_stretch([long, short], lambda r: 0, now, 2, speed)[0].name

    for now in (60, 600, 2_000):
        assert order(now, 55_000) == order(now / 2, 110_000)


def test_random_traffic_finishes_in_stretch_order_too(make):
    rng, s = random.Random(1), make()
    s.gleipnir_stretch = 2.0
    done = []
    for i in range(400):
        if i < 40:
            add(s, str(i), rng.choice([5, 90, 700]))
        done += step(s)[1]
    assert sorted(done) == sorted(s.requests)

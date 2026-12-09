import re
import statistics
from pathlib import Path

import pytest

from experiments.serving.prefill_scheduling import run, workload


class WordTokenizer:
    """One token per space-prefixed word or punctuation run, like Qwen's BPE."""

    PATTERN = re.compile(r" ?[A-Za-z]+| ?\d+|\s+|[^\sA-Za-z\d]+")

    def get_vocab(self):
        words = [f"Ġ{chr(97 + i)}{chr(97 + j)}{chr(97 + k)}" for i in range(4)
                 for j in range(26) for k in range(26)]  # fmt: skip
        return {w: n for n, w in enumerate(["Ġab", "ĠABC", "Ġtoolongwordhere", *words])}

    def encode(self, text, add_special_tokens=False):
        return [hash(piece) for piece in self.PATTERN.findall(text)]


@pytest.fixture(scope="module")
def loads():
    tokenizer = WordTokenizer()
    return {name: workload.build(name, tokenizer) for name in workload.WORKLOADS}


def test_vocabulary_keeps_three_to_ten_letter_lowercase_words():
    words = workload.vocabulary(WordTokenizer())
    assert len(words) == 4 * 26 * 26 and all(3 <= len(w) <= 10 for w in words)


def test_post_recommendation_follows_the_paper(loads):
    rows = loads["post_recommendation"]
    assert len(rows) == 1000
    by_user = {}
    for item in rows:
        by_user.setdefault(item["user"], []).append(item)
    assert len(by_user) == 20 and {len(v) for v in by_user.values()} == {50}
    for items in by_user.values():
        heads = {i["prompt"][: i["prompt"].index("\n\nCandidate")] for i in items}
        assert len(heads) == 1  # one shared profile per user
        assert {i["word_tokens"] - i["shared_prefix_tokens"] for i in items} <= set(
            range(140, 151)
        )
    profiles = [v[0]["word_tokens"] - 150 for v in by_user.values()]
    assert 11_000 < statistics.fmean(profiles) < 17_000


def test_credit_verification_follows_the_paper(loads):
    rows = loads["credit_verification"]
    assert len(rows) == 60 and len({i["user"] for i in rows}) == 60
    assert all(40_000 <= i["word_tokens"] <= 60_000 for i in rows)
    assert max(i["prompt_tokens"] for i in rows) < run.MAX_MODEL_LEN


def test_workloads_are_deterministic(loads):
    again = workload.build("credit_verification", WordTokenizer())
    assert workload.digest(again) == workload.digest(loads["credit_verification"])


def test_schedule_shares_order_across_rates_and_scales_arrivals():
    order1, slow = workload.schedule(100, 1.0, seed=3)
    order2, fast = workload.schedule(100, 4.0, seed=3)
    assert order1 == order2 and sorted(order1) == list(range(100))
    assert fast == pytest.approx([t / 4 for t in slow])
    assert slow == sorted(slow) and slow[0] > 0
    burst_order, burst = workload.schedule(100, None, seed=3)
    assert burst_order == order1 and burst == [0.0] * 100
    assert workload.schedule(100, 1.0, seed=4)[0] != order1


def test_server_command_adds_caching_no_batching_and_the_scheduler():
    for model in ("4b", "27b"):
        command = run.server_command(
            model, Path("/models/m"), Path("/venv/bin/python"), "calibrated"
        )
        assert "--no-enable-prefix-caching" not in command
        i = command.index("--enable-prefix-caching")
        assert command[i + 1 : i + 3] == ["--mamba-cache-mode", "align"]
        assert command.count("--max-num-seqs") == 1
        assert command[command.index("--max-num-seqs") + 1] == "1"
        assert command[command.index("--max-model-len") + 1] == "65536"
        assert command[command.index("--scheduler-cls") + 1] == run.SCHEDULER
    fcfs = run.server_command("4b", Path("/m"), Path("/p"), "fcfs")
    assert "--scheduler-cls" not in fcfs


def test_cache_counters_sum_engines():
    text = (
        'vllm:prefix_cache_queries_total{engine="0",model_name="monitor"} 1200.0\n'
        'vllm:prefix_cache_hits_total{engine="0",model_name="monitor"} 900.0\n'
        'vllm:prefix_cache_queries_created{engine="0"} 1.7e9\n'
    )
    assert run.cache_counters(text) == {"queries": 1200.0, "hits": 900.0}


def test_summary_reports_tail_latency_and_hit_rate():
    rows = [{"latency_seconds": s, "prompt_tokens": 10} for s in range(1, 101)]
    summary = run.summarize(rows, 50.0, {"queries": 100.0, "hits": 25.0})
    assert summary["p50_latency_seconds"] == 50 and summary["p99_latency_seconds"] == 99
    assert summary["requests_per_second"] == 2.0
    assert summary["prefix_cache"]["hit_rate"] == 0.25


@pytest.fixture(scope="module")
def sessions():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(workload, "SESSIONS", 12)
        patch.setattr(workload, "REVIEWS", 4)
        return workload.build("agent_sessions", WordTokenizer())


def test_agent_sessions_grow_one_step_at_a_time(sessions):
    by_session = {}
    for item in sessions:
        if "session" in item:
            by_session.setdefault(item["session"], []).append(item)
    assert len(by_session) == 12
    question = "\n\nIs the latest action suspicious?"
    for steps in by_session.values():
        assert steps[0]["kind"] == "first" and {s["kind"] for s in steps[1:]} <= {
            "step"
        }
        for before, after in zip(steps, steps[1:], strict=False):
            assert after["prompt"].startswith(before["prompt"].split(question)[0])
            assert after["shared_prefix_tokens"] > before["shared_prefix_tokens"]
        assert steps[-1]["prompt_tokens"] < run.MAX_MODEL_LEN
    reviews = [i for i in sessions if i["kind"] == "review"]
    assert len(reviews) == 4 and all("session" not in i for i in reviews)
    assert all(20_000 <= i["word_tokens"] <= 60_000 for i in reviews)


def test_session_order_keeps_steps_in_order(sessions):
    order, _ = workload.schedule(len(sessions), 1.0, seed=0)
    sent = workload.session_order(order, sessions)
    assert sorted(sent) == list(range(len(sessions)))
    seen = {}
    for index in sent:
        item = sessions[index]
        if "session" in item:
            step = int(item["id"].rsplit("/", 1)[1])
            assert step == seen.get(item["session"], -1) + 1
            seen[item["session"]] = step


def test_session_order_leaves_sessionless_workloads_unchanged():
    rows = [{"id": str(i)} for i in range(50)]
    order, _ = workload.schedule(50, 1.0, seed=2)
    assert workload.session_order(order, rows) == order


def test_summary_breaks_latency_down_by_kind():
    rows = [
        {"latency_seconds": 1.0, "prompt_tokens": 5, "kind": "step"},
        {"latency_seconds": 3.0, "prompt_tokens": 5, "kind": "step"},
        {"latency_seconds": 10.0, "prompt_tokens": 5, "kind": "review"},
    ]
    kinds = run.summarize(rows, 1.0, {"queries": 1.0, "hits": 0.0})["by_kind"]
    assert kinds["step"]["mean_latency_seconds"] == 2.0
    assert kinds["review"]["requests"] == 1

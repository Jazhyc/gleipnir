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

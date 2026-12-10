import re
import statistics
from pathlib import Path

import pytest

from experiments.serving.prefill_scheduling import run, tracelab, workload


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
    assert "--kv-cache-dtype" not in fcfs
    assert "--kv-transfer-config" not in fcfs


def test_server_command_takes_an_fp8_kv_cache():
    command = run.server_command(
        "4b", Path("/m"), Path("/p"), "calibrated", kv_cache_dtype="fp8"
    )
    assert command[command.index("--kv-cache-dtype") + 1] == "fp8"
    with pytest.raises(ValueError):
        run.server_command("4b", Path("/m"), Path("/p"), "fcfs", kv_cache_dtype="int4")


def test_server_command_adds_the_patched_offload_tier():
    import json

    from gleipnir.serving import offload_connector

    command = run.server_command("4b", Path("/m"), Path("/p"), "fcfs", offload_gib=150)
    config = json.loads(command[command.index("--kv-transfer-config") + 1])
    assert config["kv_connector"] == offload_connector.CONNECTOR
    assert config["kv_connector_module_path"] == "gleipnir.serving.offload_connector"
    assert config["kv_role"] == "kv_both"
    assert config["kv_connector_extra_config"] == {"cpu_bytes_to_use": 150 << 30}
    with pytest.raises(ValueError):
        run.server_command("4b", Path("/m"), Path("/p"), "fcfs", offload_gib=-1)
    with pytest.raises(ValueError):
        run.run("4b", "fcfs", "x", workloads=("credit_verification",), offload_gib=8)


def test_offload_guard_drops_only_out_of_window_partial_tails():
    from gleipnir.serving.offload_connector import in_window

    entries = [("g0", 7, 1056), ("g1", 8, 1100), ("g2", 9, 2000), ("g3", 5, 1584)]
    # 528-token blocks, a 1,200-token window: the 2,000 tail goes; aligned stay.
    assert in_window(entries, 528, 1200) == [entries[0], entries[1], entries[3]]


def test_cache_counters_sum_engines():
    text = (
        'vllm:prefix_cache_queries_total{engine="0",model_name="monitor"} 1200.0\n'
        'vllm:prefix_cache_hits_total{engine="0",model_name="monitor"} 900.0\n'
        'vllm:prefix_cache_queries_created{engine="0"} 1.7e9\n'
        'vllm:external_prefix_cache_queries_total{engine="0"} 300.0\n'
        'vllm:external_prefix_cache_hits_total{engine="0"} 250.0\n'
    )
    assert run.cache_counters(text) == {
        "queries": 1200.0,
        "hits": 900.0,
        "external_queries": 300.0,
        "external_hits": 250.0,
    }


def test_summary_reports_tail_latency_and_hit_rate():
    rows = [{"latency_seconds": s, "prompt_tokens": 10} for s in range(1, 101)]
    summary = run.summarize(rows, 50.0, {"queries": 100.0, "hits": 25.0})
    assert summary["p50_latency_seconds"] == 50 and summary["p99_latency_seconds"] == 99
    assert summary["requests_per_second"] == 2.0
    assert summary["prefix_cache"]["hit_rate"] == 0.25
    assert summary["prefix_cache"]["host_hit_rate"] == 0.0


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


def trace_row(session, index, context, output, second):
    stamp = f"2026-04-18T08:{second // 60:02d}:{second % 60:02d}.000Z"
    return {
        "session_id": session,
        "round_index": index,
        "input_tokens_total": context,
        "output_tokens": output,
        "timing_events": [{"timestamp": stamp}],
    }


def test_trace_sessions_group_rounds_and_cap_gaps():
    rows = [
        trace_row("b", 1, 2000, 10, 30),
        trace_row("b", 0, 1000, 10, 0),
        trace_row("a", 0, 500, 5, 0),
        {**trace_row("a", 1, 600, 5, 1), "timing_events": []},  # no times: dropped
        trace_row("b", 2, 900, 10, 59),
    ]
    sessions = tracelab.sessions_from_rows(rows)
    assert [s.id for s in sessions] == ["a", "b"]
    assert sessions[1].contexts == (1010, 2010, 910)
    assert sessions[1].gaps == (30.0, 29.0)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(tracelab, "GAP_CAP_SECONDS", 10.0)
        assert tracelab.sessions_from_rows(rows)[1].gaps == (10.0, 10.0)


def test_trace_windows_stop_before_an_over_limit_round():
    sessions = [
        tracelab.Session("a", (10, 20, 30, 99, 40), (1.0,) * 4),
        tracelab.Session("b", (50, 60), (1.0,)),
    ]
    found = tracelab.windows(sessions, limit=60, seed=0, count=500)
    assert found == tracelab.windows(sessions, limit=60, seed=0, count=500)
    for s, start, stop in found:
        contexts = sessions[s].contexts
        assert all(c <= 60 for c in contexts[start:stop])
        assert stop == len(contexts) or contexts[stop] > 60
    assert {(s, start) for s, start, _ in found} == {
        (0, 0),
        (0, 1),
        (0, 2),
        (0, 4),
        (1, 0),
        (1, 1),
    }


@pytest.fixture
def three_letter(monkeypatch):
    monkeypatch.setattr(tracelab, "WORD_LETTERS", 3)
    tokenizer = WordTokenizer()
    words = tracelab.vocabulary(tokenizer)
    return tokenizer, words, tracelab.overhead(tokenizer, words)


def test_trace_stream_prompts_are_exact_growing_prefixes(three_letter):
    tokenizer, words, template = three_letter
    session = tracelab.Session("s", (40, 55, 55, 20, 31), (2.0,) * 4)
    stream = tracelab.Stream(session, 0, 5, words, template, "k")
    got = [stream.request(k) for k in range(len(stream))]
    assert [g["kind"] for g in got] == ["first", "step", "step", "compaction", "step"]
    for g in got:
        assert len(tokenizer.encode(g["prompt"])) == g["prompt_tokens"]
        assert g["prompt_tokens"] == g["context_tokens"] + template
    body = [g["prompt"][: -len(tracelab.QUESTION)] for g in got]
    assert body[1].startswith(body[0]) and body[2] == body[1]
    assert not body[3].startswith(body[2][: len(body[3])])  # fresh after compaction
    assert body[4].startswith(body[3])
    again = tracelab.Stream(session, 0, 5, words, template, "k")
    assert [again.request(k)["prompt"] for k in range(5)] == [g["prompt"] for g in got]


def test_server_command_turns_on_yarn_beyond_native_positions(tmp_path):
    import json

    rope = {"rope_type": "default", "mrope_section": [11, 11, 10]}
    config = {
        "text_config": {"rope_parameters": rope, "max_position_embeddings": 262144}
    }
    (tmp_path / "config.json").write_text(json.dumps(config))
    native = run.server_command("4b", tmp_path, Path("/p"), "fcfs", 262144)
    long = run.server_command("4b", tmp_path, Path("/p"), "fcfs", 1048576)
    assert "yarn" not in " ".join(native)
    assert long[long.index("--max-model-len") + 1] == "1048576"
    text = json.loads(long[long.index("--hf-overrides") + 1])["text_config"]
    assert text["rope_parameters"]["rope_type"] == "yarn"
    assert "--enable-prefix-caching" in long


def test_replay_sessions_keeps_sessions_active_closed_loop(three_letter):
    import asyncio

    import httpx

    _, words, template = three_letter
    seen = []

    def handler(request):
        if request.url.path == "/reset_prefix_cache":
            return httpx.Response(200, json={})
        if request.url.path == "/metrics":
            return httpx.Response(200, text="")
        body = __import__("json").loads(request.content)
        tokens = len(WordTokenizer().encode(body["input"]))
        seen.append(tokens)
        return httpx.Response(
            200,
            json={"data": [{"probs": [0.0, 1.0]}], "usage": {"prompt_tokens": tokens}},
        )

    sessions = [tracelab.Session(str(i), (30, 40, 50), (0.01, 0.01)) for i in range(20)]
    streams = run.trace_streams(sessions, words, template, 1000, seed=0)

    async def go():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://x"
        ) as http:
            return await run.replay_sessions(http, streams, 3, 0.5)

    rows, elapsed, cache = asyncio.run(go())
    assert elapsed >= 0.5 and not any(cache.values())
    # The three opening contexts are sent untimed before the clock starts.
    assert len({r["slot"] for r in rows}) == 3 and len(rows) == len(seen) - 3 > 9
    assert {r["round"] for r in rows if r["window"] < 3} <= {1, 2}
    assert all(r["kind"] == "first" for r in rows if r["round"] == 0)
    for window in {r["window"] for r in rows}:
        mine = [r for r in rows if r["window"] == window]
        assert [r["round"] for r in mine] == list(
            range(mine[0]["round"], mine[0]["round"] + len(mine))
        )
        assert len({r["slot"] for r in mine}) == 1


def test_offload_reset_retries_until_transfers_finish():
    import asyncio

    import httpx

    calls = []

    def handler(request):
        if request.url.path == "/metrics":
            return httpx.Response(200, text="")
        calls.append(dict(request.url.params))
        return httpx.Response(200, json={"success": len(calls) > 1})

    async def go():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), base_url="http://x"
        ) as http:
            await run.reset_cache(http, external=True)

    asyncio.run(go())
    assert calls == [{"reset_external": "true"}] * 2

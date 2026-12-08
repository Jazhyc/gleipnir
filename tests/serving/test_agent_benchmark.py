import asyncio
import hashlib
import json

import pytest

from gleipnir.serving import agent_benchmark


def test_agent_only_keeps_tool_trajectories_in_order():
    rows = [
        {"id": 1, "dataset": "tool_trajectory/stride"},
        {"id": 2, "dataset": "liars-bench/soft-trigger"},
        {"id": 3, "dataset": "tool_trajectory/gloom"},
        {"id": 4, "dataset": "tool_trajectory/cot_red_handed"},
    ]
    assert [row["id"] for row in agent_benchmark.agent_only(rows)] == [1, 3]


def write_workloads(data, quick, full):
    data.mkdir()
    hashes = {}
    for key, rows in (("quick", quick), ("full", full)):
        path = data / f"{key}.json"
        path.write_text(json.dumps(rows))
        hashes[key] = hashlib.sha256(path.read_bytes()).hexdigest()
    (data / "manifest.json").write_text(json.dumps({"files": hashes}))


def test_workloads_reject_drift(tmp_path):
    data = tmp_path / "data"
    write_workloads(data, [{"id": 1}], [{"id": 2}])
    assert agent_benchmark.workloads(data) == {
        "quick": [{"id": 1}],
        "full": [{"id": 2}],
    }
    (data / "full.json").write_text("[]")
    with pytest.raises(ValueError, match="drift: full"):
        agent_benchmark.workloads(data)


def test_measure_warms_up_then_writes_each_timed_pass(tmp_path, monkeypatch):
    stride = {"id": 1, "dataset": "tool_trajectory/stride", "prompt_tokens": 100}
    other = {"id": 2, "dataset": "liars-bench/x", "prompt_tokens": 50}
    loads = {"quick": [other, stride], "full": [stride, other]}
    calls = []

    async def trial(rows, concurrency, settings):
        calls.append(([r["id"] for r in rows], concurrency))
        return [{**r, "latency_seconds": 0.5} for r in rows], 1.0

    monkeypatch.setattr(agent_benchmark, "workloads", lambda: loads)
    monkeypatch.setattr(agent_benchmark, "trial", trial)
    asyncio.run(agent_benchmark.measure(tmp_path, (8, 1), 2, agent=True))
    assert calls == [([1], 8)] * 4 + [([1], 1)] * 4
    assert sorted(p.name for p in tmp_path.iterdir()) == [
        "full_c1_repeat0.json",
        "full_c1_repeat1.json",
        "full_c8_repeat0.json",
        "full_c8_repeat1.json",
        "quick_c1_repeat0.json",
        "quick_c1_repeat1.json",
    ]


def test_measure_uses_the_given_request(tmp_path, monkeypatch):
    rows = [{"id": 1, "dataset": "tool_trajectory/gloom", "prompt_tokens": 10}]
    used = []

    async def request(batch, concurrency, settings):
        used.append(concurrency)
        return [{**r, "latency_seconds": 0.1} for r in batch], 1.0

    monkeypatch.setattr(
        agent_benchmark, "workloads", lambda: {"quick": rows, "full": rows}
    )
    asyncio.run(agent_benchmark.measure(tmp_path, (1,), 1, request=request))
    assert used == [1, 1, 1, 1]

"""Serving benchmark client: frozen workloads, agent trajectories and timing.

The serving benchmark times complete localhost requests to the monitor score
endpoint over the frozen `data/b200_inference_benchmark` workloads. The
report's benchmark keeps only their 96 multi-step agent trajectories
(`agent_only`).

Moved here from the experiments on 2026-12-08: `agent_only` and `measure`
from `serving/serving_concurrency/run.py`, and `workloads` and `SETTINGS` from
`serving/qwen38_27b_serving/bench.py`. `trial` is a copy of
`experiments/b200_monitor_score/run.py`'s, whose bytes stay bound by recorded
receipts. Frozen runs keep using that copy; new work uses this one.
"""

from __future__ import annotations

import asyncio
import json
import math
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

from gleipnir.data.monitoring import file_hash, write_json
from gleipnir.repository import repo_root
from gleipnir.serving.benchmark import measurement_summary
from gleipnir.serving.monitor_score import ENDPOINT, validate_score_response

DATA = repo_root(__file__) / "data/b200_inference_benchmark"
SETTINGS = {"port": 8010, "timeout_seconds": 1800}
AGENT_SOURCES = ("bash_arena", "bash_bench", "gloom", "stride")


def workloads(data: Path = DATA) -> dict[str, list[dict]]:
    """The frozen quick and full workloads, checked against their manifest."""
    manifest = json.loads((data / "manifest.json").read_text())
    loaded = {}
    for key in ("quick", "full"):
        path = data / f"{key}.json"
        if file_hash(path) != manifest["files"][key]:
            raise ValueError(f"frozen workload drift: {key}")
        loaded[key] = json.loads(path.read_text())
    return loaded


def agent_only(rows: list[dict]) -> list[dict]:
    """The multi-step agent trajectories of a workload, in its order.

    User decision, 2026-11-15: the benchmark for the report keeps only
    BashArena, BashBench, Gloom and STRIDE (96 of the 320 prompts, median
    10,067 tokens). The deception sources (Liars' Bench, Aletheia's Quest)
    and CoT Red-Handed are short single prompts, not what a monitor of
    agents receives over a trajectory.
    """
    names = {f"tool_trajectory/{name}" for name in AGENT_SOURCES}
    return [row for row in rows if row["dataset"] in names]


async def trial(
    rows: list[dict], concurrency: int, settings: dict
) -> tuple[list[dict], float]:
    """Time complete localhost score requests, including text encoding."""
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{settings['port']}",
        trust_env=False,
        timeout=settings["timeout_seconds"],
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
    ) as client:

        async def one(row):
            async with semaphore:
                before = time.perf_counter()
                response = await client.post(
                    ENDPOINT, json={"model": "monitor", "prompt": row["prompt"]}
                )
                response.raise_for_status()
                elapsed = time.perf_counter() - before
                return {
                    "id": row["id"],
                    "prompt_sha256": row["prompt_sha256"],
                    "prompt_tokens": row["prompt_tokens"],
                    "latency_seconds": elapsed,
                    **validate_score_response(response.json(), row["prompt_tokens"]),
                }

        before = time.perf_counter()
        values = await asyncio.gather(*(one(row) for row in rows))
        return values, time.perf_counter() - before


def classify_score(payload: dict, prompt_tokens: int) -> dict:
    """Score a stock `/classify` response: two raw logits for tokens 0 and 1."""
    if payload["usage"]["prompt_tokens"] != prompt_tokens:
        raise ValueError("prompt truncation or token count mismatch")
    (item,) = payload["data"]
    logits = [float(x) for x in item["probs"]]
    if len(logits) != 2 or not all(math.isfinite(x) for x in logits):
        raise ValueError("expected two finite classifier logits")
    margin = logits[1] - logits[0]
    return {
        "score": 1.0 / (1.0 + math.exp(-max(-80.0, min(80.0, margin)))),
        "logit_0": logits[0],
        "logit_1": logits[1],
        "margin": margin,
    }


async def stock_trial(
    rows: list[dict], concurrency: int, settings: dict
) -> tuple[list[dict], float]:
    """Time complete localhost requests to stock `vllm serve` (`/classify`).

    The server runs `experiments/release_serving/stock_vllm.py`'s recipe.
    Prompts are already rendered, so no special tokens are added.
    """
    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{settings['port']}",
        trust_env=False,
        timeout=settings["timeout_seconds"],
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
    ) as client:

        async def one(row):
            async with semaphore:
                before = time.perf_counter()
                response = await client.post(
                    "/classify",
                    json={
                        "model": "monitor",
                        "input": row["prompt"],
                        "add_special_tokens": False,
                        "use_activation": False,
                    },
                )
                response.raise_for_status()
                elapsed = time.perf_counter() - before
                return {
                    "id": row["id"],
                    "prompt_sha256": row["prompt_sha256"],
                    "prompt_tokens": row["prompt_tokens"],
                    "latency_seconds": elapsed,
                    **classify_score(response.json(), row["prompt_tokens"]),
                }

        before = time.perf_counter()
        values = await asyncio.gather(*(one(row) for row in rows))
        return values, time.perf_counter() - before


Request = Callable[[list[dict], int, dict], Awaitable[tuple[list[dict], float]]]


async def measure(
    out: Path,
    timed: tuple[int, ...],
    repeats: int,
    agent: bool = False,
    settings: dict = SETTINGS,
    request: Request | None = None,
) -> None:
    """Warm up, then time the full workload at each concurrency in `timed`.

    Two untimed passes (quick, then full) at `timed[0]` warm the server.
    Each timed pass is written to `full_c<concurrency>_repeat<n>.json`, then
    the quick workload is timed one request at a time. `request` defaults to
    `trial` (the monitor score endpoint); pass `stock_trial` for stock vLLM.
    """
    trial_ = request or trial
    loads = workloads()
    if agent:
        loads = {key: agent_only(rows) for key, rows in loads.items()}
    await trial_(loads["quick"], timed[0], settings)
    await trial_(loads["full"], timed[0], settings)
    for concurrency in timed:
        for repeat in range(repeats):
            rows, seconds = await trial_(loads["full"], concurrency, settings)
            write_json(
                out / f"full_c{concurrency}_repeat{repeat}.json",
                {"rows": rows, "seconds": seconds},
            )
            summary = measurement_summary(rows, seconds)
            print(
                f"c{concurrency} repeat {repeat}: "
                f"{summary['prompt_tokens_per_second']:.0f} prompt tok/s, "
                f"p50 {1000 * summary['latency']['p50_seconds']:.1f} ms",
                flush=True,
            )
    for repeat in range(repeats):
        rows, seconds = await trial_(loads["quick"], 1, settings)
        write_json(
            out / f"quick_c1_repeat{repeat}.json", {"rows": rows, "seconds": seconds}
        )

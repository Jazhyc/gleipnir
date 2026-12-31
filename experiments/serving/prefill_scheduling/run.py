"""Replay PrefillOnly's workloads against one admission policy on one H100.

Run on the Lambda instance from the synced checkout, calibrated first (it
measures each workload's burst throughput x, which the other policies reuse):

    python -m experiments.serving.prefill_scheduling.run --model 4b \
        --policy calibrated --session s01

The server is the H100 fast stack (`experiments/serving/h100_serving`) with
align-mode prefix caching, one request at a time (`--max-num-seqs 1`) and a
65,536-token context. Each pass starts from an empty prefix cache.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

from experiments.serving.h100_serving import run as h100
from experiments.serving.prefill_scheduling import tracelab, workload
from gleipnir.repository import repo_root
from gleipnir.serving.agent_benchmark import classify_score
from gleipnir.serving.offload_connector import RECEIPT as OFFLOAD_RECEIPT
from gleipnir.serving.offload_connector import connector_config

ROOT = repo_root(__file__)
OUT = ROOT / "results/prefill_scheduling"
LOGS = ROOT / "logs/lambda/prefill_scheduling"
PORT = h100.PORT
# The reload-aware arms order as `calibrated` and need the host tier's state.
RELOAD_AWARE = ("protect", "displace", "displace_protect")
POLICIES = ("calibrated", "srjf", "fcfs", *RELOAD_AWARE)
FRACTIONS = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
SEEDS = (0, 1)
REUSE = (
    "post_recommendation",
    "agent_sessions",
    "tracelab",
)  # must hit the prefix cache
WARM_ROWS = 20
LAMBDA = 500.0
HOST_COST = 0.05  # a host-tier token against a recomputed one (offload runs)
MAX_MODEL_LEN = 65536
TRACELAB = "tracelab"
CONCURRENCY = (4, 8, 16, 32)  # active TraceLab sessions per pass
PASS_SECONDS = 600.0
KV_DTYPES = ("auto", "fp8")
TRACE_DIR = ROOT / "data/tracelab"
SCHEDULER = "gleipnir.serving.prefill_scheduler.PrefillScheduler"
TIMEOUT_SECONDS = 3600
METRICS = re.compile(
    r"^vllm:((?:external_)?prefix_cache_(?:queries|hits))_total\{[^}]*\}"
    r"\s+([0-9.eE+-]+)$",
    re.M,
)  # local (GPU) and external (offload tier) prefix-cache tokens
RESET_SECONDS = 120.0  # an offload reset waits for in-flight transfers


def set_flag(command: list[str], flag: str, value: str) -> None:
    if flag in command:
        command[command.index(flag) + 1] = value
    else:
        command += [flag, value]


def server_command(
    model: str,
    model_path: Path,
    python: Path,
    policy: str,
    max_model_len: int = MAX_MODEL_LEN,
    kv_cache_dtype: str = "auto",
    offload_gib: float = 0.0,
) -> list[str]:
    """The H100 fast stack with prefix caching and no batching.

    Contexts beyond the native 262,144 positions use static YaRN x4. An FP8
    KV cache (the H100 `fastkv` step) holds about twice the attention tokens.
    `offload_gib` adds a pinned host-memory tier behind the prefix cache
    (vLLM's native offloading, `gleipnir.serving.offload_connector`).
    """
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy}")
    command = h100.fast_command(model, model_path, python)
    if max_model_len > h100.NATIVE_POSITIONS:
        command = h100.yarn_command(command, model_path)
    i = command.index("--no-enable-prefix-caching")
    command[i : i + 1] = ["--enable-prefix-caching", "--mamba-cache-mode", "align"]
    set_flag(command, "--max-model-len", str(max_model_len))
    set_flag(command, "--max-num-seqs", "1")
    if kv_cache_dtype not in KV_DTYPES:
        raise ValueError(f"unknown KV cache dtype {kv_cache_dtype}")
    if kv_cache_dtype != "auto":
        command += ["--kv-cache-dtype", kv_cache_dtype]
    if offload_gib < 0:
        raise ValueError("offload size must be non-negative")
    if offload_gib:
        config = connector_config(int(offload_gib * (1 << 30)))
        command += ["--kv-transfer-config", json.dumps(config)]
    if policy != "fcfs":
        command += ["--scheduler-cls", SCHEDULER]
    return command


def server_env(out: Path, policy: str, offload: bool = False) -> dict[str, str]:
    env = h100.fast_env(out, dict(os.environ), h100.gigatoken_dir())
    env["VLLM_SERVER_DEV_MODE"] = "1"  # for POST /reset_prefix_cache
    if offload:
        env[OFFLOAD_RECEIPT] = str(out / "offload.json")
    if policy != "fcfs":
        env["GLEIPNIR_SCHEDULER_POLICY"] = policy
        env["GLEIPNIR_SCHEDULER_LAMBDA"] = str(LAMBDA)
        env["GLEIPNIR_SCHEDULER_RECEIPT"] = str(out / "scheduler.json")
        env["GLEIPNIR_SCHEDULER_ADMISSIONS"] = str(out / "admissions.jsonl")
        if offload:
            env["GLEIPNIR_SCHEDULER_HOST_COST"] = str(HOST_COST)
    return env


def cache_counters(text: str) -> dict[str, float]:
    found = {"queries": 0.0, "hits": 0.0, "external_queries": 0.0}
    found["external_hits"] = 0.0
    for name, value in METRICS.findall(text):
        found[name.replace("prefix_cache_", "")] += float(value)
    return found


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, math.ceil(q * len(ordered)) - 1)]


def latency_summary(latency: list[float]) -> dict:
    return {
        "requests": len(latency),
        "mean_latency_seconds": statistics.fmean(latency),
        "p50_latency_seconds": percentile(latency, 0.50),
        "p99_latency_seconds": percentile(latency, 0.99),
    }


def summarize(rows: list[dict], seconds: float, cache: dict) -> dict:
    latency = [r["latency_seconds"] for r in rows]
    tokens = sum(r["prompt_tokens"] for r in rows)
    kinds: dict[str, list[float]] = {}
    for r in rows:
        if r.get("kind"):
            kinds.setdefault(r["kind"], []).append(r["latency_seconds"])
    return {
        "by_kind": {k: latency_summary(v) for k, v in sorted(kinds.items())},
        "requests": len(rows),
        "makespan_seconds": seconds,
        "requests_per_second": len(rows) / seconds,
        "prompt_tokens_per_second": tokens / seconds,
        "mean_latency_seconds": statistics.fmean(latency),
        "p50_latency_seconds": percentile(latency, 0.50),
        "p99_latency_seconds": percentile(latency, 0.99),
        "max_latency_seconds": max(latency),
        "prefix_cache": {
            **cache,
            "hit_rate": cache["hits"] / cache["queries"] if cache["queries"] else 0.0,
            # Offload-tier hits, as a share of all prompt tokens.
            "host_hit_rate": (
                cache.get("external_hits", 0.0) / cache["queries"]
                if cache["queries"]
                else 0.0
            ),
        },
    }


async def replay(
    client: httpx.AsyncClient,
    rows: list[dict],
    order: list[int],
    offsets: list[float],
) -> tuple[list[dict], float, dict]:
    """Send each request at its arrival offset; latency counts from arrival."""
    reset = await client.post("/reset_prefix_cache")
    reset.raise_for_status()
    if reset.json().get("success") is False:
        raise RuntimeError("prefix cache reset refused")
    before = cache_counters((await client.get("/metrics")).text)
    start = time.perf_counter()

    async def one(index: int, offset: float) -> dict:
        item = rows[index]
        await asyncio.sleep(max(0.0, start + offset - time.perf_counter()))
        arrived = start + offset
        response = await client.post(
            "/classify",
            json={
                "model": "monitor",
                "input": item["prompt"],
                "add_special_tokens": False,
                "use_activation": False,
            },
        )
        response.raise_for_status()
        done = time.perf_counter()
        return {
            "id": item["id"],
            "user": item["user"],
            "kind": item.get("kind"),
            "prompt_tokens": item["prompt_tokens"],
            "arrival_seconds": offset,
            "done_seconds": done - start,
            "latency_seconds": done - arrived,
            **classify_score(response.json(), item["prompt_tokens"]),
        }

    results = await asyncio.gather(
        *(one(i, t) for i, t in zip(order, offsets, strict=True))
    )
    seconds = time.perf_counter() - start
    after = cache_counters((await client.get("/metrics")).text)
    cache = {key: after[key] - before[key] for key in after}
    return list(results), seconds, cache


async def reset_cache(
    client: httpx.AsyncClient, external: bool = False
) -> dict[str, float]:
    """Empty the prefix cache, and with `external` the offload tier too."""
    params = {"reset_external": "true"} if external else None
    deadline = time.perf_counter() + (RESET_SECONDS if external else 0.0)
    while True:
        reset = await client.post("/reset_prefix_cache", params=params)
        reset.raise_for_status()
        if reset.json().get("success") is not False:
            return cache_counters((await client.get("/metrics")).text)
        if time.perf_counter() >= deadline:
            raise RuntimeError("prefix cache reset refused")
        await asyncio.sleep(1.0)


async def classify(client: httpx.AsyncClient, item: dict) -> dict:
    """One request to Gleipnir 1's server; returns its score fields."""
    response = await client.post("/classify", json=classify_body(item))
    response.raise_for_status()
    return classify_score(response.json(), item["prompt_tokens"])


async def replay_sessions(
    client: httpx.AsyncClient,
    streams: list[tracelab.Stream],
    concurrency: int,
    seconds: float,
    external: bool = False,
    score: Callable[[httpx.AsyncClient, dict], Awaitable[dict]] = classify,
) -> tuple[list[dict], float, dict]:
    """Keep `concurrency` sessions active for `seconds`, closed loop.

    The monitor is already watching running sessions: each slot's first
    window context is sent untimed, one at a time, before the clock starts
    (cache counters too), and slots start staggered over their first gap.
    Each slot then sends its window's rounds one at a time, waits the
    recorded gap after each answer, and takes the next window when one ends
    (that window's first request is a cold `first`). Nothing new is sent
    after the deadline; requests in flight finish and count.
    """
    await reset_cache(client, external)
    queue = iter(enumerate(streams))
    opening = [next(queue) for _ in range(concurrency)]
    for _, stream in opening:
        item = await asyncio.to_thread(stream.request, 0)
        await score(client, item)
    before = cache_counters((await client.get("/metrics")).text)
    start = time.perf_counter()
    deadline = start + seconds
    found: list[dict] = []

    async def send(number: int, stream: tracelab.Stream, k: int, index: int) -> None:
        item = await asyncio.to_thread(stream.request, k)
        arrived = time.perf_counter()
        fields = await score(client, item)
        done = time.perf_counter()
        found.append(
            {
                "window": number,
                "session": stream.session.id,
                "round": stream.start + k,
                "slot": index,
                "kind": item["kind"],
                "context_tokens": item["context_tokens"],
                "prompt_tokens": item["prompt_tokens"],
                "arrival_seconds": arrived - start,
                "done_seconds": done - start,
                "latency_seconds": done - arrived,
                **fields,
            }
        )

    async def slot(index: int) -> None:
        number, stream = opening[index]
        first, offset = 1, (index + 0.5) / concurrency
        while True:
            for k in range(first, len(stream)):
                gap = stream.gap(k - 1) * (offset if k == first and first else 1)
                await asyncio.sleep(max(0.0, min(gap, deadline - time.perf_counter())))
                if time.perf_counter() >= deadline:
                    return
                await send(number, stream, k, index)
            stream.text = ""  # free the window's text
            if time.perf_counter() >= deadline:
                return
            number, stream = next(queue, (None, None))
            if stream is None:
                raise RuntimeError("ran out of TraceLab windows")
            await send(number, stream, 0, index)
            first, offset = 1, 1.0

    await asyncio.gather(*(slot(i) for i in range(concurrency)))
    elapsed = time.perf_counter() - start
    after = cache_counters((await client.get("/metrics")).text)
    return found, elapsed, {key: after[key] - before[key] for key in after}


def classify_body(item: dict) -> dict:
    return {
        "model": "monitor",
        "input": item["prompt"],
        "add_special_tokens": False,
        "use_activation": False,
    }


def trace_streams(
    sessions: list[tracelab.Session],
    words: list[str],
    template: int,
    limit: int,
    seed: int,
) -> list[tracelab.Stream]:
    """The seed's windows; every policy and concurrency replays the same list."""
    return [
        tracelab.Stream(sessions[s], start, stop, words, template, f"{seed}:{n}")
        for n, (s, start, stop) in enumerate(
            tracelab.windows(sessions, limit - template, seed)
        )
    ]


async def sweep_tracelab(
    out: Path,
    trace: tuple[list[tracelab.Session], list[str], int],
    limit: int,
    levels: tuple[int, ...],
    seeds: tuple[int, ...],
    seconds: float,
    external: bool = False,
) -> dict:
    from gleipnir.data.monitoring import write_json

    sessions, words, template = trace
    summaries = {}
    async with client() as http:
        warm = trace_streams(sessions, words, template, limit, seed=-1)
        await replay_sessions(http, warm, 4, 30.0, external)
        for seed in seeds:
            for level in levels:
                streams = trace_streams(sessions, words, template, limit, seed)
                found, elapsed, cache = await replay_sessions(
                    http, streams, level, seconds, external
                )
                summary = summarize(found, elapsed, cache)
                summary["windows"] = len({r["window"] for r in found})
                key = f"{TRACELAB}_seed{seed}_c{level}"
                write_json(
                    out / f"{key}.json",
                    {"concurrency": level, "seed": seed, "limit": limit,
                     "seconds": seconds, "rows": found, "summary": summary},
                )  # fmt: skip
                summaries[key] = summary
                kinds = summary["by_kind"]
                print(
                    f"{key}: {summary['requests']} requests, "
                    f"mean {summary['mean_latency_seconds']:.3f} s, "
                    f"p99 {summary['p99_latency_seconds']:.3f} s, step mean "
                    f"{kinds.get('step', {}).get('mean_latency_seconds', 0):.3f} s, "
                    f"hit rate {summary['prefix_cache']['hit_rate']:.3f}, "
                    f"host {summary['prefix_cache']['host_hit_rate']:.3f}",
                    flush=True,
                )
    return summaries


def client() -> httpx.AsyncClient:
    # No connection cap: queueing must happen in the engine, not the client.
    return httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{PORT}",
        trust_env=False,
        timeout=TIMEOUT_SECONDS,
        # vLLM closes connections idle for 5 s; reusing one just then fails.
        limits=httpx.Limits(
            max_connections=None, max_keepalive_connections=None, keepalive_expiry=2
        ),
    )


def calibration_path(session: str, model: str) -> Path:
    return OUT / session / f"{model}_calibration.json"


async def sweep(
    out: Path,
    loads: dict[str, list[dict]],
    session: str,
    model: str,
    policy: str,
    fractions: tuple[float, ...],
    seeds: tuple[int, ...],
) -> dict:
    from gleipnir.data.monitoring import write_json

    summaries = {}
    async with client() as http:
        # Warm-up: each workload's first rows, sent at once and discarded.
        for rows in loads.values():
            warm = rows[:WARM_ROWS]
            await replay(http, warm, list(range(len(warm))), [0.0] * len(warm))
        calibration = calibration_path(session, model)
        x = (
            json.loads(calibration.read_text())["x_requests_per_second"]
            if calibration.exists()
            else {}
        )
        missing = [name for name in loads if name not in x]
        if missing and policy != "calibrated":
            raise FileNotFoundError(f"no burst throughput x for {missing}")
        for name in missing:
            rows = loads[name]
            order, offsets = workload.schedule(len(rows), None, 0)
            order = workload.session_order(order, rows)
            found, seconds, cache = await replay(http, rows, order, offsets)
            write_json(out / f"{name}_burst.json", {"rows": found, "cache": cache})
            x[name] = len(rows) / seconds
            print(f"{name} burst: x = {x[name]:.3f} req/s", flush=True)
            write_json(calibration, {"policy": policy, "x_requests_per_second": x})
        for name, rows in loads.items():
            for seed in seeds:
                for fraction in fractions:
                    rate = fraction * x[name]
                    order, offsets = workload.schedule(len(rows), rate, seed)
                    order = workload.session_order(order, rows)
                    found, seconds, cache = await replay(http, rows, order, offsets)
                    summary = summarize(found, seconds, cache)
                    key = f"{name}_seed{seed}_x{fraction:g}"
                    write_json(
                        out / f"{key}.json",
                        {"rate": rate, "fraction": fraction, "seed": seed,
                         "rows": found, "summary": summary},
                    )  # fmt: skip
                    summaries[key] = summary
                    print(
                        f"{key}: mean {summary['mean_latency_seconds']:.3f} s, "
                        f"p99 {summary['p99_latency_seconds']:.3f} s, "
                        f"hit rate {summary['prefix_cache']['hit_rate']:.3f}",
                        flush=True,
                    )
    return summaries


def run(
    model: str,
    policy: str,
    session: str,
    fractions: tuple[float, ...] = FRACTIONS,
    seeds: tuple[int, ...] = SEEDS,
    workloads: tuple[str, ...] = workload.WORKLOADS,
    levels: tuple[int, ...] = CONCURRENCY,
    max_model_len: int = MAX_MODEL_LEN,
    seconds: float = PASS_SECONDS,
    kv_cache_dtype: str = "auto",
    offload_gib: float = 0.0,
) -> Path:
    from transformers import AutoTokenizer

    from gleipnir.data.monitoring import write_json
    from gleipnir.serving import bf16_launch

    suffix = "" if kv_cache_dtype == "auto" else f"_{kv_cache_dtype}kv"
    if offload_gib:
        if workloads != (TRACELAB,):
            raise ValueError("offloading runs only with the TraceLab replay")
        suffix += f"_offload{offload_gib:g}g"
    out = OUT / session / f"{model}_{policy}{suffix}"
    if out.exists():
        raise FileExistsError(out)
    trace_run = TRACELAB in workloads
    if trace_run and len(workloads) > 1:
        raise ValueError("the TraceLab replay runs on its own")
    if (
        not trace_run
        and policy != "calibrated"
        and not calibration_path(session, model).exists()
    ):
        raise FileNotFoundError("run the calibrated policy first; it measures x")
    out.mkdir(parents=True)
    write_json(out / "hardware.json", h100.hardware())
    model_path = h100.stage_model(model)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    if trace_run:
        path = tracelab.fetch(TRACE_DIR)
        sessions = tracelab.load(path)
        words = tracelab.vocabulary(tokenizer)
        trace = (sessions, words, tracelab.overhead(tokenizer, words))
        write_json(
            out / "workloads.json",
            {
                TRACELAB: {
                    "source": tracelab.TRACE_URL,
                    "sha256": tracelab.TRACE_SHA256,
                    "license": "CC BY 4.0, TraceLab (SyFI Lab, U. Washington)",
                    "sessions": len(sessions),
                    "rounds": sum(len(x.contexts) for x in sessions),
                    "words": len(words),
                    "template_tokens": trace[2],
                    "max_model_len": max_model_len,
                    "gap_cap_seconds": tracelab.GAP_CAP_SECONDS,
                    "pass_seconds": seconds,
                    "concurrency": list(levels),
                    "kv_cache_dtype": kv_cache_dtype,
                    "offload_gib": offload_gib,
                }
            },
        )
    else:
        loads = {name: workload.build(name, tokenizer) for name in workloads}
        write_json(
            out / "workloads.json",
            {
                name: {
                    "sha256": workload.digest(rows),
                    "requests": len(rows),
                    "prompt_tokens": [r["prompt_tokens"] for r in rows],
                }
                for name, rows in loads.items()
            },
        )
    command = server_command(
        model,
        model_path,
        Path(sys.executable),
        policy,
        max_model_len,
        kv_cache_dtype,
        offload_gib,
    )
    extra = server_env(out, policy, offload_gib > 0)
    env = {**os.environ, **h100.cache_env(), **h100.cuda_env(dict(os.environ)), **extra}
    log = LOGS / session / f"{out.name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("x") as handle:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    try:
        startup = bf16_launch.wait_ready(process, PORT)
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        summaries = asyncio.run(
            sweep_tracelab(
                out, trace, max_model_len, levels, seeds, seconds, offload_gib > 0
            )
            if trace_run
            else sweep(out, loads, session, model, policy, fractions, seeds)
        )
        step = "fast" if kv_cache_dtype == "auto" else "fastkv"
        found = h100.receipts(out, step, model)
        problems = list(found.get("checks", {}).get("problems", []))
        if policy != "fcfs":
            scheduler = json.loads((out / "scheduler.json").read_text())
            found["scheduler"] = scheduler
            if scheduler.get("policy") != policy or scheduler.get("orderings", 0) < 1:
                problems.append("custom scheduler never reordered the queue")
            if offload_gib and not scheduler.get("host_tier"):
                problems.append("the scheduler did not price the offload tier")
            if scheduler.get("admissions", 0) < 1:
                problems.append("no admission was recorded")
            if scheduler.get("host_order_unavailable", 0):
                problems.append("the host tier's eviction order was unreadable")
            moved = scheduler.get("protected_blocks") or scheduler.get(
                "protected_chunks"
            )
            pressed = scheduler.get("head_displacement_tokens", 0) > 0
            if policy in ("protect", "displace_protect") and pressed and not moved:
                problems.append("protection never moved an entry the head would evict")
        for name in set(REUSE) & set(workloads):
            # Caching must be on; one overloaded pass may thrash to no hits.
            hits = [s for k, s in summaries.items() if k.startswith(name)]
            if not hits or max(s["prefix_cache"]["hit_rate"] for s in hits) <= 0:
                problems.append(f"{name} never hit the prefix cache")
        if offload_gib:
            found["offload"] = json.loads((out / "offload.json").read_text())
            host = [s["prefix_cache"]["host_hit_rate"] for s in summaries.values()]
            if not host or max(host) <= 0:
                problems.append("the offload tier was never hit")
        write_json(
            out / "summary.json",
            {
                "model": model,
                "policy": policy,
                "lambda_tokens_per_second": (
                    LAMBDA if policy in ("calibrated", *RELOAD_AWARE) else None
                ),
                "command": command,
                "extra_env": extra,
                "cache_env": h100.cache_env(),
                "startup_seconds": startup,
                "started": started,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "backends": h100.backends(log),
                "receipts": found,
                "problems": problems,
                "passes": summaries,
            },
        )
        if problems:
            raise RuntimeError(f"{policy} checks failed: {problems}")
    finally:
        bf16_launch.stop(process)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("4b", "27b"))
    parser.add_argument("--policy", required=True, choices=POLICIES)
    parser.add_argument("--session", required=True)
    parser.add_argument(
        "--fractions", type=float, nargs="+", default=list(FRACTIONS),
        help="rates as multiples of the burst throughput x",
    )  # fmt: skip
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument(
        "--workloads", nargs="+", default=list(workload.WORKLOADS),
        choices=[*sorted(workload.BUILDERS), TRACELAB],
    )  # fmt: skip
    parser.add_argument(
        "--concurrency", type=int, nargs="+", default=list(CONCURRENCY),
        help="active TraceLab sessions per pass",
    )  # fmt: skip
    parser.add_argument("--max-model-len", type=int, default=MAX_MODEL_LEN)
    parser.add_argument("--pass-seconds", type=float, default=PASS_SECONDS)
    parser.add_argument("--kv-cache-dtype", default="auto", choices=KV_DTYPES)
    parser.add_argument(
        "--offload-gib", type=float, default=0.0,
        help="pinned host memory for the KV offload tier (TraceLab only)",
    )  # fmt: skip
    args = parser.parse_args()
    out = run(
        args.model,
        args.policy,
        args.session,
        tuple(args.fractions),
        tuple(args.seeds),
        tuple(args.workloads),
        tuple(args.concurrency),
        args.max_model_len,
        args.pass_seconds,
        args.kv_cache_dtype,
        args.offload_gib,
    )
    print("PREFILL_SCHEDULING_DONE", out, flush=True)


if __name__ == "__main__":
    main()

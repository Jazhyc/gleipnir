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
from pathlib import Path

import httpx

from experiments.serving.h100_serving import run as h100
from experiments.serving.prefill_scheduling import workload
from gleipnir.repository import repo_root
from gleipnir.serving.agent_benchmark import classify_score

ROOT = repo_root(__file__)
OUT = ROOT / "results/prefill_scheduling"
LOGS = ROOT / "logs/lambda/prefill_scheduling"
PORT = h100.PORT
POLICIES = ("calibrated", "srjf", "fcfs")
FRACTIONS = (0.25, 0.5, 1.0, 2.0, 3.0, 4.0)
SEEDS = (0, 1)
REUSE = ("post_recommendation", "agent_sessions")  # must hit the prefix cache
WARM_ROWS = 20
LAMBDA = 500.0
MAX_MODEL_LEN = 65536
SCHEDULER = "gleipnir.serving.prefill_scheduler.PrefillScheduler"
TIMEOUT_SECONDS = 3600
METRICS = re.compile(
    r"^vllm:prefix_cache_(queries|hits)_total\{[^}]*\}\s+([0-9.eE+-]+)$", re.M
)


def set_flag(command: list[str], flag: str, value: str) -> None:
    if flag in command:
        command[command.index(flag) + 1] = value
    else:
        command += [flag, value]


def server_command(
    model: str, model_path: Path, python: Path, policy: str
) -> list[str]:
    """The H100 fast stack with prefix caching, no batching and a 64K context."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy}")
    command = h100.fast_command(model, model_path, python)
    i = command.index("--no-enable-prefix-caching")
    command[i : i + 1] = ["--enable-prefix-caching", "--mamba-cache-mode", "align"]
    set_flag(command, "--max-model-len", str(MAX_MODEL_LEN))
    set_flag(command, "--max-num-seqs", "1")
    if policy != "fcfs":
        command += ["--scheduler-cls", SCHEDULER]
    return command


def server_env(out: Path, policy: str) -> dict[str, str]:
    env = h100.fast_env(out, dict(os.environ), h100.gigatoken_dir())
    env["VLLM_SERVER_DEV_MODE"] = "1"  # for POST /reset_prefix_cache
    if policy != "fcfs":
        env["GLEIPNIR_SCHEDULER_POLICY"] = policy
        env["GLEIPNIR_SCHEDULER_LAMBDA"] = str(LAMBDA)
        env["GLEIPNIR_SCHEDULER_RECEIPT"] = str(out / "scheduler.json")
    return env


def cache_counters(text: str) -> dict[str, float]:
    found = {"queries": 0.0, "hits": 0.0}
    for name, value in METRICS.findall(text):
        found[name] += float(value)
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


def client() -> httpx.AsyncClient:
    # No connection cap: queueing must happen in the engine, not the client.
    return httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{PORT}",
        trust_env=False,
        timeout=TIMEOUT_SECONDS,
        limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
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
) -> Path:
    from transformers import AutoTokenizer

    from gleipnir.data.monitoring import write_json
    from gleipnir.serving import bf16_launch

    out = OUT / session / f"{model}_{policy}"
    if out.exists():
        raise FileExistsError(out)
    if policy != "calibrated" and not calibration_path(session, model).exists():
        raise FileNotFoundError("run the calibrated policy first; it measures x")
    out.mkdir(parents=True)
    write_json(out / "hardware.json", h100.hardware())
    model_path = h100.stage_model(model)
    tokenizer = AutoTokenizer.from_pretrained(model_path)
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
    command = server_command(model, model_path, Path(sys.executable), policy)
    extra = server_env(out, policy)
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
            sweep(out, loads, session, model, policy, fractions, seeds)
        )
        found = h100.receipts(out, "fast")
        problems = list(found.get("checks", {}).get("problems", []))
        if policy != "fcfs":
            scheduler = json.loads((out / "scheduler.json").read_text())
            found["scheduler"] = scheduler
            if scheduler.get("policy") != policy or scheduler.get("orderings", 0) < 1:
                problems.append("custom scheduler never reordered the queue")
        for name in set(REUSE) & set(loads):
            hits = [s for k, s in summaries.items() if k.startswith(name)]
            if not hits or min(s["prefix_cache"]["hit_rate"] for s in hits) <= 0:
                problems.append(f"{name} never hit the prefix cache")
        write_json(
            out / "summary.json",
            {
                "model": model,
                "policy": policy,
                "lambda_tokens_per_second": LAMBDA if policy == "calibrated" else None,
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
        choices=sorted(workload.BUILDERS),
    )  # fmt: skip
    args = parser.parse_args()
    out = run(
        args.model,
        args.policy,
        args.session,
        tuple(args.fractions),
        tuple(args.seeds),
        tuple(args.workloads),
    )
    print("PREFILL_SCHEDULING_DONE", out, flush=True)


if __name__ == "__main__":
    main()

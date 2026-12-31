"""Agent sessions from TraceLab's trace against the version 2 image.

    python -m experiments.serving.gleipnir2_h100.tracelab_replay --policy fcfs \
        --image gleipnir-serve:2.0-rc5 --seeds 0 --concurrency 8 16 32

The replay, its windows and its seeds are those the Gleipnir 4B was measured
with (`experiments/serving/prefill_scheduling`). Starts the image with prefix
caching, runs every pass that has no result file yet, and stops it. `fcfs` is
arrival order; `protect` serves cached requests first; `short-first`, the image's
default, also ranks running and loaded requests and pauses long prompts;
`--offload-gib` adds vLLM's host-memory tier behind the GPU's prefix cache.
"""

from __future__ import annotations

import argparse
import asyncio
import subprocess
import time
from pathlib import Path

import httpx

from experiments.serving.prefill_scheduling import run as replay
from experiments.serving.prefill_scheduling import tracelab
from gleipnir.data.monitoring import write_json
from gleipnir.repository import repo_root
from gleipnir.serving import token_ids
from gleipnir.training.backends.qwen4_tokenizer import load_reference_tokenizer

ROOT = repo_root(__file__)
OUT = ROOT / "results/gleipnir2_h100/tracelab"
LOGS = ROOT / "logs/lambda/gleipnir2_h100/tracelab"
NAME = "gleipnir2-tracelab"
CONTEXT = 1_048_576
POLICIES = ("fcfs", "protect", "short-first")


SOURCES = (
    "src/gleipnir/serving/prefill_scheduler.py",
    "src/gleipnir/serving/ssd_tier.py",
    "src/gleipnir/serving/gleipnir2_server.py",
    "src/gleipnir/serving/long_prompts.py",
    "src/gleipnir/serving/token_ids.py",
    "src/gleipnir/serving/_token_ids.so",
    "experiments/release_serving/gleipnir2/serve.py",
    "experiments/release_serving/gleipnir2/stacks.py",
)


def docker_command(
    image: str,
    model: Path,
    out: Path,
    policy: str,
    offload_gib: int = 0,
    source: bool = False,
    disk: Path | None = None,
) -> list[str]:
    command = [
        "sudo", "docker", "run", "-d", "--name", NAME,
        "--device", "nvidia.com/gpu=all", "--shm-size", f"{16 + offload_gib}g",
        "-p", f"127.0.0.1:{replay.PORT}:8000",
        "-v", f"{model}:/models/gleipnir-2-35b:ro", "-v", f"{out}:/receipts",
        "-e", "VLLM_SERVER_DEV_MODE=1",  # for POST /reset_prefix_cache
    ]  # fmt: skip
    options = ["--prefix-caching", "--order", policy]
    if policy != "fcfs":
        command += ["-e", "GLEIPNIR_SCHEDULER_RECEIPT=/receipts/scheduler.json"]
        command += ["-e", "GLEIPNIR_SCHEDULER_ADMISSIONS=/receipts/admissions.jsonl"]
    if source:  # this checkout's files, not the image's
        token_ids.build()
        for name in SOURCES:
            command += ["-v", f"{ROOT / name}:/opt/gleipnir/repo/{name}:ro"]
    if offload_gib:
        options += ["--kv-offload-gib", str(offload_gib)]
    if disk:
        command += ["-v", f"{disk}:/kv"]
        options += ["--kv-offload-dir", "/kv"]
    return [*command, image, *options]


def remove_container() -> None:
    """Docker gives up while the kernel still frees a large pinned tier: retry."""
    for _ in range(30):
        subprocess.run(["sudo", "docker", "rm", "-f", NAME], capture_output=True)
        left = subprocess.run(
            ["sudo", "docker", "ps", "-aq", "--filter", f"name={NAME}"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        if not left.stdout.strip():
            return
        time.sleep(2)
    raise RuntimeError(f"could not remove {NAME}")


async def score(client: httpx.AsyncClient, item: dict) -> dict:
    response = await client.post(
        "/v1/monitor/score", json={"model": "monitor", "prompt": item["prompt"]}
    )
    response.raise_for_status()
    found = response.json()
    if found["prompt_tokens"] != item["prompt_tokens"]:
        raise ValueError("prompt truncation or token count mismatch")
    return {"score": found["score"], "margin": found["margin"]}


def wait_ready() -> None:
    while True:
        try:
            if httpx.get(f"http://127.0.0.1:{replay.PORT}/health").status_code == 200:
                return
        except httpx.TransportError:
            pass
        running = subprocess.run(
            ["sudo", "docker", "ps", "-q", "--filter", f"name={NAME}"],
            capture_output=True, text=True, check=True,
        )  # fmt: skip
        if not running.stdout.strip():
            raise RuntimeError(f"{NAME} stopped while starting")
        time.sleep(1)


async def passes(out: Path, trace: tuple, args: argparse.Namespace) -> None:
    sessions, words, template = trace
    async with replay.client() as http:
        warm = replay.trace_streams(sessions, words, template, CONTEXT, seed=-1)
        external = args.offload_gib > 0
        await replay.replay_sessions(http, warm, 4, 10.0, external, score)
        for seed in args.seeds:
            for level in args.concurrency:
                path = out / f"seed{seed}_c{level}.json"
                if path.exists():
                    continue
                streams = replay.trace_streams(sessions, words, template, CONTEXT, seed)
                rows, elapsed, cache = await replay.replay_sessions(
                    http, streams, level, args.pass_seconds, external, score
                )
                summary = replay.summarize(rows, elapsed, cache)
                write_json(
                    path,
                    {"policy": args.policy, "seed": seed, "concurrency": level,
                     "image": args.image, "seconds": args.pass_seconds,
                     "rows": rows, "summary": summary},
                )  # fmt: skip
                print(
                    f"{out.name} seed{seed} c{level}:"
                    f" {summary['requests']} requests,"
                    f" mean {summary['mean_latency_seconds']:.3f} s,"
                    f" p50 {summary['p50_latency_seconds']:.3f},"
                    f" p99 {summary['p99_latency_seconds']:.3f},"
                    f" max {summary['max_latency_seconds']:.1f},"
                    f" hit {summary['prefix_cache']['hit_rate']:.3f}"
                    f" host {summary['prefix_cache']['host_hit_rate']:.3f}",
                    flush=True,
                )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", required=True, choices=POLICIES)
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--model", type=Path, default=Path.home() / "merged/s2-fp8-proj"
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--concurrency", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--pass-seconds", type=float, default=replay.PASS_SECONDS)
    parser.add_argument(
        "--source", action="store_true", help="mount this checkout's SOURCES"
    )
    parser.add_argument("--offload-gib", type=int, default=0)
    parser.add_argument(
        "--disk",
        type=Path,
        help="new folder for the file tier behind --offload-gib, removed afterwards; "
        "vLLM keeps its files across cache resets, so give it one pass",
    )
    parser.add_argument("--name", default="", help="subfolder, for trial runs")
    args = parser.parse_args()
    arm = args.policy + (f"_offload{args.offload_gib}g" if args.offload_gib else "")
    if args.disk:
        arm += "_disk"
        args.disk.mkdir(parents=True)  # refuses a folder that exists
    out = OUT / args.name / arm
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_reference_tokenizer(args.model)
    sessions = tracelab.load(tracelab.fetch(replay.TRACE_DIR))
    words = tracelab.vocabulary(tokenizer)
    trace = (sessions, words, tracelab.overhead(tokenizer, words))
    command = docker_command(
        args.image,
        args.model,
        out,
        args.policy,
        args.offload_gib,
        args.source,
        args.disk,
    )
    write_json(out / "command.json", {"command": command, "template": trace[2]})
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    try:
        wait_ready()
        asyncio.run(passes(out, trace, args))
    finally:
        stamp = time.strftime("%H%M%S", time.gmtime())
        log = LOGS / args.name / f"{arm}_{stamp}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as handle:
            subprocess.run(
                ["sudo", "docker", "logs", NAME], stdout=handle, stderr=handle
            )
        remove_container()
        if args.disk:
            subprocess.run(["du", "-sh", str(args.disk)])
            subprocess.run(["sudo", "rm", "-rf", str(args.disk)], check=True)
    print("TRACELAB_DONE", arm, flush=True)


if __name__ == "__main__":
    main()

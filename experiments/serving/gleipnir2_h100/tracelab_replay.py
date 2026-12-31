"""Agent sessions from TraceLab's trace against the version 2 image.

    python -m experiments.serving.gleipnir2_h100.tracelab_replay --policy fcfs \
        --image gleipnir-serve:2.0-rc5 --seeds 0 --concurrency 8 16 32

The replay, its windows and its seeds are those the Gleipnir 4B was measured
with (`experiments/serving/prefill_scheduling`). Starts the image with prefix
caching, runs every pass that has no result file yet, and stops it. `fcfs` is
arrival order; `protect` serves cached requests first; `short-first`, the image's
default, also ranks running and loaded requests and pauses long prompts;
`--offload-gib` adds vLLM's host-memory tier behind the GPU's prefix cache.
Inside the image (a Runpod Pod has no Docker), `--image local` starts this
checkout's entrypoint itself.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import os
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path

import httpx

from experiments.release_serving.gleipnir2.serve import offload_size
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
    "src/gleipnir/serving/host_tier.py",
    "src/gleipnir/serving/offload_connector.py",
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
    offload_gib: int | str = 0,
    source: bool = False,
    disk: Path | None = None,
) -> list[str]:
    shared = 16 + (0 if offload_gib == "auto" else int(offload_gib))
    command = [
        "sudo", "docker", "run", "-d", "--name", NAME,
        "--device", "nvidia.com/gpu=all", "--shm-size", f"{shared}g",
        "-p", f"127.0.0.1:{replay.PORT}:8000",
        "-v", f"{model}:/models/gleipnir-2-35b:ro", "-v", f"{out}:/receipts",
    ]  # fmt: skip
    for name, value in receipts(policy, "/receipts").items():
        command += ["-e", f"{name}={value}"]
    if source:  # this checkout's files, not the image's
        token_ids.build()
        for name in SOURCES:
            command += ["-v", f"{ROOT / name}:/opt/gleipnir/repo/{name}:ro"]
    if disk:
        command += ["-v", f"{disk}:/kv"]
    options = serve_options(policy, offload_gib, "/kv" if disk else None)
    return [*command, image, *options]


def serve_options(
    policy: str, offload_gib: int | str = 0, disk: str | None = None
) -> list[str]:
    options = ["--prefix-caching", "--order", policy]
    options += ["--kv-offload-gib", str(offload_gib)]  # by default it is automatic
    if disk:
        options += ["--kv-offload-dir", disk]
    return options


def receipts(policy: str, folder: str) -> dict[str, str]:
    env = {"VLLM_SERVER_DEV_MODE": "1"}  # for POST /reset_prefix_cache
    if policy != "fcfs":
        env["GLEIPNIR_SCHEDULER_RECEIPT"] = f"{folder}/scheduler.json"
        env["GLEIPNIR_SCHEDULER_ADMISSIONS"] = f"{folder}/admissions.jsonl"
    return env


SHARED_MEMORY = Path("/dev/shm")
OFFLOAD_FILES = "vllm_offload_*"


class LocalServer:
    """The image's entrypoint as a child process, for a machine without Docker."""

    def __init__(self, command: list[str], env: dict[str, str], log: Path) -> None:
        self.shared = set(SHARED_MEMORY.glob(OFFLOAD_FILES))
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as handle:
            self.process = subprocess.Popen(
                command, env={**os.environ, **env}, stdout=handle, stderr=handle,
                start_new_session=True, cwd=ROOT,
            )  # fmt: skip

    def running(self) -> bool:
        return self.process.poll() is None

    def members(self) -> list[int]:
        """Live processes of the server's group. Dead ones stay listed as zombies
        where nothing collects them, as in a Pod."""
        found = []
        for stat in Path("/proc").glob("[0-9]*/stat"):
            try:
                state, _, group = stat.read_text().rpartition(")")[2].split()[:3]
            except (FileNotFoundError, ProcessLookupError):
                continue
            if int(group) == self.process.pid and state != "Z":
                found.append(int(stat.parent.name))
        return found

    def free_shared_memory(self) -> None:
        """Remove the host tier's files, which a stopped server leaves behind and
        which only end with the container."""
        for path in set(SHARED_MEMORY.glob(OFFLOAD_FILES)) - self.shared:
            path.unlink(missing_ok=True)

    def stop(self, seconds: float = 120.0) -> None:
        """End the server, its engine and the disk trimmer."""
        for number in (signal.SIGTERM, signal.SIGKILL):
            for pid in self.members():
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, number)
            deadline = time.monotonic() + seconds
            while time.monotonic() < deadline:
                self.process.poll()
                if not self.members():
                    self.free_shared_memory()
                    return
                time.sleep(0.5)
        raise RuntimeError("the server's processes did not stop")


def container_running() -> bool:
    found = subprocess.run(
        ["sudo", "docker", "ps", "-q", "--filter", f"name={NAME}"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    return bool(found.stdout.strip())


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


def wait_ready(running: Callable[[], bool] = container_running) -> None:
    while True:
        try:
            if httpx.get(f"http://127.0.0.1:{replay.PORT}/health").status_code == 200:
                return
        except httpx.TransportError:
            pass
        if not running():
            raise RuntimeError(f"{NAME} stopped while starting")
        time.sleep(1)


async def passes(out: Path, trace: tuple, args: argparse.Namespace) -> None:
    sessions, words, template = trace
    async with replay.client() as http:
        warm = replay.trace_streams(sessions, words, template, CONTEXT, seed=-1)
        external = args.offload_gib != 0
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


def run_local(args: argparse.Namespace, out: Path, trace: tuple, log: Path) -> None:
    disk = str(args.disk) if args.disk else None
    options = serve_options(args.policy, args.offload_gib, disk)
    command = [
        sys.executable, "-m", "experiments.release_serving.gleipnir2.serve",
        "--model-dir", str(args.model), "--host", "127.0.0.1",
        "--port", str(replay.PORT), *options, *args.serve_args,
    ]  # fmt: skip
    env = receipts(args.policy, str(out.resolve()))
    write_json(
        out / "command.json", {"command": command, "env": env, "template": trace[2]}
    )
    server = LocalServer(command, env, log)
    try:
        wait_ready(server.running)
        asyncio.run(passes(out, trace, args))
    finally:
        server.stop()
        if args.disk:
            subprocess.run(["du", "-sh", str(args.disk)])
            shutil.rmtree(args.disk)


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
    parser.add_argument("--offload-gib", type=offload_size, default=0)
    parser.add_argument(
        "--disk",
        type=Path,
        help="new folder for the file tier behind --offload-gib, removed afterwards; "
        "vLLM keeps its files across cache resets, so give it one pass",
    )
    parser.add_argument("--name", default="", help="subfolder, for trial runs")
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--logs", type=Path, default=LOGS)
    parser.add_argument(
        "--serve-args", nargs="*", default=[], help="with --image local: more options"
    )
    args = parser.parse_args()
    arm = args.policy + (f"_offload{args.offload_gib}g" if args.offload_gib else "")
    if args.disk:
        arm += "_disk"
        args.disk.mkdir(parents=True)  # refuses a folder that exists
    out = args.output / args.name / arm
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = load_reference_tokenizer(args.model)
    sessions = tracelab.load(tracelab.fetch(replay.TRACE_DIR))
    words = tracelab.vocabulary(tokenizer)
    trace = (sessions, words, tracelab.overhead(tokenizer, words))
    stamp = time.strftime("%H%M%S", time.gmtime())
    log = args.logs / args.name / f"{arm}_{stamp}.log"
    if args.image == "local":
        run_local(args, out, trace, log)
        print("TRACELAB_DONE", arm, flush=True)
        return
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

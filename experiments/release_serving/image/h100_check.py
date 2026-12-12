"""Validate the image's H100 path: launches, smoke tests, receipts, refusals.

Run on an H100 from the repository with the serving interpreter, after
``experiments.release_serving.fetch`` has placed both checkpoints:

    PYTHONPATH=src:. python -m experiments.release_serving.image.h100_check \\
        --session h100val01 [--docker IMAGE]

Each case starts ``experiments.release_serving.serve`` (or, with ``--docker``,
the image's entrypoint with this checkout mounted over its repository), runs
``image/smoke.py`` against it, checks the H100 stack's load receipts and, for
the scheduler cases, sends a burst so the scheduler reorders a queue.
Refusal cases must exit before loading a model. Results go to
``results/release_serving/<session>/``, server logs to
``logs/<platform>/release_serving/<session>/``. The cases and their pass
conditions are frozen in ``experiments/release_serving/README.md``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from experiments.release_serving.image.smoke import prompt
from experiments.release_serving.targets import ROOT

PORT = 8000
STATE = Path("/tmp/gleipnir-release")
LENGTHS = ["200000", "512000", "1000000"]
# Rebuilds that copy validated runtime trees unchanged (user, 2026-12-10): the
# 200K prompt with exact score identity; release and B200 checks keep LENGTHS.
REBUILD_LENGTHS = ["200000"]
FP8_PROJECTIONS = {"4b": 128, "27b": 256}
BURST = (40, 4000, 400, 20000, 2000, 80)  # smoke lines per request, mixed lengths
REFUSE_SECONDS = 1200  # the image entrypoint verifies the weights first
YARN_LIMIT = "1048576"


@dataclass(frozen=True)
class Case:
    name: str
    model: str
    serve: tuple[str, ...] = ()
    smoke: tuple[str, ...] = ()
    refuse: str | None = None  # text the refusal must contain
    burst: bool = False
    docker_ipc: bool = True
    docker_memory: str | None = None  # --memory, a cgroup limit
    receipts: dict = field(default_factory=dict)


def cases(
    offload_gib: float, too_big_gib: float, lengths: list[str] = LENGTHS
) -> list[Case]:
    tier = f"{offload_gib:g}"
    return [
        Case(
            "refuse_offload_without_prefix",
            "4b",
            ("--kv-offload-gib", tier),
            refuse="need --prefix-caching",
        ),
        Case(
            "refuse_offload_over_memory",
            "4b",
            ("--prefix-caching", "--kv-offload-gib", f"{too_big_gib:g}"),
            refuse="available host memory",
        ),
        Case("4b_default", "4b", smoke=("--long-tokens", *lengths)),
        Case(
            "4b_protect_offload",
            "4b",
            ("--prefix-caching", "--scheduler", "protect", "--kv-offload-gib", tier),
            ("--prefix-caching", "--offload"),
            burst=True,
            docker_ipc=False,  # the tier needs no /dev/shm (Docker's 64 MB)
        ),
        Case("27b_default", "27b", smoke=("--long-tokens", *lengths)),
        Case(
            "27b_protect",
            "27b",
            ("--prefix-caching", "--scheduler", "protect"),
            ("--prefix-caching",),
            burst=True,
        ),
    ]


def auto_cases(docker: bool) -> list[Case]:
    """`--kv-offload-gib auto` with the default (protect) scheduler.

    The tier is anonymous memory, so containers keep Docker's default
    /dev/shm; a 36 GiB cgroup limit leaves under the 8 GiB minimum.
    """
    serve = ("--prefix-caching", "--kv-offload-gib", "auto")
    smoke = ("--prefix-caching", "--offload")
    if docker:
        return [
            Case(
                f"{model}_offload_auto",
                model,
                serve,
                smoke,
                burst=True,
                docker_ipc=False,
            )
            for model in ("4b", "27b")
        ] + [
            Case(
                "refuse_offload_auto_small_container",
                "4b",
                serve,
                refuse="at least 8 GiB",
                docker_ipc=False,
                docker_memory="36g",
            )
        ]
    return [
        Case(f"{model}_offload_auto_host", model, serve, smoke, burst=True)
        for model in ("4b", "27b")
    ]


def auto_size(log: Path) -> int | None:
    for line in log.read_text(errors="replace").splitlines():
        if "gleipnir_serve_offload auto: " in line:
            return int(line.split("gleipnir_serve_offload auto: ")[1].split()[0])
    return None


def auto_problems(case: Case, found: dict, log: Path, before: dict) -> list[str]:
    """The tier is available memory minus 30 GiB."""
    from experiments.release_serving.serve import OFFLOAD_RESERVE_GIB

    size = auto_size(log)
    if size is None:
        return ["no auto sizing line in the server log"]
    # What the server sizes against: MemAvailable, or less under a cgroup
    # limit (a Runpod Pod's /proc/meminfo shows the whole host).
    available = before.get("serve_available_gib", before["mem_available_gib"])
    want = int(available - OFFLOAD_RESERVE_GIB)
    command = found.get("command", {}).get("command", [])
    config = command[command.index("--kv-transfer-config") + 1] if command else "{}"
    cpu_bytes = json.loads(config).get("kv_connector_extra_config", {})
    problems = []
    if abs(size - want) > 2:
        problems.append(f"auto chose {size} GiB, expected about {want}")
    if cpu_bytes.get("cpu_bytes_to_use") != size << 30:
        problems.append("the connector's size differs from the auto size")
    return problems


def tier_problems(log: Path) -> list[str]:
    """The connector built the tier from anonymous memory (one worker)."""
    text = log.read_text(errors="replace")
    return [] if "gleipnir_offload_tier anonymous" in text else ["no anonymous tier"]


def host() -> dict:
    gpu = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    meminfo = dict(
        line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines()
    )
    shm = shutil.disk_usage("/dev/shm")
    from experiments.release_serving.serve import available_memory

    return {
        "serve_available_gib": available_memory() / (1 << 30),
        "gpu": gpu,
        "mem_total_gib": int(meminfo["MemTotal"].split()[0]) / (1 << 20),
        "mem_available_gib": int(meminfo["MemAvailable"].split()[0]) / (1 << 20),
        "shm_total_gib": shm.total / (1 << 30),
        "shm_free_gib": shm.free / (1 << 30),
    }


def launch(
    case: Case, docker: str | None, state: Path, models: Path, baked: bool = False
) -> list[str]:
    if docker is None:
        return [
            sys.executable,
            "-m",
            "experiments.release_serving.serve",
            case.model,
            "--port",
            str(PORT),
            *case.serve,
        ]
    return [
        "docker",
        "run",
        "--rm",
        "--name",
        f"gleipnir-{case.name}",
        "--gpus",
        "all",
        *(["--ipc=host"] if case.docker_ipc else []),
        *([f"--memory={case.docker_memory}"] if case.docker_memory else []),
        "-p",
        f"{PORT}:{PORT}",
        *([] if baked else ["-v", f"{ROOT}:/workspace/gleipnir"]),
        "-v",
        f"{state}:{STATE}",
        "-v",
        f"{models}:/models",
        "-e",
        "GLEIPNIR_MODEL_CACHE=/models",
        "-e",
        "VLLM_SERVER_DEV_MODE=1",
        docker,
        case.model,
        "--port",
        str(PORT),
        *case.serve,
    ]


def stop(process: subprocess.Popen, case: Case, docker: str | None) -> None:
    if docker is not None:
        subprocess.run(["docker", "stop", f"gleipnir-{case.name}"], check=False)
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=120)
        except subprocess.TimeoutExpired:
            process.kill()


def wait_ready(process: subprocess.Popen, timeout: float = 3600) -> float:
    started = time.perf_counter()
    with httpx.Client(trust_env=False, timeout=10) as client:
        while time.perf_counter() - started < timeout:
            if process.poll() is not None:
                raise RuntimeError(f"server exited ({process.returncode})")
            try:
                if client.get(f"http://127.0.0.1:{PORT}/health").status_code == 200:
                    return time.perf_counter() - started
            except httpx.HTTPError:
                pass
            time.sleep(2)
    raise TimeoutError("server startup exceeded the timeout")


async def burst() -> list[float]:
    """Concurrent mixed-length requests, so the scheduler sees a queue."""
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{PORT}", trust_env=False, timeout=1800
    ) as client:

        async def one(lines: int) -> float:
            response = await client.post(
                "/v1/monitor/score", json={"model": "monitor", "prompt": prompt(lines)}
            )
            response.raise_for_status()
            return response.json()["score"]

        return await asyncio.gather(*(one(n) for n in BURST))


def receipts(case: Case, state: Path) -> tuple[dict, list[str]]:
    from gleipnir.serving.h100_stack import receipt_problems

    directory = state / case.model
    found = {
        name: json.loads((directory / f"{name}.json").read_text())
        for name in ("command", "h100", "tokenizer", "frontend", "scheduler", "offload")
        if (directory / f"{name}.json").is_file()
    }
    fp8, problems = receipt_problems(
        case.model, found.get("h100", {}), found.get("tokenizer", {})
    )
    command = found.get("command", {}).get("command", [])
    limit = command[command.index("--max-model-len") + 1] if command else None
    overrides = command[command.index("--hf-overrides") + 1] if command else ""
    if limit != YARN_LIMIT or '"rope_type": "yarn"' not in overrides:
        problems.append(f"not served with YaRN to {YARN_LIMIT} tokens")
    if fp8 != FP8_PROJECTIONS[case.model]:
        problems.append(
            f"{fp8} FP8 projections, expected {FP8_PROJECTIONS[case.model]}"
        )
    scheduled = "--scheduler" in case.serve or "--prefix-caching" in case.serve
    if scheduled:  # explicit, or the default with prefix caching
        scheduler = found.get("scheduler", {})
        offload = "--kv-offload-gib" in case.serve
        problems += [
            message
            for failed, message in (
                (scheduler.get("policy") != "protect", "scheduler not protect"),
                (scheduler.get("max_num_seqs") != 1, "scheduler not one at a time"),
                (scheduler.get("orderings", 0) < 1, "scheduler never reordered"),
                (scheduler.get("host_tier") is not offload, "host tier mismatch"),
            )
            if failed
        ]
    if "--kv-offload-gib" in case.serve and "offload" not in found:
        problems.append("no offload receipt")
    return found, problems


def run_case(
    case: Case,
    docker: str | None,
    state: Path,
    models: Path,
    out: Path,
    logs: Path,
    baked: bool = False,
    check=None,
    after_smoke=None,
) -> dict:
    """Run one case. ``check`` replaces the H100 receipt checks (B200 check);
    ``after_smoke(case)`` returns further problems, run while the server is up.
    """
    check = receipts if check is None else check
    command = launch(case, docker, state, models, baked)
    for stale in (state / case.model).glob("*.json"):
        stale.unlink()
    env = {**os.environ, "VLLM_SERVER_DEV_MODE": "1"}
    log = logs / f"{case.name}.log"
    before = host()  # what `auto` sizes against
    result: dict = {"case": case.name, "command": command}
    started = time.perf_counter()
    with log.open("w") as handle:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            if case.refuse is not None:
                code = process.wait(timeout=REFUSE_SECONDS)
                text = log.read_text(errors="replace")
                result.update(
                    exit_code=code,
                    seconds=time.perf_counter() - started,
                    passed=code != 0
                    and case.refuse in text
                    and "gleipnir_serve_start" not in text,
                )
                return result
            result["startup_seconds"] = wait_ready(process)
            smoke = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.release_serving.image.smoke",
                    "--port",
                    str(PORT),
                    *case.smoke,
                ],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}"},
                capture_output=True,
                text=True,
            )
            result["smoke_exit"] = smoke.returncode
            lines = [x for x in smoke.stdout.splitlines() if x.startswith("smoke_ok ")]
            result["smoke"] = (
                json.loads(lines[-1][9:]) if lines else smoke.stderr[-4000:]
            )
            if case.burst:
                result["burst_scores"] = asyncio.run(burst())
            time.sleep(2)  # let the scheduler receipt land
            found, problems = check(case, state)
            if after_smoke is not None:
                problems += after_smoke(case)
            if "auto" in case.serve:
                problems += auto_problems(case, found, log, before)
            if "--kv-offload-gib" in case.serve:
                problems += tier_problems(log)
            result.update(receipts=found, problems=problems)
            result["passed"] = smoke.returncode == 0 and not problems
            return result
        except Exception as error:  # noqa: BLE001 (recorded, then the next case)
            result.update(error=repr(error), passed=False)
            return result
        finally:
            stop(process, case, docker)
            (out / f"{case.name}.json").write_text(json.dumps(result, indent=2) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", required=True)
    parser.add_argument("--docker", help="image to run instead of the checkout")
    parser.add_argument("--models", type=Path, default=Path("/home/ubuntu/models"))
    parser.add_argument("--offload-gib", type=float, default=64.0)
    parser.add_argument("--only", nargs="+", help="case names to run")
    parser.add_argument("--platform", default="runpod", help="log directory name")
    parser.add_argument(
        "--auto-cases",
        action="store_true",
        help="run the `--kv-offload-gib auto` cases instead of the frozen set",
    )
    parser.add_argument(
        "--baked",
        action="store_true",
        help="with --docker: test the image's own code, not the mounted checkout",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="200K prompts only, for rebuilds of unchanged runtime trees",
    )
    args = parser.parse_args()
    out = ROOT / "results/release_serving" / args.session
    logs = ROOT / "logs" / args.platform / "release_serving" / args.session
    out.mkdir(parents=True, exist_ok=False)
    logs.mkdir(parents=True, exist_ok=True)
    state = out / "state" if args.docker else STATE
    for model in FP8_PROJECTIONS:  # owned by this user, so stale receipts can go
        (state / model).mkdir(parents=True, exist_ok=True)
    machine = host()
    (out / "host.json").write_text(json.dumps(machine, indent=2) + "\n")
    lengths = REBUILD_LENGTHS if args.rebuild else LENGTHS
    selected = cases(args.offload_gib, machine["mem_available_gib"] + 16, lengths)
    if args.auto_cases:
        selected = auto_cases(args.docker is not None)
    if args.only:
        selected = [c for c in selected if c.name in args.only]
    results = []
    for case in selected:
        result = run_case(case, args.docker, state, args.models, out, logs, args.baked)
        results.append({"case": case.name, "passed": result["passed"]})
        print(f"{case.name}: {'PASS' if result['passed'] else 'FAIL'}", flush=True)
    summary = {"host": machine, "docker": args.docker, "cases": results}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("H100_CHECK_DONE", all(r["passed"] for r in results), flush=True)


if __name__ == "__main__":
    main()

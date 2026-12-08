"""Time one H100 serving condition on the agent benchmark, then retire it.

Run on the Lambda instance from the synced checkout:

    python -m experiments.serving.h100_serving.run --model 4b --step stock \
        --session base01

Weights, the Hugging Face cache and every compiler/JIT cache live on the
persistent Lambda filesystem (`GLEIPNIR_H100_FS`). Weights are copied to local
disk before serving, because memory-mapped reads from Lambda's NFS stall.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
FS = Path(os.environ.get("GLEIPNIR_H100_FS", "/lambda/nfs/gleipnir-h100"))
LOCAL_MODELS = Path(os.environ.get("GLEIPNIR_H100_MODELS", "/home/ubuntu/models"))
OUT = ROOT / "results/h100_serving"
LOGS = ROOT / "logs/lambda/h100_serving"
CUDA_13 = Path("/usr/local/cuda-13.0")
PORT = 8010
LEVELS = (8, 1)
REPEATS = 3
STEPS = ("stock",)
BACKEND_LINES = re.compile(
    r"(Using \S+(?: \S+)? GDN prefill kernel[^\n]*"
    r"|Using \S+ attention backend[^\n]*"
    r"|Using \S+ backend[^\n]*)"
)


def cache_env(fs: Path = FS) -> dict[str, str]:
    """Point every download and compiler cache at the persistent filesystem."""
    cache = fs / "cache"
    return {
        "HF_HOME": str(fs / "hf"),
        "XDG_CACHE_HOME": str(cache),
        "VLLM_CACHE_ROOT": str(cache / "vllm"),
        "TORCHINDUCTOR_CACHE_DIR": str(cache / "torchinductor"),
        "TRITON_CACHE_DIR": str(cache / "triton"),
        "FLASHINFER_WORKSPACE_BASE": str(cache),
        "CUDA_CACHE_PATH": str(cache / "nv"),
    }


def cuda_env(environ: dict[str, str], toolkit: Path = CUDA_13) -> dict[str, str]:
    """Use the CUDA 13.0 compiler for JIT builds; torch is cu13, the image 12.8."""
    if not (toolkit / "bin/nvcc").is_file():
        return {}
    return {
        "CUDA_HOME": str(toolkit),
        "PATH": f"{toolkit / 'bin'}:{environ.get('PATH', '')}",
    }


def stage_model(model: str) -> Path:
    """Download once to the filesystem, then copy to local disk, both verified."""
    from experiments.release_serving.fetch import expected_files, verified
    from experiments.release_serving.targets import TARGETS

    target = TARGETS[model]
    expected = expected_files(target.merged_artifact)
    name = f"{target.merged_repo.split('/')[-1]}@{target.version}"
    stored, local = FS / "models" / name, LOCAL_MODELS / name
    marker = json.dumps(expected, sort_keys=True)

    def checked(directory: Path) -> bool:
        stamp = directory / ".gleipnir_verified"
        if stamp.is_file() and stamp.read_text() == marker:
            return True
        if not verified(directory, expected):
            return False
        stamp.write_text(marker)
        return True

    if not checked(stored):
        from huggingface_hub import snapshot_download

        snapshot_download(
            target.merged_repo,
            revision=target.version,
            local_dir=stored,
            allow_patterns=sorted(expected),
        )
        if not checked(stored):
            raise ValueError(f"{name} does not match the release hashes")
    if not checked(local):
        local.mkdir(parents=True, exist_ok=True)
        for file in sorted(expected):
            (local / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(stored / file, local / file)
        if not checked(local):
            raise ValueError(f"local copy of {name} does not match")
    return local


def stock_command(model_path: Path, revision: str, executable: Path) -> list[str]:
    """The documented stock recipe, served from a local copy on localhost."""
    from experiments.release_serving.stock_vllm import serve_command

    command = serve_command(str(model_path), revision, PORT)
    i = command.index("--revision")
    del command[i : i + 2]
    command[0] = str(executable)
    return [*command, "--host", "127.0.0.1"]


def condition(model: str, step: str, model_path: Path) -> tuple[list[str], object]:
    """Server command and request client for a step."""
    from experiments.release_serving.targets import TARGETS
    from gleipnir.serving.agent_benchmark import stock_trial

    executable = Path(sys.executable).parent / "vllm"
    if step == "stock":
        return stock_command(model_path, TARGETS[model].version, executable), (
            stock_trial
        )
    raise ValueError(f"unknown step {step}")


def hardware() -> dict:
    """GPU, driver, clocks, CPU and runtime versions of this machine."""
    from importlib.metadata import PackageNotFoundError, version

    import torch

    query = (
        "name,uuid,driver_version,pci.bus_id,power.limit,clocks.max.sm,"
        "clocks.max.mem,temperature.gpu,memory.total"
    )
    gpu = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"], text=True
    ).strip()
    cpu = next(
        (
            line.split(":", 1)[1].strip()
            for line in subprocess.check_output(["lscpu"], text=True).splitlines()
            if line.startswith("Model name")
        ),
        None,
    )
    versions = {}
    for package in ("vllm", "torch", "flashinfer-python", "transformers"):
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return {
        "gpu": dict(zip(query.split(","), gpu.split(", "), strict=True)),
        "capability": list(torch.cuda.get_device_capability()),
        "torch_cuda": torch.version.cuda,
        "cpu": cpu,
        "cpus": os.cpu_count(),
        "versions": versions,
    }


def backends(log: Path) -> list[str]:
    """Kernel/backend selections vLLM logged, in order, without repeats."""
    seen = []
    for match in BACKEND_LINES.findall(log.read_text(errors="replace")):
        if match not in seen:
            seen.append(match)
    return seen


def summarize(out: Path, levels: tuple[int, ...], repeats: int) -> dict:
    from gleipnir.serving.benchmark import measurement_summary

    result = {}
    for level in levels:
        passes = []
        for repeat in range(repeats):
            data = json.loads((out / f"full_c{level}_repeat{repeat}.json").read_text())
            passes.append(measurement_summary(data["rows"], data["seconds"]))
        result[f"c{level}"] = {
            "prompt_tokens_per_second": statistics.median(
                p["prompt_tokens_per_second"] for p in passes
            ),
            "p50_ms": 1000
            * statistics.median(p["latency"]["p50_seconds"] for p in passes),
            "p95_ms": 1000
            * statistics.median(p["latency"]["p95_seconds"] for p in passes),
            "passes": passes,
        }
    return result


def run(model: str, step: str, session: str, repeats: int) -> Path:
    from gleipnir.data.monitoring import write_json
    from gleipnir.serving import bf16_launch
    from gleipnir.serving.agent_benchmark import SETTINGS, measure

    if SETTINGS["port"] != PORT:
        raise ValueError("benchmark port changed")
    out = OUT / session / f"{model}_{step}"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    write_json(out / "hardware.json", hardware())
    model_path = stage_model(model)
    command, request = condition(model, step, model_path)
    env = {**os.environ, **cache_env(), **cuda_env(dict(os.environ))}
    log = LOGS / session / f"{model}_{step}.log"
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
        asyncio.run(measure(out, LEVELS, repeats, agent=True, request=request))
        write_json(
            out / "summary.json",
            {
                "model": model,
                "step": step,
                "command": command,
                "cache_env": cache_env(),
                "cuda_home": env.get("CUDA_HOME"),
                "startup_seconds": startup,
                "started": started,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "backends": backends(log),
                "levels": summarize(out, LEVELS, repeats),
            },
        )
    finally:
        bf16_launch.stop(process)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=("4b", "27b"))
    parser.add_argument("--step", choices=STEPS, default="stock")
    parser.add_argument("--session", required=True)
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument(
        "--stage-only", action="store_true", help="download and copy weights only"
    )
    args = parser.parse_args()
    if args.stage_only:
        print(stage_model(args.model), flush=True)
        return
    out = run(args.model, args.step, args.session, args.repeats)
    summary = json.loads((out / "summary.json").read_text())
    for level, values in summary["levels"].items():
        print(
            f"{args.model} {args.step} {level}: "
            f"{values['prompt_tokens_per_second']:.0f} prompt tok/s, "
            f"p50 {values['p50_ms']:.1f} ms, p95 {values['p95_ms']:.1f} ms",
            flush=True,
        )
    print("H100_RUN_DONE", out, flush=True)


if __name__ == "__main__":
    main()

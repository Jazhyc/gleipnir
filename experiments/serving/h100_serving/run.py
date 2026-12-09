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
STEPS = ("stock", "fast", "fastkv")
GIGATOKEN = "0.10.0"
TOKENIZER_HOOK = ROOT / "experiments/release_serving/tokenizer_hook"
FAST_CHUNK_TOKENS = 32768
NATIVE_POSITIONS = 262144
YARN_FACTOR = 4
H100_WORKER = "gleipnir.serving.h100_worker.H100Worker"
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


def graph_sizes(model: str) -> list[int]:
    """The release's CUDA graph sizes: to 4,096 tokens (4B), 2,048 (27B)."""
    from experiments.release_serving.targets import GRAPH_SIZES_4B

    cap = 4096 if model == "4b" else 2048
    return [n for n in GRAPH_SIZES_4B if n <= cap]


def fast_command(model: str, model_path: Path, python: Path) -> list[str]:
    """The stock recipe plus the H100 stack (see the plan and the README)."""
    from gleipnir.serving.h100_server import FP8_TARGETS

    stock = stock_command(model_path, "unused", python)
    # vLLM 0.31 profiles graph memory with a scratch cache of
    # min(max_num_seqs, largest capture size) blocks. A 27B block spans all
    # 64 layers' GDN state, so 2,048-wide capture without a request cap ran out
    # of memory on 80 GB (fast02, 2026-12-08). 128 is the evaluation
    # client's concurrency (`validate.BATCH_ROWS`); outputs are unaffected.
    requests = ["--max-num-seqs", "128"] if model == "27b" else []
    compilation = {
        "cudagraph_capture_sizes": graph_sizes(model),
        "pass_config": {"fuse_norm_quant": True, "fuse_act_quant": True},
    }
    return [
        str(python),
        "-m",
        "gleipnir.serving.h100_server",
        *stock[1:],
        "--max-num-batched-tokens",
        str(FAST_CHUNK_TOKENS),
        *requests,
        "--compilation-config",
        json.dumps(compilation),
        "--worker-cls",
        H100_WORKER,
        "--quantization",
        "online",
        "--quantization-config",
        json.dumps({"targets": FP8_TARGETS}),
    ]


def gigatoken_dir(fs: Path = FS) -> Path:
    """Gigatoken installed once on the filesystem, outside the locked venv."""
    target = fs / f"gigatoken-{GIGATOKEN}"
    if not (target / "gigatoken").is_dir():
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--target",
                str(target),
                "--no-deps",
                f"gigatoken=={GIGATOKEN}",
            ],
            check=True,
        )
    return target


def fast_env(out: Path, environ: dict[str, str], gigatoken: Path) -> dict[str, str]:
    path = [str(TOKENIZER_HOOK), str(gigatoken), str(ROOT / "src"), str(ROOT)]
    if environ.get("PYTHONPATH"):
        path.append(environ["PYTHONPATH"])
    return {
        "PYTHONPATH": ":".join(path),
        "GLEIPNIR_TOKENIZER_HOOK": "1",
        "GLEIPNIR_TOKENIZER_RECEIPT": str(out / "tokenizer.json"),
        "GLEIPNIR_GIGATOKEN_RECEIPT": str(out / "frontend.json"),
        "GLEIPNIR_H100_RECEIPT": str(out / "h100.json"),
    }


def condition(
    model: str, step: str, model_path: Path, out: Path
) -> tuple[list[str], dict[str, str]]:
    """Server command and extra environment for a step."""
    if step == "stock":
        return stock_command(
            model_path, "unused", Path(sys.executable).parent / "vllm"
        ), {}
    if step in ("fast", "fastkv"):
        command = fast_command(model, model_path, Path(sys.executable))
        if step == "fastkv":  # FA3 then runs attention in FP8 on Hopper
            command += ["--kv-cache-dtype", "fp8"]
        return command, fast_env(out, dict(os.environ), gigatoken_dir())
    raise ValueError(f"unknown step {step}")


def yarn_command(command: list[str], model_path: Path) -> list[str]:
    """Qwen's static YaRN x4 over the native 262,144 positions (1,048,576).

    Only RoPE changes; `--max-model-len` is left to the caller (the quality
    runs keep 32,768, which an H100's 27B KV cache can hold). The checkpoint's own RoPE
    parameters (mRoPE sections, partial rotary) are kept and extended, and
    vLLM 0.31 wants the scaled limit as `max_position_embeddings`, as in
    `experiments/b200_context_million`.
    """
    text = json.loads((model_path / "config.json").read_text())["text_config"]
    rope = dict(text["rope_parameters"])
    if rope.get("rope_type") != "default" or (
        text["max_position_embeddings"] != NATIVE_POSITIONS
    ):
        raise ValueError("checkpoint RoPE contract changed")
    rope.update(
        rope_type="yarn",
        factor=float(YARN_FACTOR),
        original_max_position_embeddings=NATIVE_POSITIONS,
    )
    command = command.copy()
    limit = NATIVE_POSITIONS * YARN_FACTOR
    index = command.index("--hf-overrides") + 1
    overrides = json.loads(command[index])
    overrides["text_config"].update(rope_parameters=rope, max_position_embeddings=limit)
    command[index] = json.dumps(overrides)
    return command


def receipts(out: Path, step: str) -> dict:
    """Load-time receipts; the fast step must show every layer it adds ran."""
    found = {
        name: json.loads((out / f"{name}.json").read_text())
        for name in ("h100", "tokenizer", "frontend")
        if (out / f"{name}.json").is_file()
    }
    if step in ("fast", "fastkv"):
        h100, tokenizer = found.get("h100", {}), found.get("tokenizer", {})
        methods = h100.get("projection_methods", {})
        fp8 = sum(
            n for k, n in methods.items() if k.endswith("Fp8PtpcOnlineLinearMethod")
        )
        gates = sum(n for k, n in methods.items() if ":in_proj_ba:" in k)
        problems = [
            message
            for failed, message in (
                (h100.get("lean_gdn_calls") != 1, "lean GDN path never ran"),
                (not h100.get("fresh_branch_seen"), "fresh GDN branch never ran"),
                (tokenizer.get("native", 0) < 1, "Gigatoken never tokenized"),
                (fp8 != sum(methods.values()) - gates, "a large projection is not FP8"),
            )
            if failed
        ]
        found["checks"] = {"fp8_projections": fp8, "problems": problems}
    return found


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


def run(
    model: str,
    step: str,
    session: str,
    repeats: int,
    evaluate: bool = False,
    yarn: bool = False,
    splits: tuple[str, ...] = (),
) -> Path:
    from gleipnir.data.monitoring import write_json
    from gleipnir.serving import bf16_launch
    from gleipnir.serving.agent_benchmark import SETTINGS, measure, stock_trial

    if SETTINGS["port"] != PORT:
        raise ValueError("benchmark port changed")
    suffix = ("_yarn" if yarn else "") + ("_quality" if evaluate else "")
    out = OUT / session / f"{model}_{step}{suffix}"
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    write_json(out / "hardware.json", hardware())
    model_path = stage_model(model)
    command, extra = condition(model, step, model_path, out)
    if yarn:
        command = yarn_command(command, model_path)
    env = {**os.environ, **cache_env(), **cuda_env(dict(os.environ)), **extra}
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
        if evaluate:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "experiments.release_serving.stock_vllm",
                    model,
                    "--port",
                    str(PORT),
                    "--output",
                    str(out / "quality.json"),
                    "--rows",
                    str(out / "rows"),
                    *(["--splits", *splits] if splits else []),
                ],
                cwd=ROOT,
                env={**os.environ, "PYTHONPATH": f"{ROOT / 'src'}:{ROOT}"},
                check=True,
            )
        else:
            asyncio.run(measure(out, LEVELS, repeats, agent=True, request=stock_trial))
        found = receipts(out, step)
        write_json(
            out / "summary.json",
            {
                "model": model,
                "step": step,
                "evaluate": evaluate,
                "yarn": yarn,
                "command": command,
                "extra_env": extra,
                "cache_env": cache_env(),
                "cuda_home": env.get("CUDA_HOME"),
                "startup_seconds": startup,
                "started": started,
                "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "backends": backends(log),
                "receipts": found,
                "levels": {} if evaluate else summarize(out, LEVELS, repeats),
            },
        )
        problems = found.get("checks", {}).get("problems")
        if problems:
            raise RuntimeError(f"{step} checks failed: {problems}")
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
    parser.add_argument(
        "--evaluate", action="store_true", help="score frozen ID/OOD, not timing"
    )
    parser.add_argument(
        "--yarn", action="store_true", help="static YaRN x4 RoPE (1,048,576 positions)"
    )
    parser.add_argument("--splits", nargs="+", choices=("id", "ood"), default=[])
    args = parser.parse_args()
    if args.stage_only:
        print(stage_model(args.model), flush=True)
        return
    out = run(
        args.model,
        args.step,
        args.session,
        args.repeats,
        args.evaluate,
        args.yarn,
        tuple(args.splits),
    )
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

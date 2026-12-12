"""Serve a release target through its validated optimized B200 stack.

Replays the recorded server command (same flags, workers, receipts and merged
path) with the environment the recorded run used, then supervises the server
in the foreground. The intermittent CuTeDSL MXFP8 compile race
(``TYPE_UNSTABLE_JOIN``) is retried; any other startup failure is fatal.
On a B300 the same stack runs through ``hardware_hook`` after the attention
kernel is compiled outside the server (``compile_attention``). On an H100 the
image serves the H100 stack instead (``gleipnir.serving.h100_stack``, see
``prepare_h100``), with the 27B on an FP8 KV cache. On both GPUs the image
serves static YaRN x4 to 1,048,576 tokens by default (``--native-rope``: at
most 262,144), the ``protect`` admission scheduler whenever prefix caching is
on, and optionally a host-memory KV tier.
Run with the serving interpreter, ``PYTHONPATH=src:.``, from the repository.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

from experiments.release_serving.targets import (
    CONTEXT_LIMIT,
    PREFIX_CACHE_FLAGS,
    PREFIX_WORKER_SOURCE,
    RECORDED_CONTEXT,
    ROOT,
    SHARED_DIAGNOSTIC_SOURCES,
    TARGETS,
    YARN_CONTEXT,
    Target,
)
from gleipnir.serving.h100_stack import VALIDATED_GPUS as H100_GPUS

STATE = Path("/tmp/gleipnir-release")
GRAPHS = "--compilation-config"
TOKENIZER_HOOK = Path(__file__).resolve().parent / "tokenizer_hook"
PRISTINE = Path("/opt/gleipnir-release/sources-27b")
COMPILE_RACE = "TYPE_UNSTABLE_JOIN"
HARDWARE_HOOK = Path(__file__).resolve().parent / "hardware_hook"
# The GPU of the kernel receipts, and its compute capability.
VALIDATED_GPU = ("NVIDIA B200", "10.0")
# Other GPUs that run the validated kernels with identical scores.
COMPATIBLE_GPUS = ("NVIDIA B300 SXM6 AC",)
# Query and key/value heads of the targets whose attention plan is derived
# from the model config.
ATTENTION_HEADS = {"27b": (24, 4)}
# Admission options (docs/findings/serving/h100_tracelab_scheduling.md). The
# B200 stack keeps its corrected pooling scheduler underneath.
SCHEDULERS = ("fcfs", "calibrated", "protect")
SCHEDULER_CLS = "gleipnir.serving.prefill_scheduler.PrefillScheduler"
B200_SCHEDULER_CLS = (
    "gleipnir.serving.pooling_prefill_scheduler.PoolingPrefillScheduler"
)
SCHEDULER_LAMBDA = 500.0
# Targets the host-memory KV tier was measured with (4B, TraceLab s05).
OFFLOAD_RESERVE_GIB = 30.0  # host memory `auto` leaves to the server (user)
OFFLOAD_MIN_GIB = 8
# H100 targets that serve with an FP8 KV cache: the 27B's BF16 cache holds
# only about 622K tokens on 80 GB (kv27 passed its ID check).
H100_FP8_KV = ("27b",)
GIGATOKEN = Path("/tmp/gleipnir-gigatoken-0.10.0")
CUDA_13 = Path("/usr/local/cuda-13.0")


def scheduler_binding(selection: dict) -> dict:

    from gleipnir.serving.sources import scheduler_binding as live_binding

    return live_binding(ROOT, selection["scheduler_binding"])


def extend_context(command: list[str], env: dict, target: Target, limit: int) -> None:
    """Change only the context limit and bind the target's MXFP8 envelope receipt."""
    from gleipnir.data.monitoring import file_hash

    for flag in ("--max-model-len", "--max-num-batched-tokens"):
        if command[command.index(flag) + 1] != str(RECORDED_CONTEXT):
            raise ValueError("recorded context/chunk recipe changed")
    if limit == RECORDED_CONTEXT:
        return
    if not RECORDED_CONTEXT < limit <= YARN_CONTEXT:
        raise ValueError(
            f"context limit must be in ({RECORDED_CONTEXT}, {YARN_CONTEXT}]"
        )
    spec = target.long_context
    if file_hash(ROOT / spec.receipt) != spec.receipt_sha256:
        raise ValueError(f"long-context receipt changed: {spec.receipt}")
    command[command.index("--max-model-len") + 1] = str(limit)
    index = command.index("--additional-config") + 1
    additional = json.loads(command[index])
    if spec.worker is not None:
        worker = command.index("--worker-cls") + 1
        if command[worker] != spec.worker[0]:
            raise ValueError("recorded worker changed")
        command[worker] = spec.worker[1]
    for path in spec.sources:
        additional["gleipnir_frost_fp4"][path] = file_hash(ROOT / path)
    if spec.additional_key is not None:
        additional[spec.additional_key] = {
            "validation": spec.receipt,
            "validation_sha256": spec.receipt_sha256,
        }
    command[index] = json.dumps(additional, sort_keys=True)
    if spec.receipt_env is not None:
        env[spec.receipt_env] = spec.receipt


def enable_prefix_caching(command: list[str], target: Target) -> None:
    """Switch to align-mode prefix caching; scores then drift (opt-in only)."""
    from gleipnir.data.monitoring import file_hash

    if "--no-enable-prefix-caching" not in command:
        raise ValueError("recorded command no longer disables prefix caching")
    index = command.index("--no-enable-prefix-caching")
    command[index : index + 1] = PREFIX_CACHE_FLAGS
    if target.prefix_workers:
        worker = command.index("--worker-cls") + 1
        if command[worker] not in target.prefix_workers:
            raise ValueError(f"no prefix-cached twin for {command[worker]}")
        command[worker] = target.prefix_workers[command[worker]]
        index = command.index("--additional-config") + 1
        additional = json.loads(command[index])
        additional["gleipnir_frost_fp4"][PREFIX_WORKER_SOURCE] = file_hash(
            ROOT / PREFIX_WORKER_SOURCE
        )
        command[index] = json.dumps(additional, sort_keys=True)


def add_graphs(command: list[str], target: Target) -> None:
    """Capture the target's larger CUDA graphs (scores stay bit-identical)."""
    if not target.graph_sizes:
        return
    if GRAPHS in command:
        raise ValueError("recorded command already sets a compilation config")
    sizes = {"cudagraph_capture_sizes": list(target.graph_sizes)}
    command += [GRAPHS, json.dumps(sizes)]


def enable_native_tokenizer(env: dict, state: Path) -> None:
    """Make the installed Gigatoken encoder effective on vLLM 0.31."""
    env.update(
        GLEIPNIR_TOKENIZER_HOOK="1",
        GLEIPNIR_TOKENIZER_RECEIPT=str(state / "tokenizer.json"),
        PYTHONPATH=f"{TOKENIZER_HOOK}:{env['PYTHONPATH']}",
    )


def gpu_name() -> str:
    """Model name of the first GPU, without creating a CUDA context."""
    query = ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"]
    listing = subprocess.run(query, check=True, capture_output=True, text=True)
    return listing.stdout.splitlines()[0].strip()


def enable_compatible_gpu(env: dict, gpu: str) -> bool:
    """Route a compatible GPU through ``hardware_hook``; True if it applies."""
    if gpu not in COMPATIBLE_GPUS:
        return False
    env.update(
        GLEIPNIR_GPU_ALIAS=VALIDATED_GPU[0],
        GLEIPNIR_GPU_CAPABILITY=VALIDATED_GPU[1],
        PYTHONPATH=f"{HARDWARE_HOOK}:{env['PYTHONPATH']}",
    )
    return True


def attention_compile_command(target: Target, limit: int) -> list[str]:
    module = "experiments.release_serving.compile_attention"
    command = [sys.executable, "-m", module, "--length", str(limit)]
    if target.key in ATTENTION_HEADS:
        command += ["--heads", *map(str, ATTENTION_HEADS[target.key])]
    return command


def compile_attention(target: Target, env: dict, limit: int) -> None:
    """Build the attention kernel for this GPU before the server needs it."""
    log_path = STATE / target.key / "compile_attention.log"
    started = time.perf_counter()
    with log_path.open("w") as log:
        code = subprocess.call(
            attention_compile_command(target, limit),
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if code:
        raise SystemExit(f"attention kernel compile failed ({code}); see {log_path}")
    seconds = time.perf_counter() - started
    print(f"gleipnir_serve_attention_compiled seconds={seconds:.0f}", flush=True)


def prepare(
    target: Target,
    host: str,
    port: int,
    limit: int = CONTEXT_LIMIT,
    prefix_caching: bool = False,
    graphs: bool = False,
    native_tokenizer: bool = False,
    yarn: bool = False,
    scheduler: str | None = "fcfs",
    offload_gib: float | str = 0.0,
) -> tuple[list[str], dict]:
    """The recorded command and environment, plus the image's serving options.

    ``graphs`` and ``native_tokenizer`` are what the image adds since 1.0, and
    ``yarn``, ``scheduler`` and ``offload_gib`` since 1.3 (``scheduler=None``
    picks ``protect`` with prefix caching); without them (the defaults) the
    recorded command is replayed, which the serving experiments rely on.
    """
    scheduler = admission_options(prefix_caching, scheduler, offload_gib)
    ceiling = YARN_CONTEXT if yarn else CONTEXT_LIMIT
    if limit > ceiling:
        raise SystemExit(f"context limit must be at most {ceiling}")
    offload_gib = size_offload(offload_gib)
    from gleipnir.serving.reference import selected_serving_default
    from gleipnir.serving.sources import promote_command
    from gleipnir.serving.stack.environment import candidate_environment
    from gleipnir.serving.stack.source_bindings import restore_diagnostic_sources

    state = STATE / target.key
    state.mkdir(parents=True, exist_ok=True)
    command = json.loads((ROOT / target.server_receipt).read_text())["command"]
    command[0] = sys.executable
    command[command.index("--host") + 1] = host
    command[command.index("--port") + 1] = str(port)
    if command[command.index("--model") + 1] != str(target.merged_path):
        raise ValueError("recorded command and merged artifact disagree")
    # The recorded command names the experiment modules it was validated with;
    # serve it on the promoted gleipnir.serving.stack after verifying sources.
    command = promote_command(ROOT, command)
    if target.key == "27b":
        for relative in SHARED_DIAGNOSTIC_SOURCES:
            shutil.copy2(PRISTINE / relative, ROOT / relative)
    selection, _ = selected_serving_default(
        ROOT, last_query=target.launch == "optimized"
    )
    runtime = {n: importlib.metadata.version(n) for n in selection["runtime"]}
    if runtime != selection["runtime"]:
        raise ValueError("selected serving runtime changed")
    additional = json.loads(command[command.index("--additional-config") + 1])
    restore_diagnostic_sources(
        ROOT,
        additional["serving_condition"],
        ROOT / "results/b200_vllm031/pre_migration_sources.tar.gz",
    )
    parent = json.loads((ROOT / selection["host_parent"]).read_text())
    env = candidate_environment(ROOT)
    env.update(
        GLEIPNIR_GIGATOKEN_RECEIPT=str(state / "frontend.json"),
        VLLM_GDN_DECODE_KERNEL="cuda",
        GLEIPNIR_FLASHINFER_GDN_CP="auto",
        GLEIPNIR_VLLM031_SCHEDULER_BINDING=json.dumps(scheduler_binding(selection)),
    )
    if target.launch == "optimized":
        env["GLEIPNIR_FROST_WRAPPER_VALIDATION"] = parent["host_wrapper"]["validation"]
    else:
        env.pop("GLEIPNIR_FROST_WRAPPER_VALIDATION", None)
        env["GLEIPNIR_BF16_AUDIT"] = str(state / "bf16_audit.json")
    extend_context(command, env, target, limit)
    if prefix_caching:
        enable_prefix_caching(command, target)
    if graphs:
        add_graphs(command, target)
    if native_tokenizer:
        enable_native_tokenizer(env, state)
    if yarn:
        from gleipnir.serving.h100_stack import yarn_command

        command = yarn_command(command, target.merged_path)
    apply_admission(command, env, state, scheduler, offload_gib, B200_SCHEDULER_CLS)
    return command, env


def set_flag(command: list[str], flag: str, value: str) -> None:
    if flag in command:
        command[command.index(flag) + 1] = value
    else:
        command += [flag, value]


CGROUP = Path("/sys/fs/cgroup")


def available_memory(
    meminfo: Path = Path("/proc/meminfo"), cgroup: Path = CGROUP
) -> int:
    """MemAvailable, or less when the container's cgroup limit leaves less.

    A container's /proc/meminfo shows the host, so a Pod given part of a host
    would otherwise size its tier from memory it may not use. Against the
    limit counts the working set (usage minus reclaimable inactive file
    cache, as ``docker stats`` reports), not the weights just read.
    """
    fields = dict(line.split(":", 1) for line in meminfo.read_text().splitlines())
    available = int(fields["MemAvailable"].split()[0]) * 1024
    try:
        limit = (cgroup / "memory.max").read_text().strip()
        current = int((cgroup / "memory.current").read_text())
        stat = dict(
            line.split() for line in (cgroup / "memory.stat").read_text().splitlines()
        )
    except (OSError, ValueError):
        return available
    if limit == "max":
        return available
    working_set = current - int(stat.get("inactive_file", 0))
    return min(available, int(limit) - working_set)


def check_offload_memory(
    gib: float, meminfo: Path = Path("/proc/meminfo"), cgroup: Path = CGROUP
) -> None:
    """Refuse a tier larger than available memory before loading the model."""
    available = available_memory(meminfo, cgroup)
    if available < int(gib * (1 << 30)):
        raise SystemExit(
            f"--kv-offload-gib {gib:g} exceeds the {available / (1 << 30):.1f} GiB "
            "of available host memory"
        )


def auto_offload_gib(
    meminfo: Path = Path("/proc/meminfo"), cgroup: Path = CGROUP
) -> int:
    """Available host memory minus the reserve, whole GiB."""
    available = available_memory(meminfo, cgroup)
    gib = int(available / (1 << 30) - OFFLOAD_RESERVE_GIB)
    note = (
        f"available {available / (1 << 30):.1f} GiB minus a "
        f"{OFFLOAD_RESERVE_GIB:g} GiB reserve"
    )
    if gib < OFFLOAD_MIN_GIB:
        raise SystemExit(
            f"--kv-offload-gib auto found {max(gib, 0)} GiB ({note}); the tier "
            f"needs at least {OFFLOAD_MIN_GIB} GiB, so give the container more "
            "memory or serve without it"
        )
    print(f"gleipnir_serve_offload auto: {gib} GiB ({note})", flush=True)
    return gib


def parse_offload(value: str) -> float | str:
    return value if value == "auto" else float(value)


def admission_options(
    prefix_caching: bool, scheduler: str | None, offload_gib: float | str
) -> str:
    """The scheduler to serve with (None: protect with prefix caching)."""
    if scheduler is None:
        scheduler = "protect" if prefix_caching else "fcfs"
    if scheduler not in SCHEDULERS:
        raise ValueError(f"scheduler must be one of {SCHEDULERS}")
    if (scheduler != "fcfs" or offload_gib) and not prefix_caching:
        raise SystemExit("--scheduler and --kv-offload-gib need --prefix-caching")
    if offload_gib != "auto" and offload_gib < 0:
        raise SystemExit("--kv-offload-gib must be non-negative")
    return scheduler


def size_offload(offload_gib: float | str) -> float:
    """Size `auto` and refuse a tier larger than memory, before loading."""
    if offload_gib == "auto":
        offload_gib = auto_offload_gib()
    if offload_gib:
        check_offload_memory(offload_gib)
    return offload_gib


def apply_admission(
    command: list[str],
    env: dict,
    state: Path,
    scheduler: str,
    offload_gib: float,
    scheduler_cls: str,
) -> None:
    """One request at a time under the admission scheduler, and the host tier."""
    from gleipnir.serving.offload_connector import RECEIPT, connector_config

    if scheduler != "fcfs":
        set_flag(command, "--max-num-seqs", "1")
        set_flag(command, "--scheduler-cls", scheduler_cls)
        env.update(
            GLEIPNIR_SCHEDULER_POLICY=scheduler,
            GLEIPNIR_SCHEDULER_LAMBDA=str(SCHEDULER_LAMBDA),
            GLEIPNIR_SCHEDULER_RECEIPT=str(state / "scheduler.json"),
        )
    if offload_gib:
        config = connector_config(int(offload_gib * (1 << 30)))
        command += ["--kv-transfer-config", json.dumps(config)]
        env[RECEIPT] = str(state / "offload.json")


def h100_environment(state: Path, environ: dict) -> dict:
    """Gigatoken through the tokenizer hook, CUDA 13 for JIT builds, receipts."""
    env = dict(environ)
    paths = [str(TOKENIZER_HOOK)]
    if GIGATOKEN.is_dir():
        paths.append(str(GIGATOKEN))
    paths += [str(ROOT / "src"), str(ROOT)]
    if environ.get("PYTHONPATH"):
        paths.append(environ["PYTHONPATH"])
    env.update(
        PYTHONPATH=":".join(paths),
        GLEIPNIR_TOKENIZER_HOOK="1",
        GLEIPNIR_TOKENIZER_RECEIPT=str(state / "tokenizer.json"),
        GLEIPNIR_GIGATOKEN_RECEIPT=str(state / "frontend.json"),
        GLEIPNIR_H100_RECEIPT=str(state / "h100.json"),
    )
    if (CUDA_13 / "bin/nvcc").is_file():
        env.update(
            CUDA_HOME=str(CUDA_13), PATH=f"{CUDA_13 / 'bin'}:{env.get('PATH', '')}"
        )
    return env


def prepare_h100(
    target: Target,
    host: str,
    port: int,
    limit: int | None = None,
    native_rope: bool = False,
    prefix_caching: bool = False,
    scheduler: str | None = None,
    offload_gib: float | str = 0.0,
    environ: dict | None = None,
) -> tuple[list[str], dict]:
    """The H100 stack's command and environment for a release target."""
    from experiments.release_serving.stock_vllm import serve_command
    from experiments.release_serving.targets import GRAPH_SIZES_4B
    from gleipnir.serving import h100_stack

    scheduler = admission_options(prefix_caching, scheduler, offload_gib)
    ceiling = h100_stack.NATIVE_POSITIONS if native_rope else h100_stack.YARN_POSITIONS
    limit = ceiling if limit is None else limit
    if not 0 < limit <= ceiling:
        raise SystemExit(f"context limit must be in (0, {ceiling}]")
    offload_gib = size_offload(offload_gib)
    state = STATE / target.key
    state.mkdir(parents=True, exist_ok=True)
    model_path = target.merged_path
    stock = serve_command(str(model_path), target.version, port)
    i = stock.index("--revision")
    del stock[i : i + 2]
    stock[0] = sys.executable
    sizes = h100_stack.graph_sizes(target.key, GRAPH_SIZES_4B)
    command = h100_stack.fast_command(target.key, stock, sizes)
    command += ["--host", host]
    if not native_rope:
        command = h100_stack.yarn_command(command, model_path)
    set_flag(command, "--max-model-len", str(limit))
    if target.key in H100_FP8_KV:
        command += ["--kv-cache-dtype", "fp8"]
    env = h100_environment(state, os.environ if environ is None else environ)
    if prefix_caching:
        index = command.index("--no-enable-prefix-caching")
        command[index : index + 1] = PREFIX_CACHE_FLAGS
    apply_admission(command, env, state, scheduler, offload_gib, SCHEDULER_CLS)
    return command, env


def stream(process: subprocess.Popen, log_path: Path) -> None:
    """Copy server output to stdout and the attempt log."""
    with log_path.open("w") as log:
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        sys.stdout.flush()


def wait_ready(process: subprocess.Popen, port: int, timeout: float) -> bool:
    started = time.perf_counter()
    with httpx.Client(trust_env=False, timeout=10) as client:
        while time.perf_counter() - started < timeout:
            if process.poll() is not None:
                return False
            try:
                if client.get(f"http://127.0.0.1:{port}/health").status_code == 200:
                    return True
            except httpx.HTTPError:
                pass
            time.sleep(2)
    raise TimeoutError("server startup exceeded the timeout")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(TARGETS))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--attempts", type=int, default=3)
    parser.add_argument("--startup-timeout", type=float, default=2400)
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=None,
        help=f"default {YARN_CONTEXT} (YaRN), {CONTEXT_LIMIT} with --native-rope; "
        f"B200: {RECORDED_CONTEXT} with --native-rope replays the recorded "
        "command unchanged",
    )
    parser.add_argument(
        "--native-rope",
        action="store_true",
        help="native RoPE (at most 262,144 tokens) instead of YaRN x4",
    )
    parser.add_argument(
        "--scheduler",
        choices=SCHEDULERS,
        default=None,
        help="with --prefix-caching (default there: protect): "
        "calibrated serves one request at a time, cheapest uncached work first "
        "(aged at 500 tokens/s); protect orders as calibrated and keeps waiting "
        "sessions' cached blocks from being evicted first; fcfs keeps vLLM's "
        "arrival order",
    )
    parser.add_argument(
        "--kv-offload-gib",
        type=parse_offload,
        default=0.0,
        help="with --prefix-caching: a host-memory KV tier of this "
        "many GiB (pinned, with huge pages where the host allows; no "
        "--shm-size needed), or auto: available memory minus 30 GiB",
    )
    parser.add_argument(
        "--prefix-caching",
        action="store_true",
        help="opt-in align-mode prefix caching for growing sessions; cached "
        "scores drift from uncached by up to about 0.15, so keep it off for "
        "evaluation",
    )
    parser.add_argument(
        "--recorded-graphs",
        action="store_true",
        help="keep the CUDA graph sizes of the recorded command (4B: up to 256)",
    )
    parser.add_argument(
        "--transformers-tokenizer",
        action="store_true",
        help="tokenize with Transformers, as stock vLLM does, not Gigatoken",
    )
    args = parser.parse_args()
    target = TARGETS[args.model]
    gpu = gpu_name()
    if gpu in H100_GPUS:
        if args.recorded_graphs or args.transformers_tokenizer:
            raise SystemExit("the H100 stack has no recorded-command options")
        if not (GIGATOKEN / "gigatoken").is_dir():
            raise SystemExit(f"the H100 stack tokenizes with Gigatoken at {GIGATOKEN}")
        command, env = prepare_h100(
            target,
            args.host,
            args.port,
            args.max_model_len,
            args.native_rope,
            args.prefix_caching,
            args.scheduler,
            args.kv_offload_gib,
        )
        print(f"gleipnir_serve_gpu {gpu}: H100 stack", flush=True)
        supervise(target, command, env, args)
        return
    ceiling = CONTEXT_LIMIT if args.native_rope else YARN_CONTEXT
    limit = ceiling if args.max_model_len is None else args.max_model_len
    command, env = prepare(
        target,
        args.host,
        args.port,
        limit,
        args.prefix_caching,
        graphs=not args.recorded_graphs,
        native_tokenizer=not args.transformers_tokenizer,
        yarn=not args.native_rope,
        scheduler=args.scheduler,
        offload_gib=args.kv_offload_gib,
    )
    if enable_compatible_gpu(env, gpu):
        print(f"gleipnir_serve_gpu {gpu} served as {VALIDATED_GPU[0]}", flush=True)
        compile_attention(target, env, limit)
    supervise(target, command, env, args)


def supervise(target: Target, command: list[str], env: dict, args) -> None:
    """Start the server, retrying only the known compile race, then wait on it."""
    receipt = STATE / target.key / "command.json"
    receipt.write_text(json.dumps({"command": command}, indent=1) + "\n")
    for attempt in range(1, args.attempts + 1):
        log_path = STATE / target.key / f"server.{attempt}.log"
        print(
            f"gleipnir_serve_start {target.key} attempt={attempt} log={log_path}",
            flush=True,
        )
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
        )
        tee = threading.Thread(target=stream, args=(process, log_path), daemon=True)
        tee.start()
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *_, child=process: child.terminate())
        if wait_ready(process, args.port, args.startup_timeout):
            print(f"gleipnir_serve_ready {target.key} port={args.port}", flush=True)
            code = process.wait()
            tee.join()
            sys.exit(code)
        tee.join()
        tail = log_path.read_text(errors="replace")[-20000:]
        if COMPILE_RACE not in tail or attempt == args.attempts:
            raise SystemExit(f"server exited during startup ({process.returncode})")
        print(f"gleipnir_serve_retry compile race on attempt {attempt}", flush=True)


if __name__ == "__main__":
    main()

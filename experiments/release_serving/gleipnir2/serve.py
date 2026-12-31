"""Serve Gleipnir 2 35B on an H100: the version 2 image's entrypoint.

    python -m experiments.release_serving.gleipnir2.serve [--model-dir DIR]
        [--port 8000] [--prefix-caching] [-- <more vllm serve flags>]

The checkpoint comes from ``--model-dir`` (``GLEIPNIR_MODEL_DIR``) or, if that
directory is empty, from the repository named in ``release.json``. Code and
settings are checked against ``release.json`` before the server starts, the
weights while it loads; a difference stops it. The kernel patches
are applied when the image is built (``Dockerfile``), not here.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RELEASE = Path(__file__).resolve().parent / "release.json"
MODEL_DIR = "/models/gleipnir-2-35b"
SERVED_NAME = "monitor"
# CUDA graphs save up to a third of the time of prompts under about 8K tokens;
# longer ones gain nothing. A prompt is padded up to the next size; none is below
# 256, which every evaluated prompt reaches and each size adds to the startup.
GRAPH_TOKENS = [
    256, *range(320, 513, 64), *range(640, 1025, 128), *range(1280, 8193, 256)
]  # fmt: skip
GRAPHS = {
    "prefill_cudagraph_capture_token_sizes": GRAPH_TOKENS,
    "max_prefill_cudagraph_capture_tokens": GRAPH_TOKENS[-1],
}
# The settings the monitor is evaluated with (docs/findings/serving/
# gleipnir2_h100_serving.md); scoring runs one request at a time.
SERVE_ARGS = [
    "--trust-remote-code",
    "--language-model-only",
    "--dtype", "bfloat16",
    "--generation-config", "vllm",
    "--kv-cache-dtype", "nvfp4",
    "--attention-config.indexer_kv_dtype", "fp8",
    # The n-gram table stays in host memory (19 GiB), which leaves the GPU room for
    # about twice as many cached tokens.
    "--engram-config", '{"cpu_offload": true}',
    "--moe-backend", "deep_gemm",
    "--compilation-config", json.dumps(GRAPHS),
    # vLLM would first compile kernels for batches of 1 to 48 tokens (21 s), for
    # decoding; the few a prompt's last token needs are compiled in the warmup.
    "--kernel-config", '{"enable_cutedsl_warmup": false}',
    "--load-format", "fastsafetensors",  # 11 s for the weights instead of 16
    "--max-num-seqs", "1",
    "--gpu-memory-utilization", "0.9",
    "--seed", "20260830",
]  # fmt: skip
ENVIRONMENT = {
    "GLEIPNIR_CANONICAL_TOPK": "stock",
    "GLEIPNIR_CANONICAL_SETTLE": "split",
    "GLEIPNIR_HC": "fp8up",
    "GLEIPNIR_SCHEDULER_POLICY": "protect",  # read only by SCHEDULER_ARGS' class
    "GLEIPNIR_SCHEDULER_STRETCH": "2",  # read only with SHORT_FIRST_ARGS
    # Copying the loaded server process saves a second import of vLLM (8 s); vLLM
    # starts a fresh one by itself where that is unsafe.
    "VLLM_WORKER_MULTIPROC_METHOD": "fork",
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    "VLLM_NO_USAGE_STATS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "4",
}
VALIDATED_DRIVER = 580
CONTEXT = 1_048_576  # the model's own window
DISK_MARGIN = 20 * 10**9  # freed beyond --kv-offload-reserve-gb each time
DISK_THREADS = 32  # each way, for --kv-offload-dir
STEP_TOKENS = 32768  # longest piece of a prompt computed at once


# With prefix caching: serve waiting requests with the fewest uncached tokens first,
# and keep their cached blocks from being evicted. The class extends vLLM's
# synchronous scheduler.
SCHEDULER_ARGS = [
    "--scheduler-cls", "gleipnir.serving.prefill_scheduler.PrefillScheduler",
    "--no-async-scheduling",
]  # fmt: skip
# `--order short-first`, the default: still one request at a time, but up to
# three long prompts can be paused for shorter ones, and up to four sessions loaded
# back meanwhile.
SHORT_FIRST_ARGS = [
    *SCHEDULER_ARGS,
    "--max-num-seqs", "4",
    "--max-num-active-seqs", "1",
    "--max-num-inflight-kv-loads", "4",
]  # fmt: skip


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    return digest.hexdigest()


def mismatched(folder: Path, expected: dict[str, str]) -> list[str]:
    """Files that are absent or differ from the release, hashed in parallel."""

    def bad(item: tuple[str, str]) -> bool:
        path = folder / item[0]
        return not path.is_file() or file_sha256(path) != item[1]

    with ThreadPoolExecutor(8) as pool:  # hashlib releases the GIL
        flags = list(pool.map(bad, expected.items()))
    return [name for name, flag in zip(expected, flags, strict=True) if flag]


def ensure_model(folder: Path, release: dict) -> dict[str, str]:
    """Download the checkpoint into an empty ``folder`` and check every file but
    the weights, whose code and settings vLLM is about to run. Returns the
    weights' hashes for ``verify_weights``."""
    expected = release["files_sha256"]
    if not any((folder / name).is_file() for name in expected):
        if not release.get("repo"):
            raise SystemExit(f"no checkpoint in {folder}: mount one there")
        from huggingface_hub import snapshot_download

        snapshot_download(
            release["repo"],
            revision=release["revision"],
            local_dir=folder,
            allow_patterns=sorted(expected),
        )
    weights = {k: v for k, v in expected.items() if k.endswith(".safetensors")}
    bad = [name for name in weights if not (folder / name).is_file()]
    bad += mismatched(folder, {k: expected[k] for k in expected.keys() - weights})
    if bad:
        raise SystemExit(f"files in {folder} differ from the release: {bad[:5]}")
    return weights


def verify_weights(folder: Path, weights: dict[str, str], server: int) -> None:
    """Hash the weights while the server loads them; kill it if they differ."""
    try:
        bad = mismatched(folder, weights)
    except OSError as error:
        bad = [str(error)]
    if bad:
        print(f"gleipnir: weights differ from the release: {bad[:5]}", flush=True)
        os.kill(server, signal.SIGKILL)
    else:
        print("gleipnir: checkpoint verified", flush=True)


def check_gpu(query: str, allow_other: bool) -> list[str]:
    """Warnings for ``name, driver`` as nvidia-smi prints them; refuses other GPUs."""
    name, driver = (x.strip() for x in query.strip().splitlines()[0].split(","))
    if "H100" not in name and not allow_other:
        raise SystemExit(f"this image is built for an H100, not {name} (--any-gpu)")
    warnings = [] if "H100" in name else [f"{name}: untested, only the H100 is"]
    if int(driver.split(".")[0]) < VALIDATED_DRIVER:
        warnings.append(f"driver {driver} is older than {VALIDATED_DRIVER}")
    return warnings


def check_shm(offload_gib: int, free_bytes: int) -> None:
    """vLLM keeps the offloaded cache in /dev/shm, 64 MB in Docker by default."""
    if offload_gib * (1 << 30) > free_bytes:
        raise SystemExit(
            f"--kv-offload-gib {offload_gib} needs that much /dev/shm, which has "
            f"{free_bytes >> 30} GiB: docker run --shm-size {offload_gib + 16}g"
        )


def disk_tier(args: argparse.Namespace) -> dict:
    """A file tier: the host tier's blocks are also written to a folder."""
    tier = {"type": "SsdTier", "module_path": "gleipnir.serving.ssd_tier"}
    tier |= {"root_dir": str(args.kv_offload_dir)}
    tier |= {"n_read_threads": DISK_THREADS, "n_write_threads": DISK_THREADS}
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "spec_name": "TieringOffloadingSpec",
            "secondary_tiers": [tier],
        },
    }


def trim_files(folder: Path, reserve: int, margin: int) -> int:
    """Delete the least recently used cache files once less than ``reserve`` bytes
    of the disk are free, until ``margin`` more are. vLLM recomputes what is gone."""
    if shutil.disk_usage(folder).free >= reserve:
        return 0
    files = []
    for path in folder.rglob("*.bin"):
        with contextlib.suppress(FileNotFoundError):
            stat = path.stat()
            files.append((stat.st_mtime, str(path), stat.st_size))
    need = reserve + margin - shutil.disk_usage(folder).free
    deleted = 0
    for _, name, size in sorted(files):
        if need <= 0:
            break
        Path(name).unlink(missing_ok=True)
        need -= size
        deleted += 1
    return deleted


def keep_disk_free(folder: Path, reserve: int, server: int) -> None:
    """Trim every few seconds for as long as the server runs."""
    while os.getppid() == server:
        try:
            if deleted := trim_files(folder, reserve, DISK_MARGIN):
                print(f"gleipnir: deleted {deleted} old cache files", flush=True)
        except OSError as error:
            print(f"gleipnir warning: cache cleanup: {error}", flush=True)
        time.sleep(5)


def serve_args(args: argparse.Namespace) -> list[str]:
    tokens = str(args.max_model_len)
    caching = ["--no-enable-prefix-caching"]
    if args.prefix_caching:
        caching = ["--enable-prefix-caching"]
        orders = {
            "protect": SCHEDULER_ARGS,
            "short-first": SHORT_FIRST_ARGS,
            "fcfs": [],
        }
        caching += orders[args.order]
        if args.kv_offload_gib:
            caching += ["--kv-offloading-size", str(args.kv_offload_gib)]
        if args.kv_offload_dir:
            caching += ["--kv-transfer-config", json.dumps(disk_tier(args))]
    return [
        str(args.model_dir),
        *SERVE_ARGS,
        "--served-model-name", SERVED_NAME,
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", tokens,
        "--max-num-batched-tokens", str(args.max_batched_tokens),
        *caching,
        *args.extra,
    ]  # fmt: skip


def parse(argv: list[str]) -> argparse.Namespace:
    argv, extra = (
        (argv[: argv.index("--")], argv[argv.index("--") + 1 :])
        if "--" in argv
        else (argv, [])
    )
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    default = os.environ.get("GLEIPNIR_MODEL_DIR", MODEL_DIR)
    parser.add_argument("--model-dir", type=Path, default=Path(default))
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=CONTEXT)
    parser.add_argument(
        "--max-batched-tokens",
        type=int,
        default=STEP_TOKENS,
        help="longest piece of a prompt computed in one step",
    )
    parser.add_argument("--prefix-caching", action="store_true")
    parser.add_argument(
        "--order",
        choices=("protect", "short-first", "fcfs"),
        default="short-first",
        help="with --prefix-caching: short work first, pausing long prompts for it; "
        "protect: cached requests first, no pauses; fcfs: arrival order",
    )
    parser.add_argument(
        "--kv-offload-gib",
        type=int,
        default=0,
        help="with --prefix-caching: host memory for sessions evicted from the GPU",
    )
    parser.add_argument(
        "--kv-offload-dir",
        type=Path,
        help="with --kv-offload-gib: folder on a fast SSD that keeps sessions "
        "evicted from host memory",
    )
    parser.add_argument(
        "--kv-offload-reserve-gb",
        type=int,
        default=100,
        help="disk space --kv-offload-dir leaves free by deleting its oldest files",
    )
    parser.add_argument("--any-gpu", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args(argv)
    if args.kv_offload_gib and not args.prefix_caching:
        parser.error("--kv-offload-gib needs --prefix-caching")
    if args.kv_offload_dir and not args.kv_offload_gib:
        parser.error("--kv-offload-dir needs --kv-offload-gib")
    args.extra = extra
    return args


def main() -> None:
    args = parse(sys.argv[1:])
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    for warning in check_gpu(query.stdout, args.any_gpu):
        print(f"gleipnir warning: {warning}", flush=True)
    check_shm(args.kv_offload_gib, shutil.disk_usage("/dev/shm").free)
    if not args.skip_verify:
        weights = ensure_model(args.model_dir, json.loads(RELEASE.read_text()))
        server = os.getpid()  # stays the same through execve
        if os.fork() == 0:
            verify_weights(args.model_dir, weights, server)
            os._exit(0)
    if args.kv_offload_dir:
        args.kv_offload_dir.mkdir(parents=True, exist_ok=True)
        server = os.getpid()
        if os.fork() == 0:
            reserve = args.kv_offload_reserve_gb * 10**9
            keep_disk_free(args.kv_offload_dir, reserve, server)
            os._exit(0)
    command = [sys.executable, "-m", "gleipnir.serving.gleipnir2_server"]
    command += serve_args(args)
    print("gleipnir:", " ".join(command), flush=True)
    os.execve(sys.executable, command, {**ENVIRONMENT, **os.environ})


if __name__ == "__main__":
    main()

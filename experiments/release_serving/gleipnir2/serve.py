"""Serve Gleipnir 2 35B: the version 2 image's entrypoint.

    python -m experiments.release_serving.gleipnir2.serve [--model-dir DIR]
        [--port 8000] [--prefix-caching] [-- <more vllm serve flags>]

The GPU decides the stack (``stacks.py``): H100 and H200 serve the FP8 checkpoint,
B200 and B300 the NVFP4 one. The checkpoint comes from ``--model-dir``
(``GLEIPNIR_MODEL_DIR``) or, if that directory is empty, from the repository named
for the stack in ``release.json``. Code and
settings are checked against ``release.json`` before the server starts, the
weights while it loads; a difference stops it. The patched vLLM of each stack is
made when the image is built (``vllm_trees.py``); this only picks one.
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

from experiments.release_serving.gleipnir2.stacks import (
    STACKS,
    Stack,
    stack_for,
    weights_format,
)

RELEASE = Path(__file__).resolve().parent / "release.json"
MODEL_DIR = "/models/gleipnir-2-35b"
TREES = "/opt/gleipnir/vllm"  # vllm_trees.py's output in the image
SERVED_NAME = "monitor"
# What both stacks share; scoring runs one request at a time.
SERVE_ARGS = [
    "--trust-remote-code",
    "--language-model-only",
    "--dtype", "bfloat16",
    "--generation-config", "vllm",
    "--kv-cache-dtype", "nvfp4",
    "--attention-config.indexer_kv_dtype", "fp8",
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
HELP = """Serve Gleipnir 2 35B, an AI control monitor, on one H100, H200, B200 or B300.

  docker run --gpus all --shm-size 16g -p 8000:8000 \\
    -v "$HOME/gleipnir-2-35b:/models/gleipnir-2-35b" \\
    ghcr.io/jazhyc/gleipnir-serve:2.0 [options] [-- vllm serve options]

Docker's own options, before the image name:
  --gpus all            give the container the GPU
  --shm-size 16g        shared memory, which the server's processes use to pass data to
                        each other; a limit, not a reservation (Docker's default is
                        64 MB). With --kv-offload-dir it also holds the host-memory
                        cache: use the --kv-offload-gib size + 16
  -p 8000:8000          make the server reachable on port 8000 of this machine
  -v FOLDER:/models/gleipnir-2-35b
                        keep the checkpoint in FOLDER, so only the first start
                        downloads it (59 GB on an H100 or H200, 35 GB on a B200
                        or B300)
  -e PUBLIC_KEY="..."   also start SSH, for this public key
"""
VALIDATED_DRIVER = 580
CONTEXT = 1_048_576  # the model's own window
DISK_MARGIN = 20 * 10**9  # freed beyond --kv-offload-reserve-gb each time
DISK_THREADS = 32  # each way, for --kv-offload-dir
HOST_RESERVE_GIB = 30  # host memory the automatic cache leaves, beyond the table
HOST_MIN_GIB = 8  # a smaller automatic cache is not worth having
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
    if not expected:
        raise SystemExit("this GPU's checkpoint is not released yet (--skip-verify)")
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


def check_gpu(query: str, forced: str | None = None) -> tuple[Stack, list[str]]:
    """The stack for ``name, driver`` as nvidia-smi prints them, with warnings.
    ``forced`` names a stack for a GPU that has none."""
    name, driver = (x.strip() for x in query.strip().splitlines()[0].split(","))
    stack, warnings = stack_for(name), []
    if stack is None:
        stack = next((s for s in STACKS if s.name == forced), None)
        if stack is None:
            known = ", ".join(gpu for s in STACKS for gpu in s.gpus)
            raise SystemExit(f"this image serves on {known}, not on {name} (--stack)")
        warnings.append(f"{name} is untested; using the {stack.name} stack")
    elif forced not in (None, stack.name):
        raise SystemExit(f"{name} runs the {stack.name} stack, not {forced}")
    if int(driver.split(".")[0]) < VALIDATED_DRIVER:
        warnings.append(f"driver {driver} is older than {VALIDATED_DRIVER}")
    return stack, warnings


def check_weights(folder: Path, stack: Stack) -> None:
    """Refuse a checkpoint quantized for the other GPU family."""
    path = folder / "config.json"
    if not path.is_file():
        return  # an empty folder is filled by ensure_model
    found = weights_format(json.loads(path.read_text()))
    if found != stack.weights:
        raise SystemExit(
            f"{' and '.join(stack.gpus)} need the {stack.weights} checkpoint; "
            f"{folder} holds {found} weights"
        )


def environment(stack: Stack, given: dict[str, str]) -> dict[str, str]:
    """The server's environment: its patched vLLM first on the path; variables that
    are already set win."""
    tree = Path(given.get("GLEIPNIR_VLLM_TREES", TREES)) / stack.name
    if not (tree / "vllm/__init__.py").is_file():
        raise SystemExit(f"no patched vLLM in {tree} (vllm_trees.py builds it)")
    path = [str(tree), *filter(None, [given.get("PYTHONPATH")])]
    env = {
        **ENVIRONMENT,
        **stack.environment,
        **given,
        "PYTHONPATH": os.pathsep.join(path),
    }
    if root := given.get("VLLM_CACHE_ROOT"):
        # vLLM's saved model description names the model but not its code, which
        # differs between the stacks; without a match it takes 10 s to remake.
        env["VLLM_CACHE_ROOT"] = f"{root}/{stack.name}"
    return env


def container_memory(cgroup: Path) -> int | None:
    """Bytes left under the container's memory limit, or None without one. The
    page cache, such as the checkpoint just read, counts as free."""
    v1 = cgroup / "memory"
    for folder, limit, used, cache in (
        (cgroup, "memory.max", "memory.current", "inactive_file"),
        (v1, "memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file"),
    ):
        try:
            limit_bytes = int((folder / limit).read_text())  # "max" is no number
            used_bytes = int((folder / used).read_text())
            lines = (folder / "memory.stat").read_text().splitlines()
        except (OSError, ValueError):
            continue
        stat = dict(line.split() for line in lines)
        return limit_bytes - used_bytes + int(stat.get(cache, 0))
    return None


def available_memory(
    meminfo: Path = Path("/proc/meminfo"), cgroup: Path = Path("/sys/fs/cgroup")
) -> int:
    """Host memory this container may still use; its /proc/meminfo is the host's."""
    fields = dict(line.split(":", 1) for line in meminfo.read_text().splitlines())
    available = int(fields["MemAvailable"].split()[0]) * 1024
    limited = container_memory(cgroup)
    return available if limited is None else min(available, limited)


def size_host_cache(wanted: int | str, stack: Stack, available: int) -> int:
    """GiB of host memory for the cache. ``auto`` takes what is available minus the
    server's own needs, or nothing if that is too little; a fixed size must fit."""
    free = available / (1 << 30)
    if wanted != "auto":
        if wanted > free:
            raise SystemExit(
                f"--kv-offload-gib {wanted} exceeds the {free:.0f} GiB of host "
                "memory available"
            )
        return int(wanted)
    reserve = HOST_RESERVE_GIB + stack.host_table_gib
    size = int(free - reserve)
    note = f"{free:.0f} GiB available, {reserve} kept for the server"
    if size < HOST_MIN_GIB:
        print(f"gleipnir warning: no host-memory cache: {note}", flush=True)
        return 0
    print(f"gleipnir: host-memory cache of {size} GiB ({note})", flush=True)
    return size


def check_shm(offload_gib: int, free_bytes: int) -> None:
    """With an SSD folder vLLM keeps the host cache in /dev/shm, 64 MB in Docker by
    default."""
    if offload_gib * (1 << 30) > free_bytes:
        raise SystemExit(
            f"--kv-offload-dir needs the {offload_gib} GiB of --kv-offload-gib in "
            f"/dev/shm, which has {free_bytes >> 30} GiB: "
            f"docker run --shm-size {offload_gib + 16}g"
        )


def host_tier(gib: int) -> dict:
    """What --kv-offloading-size would set, in ordinary memory (host_tier.py)."""
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": gib << 30,
            "spec_name": "HostTierSpec",
            "spec_module_path": "gleipnir.serving.host_tier",
        },
    }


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


def serve_args(args: argparse.Namespace, stack: Stack) -> list[str]:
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
        if args.kv_offload_dir:
            caching += ["--kv-offloading-size", str(args.kv_offload_gib)]
            caching += ["--kv-transfer-config", json.dumps(disk_tier(args))]
        elif args.kv_offload_gib:
            config = host_tier(args.kv_offload_gib)
            caching += ["--kv-transfer-config", json.dumps(config)]
    return [
        str(args.model_dir),
        *SERVE_ARGS,
        *stack.args,
        "--compilation-config", json.dumps(stack.graphs),
        "--served-model-name", SERVED_NAME,
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", tokens,
        "--max-num-batched-tokens", str(args.max_batched_tokens),
        *caching,
        *args.extra,
    ]  # fmt: skip


def offload_size(value: str) -> int | str:
    if value == "auto":
        return value
    if (size := int(value)) < 0:
        raise ValueError(value)
    return size


def parse(argv: list[str]) -> argparse.Namespace:
    argv, extra = (
        (argv[: argv.index("--")], argv[argv.index("--") + 1 :])
        if "--" in argv
        else (argv, [])
    )
    parser = argparse.ArgumentParser(
        prog="gleipnir-serve",
        usage="%(prog)s [options] [-- vllm serve options]",
        description=HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    default = os.environ.get("GLEIPNIR_MODEL_DIR", MODEL_DIR)
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path(default),
        help="checkpoint folder inside the container, filled by a download if empty "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="address to listen on (default: %(default)s, every interface)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="port inside the container (default: %(default)s)",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=CONTEXT,
        help="longest prompt accepted, in tokens (default: %(default)s, the model's "
        "limit)",
    )
    parser.add_argument(
        "--max-batched-tokens",
        type=int,
        default=STEP_TOKENS,
        help="longest piece of a prompt computed in one step, in tokens "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--prefix-caching",
        action="store_true",
        help="keep scored prompts cached, so a growing session is scored again by "
        "reading only its new text; for monitoring agents while they work",
    )
    parser.add_argument(
        "--order",
        choices=("protect", "short-first", "fcfs"),
        default="short-first",
        help="with --prefix-caching, which waiting request goes next. short-first "
        "(default): least new text first, pausing long prompts for it; protect: least "
        "new text first, no pauses; fcfs: arrival order",
    )
    parser.add_argument(
        "--kv-offload-gib",
        type=offload_size,
        metavar="GIB",
        help="with --prefix-caching, host memory (RAM) for sessions that no longer "
        "fit on the GPU, in GiB. auto (default): all that is free, minus what the "
        "server needs; 0: none",
    )
    parser.add_argument(
        "--kv-offload-dir",
        type=Path,
        metavar="FOLDER",
        help="also keep sessions on a fast SSD, for when host memory is full: a "
        "mounted folder (-v /ssd/kv:/kv, then --kv-offload-dir /kv). Needs a number "
        "for --kv-offload-gib, and a --shm-size 16 GiB larger than it",
    )
    parser.add_argument(
        "--kv-offload-reserve-gb",
        type=int,
        default=100,
        metavar="GB",
        help="with --kv-offload-dir, disk space to leave free by deleting the least "
        "recently used sessions (default: %(default)s)",
    )
    parser.add_argument(
        "--stack",
        choices=[s.name for s in STACKS],
        help="use these settings on a GPU other than the four tested ones",
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="start without checking the checkpoint's files or downloading them",
    )
    args = parser.parse_args(argv)
    if args.kv_offload_gib and not args.prefix_caching:
        parser.error("--kv-offload-gib needs --prefix-caching")
    if args.kv_offload_dir and args.kv_offload_gib in (None, 0, "auto"):
        parser.error("--kv-offload-dir needs a size for --kv-offload-gib")
    if args.kv_offload_gib is None:
        args.kv_offload_gib = "auto" if args.prefix_caching else 0
    args.extra = extra
    return args


def main() -> None:
    args = parse(sys.argv[1:])
    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    )  # fmt: skip
    stack, warnings = check_gpu(query.stdout, args.stack)
    env = environment(stack, dict(os.environ))
    for warning in warnings:
        print(f"gleipnir warning: {warning}", flush=True)
    if args.kv_offload_gib:
        size = size_host_cache(args.kv_offload_gib, stack, available_memory())
        args.kv_offload_gib = size
    if args.kv_offload_dir:
        check_shm(args.kv_offload_gib, shutil.disk_usage("/dev/shm").free)
    check_weights(args.model_dir, stack)
    if not args.skip_verify:
        release = json.loads(RELEASE.read_text())[stack.name]
        weights = ensure_model(args.model_dir, release)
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
    command += serve_args(args, stack)
    print("gleipnir:", " ".join(command), flush=True)
    os.execve(sys.executable, command, env)


if __name__ == "__main__":
    main()

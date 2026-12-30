"""Serve Gleipnir 2 35B on an H100: the version 2 image's entrypoint.

    python -m experiments.release_serving.gleipnir2.serve [--model-dir DIR]
        [--port 8000] [--prefix-caching] [-- <more vllm serve flags>]

The checkpoint comes from ``--model-dir`` (``GLEIPNIR_MODEL_DIR``) or, if that
directory is empty, from the repository named in ``release.json``. Every file is
checked against ``release.json`` before the server starts. The kernel patches
are applied when the image is built (``Dockerfile``), not here.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

RELEASE = Path(__file__).resolve().parent / "release.json"
MODEL_DIR = "/models/gleipnir-2-35b"
SERVED_NAME = "monitor"
# CUDA graphs save up to a third of the time of prompts under about 8K tokens;
# longer ones gain nothing. A prompt is padded up to the next size.
GRAPH_TOKENS = [
    1, 2, 4, *range(8, 65, 8), *range(80, 129, 16), *range(160, 257, 32),
    *range(320, 513, 64), *range(640, 1025, 128), *range(1280, 8193, 256),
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
    "--engram-config", '{"cpu_offload": false}',
    "--moe-backend", "deep_gemm",
    "--compilation-config", json.dumps(GRAPHS),
    "--max-num-seqs", "1",
    "--gpu-memory-utilization", "0.9",
    "--seed", "20260830",
]  # fmt: skip
ENVIRONMENT = {
    "GLEIPNIR_CANONICAL_TOPK": "stock",
    "GLEIPNIR_CANONICAL_SETTLE": "split",
    "GLEIPNIR_HC": "fp8up",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    "VLLM_ENGINE_READY_TIMEOUT_S": "3600",
    "VLLM_NO_USAGE_STATS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "4",
}
VALIDATED_DRIVER = 580
VALIDATED_CONTEXT = 32768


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


def ensure_model(folder: Path, release: dict) -> None:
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
    if bad := mismatched(folder, expected):
        raise SystemExit(f"files in {folder} differ from the release: {bad[:5]}")


def check_gpu(query: str, allow_other: bool) -> list[str]:
    """Warnings for ``name, driver`` as nvidia-smi prints them; refuses other GPUs."""
    name, driver = (x.strip() for x in query.strip().splitlines()[0].split(","))
    if "H100" not in name and not allow_other:
        raise SystemExit(f"this image is built for an H100, not {name} (--any-gpu)")
    warnings = [] if "H100" in name else [f"{name}: untested, only the H100 is"]
    if int(driver.split(".")[0]) < VALIDATED_DRIVER:
        warnings.append(f"driver {driver} is older than {VALIDATED_DRIVER}")
    return warnings


def serve_args(args: argparse.Namespace) -> list[str]:
    tokens = str(args.max_model_len)
    caching = (
        "--enable-prefix-caching"
        if args.prefix_caching
        else "--no-enable-prefix-caching"
    )
    return [
        str(args.model_dir),
        *SERVE_ARGS,
        "--served-model-name", SERVED_NAME,
        "--host", args.host,
        "--port", str(args.port),
        "--max-model-len", tokens,
        "--max-num-batched-tokens", str(args.max_batched_tokens),
        caching,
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
    parser.add_argument("--max-model-len", type=int, default=VALIDATED_CONTEXT)
    parser.add_argument(
        "--max-batched-tokens",
        type=int,
        default=VALIDATED_CONTEXT,
        help="longest piece of a prompt computed in one step",
    )
    parser.add_argument("--prefix-caching", action="store_true")
    parser.add_argument("--any-gpu", action="store_true")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args(argv)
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
    if not args.skip_verify:
        ensure_model(args.model_dir, json.loads(RELEASE.read_text()))
        print("gleipnir: checkpoint verified", flush=True)
    command = [sys.executable, "-m", "gleipnir.serving.gleipnir2_server"]
    command += serve_args(args)
    print("gleipnir:", " ".join(command), flush=True)
    os.execve(sys.executable, command, {**ENVIRONMENT, **os.environ})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Qwen4-35B-A3B on the 96 agent trajectories of the serving benchmark: the
protocol of `experiments/evaluation/inkling_ood/agent_bench.py` (closed loop, 8
then 1 concurrent requests, three passes each after one warmup pass).
``--long`` times single prompts of 32K to 1M tokens instead, built by joining
the same trajectories' ids.

Requests carry reference-tokenizer ids over localhost HTTP to a stock
`vllm serve`, so latency includes HTTP, queueing and inference but not
tokenization, which is timed separately. ``--text`` sends the Qwen 4-rendered
prompt text instead, so latency also covers server-side tokenization, as an
interactive client would see it; a first pass checks that the server's ids
equal the reference tokenizer's for every row. Scores are timing payloads."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from experiments.evaluation.qwen4_ood.interface import (
    CHECKPOINTS,
    MODEL_ID,
    RECIPE_CACHE,
    load_reference_tokenizer,
    render_ids,
    render_text,
    tokenizer_snapshot,
)
from gleipnir.serving.agent_benchmark import agent_only
from gleipnir.serving.benchmark import measurement_summary

DATA = Path("data/b200_inference_benchmark")
QWEN_HEAD = "<|im_start|>user\n"
QWEN_TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nPrediction:"
LEVELS = (8, 1)  # the report's levels; warmup at 8
REPEATS = 3
LONG_TOKENS = (32_768, 131_072, 262_144, 524_288, 1_048_000)
LONG_MAX_MODEL_LEN = 1_048_576
# Gleipnir 1's single-request length sweep
# (experiments/serving/serving_concurrency/lengths.py): its synthetic text at
# powers of two, 5 timed repeats below 131,072 tokens and 3 from there, after
# one warmup each; the top point leaves the decision token one position.
SWEEP_TOKENS = (*(2**i for i in range(8, 20)), LONG_MAX_MODEL_LEN - 1)
PORT = 8010
SERVER_ARGS = [
    "--served-model-name", "qwen4",
    "--trust-remote-code",
    "--language-model-only",
    "--dtype", "bfloat16",
    "--max-model-len", "32768",
    "--generation-config", "vllm",
    "--max-num-seqs", "128",
    "--max-num-batched-tokens", "32768",
    "--no-enable-prefix-caching",
    "--seed", "20260830",
    "--host", "127.0.0.1",
    "--port", str(PORT),
]  # fmt: skip
CACHE_FLAGS = {
    "bf16": [],
    "fp8": [
        "--kv-cache-dtype", "fp8",
        "--attention-config.indexer_kv_dtype", "fp8",
    ],
    "nvfp4": [
        "--kv-cache-dtype", RECIPE_CACHE["kv_cache_dtype"],
        "--attention-config.indexer_kv_dtype",
        RECIPE_CACHE["attention_config"]["indexer_kv_dtype"],
    ],
}  # fmt: skip


def server_args(cache: str, long: bool) -> list[str]:
    args = SERVER_ARGS + CACHE_FLAGS[cache]
    if long:
        args[args.index("--max-model-len") + 1] = str(LONG_MAX_MODEL_LEN)
    return args


def long_rows(rows: list[dict]) -> list[dict]:
    """One prompt per length; each starts at another trajectory."""
    out = []
    for offset, tokens in enumerate(LONG_TOKENS):
        ids: list[int] = []
        index = offset
        while len(ids) < tokens:
            ids += rows[index % len(rows)]["prompt"]
            index += 1
        out.append(
            {"id": f"long{tokens}", "prompt": ids[:tokens], "prompt_tokens": tokens}
        )
    return out


def user_text(prompt: str) -> str:
    if not (prompt.startswith(QWEN_HEAD) and prompt.endswith(QWEN_TAIL)):
        raise ValueError("benchmark prompt is not in the frozen Qwen wrapper")
    return prompt[len(QWEN_HEAD) : -len(QWEN_TAIL)]


def agent_rows(tokenizer) -> list[dict]:
    manifest = json.loads((DATA / "manifest.json").read_text())
    path = DATA / "full.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["files"]["full"]:
        raise ValueError("frozen workload drift")
    rows = []
    for row in agent_only(json.loads(path.read_text())):
        text = user_text(row["prompt"])
        before = time.perf_counter()
        ids = render_ids(tokenizer, text)
        rows.append(
            {
                "id": row["id"],
                "prompt": ids,
                # The Qwen 4 rendering, as a client would send it (the file's
                # text is the Qwen 3.5 wrapper the ids are built from).
                "text": render_text(tokenizer, text),
                "prompt_tokens": len(ids),
                "tokenize_seconds": time.perf_counter() - before,
                "qwen_prompt_tokens": row["prompt_tokens"],
            }
        )
    if len(rows) != 96:
        raise ValueError("expected the 96 agent trajectories")
    return rows


async def check_text_ids(rows: list[dict], token_ids: list[int]) -> None:
    """The server tokenizes each prompt text to exactly the reference ids."""
    import httpx

    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{PORT}", trust_env=False, timeout=1800
    ) as client:
        for row in rows:
            response = await client.post(
                "/v1/completions",
                json={
                    "model": "qwen4",
                    "prompt": row["text"],
                    "max_tokens": 1,
                    "temperature": 0,
                    "allowed_token_ids": token_ids,
                    "return_token_ids": True,
                },
            )
            response.raise_for_status()
            if response.json()["choices"][0]["prompt_token_ids"] != row["prompt"]:
                raise ValueError(f"server tokenization differs: {row['id']}")


async def trial(
    rows: list[dict], concurrency: int, token_ids: list[int], text: bool = False
):
    import httpx

    semaphore = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{PORT}",
        trust_env=False,
        timeout=1800,
        limits=httpx.Limits(max_connections=256, max_keepalive_connections=128),
    ) as client:

        async def one(row):
            async with semaphore:
                before = time.perf_counter()
                response = await client.post(
                    "/v1/completions",
                    json={
                        "model": "qwen4",
                        "prompt": row["text"] if text else row["prompt"],
                        "max_tokens": 1,
                        "temperature": 0,
                        "logprobs": 2,
                        "allowed_token_ids": token_ids,
                    },
                )
                response.raise_for_status()
                elapsed = time.perf_counter() - before
                body = response.json()
                if body["usage"]["prompt_tokens"] != row["prompt_tokens"]:
                    raise ValueError("endpoint token count differs")
                return {
                    "id": row["id"],
                    "prompt_tokens": row["prompt_tokens"],
                    "latency_seconds": elapsed,
                    "text": body["choices"][0]["text"],
                }

        before = time.perf_counter()
        values = await asyncio.gather(*(one(row) for row in rows))
        return values, time.perf_counter() - before


async def measure(
    out: Path,
    rows: list[dict],
    token_ids: list[int],
    levels: tuple[int, ...] = LEVELS,
    text: bool = False,
) -> dict:
    if text:
        await check_text_ids(rows, token_ids)
    await trial(rows, levels[0], token_ids, text)  # excluded warmup pass
    summary = {}
    for concurrency in levels:
        passes = []
        for repeat in range(REPEATS):
            values, seconds = await trial(rows, concurrency, token_ids, text)
            (out / f"full_c{concurrency}_repeat{repeat}.json").write_text(
                json.dumps({"rows": values, "seconds": seconds}) + "\n"
            )
            passes.append(measurement_summary(values, seconds))
            print(
                f"c{concurrency} repeat {repeat}: "
                f"{passes[-1]['prompt_tokens_per_second']:.0f} prompt tok/s, "
                f"p50 {1000 * passes[-1]['latency']['p50_seconds']:.1f} ms",
                flush=True,
            )
        summary[f"c{concurrency}"] = {
            "prompt_tokens_per_second": statistics.median(
                p["prompt_tokens_per_second"] for p in passes
            ),
            "requests_per_second": statistics.median(
                p["requests_per_second"] for p in passes
            ),
            "p50_ms": 1000
            * statistics.median(p["latency"]["p50_seconds"] for p in passes),
            "p95_ms": 1000
            * statistics.median(p["latency"]["p95_seconds"] for p in passes),
        }
    return summary


def sweep_rows(tokenizer, longest: int = LONG_MAX_MODEL_LEN) -> list[dict]:
    """Gleipnir 1's synthetic plain text at SWEEP_TOKENS, as built by
    `synthetic()` in experiments/serving/b200_long_context/run.py (copied, not
    imported: that module loads three other experiments), with Qwen 4's
    tiktoken encoding; the server's token count checks each length."""
    encode, decode = tokenizer.model.encode, tokenizer.model.decode
    body = "".join(
        f"Benchmark record {i}: amber cedar river glass, a neutral observation.\n"
        for i in range(256)
    )
    out = []
    for length in (n for n in SWEEP_TOKENS if n <= longest):
        text = body * (length // 1024 + 2)
        for _ in range(8):
            ids = encode(text)
            if len(ids) == length:
                break
            text = decode(ids[:length])
        if len(encode(text)) != length:
            raise ValueError("synthetic prompt length did not round-trip")
        out.append(
            {"id": f"synthetic{length}", "text": text, "prompt": None}
            | {"prompt_tokens": length}
        )
    return out


async def measure_sweep(out: Path, rows: list[dict], token_ids: list[int]) -> dict:
    """Median single-request latency per length, text requests."""
    summary = {}
    measurements = []
    for row in rows:
        await trial([row], 1, token_ids, text=True)
        timed = 5 if row["prompt_tokens"] < 131_072 else 3
        latencies = [
            (await trial([row], 1, token_ids, text=True))[0][0]["latency_seconds"]
            for _ in range(timed)
        ]
        measurements.append(
            {"prompt_tokens": row["prompt_tokens"], "latency_seconds": latencies}
        )
        (out / "lengths.json").write_text(
            json.dumps({"measurements": measurements}) + "\n"
        )
        median = statistics.median(latencies)
        summary[str(row["prompt_tokens"])] = {
            "median_seconds": median,
            "prompt_tokens_per_second": row["prompt_tokens"] / median,
        }
        print(f"{row['prompt_tokens']} tokens: {1000 * median:.1f} ms", flush=True)
    return summary


async def measure_long(out: Path, rows: list[dict], token_ids: list[int]) -> dict:
    """Median latency per length over three passes, after one warmup pass."""
    prompts = long_rows(rows)
    await trial(prompts, 1, token_ids)
    seconds: dict[int, list[float]] = {tokens: [] for tokens in LONG_TOKENS}
    for repeat in range(REPEATS):
        values, _ = await trial(prompts, 1, token_ids)
        for value in values:
            seconds[value["prompt_tokens"]].append(value["latency_seconds"])
        print(f"long repeat {repeat}: {seconds}", flush=True)
    (out / "long_latencies.json").write_text(json.dumps(seconds) + "\n")
    return {
        str(tokens): {
            "median_seconds": statistics.median(values),
            "prompt_tokens_per_second": tokens / statistics.median(values),
        }
        for tokens, values in seconds.items()
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=sorted(CHECKPOINTS), default=MODEL_ID)
    parser.add_argument(
        "--model-dir",
        type=Path,
        help="a local checkpoint (a merged monitor or an export) instead of --model",
    )
    parser.add_argument("--cache", choices=sorted(CACHE_FLAGS), default="bf16")
    parser.add_argument("--long", action="store_true")
    parser.add_argument(
        "--sweep", action="store_true", help="Gleipnir 1's length sweep, 256 to 1M"
    )
    parser.add_argument(
        "--sweep-max", type=int, default=LONG_MAX_MODEL_LEN, help="longest length"
    )
    parser.add_argument(
        "--text", action="store_true", help="send prompt text; the server tokenizes"
    )
    parser.add_argument(
        "--engram-config",
        help="JSON passed to vllm serve --engram-config (e.g. the PLE table's place)",
    )
    parser.add_argument("--moe-backend", help="passed to vllm serve --moe-backend")
    parser.add_argument(
        "--compilation-config", help="JSON passed to vllm serve --compilation-config"
    )
    parser.add_argument(
        "--kernel-config", help="JSON passed to vllm serve --kernel-config"
    )
    parser.add_argument(
        "--single",
        action="store_true",
        help="one request at a time only (warmup included), no 8-concurrent passes",
    )
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    import httpx
    from huggingface_hub import snapshot_download

    if args.model_dir is not None:
        revision, snapshot = None, str(args.model_dir.resolve())
        tokenizer = load_reference_tokenizer(args.model_dir)
    else:
        revision = CHECKPOINTS[args.model][0]
        snapshot = snapshot_download(args.model, revision=revision)
        tokenizer = load_reference_tokenizer(Path(tokenizer_snapshot(args.model)))
    token_ids = [tokenizer.tokenize_segment(v)[0] for v in ("0", "1")]
    rows = agent_rows(tokenizer)
    command = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve", snapshot,
        *server_args(args.cache, args.long or args.sweep),
    ]  # fmt: skip
    if args.engram_config:
        command += ["--engram-config", args.engram_config]
    if args.moe_backend:
        command += ["--moe-backend", args.moe_backend]
    if args.compilation_config:
        command += ["--compilation-config", args.compilation_config]
    if args.kernel_config:
        command += ["--kernel-config", args.kernel_config]
    log = (args.output / "server.log").open("w")
    started = time.time()
    server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
    try:
        while True:
            if server.poll() is not None:
                raise RuntimeError("vLLM server exited during startup")
            try:
                if httpx.get(f"http://127.0.0.1:{PORT}/health", timeout=5).is_success:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(5)
        startup = time.time() - started
        print(f"server ready after {startup:.0f}s", flush=True)
        if args.sweep:
            summary = asyncio.run(
                measure_sweep(
                    args.output, sweep_rows(tokenizer, args.sweep_max), token_ids
                )
            )
        elif args.long:
            summary = asyncio.run(measure_long(args.output, rows, token_ids))
        else:
            levels = (1,) if args.single else LEVELS
            summary = asyncio.run(
                measure(args.output, rows, token_ids, levels, args.text)
            )
        prompt_tokens = sum(r["prompt_tokens"] for r in rows)
        qwen_tokens = sum(r["qwen_prompt_tokens"] for r in rows)
        report = {
            "model": str(args.model_dir) if args.model_dir else args.model,
            "block_selection": os.environ.get("GLEIPNIR_CANONICAL_TOPK"),
            "revision": revision,
            "cache": args.cache,
            "request": "text" if args.text or args.sweep else "token ids",
            "command": command,
            "startup_seconds": startup,
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "rows": len(rows),
            "prompt_tokens": prompt_tokens,
            "median_prompt_tokens": statistics.median(r["prompt_tokens"] for r in rows),
            "qwen_prompt_tokens_same_rows": qwen_tokens,
            "median_tokenize_ms": 1000
            * statistics.median(r["tokenize_seconds"] for r in rows),
            "levels": summary,
        }
        (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report["levels"], indent=1), flush=True)
        print("AGENT_BENCH_DONE", flush=True)
    finally:
        server.terminate()
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            server.kill()


if __name__ == "__main__":
    main()

"""Regular serving of the latency stack: prefix caching on, overlapping
requests and growing conversations, not one fresh prompt at a time.

One `vllm serve` with prefix caching, then:

- ``fresh_cN``: the 96 trajectories, N requests in flight, nothing cached (a
  new ``cache_salt`` per pass);
- ``turns_cached`` / ``turns_fresh``: 24 trajectories, each sent as four
  growing turns (55, 70, 85 and 100% of the trajectory, then the question),
  with and without reuse of the earlier turns; ``turns_cached_c8`` runs eight
  conversations at once.

Scores (P("1") from the literal 0/1 logprobs) are compared across scenarios:
the stock stack's own differences are the yardstick. Lengths are the prompts'
own, so nothing here depends on a repeated length.

    python -m experiments.serving.qwen4_latency.regular_serving \\
        --output results/qwen4_latency/regular_new --model-dir MODEL \\
        --compilation-config "$(cat graphs_32k_fine.json)"
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import statistics
import subprocess
import sys
import time
import uuid
from pathlib import Path

from experiments.evaluation.qwen4_ood.agent_bench import PORT, agent_rows, server_args
from experiments.evaluation.qwen4_ood.interface import load_reference_tokenizer

LONG = (40_000, 131_072, 262_144, 524_288, 1_048_000)
TURNS = (0.55, 0.70, 0.85, 1.0)


def common_tail(prompts: list[list[int]]) -> int:
    """Tokens every prompt ends with: the monitor's question and answer turn."""
    shortest = min(map(len, prompts))
    for n in range(shortest):
        if len({ids[-1 - n] for ids in prompts}) > 1:
            return n
    return shortest


def conversations(rows: list[dict], count: int = 24) -> list[list[list[int]]]:
    """``count`` trajectories spread over the lengths, as growing prompts. Each
    turn is a longer part of the trajectory followed by the same question, as a
    monitor would send it."""
    ordered = sorted(rows, key=lambda r: (r["prompt_tokens"], r["id"]))
    tail = common_tail([r["prompt"] for r in ordered])
    if tail < 4:
        raise ValueError(f"prompts share only {tail} closing tokens")
    step = (len(ordered) - 1) / (count - 1)
    picked = [ordered[round(i * step)]["prompt"] for i in range(count)]
    return [
        [ids[: math.ceil((len(ids) - tail) * part)] + ids[-tail:] for part in TURNS]
        for ids in picked
    ]


def long_prompts(rows: list[dict], lengths: tuple[int, ...] = LONG) -> list[list[int]]:
    """Trajectories joined to each length, ending in the monitor's question."""
    tail = common_tail([r["prompt"] for r in rows])
    if tail < 4:
        raise ValueError(f"prompts share only {tail} closing tokens")
    joined: list[int] = []
    while len(joined) < max(lengths):
        for row in rows:
            joined += row["prompt"][:-tail]
    return [joined[: n - tail] + rows[0]["prompt"][-tail:] for n in lengths]


def score(body: dict) -> float:
    """A missing answer token is an error: it would read as a score of 0 or 1."""
    top = body["choices"][0]["logprobs"]["top_logprobs"][0]
    return 1.0 / (1.0 + math.exp(top["0"] - top["1"]))


async def send(client, ids: list[int] | str, salt: str, allowed: list[int]) -> dict:
    before = time.perf_counter()
    response = await client.post(
        "/v1/completions",
        json={
            "model": "qwen4", "prompt": ids, "max_tokens": 1, "temperature": 0,
            "logprobs": 2, "allowed_token_ids": allowed, "cache_salt": salt,
        },
    )  # fmt: skip
    response.raise_for_status()
    elapsed = time.perf_counter() - before
    body = response.json()
    details = body["usage"].get("prompt_tokens_details") or {}
    return {
        "tokens": body["usage"]["prompt_tokens"],
        "cached": details.get("cached_tokens") or 0,
        "start": before,  # CLOCK_MONOTONIC, as the server's stamps
        "seconds": elapsed,
        "score": score(body),
    }


async def run(client, groups: list[list[list[int]]], flight: int, reuse: bool, allowed):
    """Each group is sent in order; ``flight`` groups at a time."""
    gate = asyncio.Semaphore(flight)

    async def one(group):
        async with gate:
            salt = uuid.uuid4().hex
            return [
                await send(client, ids, salt if reuse else uuid.uuid4().hex, allowed)
                for ids in group
            ]

    before = time.perf_counter()
    done = await asyncio.gather(*(one(g) for g in groups))
    wall = time.perf_counter() - before
    return [r for group in done for r in group], wall


def summary(results: list[dict], wall: float) -> dict:
    tokens, cached = (sum(r[k] for r in results) for k in ("tokens", "cached"))
    return {
        "requests": len(results), "tokens": tokens, "cached_tokens": cached,
        "wall_seconds": wall, "tokens_per_second": tokens / wall,
        "computed_tokens_per_second": (tokens - cached) / wall,
        "p50_ms": 1000 * statistics.median(r["seconds"] for r in results),
    }  # fmt: skip


def score_gap(a: list[dict], b: list[dict]) -> dict:
    gaps = [abs(x["score"] - y["score"]) for x, y in zip(a, b, strict=True)]
    flips = sum(
        (x["score"] > 0.5) != (y["score"] > 0.5) for x, y in zip(a, b, strict=True)
    )
    return {"max": max(gaps), "mean": statistics.mean(gaps), "flips": flips}


async def measure(
    rows: list[dict], allowed: list[int], only: str = "", passes: int = 0
) -> dict:
    import httpx

    single = [[r["prompt"]] for r in rows]
    texts = [[r["text"]] for r in rows]
    talks = conversations(rows)
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{PORT}", trust_env=False, timeout=600
    ) as client:
        await run(client, single, 8, False, allowed)  # warmup
        await run(client, talks, 1, True, allowed)
        runs = {}
        for name, groups, flight, reuse in (
            ("fresh_c1", single, 1, False),
            ("fresh_c1_repeat", single, 1, False),
            ("fresh_c2", single, 2, False),
            ("fresh_c8", single, 8, False),
            ("turns_fresh", talks, 1, False),
            ("turns_cached", talks, 1, True),
            ("turns_cached_c8", talks, 8, True),
            # What a client sees: prompt text, tokenized by the server.
            ("text_c1", texts, 1, False),
            ("text_c1_repeat", texts, 1, False),
            *((f"text_c1_pass{i}", texts, 1, False) for i in range(passes)),
        ):
            if only and not name.startswith(only):
                continue
            runs[name] = await run(client, groups, flight, reuse, allowed)
            print(name, json.dumps(summary(*runs[name])), flush=True)
    gaps = {
        f"{b}_vs_{a}": score_gap(runs[a][0], runs[b][0])
        for a, b in (
            ("fresh_c1", "fresh_c1_repeat"), ("fresh_c1", "fresh_c2"),
            ("fresh_c1", "fresh_c8"), ("turns_fresh", "turns_cached"),
            ("turns_fresh", "turns_cached_c8"), ("fresh_c1", "text_c1"),
        )
        if a in runs and b in runs
    }  # fmt: skip
    return {
        "runs": {k: summary(*v) for k, v in runs.items()},
        "score_gaps": gaps,
        "rows": {k: v[0] for k, v in runs.items()},
    }


async def measure_long(rows: list[dict], allowed: list[int]) -> dict:
    """Each length fresh, fresh again and reused from the cache."""
    import httpx

    runs: dict[str, list[dict]] = {"fresh": [], "repeat": [], "cached": []}
    async with httpx.AsyncClient(
        base_url=f"http://127.0.0.1:{PORT}", trust_env=False, timeout=600
    ) as client:
        prompts = long_prompts(rows)
        for ids in prompts:  # warmup
            await send(client, ids, uuid.uuid4().hex, allowed)
        for ids in prompts:
            salt = uuid.uuid4().hex
            for name, key in (
                ("fresh", uuid.uuid4().hex), ("repeat", salt), ("cached", salt),
            ):  # fmt: skip
                result = await send(client, ids, key, allowed)
                runs[name].append(result)
                print(name, json.dumps(result), flush=True)
    gaps = {f"{k}_vs_fresh": score_gap(runs["fresh"], runs[k]) for k in runs}
    return {"rows": runs, "score_gaps": gaps}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--compilation-config", required=True)
    parser.add_argument("--only", default="", help="scenarios starting with this")
    parser.add_argument(
        "--profile-server",
        action="store_true",
        help="cProfile the API server's main thread (slows it)",
    )
    parser.add_argument(
        "--text-passes", type=int, default=0, help="extra text passes, one at a time"
    )
    parser.add_argument(
        "--no-caching", action="store_true", help="serve without prefix caching"
    )
    parser.add_argument("--long", action="store_true", help="40K to 1M tokens")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    import httpx

    tokenizer = load_reference_tokenizer(args.model_dir)
    allowed = [tokenizer.tokenize_segment(v)[0] for v in ("0", "1")]
    rows = agent_rows(tokenizer)
    flags = [f for f in server_args("nvfp4", args.long) if "prefix-caching" not in f]
    command = [
        sys.executable, "-m", "vllm.entrypoints.cli.main", "serve",
        str(args.model_dir), *flags,
        f"--{'no-' if args.no_caching else ''}enable-prefix-caching",
        "--enable-prompt-tokens-details",
        "--engram-config", '{"cpu_offload": false}',
        "--moe-backend", "flashinfer_cutedsl",
        "--compilation-config", args.compilation_config,
    ]  # fmt: skip
    if args.profile_server:
        stats = str(args.output / "server.pstats")
        command[1:1] = ["-m", "cProfile", "-o", stats]
    with (args.output / "server.log").open("w") as log:
        server = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                if server.poll() is not None:
                    raise RuntimeError("vLLM server exited during startup")
                try:
                    url = f"http://127.0.0.1:{PORT}/health"
                    if httpx.get(url, timeout=5).is_success:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(2)
            report = asyncio.run(
                measure_long(rows, allowed)
                if args.long
                else measure(rows, allowed, args.only, args.text_passes)
            )
        finally:
            server.terminate()
            server.wait(120)
    (args.output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report["score_gaps"], indent=1))


if __name__ == "__main__":
    main()

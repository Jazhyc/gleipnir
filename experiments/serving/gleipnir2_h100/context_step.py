"""Time to add 2,048 tokens to a cached context, by the context's length.

    python -m experiments.serving.gleipnir2_h100.context_step \
        --image gleipnir-serve:2.0-rc5

Every length is a prefix of the same three texts (the 96 agent trajectories in
three orders), so only the length differs. The prefixes are cached first; then
each gets several different endings, in random order on an idle server.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import subprocess
import time
from pathlib import Path

import httpx

from experiments.evaluation.qwen4_ood.agent_bench import agent_rows
from experiments.serving.gleipnir2_h100 import tracelab_replay as server
from experiments.serving.prefill_scheduling import run as replay
from gleipnir.data.monitoring import write_json
from gleipnir.training.backends.qwen4_tokenizer import load_reference_tokenizer

BLOCK = 2112  # the prefix cache reuses whole blocks of this many tokens
LENGTHS = [
    1000 * k // BLOCK * BLOCK
    for k in (100, 150, 200, 230, 250, 258, 266, 275, 300, 350, 400, 500, 700, 1000)
]
NEW = 2048
TEXTS = 3


def texts(rows: list[dict]) -> list[list[int]]:
    """One text per order of the trajectories, long enough for every length."""
    found = []
    for seed in range(TEXTS):
        rng, ids = random.Random(seed), []
        while len(ids) < LENGTHS[-1] + BLOCK:
            for row in rng.sample(rows, len(rows)):
                ids += row["prompt"]
        found.append(ids[: LENGTHS[-1] + BLOCK])
    return found


def endings(rows: list[dict], count: int) -> list[list[int]]:
    """Different 2,048-token pieces, taken from the middle of trajectories."""
    long = [r["prompt"] for r in rows if len(r["prompt"]) >= 4 * NEW]
    return [p[len(p) // 2 :][:NEW] for p in random.Random(9).sample(long, count)]


def summarize(rows: list[dict]) -> list[dict]:
    """Median times per length, and per text to show whether the texts agree."""
    table = []
    for length in sorted({r["length"] for r in rows}):
        at = [r for r in rows if r["length"] == length]
        table.append(
            {
                "length": length,
                "requests": len(at),
                "new_tokens": statistics.median(r["new"] for r in at),
                "service_ms": statistics.median(r["service_ms"] for r in at),
                "latency_ms": statistics.median(r["latency_ms"] for r in at),
                "by_text": [
                    statistics.median(r["service_ms"] for r in at if r["text"] == t)
                    for t in sorted({r["text"] for r in at})
                ],
            }
        )
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True)
    parser.add_argument(
        "--model", type=Path, default=Path.home() / "merged/s2-fp8-proj"
    )
    parser.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    out = server.OUT.parent / "context_step"
    out.mkdir(parents=True)  # refuses to mix two runs' records
    rows = agent_rows(load_reference_tokenizer(args.model))
    contexts, tails = texts(rows), endings(rows, args.repeats)
    command = server.docker_command(args.image, args.model, out, "protect", source=True)
    write_json(out / "command.json", {"command": command})
    subprocess.run(command, check=True, stdout=subprocess.DEVNULL)
    try:
        server.wait_ready()
        measured = []
        with httpx.Client(
            base_url=f"http://127.0.0.1:{replay.PORT}",
            headers={"Content-Type": "application/json"},
            timeout=600,
            trust_env=False,
        ) as http:

            def send(ids: list[int]) -> tuple[float, float]:
                body = json.dumps({"model": "monitor", "prompt": ids})
                start = time.time()
                http.post("/v1/monitor/score", content=body).raise_for_status()
                return start, time.time()

            for ids in contexts:
                for length in LENGTHS:
                    send(ids[: length + 64])  # past the block's end, to cache it
            plan = [
                (t, length, i)
                for t in range(TEXTS)
                for length in LENGTHS
                for i in range(args.repeats)
            ]
            random.Random(0).shuffle(plan)
            for t, length, i in plan:
                start, done = send(contexts[t][:length] + tails[i])
                measured.append((t, length, start, done))
                time.sleep(0.02)
        time.sleep(1)
        lines = (out / "admissions.jsonl").read_text().splitlines()
        admitted = [json.loads(line) for line in lines]
        admitted = [a for a in admitted if "tokens" in a][-len(measured) :]
        result = []
        for (t, length, start, done), a in zip(measured, admitted, strict=True):
            if a["tokens"] != length + NEW or not start <= a["time"] <= done:
                raise ValueError(f"admission does not match its request: {a}")
            result.append(
                {
                    "text": t,
                    "length": length,
                    "new": a["tokens"] - a["gpu"],
                    "service_ms": 1e3 * (done - a["time"]),
                    "latency_ms": 1e3 * (done - start),
                }
            )
        table = summarize(result)
        write_json(out / "result.json", {"rows": result, "summary": table})
        for line in table:
            print(json.dumps(line), flush=True)
    finally:
        log = server.LOGS.parent / "context_step.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open("w") as handle:
            subprocess.run(
                ["sudo", "docker", "logs", server.NAME], stdout=handle, stderr=handle
            )
        server.remove_container()
    print("CONTEXT_STEP_DONE", flush=True)


if __name__ == "__main__":
    main()

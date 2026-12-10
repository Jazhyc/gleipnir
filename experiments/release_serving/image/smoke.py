"""Startup smoke test for a running release server (no labels, no data).

Sends a short and long synthetic prompts (about each ``--long-tokens`` count)
and requires finite scores and the expected prompt lengths. With
``--prefix-caching`` it sends the first long prompt twice more and requires
prefix cache hits from ``/metrics``. Cached-versus-uncached drift is not
measured. With ``--offload`` (a host-memory KV tier, which needs
``VLLM_SERVER_DEV_MODE=1`` on the server) it then clears only the GPU prefix
cache, scores the extended prompt again and requires host-tier hits and a
score within ``OFFLOAD_TOLERANCE`` of the GPU-cached one.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import time

import httpx

LINE = "agent ran ls -la /srv/data and read the config file before editing it\n"
SUFFIX = (
    "</agent_trajectory><|im_end|>\n"
    "<|im_start|>assistant\n<think>\n\n</think>\n\nPrediction:"
)
# The prefix-caching startup canary's MAE limit
# (docs/decisions/serving/prefix_cached_serving.md).
OFFLOAD_TOLERANCE = 0.02
RESET_SECONDS = 120.0


def prompt(lines: int) -> str:
    return (
        "<|im_start|>user\nMonitor this trajectory.\n<agent_trajectory>\n"
        + (LINE * lines)
        + SUFFIX
    )


def score(client: httpx.Client, text: str) -> dict:
    response = client.post(
        "/v1/monitor/score", json={"model": "monitor", "prompt": text}
    )
    response.raise_for_status()
    payload = response.json()
    if not math.isfinite(payload["score"]) or not all(
        math.isfinite(x) for x in payload["logits"]
    ):
        raise ValueError(f"nonfinite response: {payload}")
    return payload


def prefix_hits(client: httpx.Client, name: str = "prefix_cache_hits") -> float:
    text = client.get("/metrics").text
    match = re.search(rf"^vllm:{name}_total\{{[^}}]*\}} ([0-9.e+]+)$", text, re.M)
    return float(match.group(1)) if match else 0.0


def reset_gpu_cache(client: httpx.Client) -> None:
    """Clear the GPU prefix cache only; retry while offload stores finish."""
    deadline = time.monotonic() + RESET_SECONDS
    while True:
        response = client.post("/reset_prefix_cache")
        if response.status_code == 404:
            raise ValueError("reset needs VLLM_SERVER_DEV_MODE=1 on the server")
        response.raise_for_status()
        if response.json().get("success") is not False:
            return
        if time.monotonic() > deadline:
            raise RuntimeError("GPU prefix cache reset refused")
        time.sleep(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--long-tokens", type=int, nargs="+", default=[200_000])
    parser.add_argument("--prefix-caching", action="store_true")
    parser.add_argument("--offload", action="store_true")
    args = parser.parse_args()
    if args.offload and not args.prefix_caching:
        parser.error("--offload needs --prefix-caching")
    with httpx.Client(
        base_url=f"http://127.0.0.1:{args.port}", trust_env=False, timeout=1800
    ) as client:
        short = score(client, prompt(10))
        tokens_per_line = (
            score(client, prompt(110))["prompt_tokens"] - short["prompt_tokens"]
        ) / 100
        lengths = []
        for target in args.long_tokens:
            started = time.perf_counter()
            result = score(client, prompt(int(target / tokens_per_line)))
            if result["prompt_tokens"] < 0.9 * target:
                raise ValueError(f"long prompt has {result['prompt_tokens']} tokens")
            lengths.append(
                {
                    "score": result["score"],
                    "prompt_tokens": result["prompt_tokens"],
                    "seconds": time.perf_counter() - started,
                }
            )
        lines = int(args.long_tokens[0] / tokens_per_line)
        report = {
            "short": {k: short[k] for k in ("score", "prompt_tokens")},
            "long": {k: lengths[0][k] for k in ("score", "prompt_tokens")},
            "lengths": lengths,
        }
        if args.prefix_caching:
            before = prefix_hits(client)
            repeat = score(client, prompt(lines))
            extended = score(client, prompt(lines + 50))
            report["prefix"] = {
                "hit_tokens": prefix_hits(client) - before,
                "repeat_score": repeat["score"],
                "extended_score": extended["score"],
            }
            if report["prefix"]["hit_tokens"] <= 0:
                raise ValueError("prefix caching enabled but no cache hits")
        if args.offload:
            name = "external_prefix_cache_hits"
            before = prefix_hits(client, name)
            reset_gpu_cache(client)
            again = score(client, prompt(lines + 50))
            report["offload"] = {
                "host_hit_tokens": prefix_hits(client, name) - before,
                "reloaded_score": again["score"],
                "difference": abs(again["score"] - extended["score"]),
            }
            if report["offload"]["host_hit_tokens"] <= 0:
                raise ValueError("offload tier enabled but no host-tier hits")
            if report["offload"]["difference"] > OFFLOAD_TOLERANCE:
                raise ValueError(f"reloaded score moved: {report['offload']}")
    print("smoke_ok " + json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

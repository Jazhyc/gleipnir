"""Check a running version 2 server: the 96 agent trajectories, one at a time.

    python -m experiments.release_serving.gleipnir2.check --model-dir DIR \\
        --reference results/gleipnir2_h100/<run>/profile/scores.json --output OUT

Sends each prompt as text and as token ids to ``/v1/monitor/score``; both must
give the same score and the reference tokenizer's prompt length. Reports the
difference to the offline scores and the latency, and requires a malformed
request to be refused.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

ENDPOINT = "/v1/monitor/score"


def compare(scores: dict[str, float], reference: dict[str, Any]) -> dict[str, Any]:
    """Differences to ``reference`` (each value one score or its repeats)."""
    if scores.keys() != reference.keys():
        raise ValueError("the runs cover different prompts")
    old = {k: v[0] if isinstance(v, list) else v for k, v in reference.items()}
    diff = [abs(scores[k] - old[k]) for k in scores]
    return {
        "identical": sum(d == 0 for d in diff),
        "mean_difference": statistics.fmean(diff),
        "max_difference": max(diff),
    }


def main() -> None:
    import httpx

    from experiments.evaluation.qwen4_ood.agent_bench import agent_rows
    from experiments.evaluation.qwen4_ood.interface import load_reference_tokenizer

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = agent_rows(load_reference_tokenizer(args.model_dir))
    report: dict[str, Any] = {}
    scores: dict[str, dict[str, float]] = {}
    with httpx.Client(base_url=args.url, trust_env=False, timeout=600) as client:

        def score(prompt: str | list[int]) -> dict[str, Any]:
            response = client.post(ENDPOINT, json={"prompt": prompt})
            response.raise_for_status()
            return response.json()

        for row in rows[:8]:  # warm up
            score(row["text"])
        for kind, field in (("text", "text"), ("ids", "prompt")):
            seconds, scores[kind] = [], {}
            started = time.perf_counter()
            for row in rows:
                before = time.perf_counter()
                body = score(row[field])
                seconds.append(time.perf_counter() - before)
                if body["prompt_tokens"] != row["prompt_tokens"]:
                    raise ValueError(f"{row['id']}: prompt length differs ({kind})")
                scores[kind][row["id"]] = body["score"]
            elapsed = time.perf_counter() - started
            report[kind] = {
                "tokens_per_second": sum(r["prompt_tokens"] for r in rows) / elapsed,
                "p50_ms": 1000 * statistics.median(seconds),
                "p95_ms": 1000 * statistics.quantiles(seconds, n=20)[-1],
            }
        for bad in ({"prompt": ""}, {}, {"prompt": "x", "temperature": 1}):
            status = client.post(ENDPOINT, json=bad).status_code
            if status not in (400, 422):
                raise ValueError(f"malformed request returned {status}: {bad}")
    report["text_equals_ids"] = scores["text"] == scores["ids"]
    report["offline"] = compare(scores["text"], json.loads(args.reference.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "scores.json").write_text(json.dumps(scores, indent=1) + "\n")
    (args.output / "check.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if not report["text_equals_ids"]:
        raise SystemExit("text and token-id prompts scored differently")


if __name__ == "__main__":
    main()

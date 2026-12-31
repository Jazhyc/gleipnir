#!/usr/bin/env python3
"""ID or OOD through a running version 2 server, against the BF16 merge's rows.

    python -m experiments.serving.gleipnir2_h100.score_served score --split id \\
        --model-dir DIR --reference REF/predictions.jsonl --output OUT/id
    python -m experiments.serving.gleipnir2_h100.score_served report --split id \\
        --reference REF/predictions.jsonl --output OUT/id

``score`` sends the prompts as text, one at a time, and needs only what the image
holds; ``report`` computes the metrics and runs anywhere (pandas, scikit-learn).
Every prompt must match the reference's by hash and by token count.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
CONTRACT = ROOT / "experiments/training/gleipnir2_first_round/config.json"
ENDPOINT = "/v1/monitor/score"
REPEAT_ROWS = 16


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def records(split: str) -> list[dict[str, Any]]:
    """The first round's evaluation set, checked against its frozen hash."""
    contract = json.loads(CONTRACT.read_text())
    entry = contract["evaluation" if split == "id" else "ood_after_selection"]
    path = ROOT / entry["set"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != entry["set_sha256"]:
        raise ValueError(f"{split} set differs from the first round's contract")
    return read(path)


def served_row(
    reference: dict[str, Any], text: str, body: dict[str, Any]
) -> dict[str, Any]:
    """The reference's row with the server's score."""
    name = reference["id"]
    if hashlib.sha256(text.encode()).hexdigest() != reference["margin_prompt_sha256"]:
        raise ValueError(f"{name}: not the prompt the reference scored")
    if body["prompt_tokens"] != reference["prompt_tokens"]:
        raise ValueError(f"{name}: prompt length differs from the reference")
    kept = ("id", "source", "label", "prompt_tokens")
    kept += ("source_prompt_sha256", "margin_prompt_sha256")
    return {
        **{key: reference[key] for key in kept},
        "score": body["score"],
        "logit_margin_1_minus_0": body["margin"],
        "prediction": int(body["margin"] > 0),
    }


def score_all(
    prompts: list[tuple[str, str]],
    reference: list[dict[str, Any]],
    send: Callable[[str], dict[str, Any]],
    output: Path,
) -> dict[str, Any]:
    """Score every (id, text) in order; rows are written as they arrive."""
    known = {r["id"]: r for r in reference}
    if len(prompts) != len(known) or {p[0] for p in prompts} != known.keys():
        raise ValueError("the set and the reference cover different ids")
    output.mkdir(parents=True, exist_ok=False)
    rows, started = [], time.perf_counter()
    with (output / "predictions.jsonl").open("w") as handle:
        for name, text in prompts:
            rows.append(served_row(known[name], text, send(text)))
            handle.write(json.dumps(rows[-1], sort_keys=True) + "\n")
            if len(rows) % 500 == 0:
                handle.flush()
                print(f"scored {len(rows)}/{len(prompts)}", flush=True)
    seconds = time.perf_counter() - started
    again = [send(text)["score"] for _, text in prompts[:REPEAT_ROWS]]
    run = {
        "rows": len(rows),
        "scoring_seconds": seconds,
        "prompt_tokens_per_second": sum(r["prompt_tokens"] for r in rows) / seconds,
        "repeat_max_absolute_score_difference": max(
            abs(a - r["score"]) for a, r in zip(again, rows, strict=False)
        ),
    }
    (output / "run.json").write_text(json.dumps(run, indent=1) + "\n")
    return run


def report(split: str, reference: Path, output: Path) -> dict[str, Any]:
    from experiments.serving.qwen4_nvfp4_experts.score_id import compare
    from experiments.training.tool_trajectory_monitoring.benchmark_gpt_oss_ood import (
        summarize,
    )

    rows, old = read(output / "predictions.jsonl"), read(reference)
    summary = summarize(rows)
    result = {
        "split": split,
        **json.loads((output / "run.json").read_text()),
        "macro": summary["metrics"]["macro"]["macro"],
        "reference": str(reference),
        "reference_macro": summarize(old)["metrics"]["macro"]["macro"],
        "against_reference": compare(rows, old),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (output / "report.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=("score", "report"))
    parser.add_argument("--split", choices=("id", "ood"), required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    if args.command == "report":
        print(json.dumps(report(args.split, args.reference, args.output), indent=1))
        return
    if args.model_dir is None:
        parser.error("score needs --model-dir for the prompt template")

    import httpx

    from experiments.evaluation.qwen4_ood.interface import (
        load_reference_tokenizer,
        render_text,
    )

    tokenizer = load_reference_tokenizer(args.model_dir)
    prompts = [
        (str(r["id"]), render_text(tokenizer, str(r["prompt"])))
        for r in records(args.split)
    ]
    with httpx.Client(base_url=args.url, trust_env=False, timeout=600) as client:

        def send(text: str) -> dict[str, Any]:
            response = client.post(ENDPOINT, json={"prompt": text})
            response.raise_for_status()
            return response.json()

        for _, text in prompts[:8]:  # warm up
            send(text)
        run = score_all(prompts, read(args.reference), send, args.output)
    print(json.dumps(run), flush=True)


if __name__ == "__main__":
    main()

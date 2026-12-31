#!/usr/bin/env python3
"""ID or OOD through a running version 2 server, against the BF16 merge's rows.

    python -m experiments.serving.gleipnir2_h100.score_served score --split id \\
        --model-dir DIR --reference REF/predictions.jsonl --output OUT/id
    python -m experiments.serving.gleipnir2_h100.score_served report --split id \\
        --reference REF/predictions.jsonl --output OUT/id

``score`` sends the prompts as text, one at a time, and needs only what the image
holds. A transcript that quotes a control token (such as ``<|im_end|>``) is sent as
token ids instead: as text the server would read the quote as the token itself, which
the reference did not. ``--resume`` keeps the rows an interrupted run wrote.
``report`` computes the metrics and runs anywhere (pandas, scikit-learn).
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
    send: Callable[[str | list[int]], dict[str, Any]],
    output: Path,
    token_ids: Callable[[str], list[int]],
    resume: bool = False,
    quoted: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Score every (id, text) in order; rows are written as they arrive."""
    known = {r["id"]: r for r in reference}
    if len(prompts) != len(known) or {p[0] for p in prompts} != known.keys():
        raise ValueError("the set and the reference cover different ids")
    output.mkdir(parents=True, exist_ok=resume)
    path = output / "predictions.jsonl"
    rows = read(path) if resume and path.exists() else []
    if [r["id"] for r in rows] != [name for name, _ in prompts[: len(rows)]]:
        raise ValueError("the rows to resume from are not this set's first rows")
    kept, as_ids, started = len(rows), [], time.perf_counter()
    with path.open("a") as handle:
        for name, text in prompts[kept:]:
            body = None if name in quoted else send(text)
            if not body or body["prompt_tokens"] != known[name]["prompt_tokens"]:
                as_ids.append(name)
                body = send(token_ids(name))
            rows.append(served_row(known[name], text, body))
            handle.write(json.dumps(rows[-1], sort_keys=True) + "\n")
            if len(rows) % 500 == 0:
                handle.flush()
                print(f"scored {len(rows)}/{len(prompts)}", flush=True)
    seconds = time.perf_counter() - started
    again = [send(text)["score"] for _, text in prompts[:REPEAT_ROWS]]
    run = {
        "rows": len(rows),
        "resumed_after": kept,
        "sent_as_token_ids": as_ids,
        "scoring_seconds": seconds,
        "prompt_tokens_per_second": sum(r["prompt_tokens"] for r in rows[kept:])
        / seconds,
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
    parser.add_argument("--resume", action="store_true")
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
        render_ids,
        render_text,
    )

    tokenizer = load_reference_tokenizer(args.model_dir)
    raw = {str(r["id"]): str(r["prompt"]) for r in records(args.split)}
    prompts = [(name, render_text(tokenizer, x)) for name, x in raw.items()]
    tokens = tuple(tokenizer.get_added_vocab())
    quoted = frozenset(n for n, x in raw.items() if any(t in x for t in tokens))
    with httpx.Client(base_url=args.url, trust_env=False, timeout=600) as client:

        def send(prompt: str | list[int]) -> dict[str, Any]:
            response = client.post(ENDPOINT, json={"prompt": prompt})
            response.raise_for_status()
            return response.json()

        for _, text in prompts[:8]:  # warm up
            send(text)
        run = score_all(
            prompts,
            read(args.reference),
            send,
            args.output,
            lambda name: render_ids(tokenizer, raw[name]),
            args.resume,
            quoted,
        )
    print(json.dumps(run), flush=True)


if __name__ == "__main__":
    main()

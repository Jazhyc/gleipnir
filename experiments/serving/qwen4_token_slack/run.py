#!/usr/bin/env python3
"""Training-free token slack of Gleipnir 2 35B (see README.md).

One recording pass scores every full prompt while the canonical block
selection records which compressed blocks the decision token's 10 sparse
attention layers select. Pruned passes then keep the instruction, the end of
the prompt and only the trajectory tokens of chosen blocks, and score again:

- ``union``: every block any layer selected;
- ``top128`` / ``top32``: each layer's 128 / 32 highest-scoring blocks, merged;
- ``random-<arm>``: as many trajectory blocks as the arm keeps for that row,
  drawn uniformly (seeded), the control for selection quality.

    python -m experiments.serving.qwen4_token_slack.run --merged DIR --output DIR
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
CONTRACT = ROOT / "experiments/training/gleipnir2_first_round/config.json"
OPEN, CLOSE = "<agent_trajectory>\n", "</agent_trajectory>"
COMPRESS_RATIO = 4  # Qwen4-35B-A3B indexer_compress_ratio: block b is tokens 4b..4b+3
LAYERS = 10  # QSA layers
ARMS = {"union": None, "top128": 128, "top32": 32}
OOD_ARMS = ("union", "top128")  # OOD is longer; the rest run on ID only
MAX_MODEL_LEN = 32_768
SEED = 20261216


def split_user(user: str) -> tuple[str, str, str]:
    """Instruction through the envelope opening, trajectory, envelope close
    onwards."""
    start = user.index(OPEN) + len(OPEN)
    end = user.rindex(CLOSE)
    return user[:start], user[start:end], user[end:]


def layer_blocks(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The decision token's selection per layer: of one request's recorded
    rows, those whose last row sees the most blocks (one per layer)."""
    most = max(r["visible"] for r in records)
    rows = [r for r in records if r["visible"] == most]
    if len(rows) != LAYERS:
        raise RuntimeError(f"expected {LAYERS} decision-row records, got {len(rows)}")
    return rows


def kept_blocks(layers: list[dict[str, Any]], per_layer: int | None) -> set[int]:
    out: set[int] = set()
    for layer in layers:
        pairs = sorted(
            zip(layer["scores"], layer["blocks"], strict=True), key=lambda x: -x[0]
        )
        out.update(b for _, b in (pairs if per_layer is None else pairs[:per_layer]))
    return out


def trajectory_blocks(start: int, end: int) -> list[int]:
    """Blocks with at least one token in the trajectory span [start, end)."""
    return list(range(start // COMPRESS_RATIO, (end - 1) // COMPRESS_RATIO + 1))


def prune(
    head: list[int], body: list[int], tail: list[int], blocks: set[int]
) -> list[int]:
    """``head`` + the trajectory tokens of ``blocks`` (positions in the full
    prompt) in order + ``tail``."""
    offset = len(head)
    keep = sorted(
        p - offset
        for b in blocks
        for p in range(b * COMPRESS_RATIO, (b + 1) * COMPRESS_RATIO)
        if offset <= p < offset + len(body)
    )
    return head + [body[k] for k in keep] + tail


def run(merged: Path, output: Path) -> None:
    from vllm import LLM, SamplingParams

    from experiments.evaluation.qwen4_ood.interface import load_reference_tokenizer
    from experiments.evaluation.qwen4_ood.long_retrieval import wrapper_ids
    from experiments.training.tool_trajectory_monitoring.benchmark_gpt_oss_ood import (
        prediction_row,
        summarize,
    )
    from gleipnir.binary_evaluation import binary_token_ids

    record_path = os.environ.get("GLEIPNIR_QSA_RECORD")
    if not record_path:
        raise SystemExit(
            "set GLEIPNIR_QSA_RECORD before starting (the engine inherits it)"
        )
    switch = Path(record_path + ".on")
    output.mkdir(parents=True, exist_ok=True)
    contract = json.loads(CONTRACT.read_text())
    sets = {
        "id": contract["evaluation"]["set"],
        "ood": contract["ood_after_selection"]["set"],
    }
    tokenizer = load_reference_tokenizer(merged)
    token_ids = binary_token_ids(tokenizer)
    head_wrap, tail_wrap = wrapper_ids(tokenizer)

    def segment(text: str) -> list[int]:
        return list(tokenizer.tokenize_segment(text, allow_special=False))

    sampling = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        logprobs=len(token_ids),
        logprob_token_ids=token_ids,
        allowed_token_ids=token_ids,
    )
    llm = LLM(
        model=str(merged),
        tokenizer=str(merged),
        trust_remote_code=True,
        dtype="bfloat16",
        language_model_only=True,
        gpu_memory_utilization=0.9,
        max_model_len=MAX_MODEL_LEN,
        max_num_seqs=1,
        max_num_batched_tokens=MAX_MODEL_LEN,
        enable_prefix_caching=False,
        enforce_eager=True,  # the recorder runs in Python, outside CUDA graphs
        seed=20260830,
    )

    def score(record: dict[str, Any], ids: list[int]) -> dict[str, Any]:
        (out,) = llm.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)
        return prediction_row(record, "", out, token_ids, "token-slack", MAX_MODEL_LEN)

    report: dict[str, Any] = {}
    for name, path in sets.items():
        records = [json.loads(x) for x in (ROOT / path).read_text().splitlines() if x]
        parts = []
        for record in records:
            head_text, body_text, tail_text = split_user(str(record["prompt"]))
            parts.append(
                (
                    head_wrap + segment(head_text),
                    segment(body_text),
                    segment(tail_text) + tail_wrap,
                )
            )
        # Recording pass on the full prompts.
        Path(record_path).write_text("")
        switch.touch()
        full, selections, offset = [], [], 0
        started = time.time()
        for record, (head, body, tail) in zip(records, parts, strict=True):
            full.append(score(record, head + body + tail))
            lines = Path(record_path).read_text().splitlines()[offset:]
            offset += len(lines)
            # Short prompts read every block and may skip top-k: no records.
            selections.append(
                layer_blocks([json.loads(x) for x in lines]) if lines else None
            )
        switch.unlink()
        seconds = time.time() - started
        write_rows(output / f"{name}-full.jsonl", full)
        with (output / f"{name}-selections.jsonl").open("w") as handle:
            for record, layers in zip(records, selections, strict=True):
                handle.write(json.dumps({"id": record["id"], "layers": layers}) + "\n")
        base = summarize(full)["metrics"]["macro"]["macro"]
        report[name] = {"full": {"macro": base, "seconds": seconds}}
        print(f"{name} full: {json.dumps(base)[:200]}", flush=True)
        # Pruned passes.
        rng = random.Random(SEED)
        arms = ARMS if name == "id" else {a: ARMS[a] for a in OOD_ARMS}
        for arm, per_layer in arms.items():
            for control in (False, True):
                label = f"random-{arm}" if control else arm
                rows, kept, total = [], 0, 0
                for record, (head, body, tail), layers in zip(
                    records, parts, selections, strict=True
                ):
                    span = trajectory_blocks(len(head), len(head) + len(body))
                    chosen = (
                        set(span) if layers is None else kept_blocks(layers, per_layer)
                    )
                    inside = chosen & set(span)
                    if control:
                        chosen = set(rng.sample(span, len(inside)))
                    ids = prune(head, body, tail, chosen)
                    kept += len(ids) - len(head) - len(tail)
                    total += len(body)
                    rows.append(score(record, ids))
                write_rows(output / f"{name}-{label}.jsonl", rows)
                macro = summarize(rows)["metrics"]["macro"]["macro"]
                shift = sum(
                    abs(a["score"] - b["score"])
                    for a, b in zip(rows, full, strict=True)
                ) / len(rows)
                report[name][label] = {
                    "macro": macro,
                    "trajectory_tokens_kept": kept / total,
                    "mean_absolute_score_shift": shift,
                }
                print(
                    f"{name} {label}: kept {kept / total:.3f} of trajectory tokens, "
                    f"pAUROC@20 {macro['pauroc_at_20']:.4f} "
                    f"(full {base['pauroc_at_20']:.4f}), shift {shift:.4f}",
                    flush=True,
                )
        (output / "report.json").write_text(json.dumps(report, indent=1) + "\n")


def write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.merged, args.output)


if __name__ == "__main__":
    main()

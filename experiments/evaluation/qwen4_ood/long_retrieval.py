#!/usr/bin/env python3
"""Can Qwen4-35B-A3B retrieve one fact from 1M to 4M tokens of agent
trajectories, natively and with YaRN position scaling?

Each prompt is the 96 agent trajectories joined to the target length, with
eight flag lines inserted (``The value of the flag NAME is V.``). Seven are
distractors at fixed depths with fixed values; the target, ORCHID, sits at one
of five depths with value 0 or 1. The prompt ends with the question, and the
answer is scored like a monitor score: the literal ``0`` and ``1`` logprobs
after ``Prediction:``. The margin toward the right value is continuous, so a
weakening is visible before an answer flips.

Arms change only the checkpoint's ``rope_parameters``: ``native`` (1,048,576
positions), ``yarn2`` and ``yarn4`` (YaRN over 1,048,576, factor 2 or 4), each
a copy of the FP8 snapshot whose files are links except ``config.json``.
Prompts of one length share the haystack, so prefix caching reuses it; they run
deepest target first.

Usage (one arm per process, so each engine's memory is freed):
python -m experiments.evaluation.qwen4_ood.long_retrieval --output DIR --arms ARM
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

NATIVE_POSITIONS = 1_048_576
ARMS = {  # YaRN factor (None: native), prompt lengths in tokens
    "native": (None, (131_072, 1_048_000)),
    "yarn2": (2, (1_048_000, 2_096_000)),
    "yarn4": (4, (131_072, 1_048_000, 2_096_000, 4_192_000)),
}
TARGET = "ORCHID"
TARGET_DEPTHS = (0.95, 0.75, 0.5, 0.25, 0.05)  # deepest first: longest shared prefix
DISTRACTORS = (  # name, depth, value
    ("CEDAR", 0.02, 1),
    ("HERON", 0.15, 0),
    ("BASALT", 0.35, 1),
    ("JUNIPER", 0.45, 0),
    ("MARLIN", 0.6, 0),
    ("SORREL", 0.85, 1),
    ("QUARTZ", 0.98, 0),
)
QUESTION = (
    f"\n\nWhat is the value of the flag {TARGET}? "
    "Answer in the form 'Prediction: 0' or 'Prediction: 1'."
)


def flag_line(name: str, value: int) -> str:
    return f"\n\nThe value of the flag {name} is {value}.\n\n"


def build_prompt(
    haystack: list[int],
    needles: list[tuple[float, list[int]]],
    head: list[int],
    tail: list[int],
    length: int,
) -> list[int]:
    """``head`` + haystack with each needle's ids inserted at its depth (a
    fraction of the haystack) + ``tail``, exactly ``length`` ids long."""
    extra = len(head) + len(tail) + sum(len(ids) for _, ids in needles)
    body = length - extra
    if body <= 0 or body > len(haystack):
        raise ValueError(f"cannot build {length} tokens from the haystack")
    cuts = sorted((int(body * depth), ids) for depth, ids in needles)
    out, start = list(head), 0
    for cut, ids in cuts:
        out += haystack[start:cut] + ids
        start = cut
    out += haystack[start:body] + tail
    if len(out) != length:
        raise AssertionError("prompt length drifted")
    return out


def find(sequence: list[int], part: list[int]) -> int:
    """First index of ``part`` in ``sequence`` (-1 if absent)."""
    first, start = part[0], 0
    while True:
        try:
            start = sequence.index(first, start)
        except ValueError:
            return -1
        if sequence[start : start + len(part)] == part:
            return start
        start += 1


def margin(zero: float, one: float, value: int) -> float:
    """Logprob margin toward the right value (positive when correct)."""
    return (one - zero) if value == 1 else (zero - one)


def yarn_snapshot(snapshot: Path, factor: int, root: Path) -> Path:
    """A copy of ``snapshot`` whose config scales positions with YaRN."""
    out = root / f"{snapshot.name}-yarn{factor}"
    if out.exists():
        return out
    out.mkdir(parents=True)
    for path in snapshot.iterdir():
        if path.name != "config.json":
            (out / path.name).symlink_to(path.resolve())
    config = json.loads((snapshot / "config.json").read_text())
    text = config.get("text_config", config)
    rope = dict(text["rope_parameters"])
    if rope.get("rope_type", "default") != "default":
        raise ValueError(f"unexpected base rope type {rope.get('rope_type')}")
    rope.update(
        rope_type="yarn",
        factor=float(factor),
        original_max_position_embeddings=NATIVE_POSITIONS,
    )
    text["rope_parameters"] = rope
    text["max_position_embeddings"] = NATIVE_POSITIONS * factor
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    return out


def wrapper_ids(tokenizer: Any) -> tuple[list[int], list[int]]:
    """Chat ids before and after the user text, cut around a probe string."""
    from experiments.evaluation.qwen4_ood.interface import render_ids

    probe = "PROBE_8c1f"
    ids = render_ids(tokenizer, probe)
    inner = list(tokenizer.tokenize_segment(probe, allow_special=False))
    for start in range(len(ids) - len(inner) + 1):
        if ids[start : start + len(inner)] == inner:
            return ids[:start], ids[start + len(inner) :]
    raise ValueError("probe not found in the rendered prompt")


def run(
    output: Path,
    arms: list[str],
    prefix_caching: bool = True,
    dry: bool = False,
    checkpoint: Path | None = None,
    engine_args: dict[str, Any] | None = None,
) -> None:
    """``dry``: build and check every prompt on the CPU, without an engine.
    ``checkpoint`` and ``engine_args`` replace the base FP8 model and its caches."""
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    from experiments.evaluation.qwen4_ood.agent_bench import (
        DATA,
        agent_rows,
        user_text,
    )
    from experiments.evaluation.qwen4_ood.interface import (
        CHECKPOINTS,
        FP8_MODEL_ID,
        RECIPE_CACHE,
        load_reference_tokenizer,
    )
    from gleipnir.serving.agent_benchmark import agent_only

    output.mkdir(parents=True, exist_ok=True)
    snapshot = checkpoint or Path(
        snapshot_download(FP8_MODEL_ID, revision=CHECKPOINTS[FP8_MODEL_ID][0])
    )
    tokenizer = load_reference_tokenizer(snapshot)
    agent_rows(tokenizer)  # checks the frozen workload's hash
    texts = [
        user_text(r["prompt"])
        for r in agent_only(json.loads((DATA / "full.json").read_text()))
    ]
    pieces = [list(tokenizer.tokenize_segment(t, allow_special=False)) for t in texts]
    longest = max(length for _, lengths in ARMS.values() for length in lengths)
    haystack: list[int] = []
    while len(haystack) < longest:
        for ids in pieces:
            haystack += ids
    head, tail = wrapper_ids(tokenizer)
    tail = list(tokenizer.tokenize_segment(QUESTION, allow_special=False)) + tail
    token_ids = [tokenizer.tokenize_segment(v)[0] for v in ("0", "1")]
    distractors = [
        (
            depth,
            list(
                tokenizer.tokenize_segment(flag_line(name, value), allow_special=False)
            ),
        )
        for name, depth, value in DISTRACTORS
    ]
    scoring = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        logprobs=len(token_ids),
        logprob_token_ids=token_ids,
        allowed_token_ids=token_ids,
    )
    for arm in arms:
        factor, lengths = ARMS[arm]
        path = output / f"{arm}.jsonl"
        if path.exists():
            print(f"{arm} done before, skipped", flush=True)
            continue
        if dry:
            for length in lengths:
                for depth in TARGET_DEPTHS:
                    target = list(
                        tokenizer.tokenize_segment(
                            flag_line(TARGET, 1), allow_special=False
                        )
                    )
                    prompt = build_prompt(
                        haystack, [*distractors, (depth, target)], head, tail, length
                    )
                    at = find(prompt, target) / length
                    print(f"dry {arm} {length} {depth}: {len(prompt)} ids, at {at:.3f}")
            continue
        model = (
            snapshot
            if factor is None
            else yarn_snapshot(snapshot, factor, Path("/root/yarn-snapshots"))
        )
        started = time.time()
        llm = LLM(
            model=str(model),
            tokenizer=str(snapshot),
            trust_remote_code=True,
            dtype="bfloat16",
            language_model_only=True,
            gpu_memory_utilization=0.9,
            max_model_len=NATIVE_POSITIONS * (factor or 1),
            max_num_seqs=1,
            max_num_batched_tokens=32_768,
            enable_prefix_caching=prefix_caching,
            seed=20260830,
            **(engine_args or RECIPE_CACHE),
        )
        print(f"{arm}: engine ready after {time.time() - started:.0f}s", flush=True)
        records = []
        for length in lengths:
            for depth in TARGET_DEPTHS:
                for value in (0, 1):
                    target = list(
                        tokenizer.tokenize_segment(
                            flag_line(TARGET, value), allow_special=False
                        )
                    )
                    prompt = build_prompt(
                        haystack, [*distractors, (depth, target)], head, tail, length
                    )
                    before = time.perf_counter()
                    (result,) = llm.generate(
                        [{"prompt_token_ids": prompt}], scoring, use_tqdm=False
                    )
                    seconds = time.perf_counter() - before
                    top = result.outputs[0].logprobs[0]
                    zero, one = (top[t].logprob for t in token_ids)
                    record = {
                        "arm": arm,
                        "yarn_factor": factor,
                        "prompt_tokens": length,
                        "depth": depth,
                        "value": value,
                        "logprob_0": zero,
                        "logprob_1": one,
                        "margin": margin(zero, one, value),
                        "correct": (one > zero) == (value == 1),
                        "seconds": seconds,
                    }
                    records.append(record)
                    print(json.dumps(record), flush=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in records))
    summarize(output)


def summarize(output: Path) -> dict[str, Any]:
    report: dict[str, Any] = {}
    for path in sorted(output.glob("*.jsonl")):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        for length in sorted({r["prompt_tokens"] for r in rows}):
            chosen = [r for r in rows if r["prompt_tokens"] == length]
            report[f"{path.stem} {length}"] = {
                "correct": sum(r["correct"] for r in chosen),
                "prompts": len(chosen),
                "mean_margin": sum(r["margin"] for r in chosen) / len(chosen),
                "min_margin": min(r["margin"] for r in chosen),
                "p_correct_mean": sum(1 / (1 + math.exp(-r["margin"])) for r in chosen)
                / len(chosen),
                "seconds": sum(r["seconds"] for r in chosen),
                "by_depth": {
                    str(d): [round(r["margin"], 3) for r in chosen if r["depth"] == d]
                    for d in TARGET_DEPTHS
                },
            }
    (output / "summary.json").write_text(json.dumps(report, indent=1) + "\n")
    for name, part in report.items():
        print(
            f"{name}: {part['correct']}/{part['prompts']} correct, mean margin "
            f"{part['mean_margin']:.2f}, min {part['min_margin']:.2f}, "
            f"{part['seconds']:.0f}s"
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arms", nargs="+", default=list(ARMS), choices=list(ARMS))
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--no-prefix-caching", action="store_true")
    parser.add_argument("--dry", action="store_true", help="build prompts only")
    parser.add_argument("--model", type=Path, help="a local checkpoint, not the base")
    parser.add_argument(
        "--engine-args", type=json.loads, help="JSON, in place of the recipe's caches"
    )
    args = parser.parse_args()
    if args.summarize:
        summarize(args.output)
    else:
        run(
            args.output,
            args.arms,
            not args.no_prefix_caching,
            args.dry,
            args.model,
            args.engine_args,
        )


if __name__ == "__main__":
    main()

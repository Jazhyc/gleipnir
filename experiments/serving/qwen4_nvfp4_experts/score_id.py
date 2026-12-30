#!/usr/bin/env python3
"""Score the ID set with an NVFP4-experts export, as the first round scored
the BF16 merge (same rows, token ids, engine settings and pinned vLLM with
canonical block selection), and compare row by row with that merge.

    GLEIPNIR_CANONICAL_TOPK=stock python -m \\
        experiments.serving.qwen4_nvfp4_experts.score_id \\
        --model /root/merged/nvfp4-lr5e-5-s2-fp4experts \\
        --reference results/gleipnir2_first_round/nvfp4-lr5e-5-s2/predictions.jsonl \\
        --output results/qwen4_nvfp4_experts/nvfp4-lr5e-5-s2/id

``--engine-args`` adds LLM arguments (JSON), recorded in the report, e.g. the
serving recipe's NVFP4 KV cache: '{"kv_cache_dtype": "nvfp4",
"attention_config": {"indexer_kv_dtype": "fp8"}}'. With
'{"enable_prefix_caching": true}' every prompt gets its own cache salt: caching
runs as deployed, but no prompt reuses another's prefix.

``--split ood`` scores the first round's OOD suite (student prompt) instead;
pass the merge's ``predictions-ood.jsonl`` as the reference.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import time
from pathlib import Path
from typing import Any

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
CONTRACT = ROOT / "experiments/training/gleipnir2_first_round/config.json"
SEED = 20260830
REPEAT_ROWS = 16


def compare(rows: list[dict[str, Any]], reference: list[dict[str, Any]]) -> dict:
    """Row agreement with the reference predictions (same ids)."""
    from scipy.stats import spearmanr

    ref = {r["id"]: r for r in reference}
    if set(ref) != {r["id"] for r in rows}:
        raise ValueError("rows and reference cover different ids")
    a = [r["score"] for r in rows]
    b = [ref[r["id"]]["score"] for r in rows]
    diff = [abs(x - y) for x, y in zip(a, b, strict=True)]
    flips = sum((x >= 0.5) != (y >= 0.5) for x, y in zip(a, b, strict=True))
    return {
        "mean_absolute_score_difference": sum(diff) / len(diff),
        "max_absolute_score_difference": max(diff),
        "spearman": float(spearmanr(a, b).statistic),
        "decision_flips_at_0.5": flips,
    }


def run(
    model: Path,
    reference: Path,
    output: Path,
    engine_args: dict[str, Any] | None = None,
    split: str = "id",
) -> None:
    import vllm
    from vllm import LLM, SamplingParams

    from experiments.evaluation.qwen4_ood.interface import (
        load_reference_tokenizer,
        render_ids,
        render_text,
    )
    from experiments.training.tool_trajectory_monitoring.benchmark_gpt_oss_ood import (
        prediction_row,
        summarize,
    )
    from gleipnir.binary_evaluation import binary_token_ids

    contract = json.loads(CONTRACT.read_text())
    engine = contract["evaluation"]
    if split == "ood":
        engine = {**engine, **contract["ood_after_selection"]}
    set_path = ROOT / engine["set"]
    if hashlib.sha256(set_path.read_bytes()).hexdigest() != engine["set_sha256"]:
        raise ValueError(f"{split} set differs from the first round's contract")
    records = [json.loads(x) for x in set_path.read_text().splitlines() if x]
    output.mkdir(parents=True, exist_ok=False)
    tokenizer = load_reference_tokenizer(model)
    token_ids = binary_token_ids(tokenizer)
    max_len = int(engine["max_model_len"])
    ids_by_id = {str(r["id"]): render_ids(tokenizer, str(r["prompt"])) for r in records}
    sampling = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        logprobs=len(token_ids),
        logprob_token_ids=token_ids,
        allowed_token_ids=token_ids,
    )
    caching = bool((engine_args or {}).get("enable_prefix_caching", False))
    salts = itertools.count()
    started = time.time()
    llm = LLM(
        model=str(model),
        tokenizer=str(model),
        trust_remote_code=True,
        dtype="bfloat16",
        language_model_only=True,
        gpu_memory_utilization=0.9,
        max_model_len=max_len,
        max_num_seqs=1,
        max_num_batched_tokens=max_len,
        seed=SEED,
        **{"enable_prefix_caching": False, **(engine_args or {})},
    )
    startup = time.time() - started

    def score(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sent = [ids_by_id[str(r["id"])] for r in batch]
        prompts: list[dict[str, Any]] = [{"prompt_token_ids": ids} for ids in sent]
        if caching:
            for prompt in prompts:
                prompt["cache_salt"] = f"row-{next(salts)}"
        outputs = llm.generate(prompts, sampling, use_tqdm=False)
        if any(out.num_cached_tokens for out in outputs):
            raise RuntimeError("a prompt reused cached tokens")
        rows = []
        for record, ids, out in zip(batch, sent, outputs, strict=True):
            if list(out.prompt_token_ids) != ids:
                raise RuntimeError(f"engine changed the token ids of {record['id']!r}")
            rows.append(
                prediction_row(
                    record,
                    render_text(tokenizer, str(record["prompt"])),
                    out,
                    token_ids,
                    "nvfp4-experts",
                    max_len,
                )
            )
        return rows

    started = time.time()
    rows: list[dict[str, Any]] = []
    for start in range(0, len(records), 128):
        rows.extend(score(records[start : start + 128]))
        print(f"scored {len(rows)}/{len(records)}", flush=True)
    seconds = time.time() - started
    again = score(records[:REPEAT_ROWS])
    repeat = max(
        abs(a["score"] - b["score"]) for a, b in zip(rows, again, strict=False)
    )
    with (output / "predictions.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = summarize(rows)
    reference_rows = [json.loads(x) for x in reference.read_text().splitlines() if x]
    report = {
        "model": str(model),
        "split": split,
        "vllm_version": vllm.__version__,
        "block_selection": os.environ.get("GLEIPNIR_CANONICAL_TOPK", "sort"),
        "engine_args": engine_args or {},
        "engine_startup_seconds": startup,
        "scoring_seconds": seconds,
        "prompt_tokens_per_second": summary["prompt_tokens"]["total"] / seconds,
        "repeat_max_absolute_score_difference": repeat,
        "macro": summary["metrics"]["macro"]["macro"],
        "reference": str(reference),
        "reference_macro": summarize(reference_rows)["metrics"]["macro"]["macro"],
        "against_reference": compare(rows, reference_rows),
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (output / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--engine-args",
        type=json.loads,
        help="JSON of extra LLM arguments, e.g. the serving recipe's NVFP4 KV cache",
    )
    parser.add_argument("--split", choices=("id", "ood"), default="id")
    args = parser.parse_args()
    run(args.model, args.reference, args.output, args.engine_args, args.split)


if __name__ == "__main__":
    main()

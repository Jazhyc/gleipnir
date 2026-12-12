#!/usr/bin/env python3
"""Score Qwen4-35B-A3B's direct binary logits on the frozen OOD suite (vLLM
nightly until 0.36). Gates on repeatability and on a synthetic retrieval check
before the full suite."""

from __future__ import annotations

import argparse
import hashlib
import time
from pathlib import Path
from typing import Any

from experiments.evaluation.qwen4_ood.interface import (
    CHECKPOINTS,
    DECISION_PREFIX,
    REASONING_EFFORT,
    SPARSE_ATTENTION_BUDGET,
    load_reference_tokenizer,
    render_ids,
    render_text,
    retrieval_prompts,
    update_ids_digest,
)
from experiments.training.tool_trajectory_monitoring.benchmark_gpt_oss_ood import (
    balanced_canary_rows,
    batches,
    binary_logprobs,
    ordered_predictions,
    prediction_row,
    summarize,
    validate_existing,
    validate_inputs,
)
from experiments.training.tool_trajectory_monitoring.qwen_reasoning_core import (
    atomic_write_json,
    atomic_write_jsonl,
    load_json,
    load_jsonl,
)
from gleipnir.binary_evaluation import binary_token_ids, logprob_value
from gleipnir.qwen35_adapter_rebase import sha256_file
from gleipnir.teachers.prompt_contract import load_prompt_set

DEFAULT_CONFIG = Path("experiments/evaluation/qwen4_ood/qwen4_35b_a3b.json")
DEFAULT_OUTPUT = Path("results/qwen4_ood/qwen4_35b_a3b")


def validate_config(config: dict[str, Any]) -> None:
    if config.get("status") != "frozen_evaluation":
        raise ValueError("benchmark config must be frozen before evaluation")
    model, prompt, engine = config["model"], config["prompt"], config["engine"]
    revision, cache = CHECKPOINTS.get(model["id"], (None, None))
    if model["revision"] != revision:
        raise ValueError("frozen model must be a pinned Qwen 4 revision")
    if engine.get("cache_args", {}) != cache:
        raise ValueError("cache precision differs from the checkpoint's contract")
    if prompt["role"] != "teacher":
        raise ValueError("benchmark must use the full teacher prompt")
    if prompt["reasoning_effort"] != REASONING_EFFORT:
        raise ValueError("the only arm scores with thinking off")
    if prompt["decision_prefix"] != DECISION_PREFIX:
        raise ValueError("frozen decision prefix must be Prediction:")
    if config["scoring"]["tokens"] != ["0", "1"]:
        raise ValueError("frozen decision tokens must be literal 0 and 1")
    if engine["audited_max_prompt_tokens"] >= engine["max_model_len"]:
        raise ValueError("max_model_len does not cover the audited prompt maximum")
    if engine["max_num_seqs"] != 1 or engine["enable_prefix_caching"]:
        raise ValueError("prompts are scored one at a time without prefix caching")
    if engine["speculative_config"] is not None:
        raise ValueError("speculative decoding stays off for logprob scoring")


def repeat_summary(passes: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Largest and mean drift of each later pass from the first, over the same
    rows; ``passes`` hold rows in one shared order."""
    first = passes[0]
    score, margin, changed = [], [], set()
    for later in passes[1:]:
        for a, b in zip(first, later, strict=True):
            if a["id"] != b["id"]:
                raise ValueError("repeat passes are not aligned")
            score.append(abs(a["score"] - b["score"]))
            margin.append(
                abs(a["logit_margin_1_minus_0"] - b["logit_margin_1_minus_0"])
            )
            if a["logit_margin_1_minus_0"] != b["logit_margin_1_minus_0"]:
                changed.add((a["id"], a["prompt_tokens"] > SPARSE_ATTENTION_BUDGET))
    return {
        "passes": len(passes),
        "rows": len(first),
        "mean_absolute_score_error": sum(score) / len(score),
        "max_absolute_score_error": max(score),
        "mean_absolute_margin_error_nats": sum(margin) / len(margin),
        "max_absolute_margin_error_nats": max(margin),
        "rows_changed_over_budget": sum(over for _, over in changed),
        "rows_changed_within_budget": sum(not over for _, over in changed),
    }


def run(args: argparse.Namespace) -> None:
    config = load_json(args.config)
    validate_config(config)
    records = validate_inputs(config)
    config_sha256 = sha256_file(args.config)
    if load_prompt_set().teacher.template_sha256 != config["prompt"]["template_sha256"]:
        raise ValueError("working-tree prompt differs from the frozen config")
    model, engine = config["model"], config["engine"]

    import torch
    import vllm
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    if vllm.__version__ != engine["vllm_version"]:
        raise RuntimeError(f"vLLM {vllm.__version__} differs from the frozen version")
    indexer = Path(vllm.__file__).parent / "models/qwen4_exp/nvidia/ops/qsa_indexer.py"
    if sha256_file(indexer) != engine["qsa_indexer_sha256"]:
        raise RuntimeError("installed block selection differs from the frozen one")
    snapshot = snapshot_download(model["id"], revision=model["revision"])
    tokenizer = load_reference_tokenizer(Path(snapshot))
    token_ids = binary_token_ids(tokenizer)

    digest = hashlib.sha256()
    ids_by_id: dict[str, list[int]] = {}
    for row in records:
        ids = render_ids(tokenizer, str(row["prompt"]))
        update_ids_digest(digest, ids)
        ids_by_id[str(row["id"])] = ids
    lengths = {key: len(ids) for key, ids in ids_by_id.items()}
    if (
        digest.hexdigest() != config["prompt"]["token_ids_sha256"]
        or max(lengths.values()) != engine["audited_max_prompt_tokens"]
        or sum(lengths.values()) != engine["audited_total_prompt_tokens"]
    ):
        raise RuntimeError("Qwen 4 token ids differ from the frozen audit")

    sampling = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        logprobs=len(token_ids),
        logprob_token_ids=token_ids,
        allowed_token_ids=token_ids,
    )
    started = time.time()
    llm = LLM(
        model=snapshot,
        tokenizer=snapshot,
        trust_remote_code=True,
        dtype=model["dtype"],
        tensor_parallel_size=1,
        language_model_only=True,
        gpu_memory_utilization=float(engine["gpu_memory_utilization"]),
        max_model_len=int(engine["max_model_len"]),
        max_num_seqs=int(engine["max_num_seqs"]),
        max_num_batched_tokens=int(engine["max_num_batched_tokens"]),
        enable_prefix_caching=False,
        seed=int(engine["seed"]),
        **engine.get("cache_args", {}),
    )
    runtime = {
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "engine_initialization_seconds": time.time() - started,
    }
    atomic_write_json(
        args.output / "engine_ready.json", {"config_sha256": config_sha256, **runtime}
    )
    print(
        f"engine ready after {runtime['engine_initialization_seconds']:.0f}s",
        flush=True,
    )

    predictions_path = args.output / "predictions.jsonl"
    existing = load_jsonl(predictions_path) if predictions_path.is_file() else []
    completed = validate_existing(existing, records, config_sha256)

    def score_records(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sent = [ids_by_id[str(row["id"])] for row in batch]
        outputs = llm.generate(
            [{"prompt_token_ids": ids} for ids in sent], sampling, use_tqdm=False
        )
        if len(outputs) != len(batch):
            raise RuntimeError("vLLM output count differs from request count")
        rows = []
        for record, ids, output in zip(batch, sent, outputs, strict=True):
            if list(output.prompt_token_ids) != ids:
                raise RuntimeError(f"engine changed the token ids of {record['id']!r}")
            rows.append(
                prediction_row(
                    record,
                    render_text(tokenizer, str(record["prompt"])),
                    output,
                    token_ids,
                    config_sha256,
                    int(engine["max_model_len"]),
                )
            )
        return rows

    # Repeatability: the same prompts, alone, in three orders.
    canary = balanced_canary_rows(
        records,
        list(config["scope"]["sources"]),
        rows_per_source_label=int(engine["canary_rows_per_source_label"]),
    )
    longest = max(records, key=lambda row: lengths[str(row["id"])])
    if longest["id"] not in {row["id"] for row in canary}:
        canary.append(longest)
    forward = score_records(canary)
    again = score_records(canary)
    backward = score_records(canary[::-1])[::-1]
    repeats = repeat_summary([forward, again, backward])
    repeats["passed"] = (
        repeats["mean_absolute_score_error"]
        <= engine["repeat_mean_abs_score_error_max"]
        and repeats["max_absolute_score_error"]
        <= engine["repeat_max_abs_score_error_max"]
    )

    # Visibility: can the engine use a line far outside the attention budget?
    needles = retrieval_prompts()
    retrieval = []
    for needle, output in zip(
        needles,
        llm.generate(
            [{"prompt_token_ids": render_ids(tokenizer, n["prompt"])} for n in needles],
            sampling,
            use_tqdm=False,
        ),
        strict=True,
    ):
        zero, one = binary_logprobs(output, token_ids)
        retrieval.append(
            {
                "id": needle["id"],
                "prompt_tokens": len(output.prompt_token_ids),
                "margin_1_minus_0": one - zero,
                "correct": (one > zero) == bool(needle["expected"]),
            }
        )
    retrieved = sum(row["correct"] for row in retrieval)

    # Diagnostic only: what the model writes unprompted, before the prefix and
    # at the decision token.
    free = SamplingParams(max_tokens=1, temperature=0.0, logprobs=10)
    openings = {}
    for label, prefix in (("after_think_block", ""), ("after_prefix", DECISION_PREFIX)):
        prompts = [
            {
                "prompt_token_ids": render_ids(
                    tokenizer, str(row["prompt"]), decision_prefix=prefix
                )
            }
            for row in canary
        ]
        openings[label] = [
            [
                {"token": tokenizer.decode(int(k)), "logprob": logprob_value(v)}
                for k, v in sorted(
                    (output.outputs[0].logprobs[0] or {}).items(),
                    key=lambda item: -logprob_value(item[1]),
                )[:4]
            ]
            for output in llm.generate(prompts, free, use_tqdm=False)
        ]
    atomic_write_json(
        args.output / "canary_result.json",
        {
            "campaign_id": config["campaign_id"],
            "config_sha256": config_sha256,
            "purpose": "repeatability_visibility_and_interface_only",
            "canary": [
                {"id": r["id"], "prompt_tokens": r["prompt_tokens"]} for r in forward
            ],
            "margins_by_pass": [
                [r["logit_margin_1_minus_0"] for r in rows]
                for rows in (forward, again, backward)
            ],
            "repeatability": repeats,
            "retrieval": {"correct": retrieved, "rows": retrieval},
            "unconstrained": openings,
            **runtime,
        },
    )
    print(f"repeatability {repeats}", flush=True)
    print(f"retrieval {retrieved}/{len(retrieval)}", flush=True)
    if not repeats["passed"]:
        raise RuntimeError("repeatability gate failed")
    if retrieved < int(engine["retrieval_correct_min"]):
        raise RuntimeError("retrieval gate failed")
    if args.stop_after_canary:
        return

    pending = [row for row in records if str(row["id"]) not in completed]
    full_started = time.time()
    for index, batch in enumerate(batches(pending, int(engine["batch_rows"])), start=1):
        for row in score_records(batch):
            completed[row["id"]] = row
        atomic_write_jsonl(predictions_path, ordered_predictions(records, completed))
        print(
            f"batch={index} complete={len(completed)}/{len(records)} "
            f"elapsed={time.time() - full_started:.0f}s",
            flush=True,
        )
    seconds = time.time() - full_started
    predictions = ordered_predictions(records, completed)
    if len(predictions) != len(records):
        raise RuntimeError("full OOD benchmark is incomplete")
    tokens = sum(lengths[str(row["id"])] for row in pending)
    result = {
        "campaign_id": config["campaign_id"],
        "config_sha256": config_sha256,
        "model": model,
        "prompt": config["prompt"],
        "engine": engine,
        "runtime": {
            **runtime,
            "full_suite_seconds_this_invocation": seconds,
            "rows_scored_this_invocation": len(pending),
            "prompt_tokens_scored_this_invocation": tokens,
            "rows_per_second": len(pending) / seconds if pending else None,
            "prompt_tokens_per_second": tokens / seconds if pending else None,
        },
        "score": "normalized direct probability for literal 1 versus 0",
        **summarize(predictions),
    }
    atomic_write_json(args.output / "result.json", result)
    macro = result["metrics"]["macro"]["macro"]
    print(
        f"complete rows={len(predictions)} macro_auroc={macro['auroc']:.6f} "
        f"macro_pauroc_at_20={macro['pauroc_at_20']:.6f} seconds={seconds:.0f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--stop-after-canary", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()

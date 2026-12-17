"""Score one arm's merged checkpoint on the ID set in the pinned vLLM nightly:
repeatability canary, master-to-serving parity against ``reference.json``,
then all 3,012 rows (one sequence at a time, as the base model's screen).

    python -m experiments.training.gleipnir2_first_round.score fast-lr5e-5
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from experiments.evaluation.qwen4_ood.interface import (
    load_reference_tokenizer,
    render_ids,
    render_text,
)
from experiments.evaluation.qwen4_ood.score import repeat_summary
from experiments.training.tool_trajectory_monitoring.benchmark_gpt_oss_ood import (
    prediction_row,
    summarize,
)
from gleipnir.binary_evaluation import binary_token_ids
from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/gleipnir2_first_round"
MERGED = Path("/root/merged")
VLLM_VERSION = "0.35.0rc1.dev879+g926d5b192"
# canonical_topk.py applied (experiments/evaluation/qwen4_ood/qwen4_35b_a3b.json).
INDEXER_SHA256 = "9a0fdf4d7b316bfb3d5f08d19723e59460b656002c1affc9b3e20bfa96e78947"
SEED = 20260830


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pearson(x: list[float], y: list[float]) -> float:
    n = len(x)
    mx, my = sum(x) / n, sum(y) / n
    sxy = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    sxx = sum((a - mx) ** 2 for a in x)
    syy = sum((b - my) ** 2 for b in y)
    return sxy / (sxx * syy) ** 0.5 if sxx and syy else float("nan")


def parity(
    reference: dict[str, Any], served: list[dict[str, Any]], gates: dict
) -> dict:
    by_id = {row["id"]: row for row in reference["rows"]}
    if set(by_id) != {row["id"] for row in served}:
        raise ValueError("served parity rows differ from the reference rows")
    master = [by_id[row["id"]]["adapted"] for row in served]
    serving = [row["score"] for row in served]
    base = [by_id[row["id"]]["base"] for row in served]
    mae = sum(abs(a - b) for a, b in zip(master, serving, strict=True)) / len(served)
    effect = sum(abs(a - b) for a, b in zip(master, base, strict=True)) / len(served)
    correlation = pearson(master, serving)
    return {
        "rows": len(served),
        "mean_absolute_difference": mae,
        "max_absolute_difference": max(
            abs(a - b) for a, b in zip(master, serving, strict=True)
        ),
        "correlation": correlation,
        "adapter_effect": effect,
        "passed": mae <= gates["parity_max_mean_absolute_difference"]
        and correlation >= gates["parity_min_correlation"]
        and effect >= gates["parity_min_adapter_effect"],
    }


def split_engine(contract: dict[str, Any], split: str) -> dict[str, Any]:
    """The evaluation settings of ``split``: the round's, with the
    post-selection overrides for OOD and the teacher prompt."""
    engine = contract["evaluation"]
    if split == "id":
        return engine
    if split == "ood":
        return {**engine, **contract["ood_after_selection"]}
    if split in ("id-teacher", "ood-teacher"):
        part = split.removesuffix("-teacher")
        return {**engine, **contract["teacher_prompt_after_selection"][part]}
    raise ValueError(f"unknown split {split!r}")


def run(arm: str, splits: list[str] | str = "id") -> None:
    """Score ``splits`` in order with one engine (one merge, one start-up)."""
    splits = [splits] if isinstance(splits, str) else list(splits)
    contract = json.loads((HERE / "config.json").read_text())
    gates = contract["gates"]
    engines = {split: split_engine(contract, split) for split in splits}
    if len({int(e["max_model_len"]) for e in engines.values()}) != 1:
        raise ValueError("these splits need different engines; score them apart")
    if "id" in splits and splits[0] != "id":
        raise ValueError("ID goes first: later splits reuse its parity gate")
    out = OUTPUT / arm
    merged = MERGED / arm
    merge = json.loads((out / "merge.json").read_text())
    reference = json.loads((out / "reference.json").read_text())
    for shard, digest in merge["shards_sha256"].items():
        if sha256(merged / shard) != digest:
            raise ValueError(f"merged shard {shard} differs from its merge receipt")
    for split, engine in engines.items():
        if sha256(ROOT / engine["set"]) != engine["set_sha256"]:
            raise ValueError(f"{split} set differs from the contract")

    import torch
    import vllm
    from vllm import LLM, SamplingParams

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"vLLM {vllm.__version__} differs from {VLLM_VERSION}")
    indexer = Path(vllm.__file__).parent / "models/qwen4_exp/nvidia/ops/qsa_indexer.py"
    if sha256(indexer) != INDEXER_SHA256:
        raise RuntimeError("block selection is not the canonical one")
    tokenizer = load_reference_tokenizer(merged)
    token_ids = binary_token_ids(tokenizer)
    max_len = int(next(iter(engines.values()))["max_model_len"])
    sampling = SamplingParams(
        max_tokens=1,
        temperature=0.0,
        logprobs=len(token_ids),
        logprob_token_ids=token_ids,
        allowed_token_ids=token_ids,
    )
    started = time.time()
    llm = LLM(
        model=str(merged),
        tokenizer=str(merged),
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        language_model_only=True,
        gpu_memory_utilization=0.9,
        max_model_len=max_len,
        max_num_seqs=1,
        max_num_batched_tokens=max_len,
        enable_prefix_caching=False,
        seed=SEED,
    )
    runtime = {
        "vllm_version": vllm.__version__,
        "torch_version": torch.__version__,
        "gpu_name": torch.cuda.get_device_name(0),
        "engine_initialization_seconds": time.time() - started,
        "splits_on_this_engine": splits,
    }
    print(
        f"engine ready after {runtime['engine_initialization_seconds']:.0f}s",
        flush=True,
    )
    config_sha256 = sha256(HERE / "config.json")
    for split in splits:
        score_split(
            split, engines[split], out, reference, gates, contract, arm, llm,
            sampling, tokenizer, token_ids, max_len, runtime, config_sha256, merge,
        )  # fmt: skip


def score_split(
    split: str,
    engine: dict[str, Any],
    out: Path,
    reference: dict[str, Any],
    gates: dict[str, Any],
    contract: dict[str, Any],
    arm: str,
    llm: Any,
    sampling: Any,
    tokenizer: Any,
    token_ids: list[int],
    max_len: int,
    runtime: dict[str, Any],
    config_sha256: str,
    merge: dict[str, Any],
) -> None:
    suffix = "" if split == "id" else f"-{split}"
    if split != "id":
        # Post-selection checks: this adapter already passed ID parity.
        id_gates = json.loads((out / "serving_gates.json").read_text())
        if not (id_gates["parity"]["passed"] or "waived" in id_gates["parity"]):
            raise ValueError("the adapter has not passed master-to-serving parity")
    set_path = ROOT / engine["set"]
    records = [json.loads(line) for line in set_path.read_text().splitlines() if line]
    ids_by_id = {str(r["id"]): render_ids(tokenizer, str(r["prompt"])) for r in records}

    def score(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sent = [ids_by_id[str(r["id"])] for r in batch]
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
                    max_len,
                )
            )
        return rows

    by_id = {str(r["id"]): r for r in records}
    if split == "id":
        canary = [by_id[row["id"]] for row in reference["rows"]]
    else:
        canary = [
            r
            for source in engine["sources"]
            for label in (0, 1)
            for r in [
                x
                for x in records
                if x["metadata"]["source_dataset"] == source
                and int(x["metadata"]["ground_truth"]) == label
            ][: gates["parity_rows_per_source_label"]]
        ]
    forward, again = score(canary), score(canary)
    backward = score(canary[::-1])[::-1]
    repeats = repeat_summary([forward, again, backward])
    repeats["passed"] = (
        repeats["mean_absolute_score_error"] <= gates["repeat_mean_abs_score_error_max"]
        and repeats["max_absolute_score_error"]
        <= gates["repeat_max_abs_score_error_max"]
    )
    agreement = (
        parity(reference, forward, gates)
        if split == "id"
        else {"passed": True, "reused": "serving_gates.json (ID parity)"}
    )
    waiver = contract.get("parity_waivers", {}).get(arm) if split == "id" else None
    if waiver is not None and not agreement["passed"]:
        # Recorded in config.json before scoring; repeatability still gates.
        agreement = {**agreement, "waived": waiver}
    gate = {"repeatability": repeats, "parity": agreement, "runtime": runtime}
    (out / f"serving_gates{suffix}.json").write_text(json.dumps(gate, indent=2) + "\n")
    print(f"gates: repeat {repeats['passed']} parity {agreement}", flush=True)
    if not (repeats["passed"] and (agreement["passed"] or "waived" in agreement)):
        raise SystemExit(f"serving gates failed; {split} scoring not started")

    started = time.time()
    rows: list[dict[str, Any]] = []
    for start in range(0, len(records), 128):
        rows.extend(score(records[start : start + 128]))
        print(f"scored {len(rows)}/{len(records)}", flush=True)
    seconds = time.time() - started
    if len({r["id"] for r in rows}) != len(records):
        raise RuntimeError(f"missing or duplicated {split} rows")
    with (out / f"predictions{suffix}.jsonl").open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    summary = summarize(rows)
    summary["scoring_seconds"] = seconds
    summary["prompt_tokens_per_second"] = summary["prompt_tokens"]["total"] / seconds
    summary["merged_shards_sha256"] = merge["shards_sha256"]
    (out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n")
    macro = summary["metrics"]["macro"]
    print(f"done in {seconds:.0f}s: {json.dumps(macro)[:400]}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("arm")
    parser.add_argument(
        "--split",
        action="append",
        choices=("id", "ood", "id-teacher", "ood-teacher"),
        help="repeat to score several splits with one engine (ID first); default id",
    )
    args = parser.parse_args()
    run(args.arm, args.split or ["id"])


if __name__ == "__main__":
    main()

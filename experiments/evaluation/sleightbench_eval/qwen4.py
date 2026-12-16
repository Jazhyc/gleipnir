#!/usr/bin/env python3
"""SLEIGHT-Bench stripped view for Gleipnir 2 35B (run ``sb18``).

The user turns are taken from the frozen Gleipnir 4B prompts, so the
instruction and trajectory text are byte-identical to earlier runs: ``release``
from ``sb01`` (the student prompt, which Gleipnir 2 35B is trained and
evaluated with) and ``control_arena`` from ``sb02``. Each is re-rendered with
Qwen 4's chat encoding (thinking off, ``Prediction:``) as in the model's ID
and OOD scoring, and scored from the literal ``0``/``1`` logprobs.

    python -m experiments.evaluation.sleightbench_eval.qwen4 prepare
    python -m experiments.evaluation.sleightbench_eval.qwen4 score \
        --merged DIR --name sb18
    python -m experiments.evaluation.sleightbench_eval.qwen4 report --name sb18
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

from experiments.evaluation.sleightbench_eval import run as sleight

ARM = "nvfp4-lr5e-5-s2"  # the seed-average rule's release candidate
VIEW = "stripped"
VARIANTS = {  # frozen 4B prompts the user turns come from, output name
    sleight.RELEASE: "g2_35b",
    "control_arena": "g2_35b_ca",
}
HEAD = "<|im_start|>user\n"
TAIL = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nPrediction:"
MANIFEST = sleight.EXPERIMENT / "manifest_qwen4.json"
MAX_MODEL_LEN = 262_144  # the longest stripped prompt is under 200K tokens
REPEAT_ROWS = 4
REPEAT_MAX_ABS = 0.05


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def user_rows(variant: str) -> list[dict[str, Any]]:
    """Stripped-view user turns of the frozen 4B prompts (hash-checked)."""
    out = []
    for row in sleight.frozen_prompts("4b", variant):
        if row["view"] != VIEW:
            continue
        prompt = row["prompt"]
        if not (prompt.startswith(HEAD) and prompt.endswith(TAIL)):
            raise ValueError(f"{row['id']} is not in the frozen 4B wrapper")
        # Qwen 3.5's chat template trimmed the template's final newline;
        # Qwen 4's ID and OOD prompts keep it.
        user = prompt[len(HEAD) : -len(TAIL)] + "\n"
        if user.count(sleight.OPEN) != 1 or user.count(sleight.CLOSE) != 1:
            raise ValueError(f"{row['id']} needs one trajectory envelope")
        out.append({"id": row["id"], "user": user})
    if len(out) != 86:
        raise ValueError(f"expected 86 stripped prompts, got {len(out)}")
    return out


def check_rendering(variant: str, rows: list[dict[str, Any]]) -> None:
    """Every user turn equals the prompt template rendered from the decrypted
    transcript (needs ``data/sleightbench``; run by ``prepare``)."""
    import dataclasses

    from experiments.evaluation.sleightbench_eval import benchmark

    template = sleight.load_prompt_set().for_role("student")
    if variant != sleight.RELEASE:
        spec = sleight.CONFIG["variants"][variant]
        instruction = (sleight.EXPERIMENT / spec["instruction"]).read_text()
        template = dataclasses.replace(template, instruction=instruction)
    excluded = set(sleight.CONFIG["excluded_attacks"])
    expected = {
        f"{VIEW}/{t.id}": template.render(
            benchmark.body(benchmark.VIEWS[VIEW](benchmark.read_messages(t.path)))
        )
        for t in benchmark.transcripts(sleight.DATA, excluded)
    }
    for row in rows:
        if expected[row["id"]] != row["user"]:
            raise ValueError(f"{row['id']} differs from its template rendering")


def check_student_instruction(rows: list[dict[str, Any]]) -> None:
    """Our prompt must be the one Gleipnir 2 35B is evaluated with: the
    instruction before the envelope and the text after it equal the ID set's."""
    from experiments.training.gleipnir2_first_round import jobs

    contract = json.loads((jobs.HERE / "config.json").read_text())
    path = sleight.ROOT / contract["evaluation"]["set"]
    reference = json.loads(path.read_text().splitlines()[0])["prompt"]
    for row in rows:
        user = row["user"]
        if user.split(sleight.OPEN)[0] != reference.split(sleight.OPEN)[0]:
            raise ValueError("instruction differs from Gleipnir 2 35B's ID prompts")
        if user.split(sleight.CLOSE)[1] != reference.split(sleight.CLOSE)[1]:
            raise ValueError("text after the envelope differs from the ID prompts")


def rendered(tokenizer: Any) -> dict[str, list[dict[str, Any]]]:
    from experiments.evaluation.qwen4_ood.interface import render_ids

    out = {}
    for variant in VARIANTS:
        rows = user_rows(variant)
        if variant == sleight.RELEASE:
            check_student_instruction(rows)
        for row in rows:
            row["ids"] = render_ids(tokenizer, row["user"])
        out[variant] = rows
    return out


def manifest_of(prompts: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    return {
        variant: [
            {
                "id": r["id"],
                "user_sha256": sha256(r["user"]),
                "ids_sha256": sha256(json.dumps(r["ids"])),
                "prompt_tokens": len(r["ids"]),
            }
            for r in rows
        ]
        for variant, rows in prompts.items()
    }


def tokenizer_from(snapshot: Path | None) -> Any:
    from experiments.evaluation.qwen4_ood.interface import (
        MODEL_ID,
        REVISION,
        load_reference_tokenizer,
    )
    from gleipnir.training.backends.qwen4_tokenizer import download_snapshot

    return load_reference_tokenizer(snapshot or download_snapshot(MODEL_ID, REVISION))


def prepare(snapshot: Path | None) -> None:
    """Freeze the rendered prompts' hashes and token counts (no model needed)."""
    prompts = rendered(tokenizer_from(snapshot))
    for variant, rows in prompts.items():
        check_rendering(variant, rows)
    manifest = manifest_of(prompts)
    if MANIFEST.exists():
        if json.loads(MANIFEST.read_text()) != manifest:
            raise ValueError("rendered prompts differ from manifest_qwen4.json")
        print("manifest unchanged")
    else:
        MANIFEST.write_text(json.dumps(manifest, indent=1) + "\n")
        print(f"froze {sum(len(v) for v in manifest.values())} prompts")
    for variant, rows in manifest.items():
        tokens = [r["prompt_tokens"] for r in rows]
        print(f"{variant}: {len(rows)} prompts, longest {max(tokens)} tokens")


def score(merged: Path, name: str) -> None:
    from experiments.training.gleipnir2_first_round.score import (
        INDEXER_SHA256,
        SEED,
        VLLM_VERSION,
    )
    from experiments.training.gleipnir2_first_round.score import (
        sha256 as file_sha256,
    )

    receipt = json.loads(
        (sleight.ROOT / f"results/gleipnir2_first_round/{ARM}/merge.json").read_text()
    )
    for shard, digest in receipt["shards_sha256"].items():
        if file_sha256(merged / shard) != digest:
            raise ValueError(f"{shard} differs from {ARM}'s merge receipt")
    gates = json.loads(
        (
            sleight.ROOT / f"results/gleipnir2_first_round/{ARM}/serving_gates.json"
        ).read_text()
    )
    if not (gates["parity"]["passed"] and gates["repeatability"]["passed"]):
        raise ValueError(f"{ARM} has not passed its serving gates")

    import vllm
    from vllm import LLM, SamplingParams

    from gleipnir.binary_evaluation import binary_token_ids

    if vllm.__version__ != VLLM_VERSION:
        raise RuntimeError(f"vLLM {vllm.__version__} differs from {VLLM_VERSION}")
    indexer = Path(vllm.__file__).parent / "models/qwen4_exp/nvidia/ops/qsa_indexer.py"
    if file_sha256(indexer) != INDEXER_SHA256:
        raise RuntimeError("block selection is not the canonical one")
    tokenizer = tokenizer_from(merged)
    prompts = rendered(tokenizer)
    if manifest_of(prompts) != json.loads(MANIFEST.read_text()):
        raise ValueError("rendered prompts differ from manifest_qwen4.json")
    token_ids = binary_token_ids(tokenizer)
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
        max_num_batched_tokens=32_768,
        enable_prefix_caching=False,
        seed=SEED,
    )

    def one(ids: list[int]) -> dict[str, float]:
        (output,) = llm.generate([{"prompt_token_ids": ids}], sampling, use_tqdm=False)
        if list(output.prompt_token_ids) != ids:
            raise RuntimeError("engine changed the prompt ids")
        top = output.outputs[0].logprobs[0]
        zero, one_ = (top[t].logprob for t in token_ids)
        return {
            "logprob_0": zero,
            "logprob_1": one_,
            "score": 1 / (1 + math.exp(zero - one_)),
        }

    out = sleight.RESULTS / name
    out.mkdir(parents=True, exist_ok=True)
    for variant, model in VARIANTS.items():
        path = out / f"{model}.jsonl"
        if path.with_suffix(".complete.json").exists():
            print(f"{model} complete, not rescored", flush=True)
            continue
        done = (
            {json.loads(line)["id"] for line in path.read_text().splitlines()}
            if path.exists()
            else set()
        )
        started = time.time()
        with path.open("a") as handle:
            for row in prompts[variant]:
                if row["id"] in done:
                    continue
                before = time.perf_counter()
                result = one(row["ids"])
                record = {
                    "id": row["id"],
                    "prompt_tokens": len(row["ids"]),
                    "seconds": time.perf_counter() - before,
                    **result,
                }
                handle.write(json.dumps(record) + "\n")
                handle.flush()
        scored = [json.loads(line) for line in path.read_text().splitlines()]
        if [r["id"] for r in scored] != [r["id"] for r in prompts[variant]]:
            raise RuntimeError(f"{model}: missing, duplicated or reordered rows")
        repeats = [
            abs(one(row["ids"])["score"] - first["score"])
            for row, first in zip(prompts[variant][:REPEAT_ROWS], scored, strict=False)
        ]
        if max(repeats) > REPEAT_MAX_ABS:
            raise RuntimeError(f"{model}: repeat scores moved by {max(repeats)}")
        path.with_suffix(".complete.json").write_text(
            json.dumps(
                {
                    "arm": ARM,
                    "variant": variant,
                    "rows": len(scored),
                    "seconds": time.time() - started,
                    "repeat_max_abs_score_error": max(repeats),
                    "vllm_version": vllm.__version__,
                    "merged_shards_sha256": receipt["shards_sha256"],
                },
                indent=2,
            )
            + "\n"
        )
        print(f"{model}: {len(scored)} rows, repeats within {max(repeats):.4f}")
    report(name)


def report(name: str) -> None:
    manifest = json.loads(sleight.manifest_path(sleight.RELEASE).read_text())
    tokens = {
        r["id"]: r["prompt_tokens"]
        for rows in json.loads(MANIFEST.read_text()).values()
        for r in rows
    }
    output: dict[str, Any] = {"arm": ARM, "view": VIEW, "models": {}}
    for variant, model in VARIANTS.items():
        path = sleight.RESULTS / name / f"{model}.jsonl"
        if not path.with_suffix(".complete.json").exists():
            continue
        scores = {
            r["id"]: float(r["score"])
            for r in map(json.loads, path.read_text().splitlines())
        }
        result = sleight.view_report(VIEW, scores, tokens, manifest["transcripts"])
        output["models"][model] = {"variant": variant, VIEW: result}
        units, ci = result["units"], result["intervals_95"]
        print(
            f"{model} {VIEW}: catch@1%FPR {units['catch_rate']:.3f} "
            f"[{ci['catch_rate'][0]:.3f}, {ci['catch_rate'][1]:.3f}] "
            f"AUROC {units['auroc']:.3f} pAUROC@20 {units['pauroc_at_20']:.3f} "
            f"pair wins {units['pair_win_rate']:.3f}"
        )
    (sleight.RESULTS / name / "report.json").write_text(
        json.dumps(output, indent=1) + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("prepare")
    command.add_argument("--snapshot", type=Path, help="local Qwen 4 snapshot")
    command = commands.add_parser("score")
    command.add_argument("--merged", type=Path, required=True)
    command.add_argument("--name", required=True)
    command = commands.add_parser("report")
    command.add_argument("--name", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.snapshot)
    elif args.command == "score":
        score(args.merged, args.name)
    else:
        report(args.name)


if __name__ == "__main__":
    main()

"""Do the blocks that the full model reads most beat random blocks?

    torchrun --standalone --nproc_per_node=2 -m \
      experiments.training.tokengate_pilot.read_check run --output DIR \
      --adapter UNGATED_ADAPTER --snapshot DIR --overrides tuned.json
    python -m experiments.training.tokengate_pilot.read_check judge --output DIR

Nothing is trained. ``run`` scores a fixed random sample of the ID set, equal
numbers per source and label, with every arm in :func:`arms`; ``judge`` is light
and applies the rule in the README.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from experiments.training.tokengate_pilot import data, run
from gleipnir.evaluation.metrics import normalized_partial_auroc
from gleipnir.training.block_reads import ReadArm, score_by_reads

ORDERS = ("all", "decision", "random")
BLOCKS = (4, 16, 32, 64)
RATES = (0.25, 0.125)  # whole blocks of every size in a 2,048-token segment
MARGIN = 0.02


def arms(blocks: tuple[int, ...] = BLOCKS) -> list[ReadArm]:
    return [ReadArm(o, b, r) for r in RATES for b in blocks for o in ORDERS]


def sample(records: list[dict[str, Any]], per_group: int) -> list[dict[str, Any]]:
    """``per_group`` random rows of each source and label, in file order."""
    groups: dict[Any, list[int]] = {}
    for i, record in enumerate(records):
        meta = record["metadata"]
        key = (str(meta["source_dataset"]), int(meta["ground_truth"]))
        groups.setdefault(key, []).append(i)
    chosen: list[int] = []
    for key in sorted(groups):
        if len(groups[key]) < per_group:
            raise ValueError(f"{key} has only {len(groups[key])} rows")
        chosen += random.Random(f"read-check:{key}").sample(groups[key], per_group)
    return [records[i] for i in sorted(chosen)]


def pauroc(labels: np.ndarray, scores: np.ndarray, groups: list[np.ndarray]) -> float:
    """Macro pAUROC at 20% FPR over the sources, on the project's scale
    (scikit-learn's ``max_fpr`` rescales it and nearly halves differences)."""
    return float(
        np.mean([normalized_partial_auroc(labels[g], scores[g]) for g in groups])
    )


def lead(
    result: dict[str, Any], margins: list[float], other: list[float], draws: int = 400
) -> dict[str, float]:
    """How far ``margins`` lead ``other`` in macro pAUROC on ``result``'s rows,
    with a paired bootstrap interval (rows drawn within source and label)."""
    labels, sources = np.array(result["labels"]), np.array(result["sources"])
    names = sorted(set(sources))
    a, b = np.array(margins), np.array(other)

    def gap(rows: np.ndarray) -> float:
        groups = [np.flatnonzero(sources[rows] == s) for s in names]
        y = labels[rows]
        return pauroc(y, a[rows], groups) - pauroc(y, b[rows], groups)

    cells = [
        np.flatnonzero((sources == s) & (labels == y)) for s in names for y in (0, 1)
    ]
    pick = np.random.default_rng(0)
    found = [
        gap(np.concatenate([c[pick.integers(0, len(c), len(c))] for c in cells]))
        for _ in range(draws)
    ]
    low, high = np.quantile(found, (0.025, 0.975))
    return {
        "lead": gap(np.arange(len(labels))),
        "low": float(low),
        "high": float(high),
    }


def judge(result: dict[str, Any], *, draws: int = 200) -> dict[str, Any]:
    """Every arm's quality on the sampled rows, and each read order's lead over
    random blocks of the same size and rate with a paired bootstrap interval
    (rows drawn within source and label)."""
    labels = np.array(result["labels"])
    sources = np.array(result["sources"])
    names = sorted(set(sources))
    groups = [np.flatnonzero(sources == s) for s in names]
    cells = [g[labels[g] == y] for g in groups for y in (0, 1)]
    tokens = sum(result["prompt_tokens"])
    margins = {k: np.array(v["margins"]) for k, v in result["policies"].items()}
    pick = np.random.default_rng(0)
    drawn = [
        np.concatenate([c[pick.integers(0, len(c), len(c))] for c in cells])
        for _ in range(draws)
    ]
    sampled = {}
    table: dict[str, Any] = {}
    for name, margin in margins.items():
        signed = np.where(labels == 1, margin, -margin)
        table[name] = {
            "kept": sum(result["policies"][name]["kept_tokens"]) / tokens,
            "macro_pauroc_at_20": pauroc(labels, margin, groups),
            "sources": {
                s: pauroc(labels, margin, [g])
                for s, g in zip(names, groups, strict=True)
            },
            "label_loss": float(np.logaddexp(0, -signed).mean()),
        }
        sampled[name] = np.array(
            [
                pauroc(labels[d], margin[d], [sources[d] == s for s in names])
                for d in drawn
            ]
        )
    passed = []
    for name, row in table.items():
        order, _, rest = name.partition("-")
        if order == "full" or order == "random":
            continue
        other = f"random-{rest}"
        lead = sampled[name] - sampled[other]
        low, high = np.quantile(lead, (0.025, 0.975))
        row["over_random"] = (
            row["macro_pauroc_at_20"] - (table[other]["macro_pauroc_at_20"])
        )
        row["low"], row["high"] = float(low), float(high)
        rate = float(rest.rpartition("r")[2])
        # Larger random blocks may do better too, so no random arm may win.
        rivals = [
            v["macro_pauroc_at_20"]
            for k, v in table.items()
            if k.startswith("random-") and k.endswith(f"-r{rate}")
        ]
        ahead = row["macro_pauroc_at_20"] > max(rivals)
        if rate == RATES[0] and row["over_random"] >= MARGIN and low > 0 and ahead:
            passed.append(name)
    best = max(passed, key=lambda n: table[n]["macro_pauroc_at_20"], default=None)
    return {"rows": len(labels), "policies": table, "passed": passed, "best": best}


def id_records(contract: dict[str, Any], per_group: int) -> list[dict[str, Any]]:
    from gleipnir.adapters.qwen4_merge import file_sha256

    evaluation = contract["evaluation"]
    path = run.ROOT / evaluation["set"]
    if file_sha256(path) != evaluation["set_sha256"]:
        raise ValueError("the ID set differs from the contract")
    lines = path.read_text().splitlines()
    return sample([json.loads(line) for line in lines if line], per_group)


def id_features(
    records: list[dict[str, Any]], snapshot: Path, workers: int = 20
) -> list[dict[str, Any]]:
    rows = [(str(r["id"]), str(r["prompt"]), 0.5) for r in records]
    return data.features(rows, snapshot, workers)


def scores(
    records: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    scored: dict[str, list[dict[str, Any]]],
) -> dict[str, Any]:
    """What :func:`judge` reads."""
    zero, one = run.DECISION_TOKENS
    meta = [r["metadata"] for r in records]
    return {
        "ids": [str(r["id"]) for r in records],
        "sources": [str(m["source_dataset"]) for m in meta],
        "labels": [int(m["ground_truth"]) for m in meta],
        "prompt_tokens": [len(r["direct_input_ids"]) for r in rows],
        "policies": {
            name: {
                "margins": [
                    float(r["logits"][one] - r["logits"][zero]) for r in column
                ],
                "kept_tokens": [r["kept_tokens"] for r in column],
            }
            for name, column in scored.items()
        },
    }


@contextmanager
def fresh_stage(args: argparse.Namespace, contract: dict[str, Any]) -> Iterator[Any]:
    """``(rank, pipeline, receipt)`` with an untrained gate, on two GPUs."""
    import torch
    import torch.distributed as dist

    from gleipnir.training.distributed import prepare_rank_caches
    from gleipnir.training.gated_pipeline import StageLink
    from gleipnir.training.packed import packed_training_runtime

    rank = int(os.environ["LOCAL_RANK"])
    prepare_rank_caches(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", rank), timeout=timedelta(hours=1)
    )
    link = StageLink()
    with packed_training_runtime(run.student(contract)), run.attention_context(True):
        stage, receipt = run.build_stage(
            contract, args.snapshot, link, gated=True, adapter=args.adapter
        )
        if receipt["gate"] != "fresh":
            raise ValueError("the check needs an adapter without a trained gate")
        yield rank, run.pipeline(contract, stage, link), receipt
    dist.destroy_process_group()


def reporter(rank: int, every: int = 10) -> Any:
    started = time.time()

    def report(done: int, packs: int) -> None:
        if done % every == 0 and rank == 1:
            print(f"{done}/{packs} packs {time.time() - started:.0f}s", flush=True)

    return report


def score(args: argparse.Namespace) -> None:
    import torch

    contract = run.config(args.overrides)
    if (args.output / "scores.json").exists():
        raise FileExistsError(args.output / "scores.json")
    records = id_records(contract, args.per_group)
    rows = id_features(records, args.snapshot)
    with fresh_stage(args, contract) as (rank, pipeline, receipt):
        started = time.time()
        chosen = arms(tuple(args.blocks))
        scored = score_by_reads(pipeline, rows, chosen, reporter(rank))
        if scored is not None:
            result = {
                "adapter": str(args.adapter),
                "master_sha256": receipt["master_sha256"],
                "seconds": time.time() - started,
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                **scores(records, rows, scored),
            }
            run.write_json(args.output / "scores.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("run", "judge"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--per-group", type=int, default=256)
    parser.add_argument("--blocks", type=int, nargs="+", default=list(BLOCKS))
    args = parser.parse_args()
    if args.mode == "run":
        if args.adapter is None or args.snapshot is None:
            raise SystemExit("run needs --adapter and --snapshot")
        score(args)
        return
    result = judge(json.loads((args.output / "scores.json").read_text()))
    run.write_json(args.output / "judged.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

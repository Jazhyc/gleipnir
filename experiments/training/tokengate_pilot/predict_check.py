"""Can a gate at layer 3 predict which blocks the full model reads most?

    torchrun --standalone --nproc_per_node=2 -m \
      experiments.training.tokengate_pilot.predict_check run --output DIR \
      --adapter UNGATED_ADAPTER --snapshot DIR --overrides tuned.json
    python -m experiments.training.tokengate_pilot.predict_check judge --output DIR

The model stays frozen. ``run`` records layer 3's states and every block's reads
on training rows, trains copies of the gate's scorer to rank the blocks, picks one
on other training rows, and scores the block check's ID rows with it. ``judge`` is
light and applies the rule in the README.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import torch

from experiments.training.tokengate_pilot import data, read_check, run
from gleipnir.training import block_reads
from gleipnir.training.block_reads import ReadArm, ReadExample
from gleipnir.training.token_gate import KeepPolicy

TARGETS = ("share", "top")
RATES = (3e-4, 1e-3, 3e-3)  # learning rates
KEEP = 0.25


def arms() -> list[ReadArm]:
    return [
        ReadArm(order, 4, rate)
        for rate in read_check.RATES
        for order in ("all", "predicted", "random")
    ]


def position_ranker(examples: list[ReadExample]) -> Any:
    """Ranks a block by its place in the segment alone: the mean share of reads
    that place got in ``examples``. What a gate that ignores the text could do."""

    def places(layout: Any) -> torch.Tensor:
        return torch.cat(
            [torch.arange(n) for row in layout.row_segments for n in row]
            or [torch.zeros(0, dtype=torch.long)]
        )

    size = examples[0].layout.segment_tokens // examples[0].layout.block_tokens
    total, count = torch.zeros(size), torch.zeros(size)
    for example in examples:
        at = places(example.layout)
        shares = block_reads.read_targets(example, "share", KEEP)
        total.index_add_(0, at, shares)
        count.index_add_(0, at, torch.ones(len(at)))
    mean = total / count.clamp_min(1)
    return lambda example: mean[places(example.layout)]


def predictors(
    scorer: Any,
    training: list[ReadExample],
    held_out: list[ReadExample],
    *,
    epochs: int,
) -> tuple[Any, dict[str, Any]]:
    """The scorer that captures the most reads on ``held_out``, and a report
    with every setting beside the best possible, random and position rankings."""
    policy = KeepPolicy(rate=KEEP, min_tokens=512)
    device = scorer.readout.device
    chance = KeepPolicy(rate=KEEP, min_tokens=512, order="random")
    report: dict[str, Any] = {
        "best_possible": block_reads.captured(lambda e: e.reads, held_out, policy),
        "random": block_reads.captured(lambda e: e.reads, held_out, chance),
        "position": block_reads.captured(position_ranker(training), held_out, policy),
        "settings": {},
    }
    best, chosen = None, ""
    for target in TARGETS:
        for lr in RATES:
            trial = copy.deepcopy(scorer).requires_grad_()
            started = time.time()
            losses = block_reads.fit(
                trial, training, target=target, lr=lr, epochs=epochs
            )
            trial.eval()

            def rank(example: ReadExample, model: Any = trial) -> torch.Tensor:
                return model(example.hidden.to(device), example.layout)

            name = f"{target}-lr{lr:g}"
            report["settings"][name] = {
                "losses": losses,
                "captured": block_reads.captured(rank, held_out, policy),
                "captured_in_training": block_reads.captured(
                    rank, training[: len(held_out)], policy
                ),
                "seconds": time.time() - started,
            }
            print(name, report["settings"][name], flush=True)
            found = report["settings"][name]["captured"]
            if best is None or found > report["settings"][chosen]["captured"]:
                best, chosen = trial, name
    report["chosen"] = chosen
    return best, report


def judge(result: dict[str, Any]) -> dict[str, Any]:
    """The block check's table, and how much of the lead that the real reads
    have over random blocks the predicted ones recover."""
    judged = read_check.judge(result)
    table = judged["policies"]
    recovered = {}
    for rate in read_check.RATES:
        name = f"b4-r{rate}"
        recovered[f"r{rate}"] = (
            table[f"predicted-{name}"]["over_random"]
            / table[f"all-{name}"]["over_random"]
        )
    row = table[f"predicted-b4-r{KEEP}"]
    return {
        **judged,
        "recovered": recovered,
        "predictable": bool(row["low"] > 0 and recovered[f"r{KEEP}"] >= 0.5),
    }


def check(args: argparse.Namespace) -> None:
    import torch.distributed as dist

    contract = run.config(args.overrides)
    if (args.output / "scores.json").exists():
        raise FileExistsError(args.output / "scores.json")
    features = run.training_features(contract, args.snapshot)
    order = [i for batch in data.epoch_order(len(features), 1, seed=2) for i in batch]
    chosen = [features[i] for i in order[: args.rows + args.held_out]]
    records = read_check.id_records(contract, args.per_group)
    rows = read_check.id_features(records, args.snapshot)
    with read_check.fresh_stage(args, contract) as (rank, pipeline, receipt):
        started = time.time()
        # Apart, so that no pack mixes training and held-out rows.
        training = block_reads.collect(pipeline, chosen[: args.rows])
        held_out = block_reads.collect(pipeline, chosen[args.rows :])
        scorer = None
        if rank == 0:
            print(f"collected {time.time() - started:.0f}s", flush=True)
            # Not in the model's autocast: the scorer runs in FP32 anyway.
            scorer, report = predictors(
                pipeline.stage.gate.scorer, training, held_out, epochs=args.epochs
            )
            run.write_json(args.output / "fit.json", report)
            torch.save(scorer.state_dict(), args.output / "scorer.pt")
        del training, held_out
        dist.barrier()
        scored = block_reads.score_by_reads(
            pipeline, rows, arms(), read_check.reporter(rank), scorer
        )
        if scored is not None:
            result = {
                "adapter": str(args.adapter),
                "master_sha256": receipt["master_sha256"],
                "seconds": time.time() - started,
                **read_check.scores(records, rows, scored),
            }
            run.write_json(args.output / "scores.json", result)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("run", "judge"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--rows", type=int, default=768, help="training rows")
    parser.add_argument("--held-out", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--per-group", type=int, default=256, help="ID rows")
    args = parser.parse_args()
    if args.mode == "run":
        if args.adapter is None or args.snapshot is None:
            raise SystemExit("run needs --adapter and --snapshot")
        check(args)
        return
    result = judge(json.loads((args.output / "scores.json").read_text()))
    run.write_json(args.output / "judged.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

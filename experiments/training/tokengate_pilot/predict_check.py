"""Can an early gate predict which blocks the full model reads most?

    torchrun --standalone --nproc_per_node=2 -m \
      experiments.training.tokengate_pilot.predict_check run --output DIR \
      --adapter UNGATED_ADAPTER --snapshot DIR --overrides tuned.json
    python -m experiments.training.tokengate_pilot.predict_check judge --output DIR \
      [--baseline DIR]

The model stays frozen. ``run`` records the states at the gate's layer and every
block's reads on training rows, trains each kind of scorer to rank the blocks,
picks its learning rate on other training rows, and scores the block check's ID
rows with it. ``judge`` is light and applies the rules in the README; the
``token`` scorer of ``--baseline`` (by default the same run) is the one to beat.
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
from gleipnir.training.token_gate import BlockScorer, KeepPolicy, SegmentScorer

RATES = (3e-4, 1e-3)  # learning rates
KEEP = 0.25
BLOCK = 4
SCORERS = ("token", "wide", "segment")
WIDE = 2048  # features, against the gate's 512
FIRST_TEST = 768  # training rows of the first test, whose held-out rows follow


def arms(kinds: tuple[str, ...] = SCORERS) -> list[ReadArm]:
    return [
        ReadArm("all", BLOCK, KEEP),
        *(ReadArm("predicted", BLOCK, KEEP, scorer=k) for k in kinds),
        ReadArm("random", BLOCK, KEEP),
    ]


def build(kind: str, scorer: BlockScorer, blocks: int) -> BlockScorer:
    """A fresh scorer of one kind from the gate's own: ``token`` is that gate's
    (each token alone), ``wide`` has four times its features, and ``segment``
    lets the blocks of a segment see each other."""
    torch.manual_seed(0)
    if kind == "token":
        made = copy.deepcopy(scorer)
    elif kind == "wide":
        made = BlockScorer.widened(scorer, WIDE)
    elif kind == "segment":
        made = SegmentScorer.around(scorer, blocks)
    else:
        raise ValueError(f"unknown scorer {kind}")
    return made.requires_grad_()


def split_rows(order: list[int], rows: int, held_out: int) -> tuple[list[int], ...]:
    """Training and held-out rows; the held-out ones are the first test's."""
    end = FIRST_TEST + held_out
    training = (order[:FIRST_TEST] + order[end:])[:rows]
    return training, order[FIRST_TEST:end]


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
    scorer: BlockScorer,
    training: list[ReadExample],
    held_out: list[ReadExample],
    *,
    epochs: int,
    kinds: tuple[str, ...] = SCORERS,
) -> tuple[dict[str, BlockScorer], dict[str, Any]]:
    """For each kind the scorer that captures the most reads on ``held_out``,
    and a report with every setting beside the best possible, random and
    position rankings."""
    policy = KeepPolicy(rate=KEEP, min_tokens=512)
    device = scorer.readout.device
    chance = KeepPolicy(rate=KEEP, min_tokens=512, order="random")
    layout = training[0].layout
    blocks = layout.segment_tokens // layout.block_tokens
    report: dict[str, Any] = {
        "best_possible": block_reads.captured(lambda e: e.reads, held_out, policy),
        "random": block_reads.captured(lambda e: e.reads, held_out, chance),
        "position": block_reads.captured(position_ranker(training), held_out, policy),
        "settings": {},
        "chosen": {},
    }
    best: dict[str, BlockScorer] = {}
    for kind in kinds:
        for lr in RATES:
            trial = build(kind, scorer, blocks)
            started = time.time()
            losses = block_reads.fit(
                trial, training, target="share", lr=lr, epochs=epochs
            )
            trial.eval()

            def rank(example: ReadExample, model: Any = trial) -> torch.Tensor:
                return model(example.hidden.to(device), example.layout)

            name = f"{kind}-lr{lr:g}"
            found = block_reads.captured(rank, held_out, policy)
            report["settings"][name] = {
                "parameters": sum(p.numel() for p in trial.parameters()),
                "losses": losses,
                "captured": found,
                "captured_in_training": block_reads.captured(
                    rank, training[: len(held_out)], policy
                ),
                "seconds": time.time() - started,
            }
            print(name, report["settings"][name], flush=True)
            chosen = report["chosen"].get(kind)
            if chosen is None or found > report["settings"][chosen]["captured"]:
                best[kind], report["chosen"][kind] = trial, name
    return best, report


def judge(
    result: dict[str, Any], baseline: dict[str, Any] | None = None
) -> dict[str, Any]:
    """The block check's table; how much of the lead that the real reads have
    over random blocks each scorer recovers; and its lead over the baseline's
    ``token`` scorer, which a stronger one must beat by the margin."""
    judged = read_check.judge(result)
    table = judged["policies"]
    baseline = baseline or result
    if baseline["ids"] != result["ids"]:
        raise ValueError("the baseline scored other rows")
    suffix = f"-b{BLOCK}-r{KEEP}"
    reference = baseline["policies"].get(f"predicted_token{suffix}")
    scorers = {}
    for name, row in table.items():
        if not name.startswith("predicted"):
            continue
        real = table["all-" + name.partition("-")[2]]["over_random"]
        found = {"recovered": row["over_random"] / real}
        found["predictable"] = bool(row["low"] > 0 and found["recovered"] >= 0.5)
        if reference is not None and name.endswith(suffix):
            over = read_check.lead(
                result, result["policies"][name]["margins"], reference["margins"]
            )
            found["over_token"] = over
            found["stronger"] = bool(
                over["lead"] >= read_check.MARGIN and over["low"] > 0
            )
        scorers[name] = found
    return {**judged, "scorers": scorers}


def check(args: argparse.Namespace) -> None:
    import torch.distributed as dist

    contract = run.config(args.overrides)
    contract.setdefault("gate", {})["layer"] = args.layer
    if (args.output / "scores.json").exists():
        raise FileExistsError(args.output / "scores.json")
    features = run.training_features(contract, args.snapshot)
    order = [i for batch in data.epoch_order(len(features), 1, seed=2) for i in batch]
    training_rows, held_out_rows = (
        [features[i] for i in part]
        for part in split_rows(order, args.rows, args.held_out)
    )
    records = read_check.id_records(contract, args.per_group)
    rows = read_check.id_features(records, args.snapshot)
    with read_check.fresh_stage(args, contract) as (rank, pipeline, receipt):
        started = time.time()
        # Apart, so that no pack mixes training and held-out rows.
        training = block_reads.collect(pipeline, training_rows)
        held_out = block_reads.collect(pipeline, held_out_rows)
        scorers = None
        if rank == 0:
            print(f"collected {time.time() - started:.0f}s", flush=True)
            # Not in the model's autocast: the scorer runs in FP32 anyway.
            scorers, report = predictors(
                pipeline.stage.gate.scorer, training, held_out, epochs=args.epochs
            )
            run.write_json(args.output / "fit.json", report)
            for kind, scorer in scorers.items():
                torch.save(scorer.state_dict(), args.output / f"scorer-{kind}.pt")
        del training, held_out
        dist.barrier()
        scored = block_reads.score_by_reads(
            pipeline, rows, arms(), read_check.reporter(rank), scorers
        )
        if scored is not None:
            result = {
                "adapter": str(args.adapter),
                "master_sha256": receipt["master_sha256"],
                "gate_layer": receipt["gate_layer"],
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
    parser.add_argument("--rows", type=int, default=1024, help="training rows")
    parser.add_argument("--held-out", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--per-group", type=int, default=256, help="ID rows")
    parser.add_argument("--layer", type=int, default=run.GATE_LAYER)
    parser.add_argument("--baseline", type=Path, help="another run's output")
    args = parser.parse_args()
    if args.mode == "run":
        if args.adapter is None or args.snapshot is None:
            raise SystemExit("run needs --adapter and --snapshot")
        check(args)
        return
    result, baseline = (
        folder and json.loads((folder / "scores.json").read_text())
        for folder in (args.output, args.baseline)
    )
    result = judge(result, baseline)
    run.write_json(args.output / "judged.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

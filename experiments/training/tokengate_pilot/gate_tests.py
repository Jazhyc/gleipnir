"""Short gate-only training tests on a frozen, finished adapter.

torchrun --nproc_per_node=2 -m experiments.training.tokengate_pilot.gate_tests \
    --output DIR --variants FILE --adapter DIR --snapshot DIR

By default the model stays fixed, so a test asks one thing: does this setting
teach the gate to pick better blocks than chance? Every variant starts from the same
fresh gate, sees the same rows, and is judged on training rows its gate never
saw (the adapter did), by the soft-target loss on pruned inputs against random
blocks at the same keep rate. ID and OOD rows are not used.

FILE is a JSON list of {"name", "matrices": "adamw"|"muon", "matrix_lr", "lr"},
with optional "schedule" ("constant" after warmup, "fade" from the warmup's end
to zero, or "hold", which fades over the last fifth) and "batch" (a multiple of
--batch: the same rows in the same order, in fewer steps). "match" weighs the
distance between each row's pruned and full final states. "seed" reorders the
same training rows and redraws their keep rates, to see how much a setting
varies. "adapter_lr" trains the adapter too, from the same start each time; it
is frozen otherwise. "readout_lr" is the scorer's readout's, "lr" by default.

"start" loads a scorer that predict_check.py trained (a path from the repository
root) in place of the zero start, centred as it was trained. "fade_in" raises its
effect on attention from nothing to full over that many steps. "frozen" trains
only the adapter: the scorer chooses blocks and adds nothing to attention.
"check_start" also checks before the first step.

--save-adapter keeps each variant's trained adapter and gate (NAME-adapter), and
--id-per-group N also scores it on the block check's ID rows (id-NAME.json, which
``read_check.judge`` reads): N of each source and label.

--rescore FILE instead compares gates that earlier tests saved: a JSON object of
names to directories, each scored on --held-out rows, with per-row losses kept.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from experiments.training.tokengate_pilot import data, read_check, run

RATES = (0.25, 0.1)


def learning_rate(kind: str, step: int, steps: int, warmup: int) -> float:
    """The share of the full learning rate at a zero-based step."""
    if step < warmup:
        return (step + 1) / warmup
    if kind == "constant":
        return 1.0
    start = {"fade": warmup, "hold": steps - steps // 5}[kind]
    return min(1.0, max(0.0, (steps - step) / (steps - start)))


def prepare(
    stage: Any, variant: dict[str, Any], fresh: dict[str, Any], *, centred: bool
) -> None:
    """Give the stage's gate the variant's start; ``fresh`` is the untrained
    gate's state and ``centred`` that gate's setting."""
    gate, frozen = stage.gate, variant.get("frozen", False)
    if not variant.get("start") and (frozen or variant.get("fade_in")):
        raise ValueError("only a trained scorer can be frozen or faded in")
    if frozen and variant.get("fade_in"):
        raise ValueError("a frozen scorer has no effect on attention to fade in")
    gate.load_state_dict(fresh)
    gate.requires_grad_(not frozen)
    if gate.scorer is None:
        return
    gate.scorer.centred = centred
    if variant.get("start"):
        saved = torch.load(
            run.ROOT / variant["start"], map_location="cpu", weights_only=True
        )
        if not saved["readout"].any():
            raise ValueError("the start is an untrained scorer")
        gate.scorer.load_state_dict(saved)
        gate.scorer.centred = True
    if frozen:
        gate.scorer.strength.zero_()


def fade_in(stage: Any, variant: dict[str, Any], step: int) -> None:
    """Set the scores' effect on attention for a zero-based step."""
    steps = variant.get("fade_in", 0)
    if steps and stage.gate.scorer is not None:
        stage.gate.scorer.strength.fill_(min(1.0, (step + 1) / steps))


def optimizers(
    stage: Any, variant: dict[str, Any], steps: int, warmup: int
) -> list[Any]:
    """The gate's matrices on AdamW or Muon (at AdamW-like step sizes, as the
    paper's code does), the rest on AdamW, all on the variant's schedule."""
    kind = variant.get("schedule", "constant")
    every = stage.parameters()
    named = [(n, p) for n, p in every if n.startswith("token_gate.")]
    adapter = [p for n, p in every if not n.startswith("token_gate.")]
    matrices = [p for _, p in named if p.ndim > 1]
    readout = [p for n, p in named if n.endswith("scorer.readout")]
    rest = [p for n, p in named if p.ndim <= 1 and not n.endswith("scorer.readout")]
    out = []
    if matrices:
        if variant["matrices"] == "muon":
            out.append(
                torch.optim.Muon(
                    matrices,
                    lr=variant["matrix_lr"],
                    weight_decay=0.0,
                    adjust_lr_fn="match_rms_adamw",
                )
            )
        else:
            out.append(
                torch.optim.AdamW(matrices, lr=variant["matrix_lr"], weight_decay=0.0)
            )
    vectors = [
        {"params": readout, "lr": variant.get("readout_lr", variant["lr"])},
        {"params": rest, "lr": variant["lr"]},
    ]
    if vectors := [g for g in vectors if g["params"]]:  # none in a frozen gate
        out.append(torch.optim.AdamW(vectors, weight_decay=0.0))
    if adapter and "adapter_lr" in variant:
        out.append(
            torch.optim.AdamW(adapter, lr=variant["adapter_lr"], weight_decay=0.0)
        )
    schedule = torch.optim.lr_scheduler.LambdaLR
    return [
        (o, schedule(o, lambda i: learning_rate(kind, i, steps, warmup))) for o in out
    ]


@contextmanager
def score_offsets(stage: Any) -> Iterator[list[torch.Tensor]]:
    """Collect ``[count, sum, sum of squares]`` of the scores the gate gives, to
    see how much of their size is an offset that every block shares."""
    seen: list[torch.Tensor] = []
    scorer = stage.gate.scorer if stage.gate is not None else None
    if scorer is None:
        yield seen
        return

    def record(_module, _inputs, scores):
        s = scores.detach().double()
        seen.append(torch.stack([s.new_tensor(len(s)), s.sum(), s.square().sum()]))

    handle = scorer.register_forward_hook(record)
    try:
        yield seen
    finally:
        handle.remove()


def balanced_weight(log: Path, skip: int = 10) -> float:
    """The match weight that gives both losses the same median pull on a row's
    final state, to one significant digit, from a calibration run's log."""
    rows = [json.loads(line) for line in log.read_text().splitlines()][skip:]
    ratio = np.median([r["pull_task"] for r in rows]) / np.median(
        [r["pull_match"] for r in rows]
    )
    if not 1e-4 <= ratio <= 1e4:
        raise ValueError(f"implausible balance between the losses: {ratio}")
    return float(f"{ratio:.0e}")


def reordered(order: list[int], seed: int | None) -> list[int]:
    """The same rows in another order; ``None`` keeps the order."""
    if seed is None:
        return list(order)
    generator = torch.Generator().manual_seed(seed)
    return [order[i] for i in torch.randperm(len(order), generator=generator)]


def judge(
    losses: dict[str, np.ndarray], *, draws: int = 2000
) -> dict[str, dict[str, float]]:
    """Mean loss per policy, and the gate's gain over random blocks with a
    paired bootstrap interval over rows (positive: the gate is better)."""
    out: dict[str, dict[str, float]] = {
        k: {"loss": float(v.mean())} for k, v in losses.items()
    }
    pick = np.random.default_rng(0)
    for name, values in losses.items():
        out[name]["over_full"] = float((values - losses["full"]).mean())
    for rate in RATES:
        gain = losses[f"random-{rate}"] - losses[f"gate-{rate}"]
        means = gain[pick.integers(0, len(gain), (draws, len(gain)))].mean(1)
        low, high = np.quantile(means, (0.025, 0.975))
        out[f"gate-{rate}"] |= {
            "gain_over_random": float(gain.mean()),
            "low": float(low),
            "high": float(high),
        }
    return out


def evaluate(pipeline: Any, rows: list[dict[str, Any]]) -> dict[str, np.ndarray] | None:
    """Per-row soft-target losses on the last stage; None on the first."""
    from gleipnir.training.token_gate import KeepPolicy

    policies: dict[str, Any] = {"full": None}
    for rate in RATES:
        policies[f"gate-{rate}"] = KeepPolicy(rate=rate, min_tokens=512)
        policies[f"random-{rate}"] = KeepPolicy(
            rate=rate, min_tokens=512, order="random"
        )
    scored = pipeline.score(rows, tuple(policies.values()))
    if scored is None:
        return None
    zero, one = run.DECISION_TOKENS
    target = torch.tensor([r["soft_target"] for r in rows], dtype=torch.float64)
    out = {}
    for name, column in zip(policies, scored, strict=True):
        margin = torch.stack([r["logits"][one] - r["logits"][zero] for r in column])
        losses = F.binary_cross_entropy_with_logits(
            margin.double(), target, reduction="none"
        )
        out[name] = losses.numpy()
    return out


def score_id(
    pipeline: Any, records: list[dict[str, Any]], rows: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """The gate and random blocks on ID rows at the block check's keep rates,
    as ``read_check.judge`` reads them; None on the first stage."""
    from gleipnir.training.token_gate import KeepPolicy

    policies: dict[str, Any] = {"full": None}
    for rate in read_check.RATES:
        for name, order in (("gate", "score"), ("random", "random")):
            policies[f"{name}-b4-r{rate}"] = KeepPolicy(
                rate=rate, min_tokens=512, order=order
            )
    scored = pipeline.score(rows, tuple(policies.values()))
    if scored is None:
        return None
    return read_check.scores(records, rows, dict(zip(policies, scored, strict=True)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--variants", type=Path)
    group.add_argument("--rescore", type=Path)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--held-out", type=int, default=192)
    parser.add_argument("--final-only", action="store_true", help="no halfway check")
    parser.add_argument("--save-adapter", action="store_true")
    parser.add_argument("--id-per-group", type=int, default=0)
    args = parser.parse_args()
    from gleipnir.training.distributed import prepare_rank_caches
    from gleipnir.training.gated_pipeline import StageLink, save_adapter
    from gleipnir.training.packed import packed_training_runtime

    contract = run.config(args.overrides)
    rank = int(os.environ["LOCAL_RANK"])
    prepare_rank_caches(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    link = StageLink()
    features = run.training_features(contract, args.snapshot)
    order = data.epoch_order(len(features), args.batch, seed=1)
    order = [i for batch in order for i in batch]
    used = args.steps * args.batch
    held_out = [features[i] for i in order[used : used + args.held_out]]
    args.output.mkdir(parents=True, exist_ok=True)
    records, id_rows = [], []
    if args.id_per_group:
        records = read_check.id_records(contract, args.id_per_group)
        id_rows = read_check.id_features(records, args.snapshot)

    def check(pipeline: Any, name: str, step: int) -> None:
        with score_offsets(pipeline.stage) as seen:
            losses = evaluate(pipeline, held_out)
        if seen:
            count, total, squares = torch.stack(seen).sum(0).tolist()
            mean = total / count
            spread = max(0.0, squares / count - mean**2) ** 0.5
            print(
                f"scores {name} step {step} mean {mean:+.3f} spread {spread:.3f}",
                flush=True,
            )
        if losses is None:
            return
        result = {"variant": name, "step": step, **judge(losses)}
        if args.rescore or step == args.steps:
            rows = {k: v.tolist() for k, v in losses.items()}
            run.write_json(args.output / f"rows-{name}.json", rows)
        with (args.output / "checks.jsonl").open("a") as log:
            log.write(json.dumps(result) + "\n")
        text = " ".join(
            f"{r}: gate {result[f'gate-{r}']['loss']:.4f} "
            f"random {result[f'random-{r}']['loss']:.4f} "
            f"gain {result[f'gate-{r}']['gain_over_random']:+.4f} "
            f"[{result[f'gate-{r}']['low']:+.4f}, {result[f'gate-{r}']['high']:+.4f}]"
            for r in RATES
        )
        print(
            f"check {name} step {step} full {result['full']['loss']:.4f} {text}",
            flush=True,
        )

    with (
        packed_training_runtime(run.student(contract)),
        run.attention_context(True),
    ):
        stage, _ = run.build_stage(
            contract, args.snapshot, link, gated=True, adapter=args.adapter
        )
        adapter = [p for p in stage.model.parameters() if p.requires_grad]
        for parameter in adapter:
            parameter.requires_grad_(False)
        start = None
        fresh = copy.deepcopy(stage.gate.state_dict())
        centred = stage.gate.scorer is None or stage.gate.scorer.centred
        if args.rescore:
            for name, folder in json.loads(args.rescore.read_text()).items():
                saved = Path(folder) / f"{name}-{rank}.pt"
                stage.gate.load_state_dict(torch.load(saved, weights_only=True))
                check(run.pipeline(contract, stage, link), name, args.steps)
        variants = json.loads(args.variants.read_text()) if args.variants else []
        for variant in variants:
            size = variant.get("batch", args.batch)
            if size % args.batch or used % size:
                raise ValueError("a variant's batch must regroup the same rows")
            rows = reordered(order[:used], variant.get("seed"))
            batches = [
                [features[i] for i in rows[s : s + size]] for s in range(0, used, size)
            ]
            joint = "adapter_lr" in variant
            if start is not None:
                with torch.no_grad():
                    for parameter, value in zip(adapter, start, strict=True):
                        parameter.copy_(value)
            elif joint:
                start = [p.detach().cpu().clone() for p in adapter]
            for parameter in adapter:
                parameter.requires_grad_(joint)
                parameter.grad = None
            steps = len(batches)
            warmup = max(1, args.warmup * args.batch // size)
            prepare(stage, variant, fresh, centred=centred)
            chosen = run.gate_settings(contract)
            if "match" in variant:
                chosen["match_weight"] = variant["match"]
            seeded = copy.deepcopy(contract)
            seeded["optimization"]["seed"] = variant.get("seed", 0)
            pipeline = run.pipeline(seeded, stage, link, **chosen)
            stepped = optimizers(stage, variant, steps, warmup)
            if variant.get("check_start"):
                check(pipeline, variant["name"], 0)
            started = time.time()
            with (args.output / f"{variant['name']}-{rank}.jsonl").open("x") as log:
                for step, rows in enumerate(batches, 1):
                    for _, parameter in stage.parameters():
                        parameter.grad = None
                    fade_in(stage, variant, step - 1)
                    metrics = pipeline.accumulate(rows, step - 1)
                    metrics["grad_norm"] = pipeline.clip()
                    for optimizer, schedule in stepped:
                        optimizer.step()
                        schedule.step()
                    if stage.gate.scorer is not None:  # a frozen one saw nothing
                        stage.gate.scorer.advance()
                    state = run.gate_state(stage)
                    log.write(json.dumps({"step": step, **metrics, **state}) + "\n")
                    log.flush()
                    if rank == 0 and step % 20 == 0:
                        print(
                            f"{variant['name']} {step}/{steps} full "
                            f"{metrics['loss_full']:.3f} pruned "
                            f"{metrics['loss_pruned']:.3f} {state} "
                            f"{time.time() - started:.0f}s",
                            flush=True,
                        )
                    if step == steps or (step == steps // 2 and not args.final_only):
                        check(pipeline, variant["name"], step)
            torch.save(
                stage.gate.state_dict(), args.output / f"{variant['name']}-{rank}.pt"
            )
            if args.save_adapter:
                if not joint:
                    raise ValueError("this variant trains no adapter to save")
                save_adapter(stage, link, args.output / f"{variant['name']}-adapter")
            if records:
                result = score_id(pipeline, records, id_rows)
                if result is not None:
                    run.write_json(args.output / f"id-{variant['name']}.json", result)
                    print(f"scored ID {variant['name']}", flush=True)
    link.flush()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Which blocks does the full model read? A training-free block ranking.

A key's *reads* are the attention weights that later tokens give it, summed over
queries and averaged over the heads and layers above the gate. They come out of
the attention kernels' own backward: the weights act on every value channel
alike, so with a gradient of one on a channel for some queries, the gradient of
the values in that channel is the weight those queries give each key. Channel 0
counts every query, channel 1 only each row's decision token.

:func:`score_by_reads` prunes the blocks read least and scores the rows, beside
random blocks, for several block sizes. The gate must be fresh: its scores are
then zero, so nothing but the choice of blocks differs between the arms.

:func:`collect` and :func:`fit` train a scorer like the gate's to predict the
reads from the gate layer's states, which a real gate would have to do.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any

import torch

from gleipnir.training.backends.qwen4_token_gate import (
    Branch,
    full_branch,
    pruned_branch,
)
from gleipnir.training.gated_pipeline import GatedPipeline
from gleipnir.training.token_gate import BlockScorer, GatedLayout, KeepPolicy

ORDERS = ("all", "decision", "random", "predicted")


@dataclass(frozen=True)
class ReadArm:
    """Keep ``rate`` of each segment's blocks: those read most by ``all`` tokens
    or by the ``decision`` token (ties go to the reads of all), ``random`` ones,
    or those a trained scorer ``predicted`` to be read most (``scorer`` names it
    when there are several)."""

    order: str
    block_tokens: int
    rate: float
    min_tokens: int = 512
    scorer: str = ""

    def __post_init__(self) -> None:
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")
        if self.scorer and self.order != "predicted":
            raise ValueError("only predicted arms have a scorer")

    @property
    def name(self) -> str:
        order = f"{self.order}_{self.scorer}" if self.scorer else self.order
        return f"{order}-b{self.block_tokens}-r{self.rate}"

    @property
    def policy(self) -> KeepPolicy:
        order = "random" if self.order == "random" else "score"
        return KeepPolicy(rate=self.rate, min_tokens=self.min_tokens, order=order)


@contextmanager
def recorded_reads(decisions: torch.Tensor) -> Iterator[list[torch.Tensor]]:
    """Collect ``[2, tokens]`` reads (all queries, decision queries), averaged
    over heads, from every attention call inside. Forward passes only."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    original = ALL_ATTENTION_FUNCTIONS["sdpa"]
    seen: list[torch.Tensor] = []

    def interface(attention, query, key, value, attention_mask, **kwargs):
        with torch.enable_grad():
            leaf = value.detach().requires_grad_()
            output, weights = original(
                attention, query, key, leaf, attention_mask, **kwargs
            )
            counted = torch.zeros_like(output)  # [1, queries, heads, width]
            counted[..., 0] = 1
            counted[:, decisions, :, 1] = 1
            (reads,) = torch.autograd.grad(output, leaf, counted)
        # [1, key heads, tokens, width]: a key head sums its query heads.
        seen.append(reads[0, ..., :2].float().sum(0).T / query.shape[1])
        return output.detach(), weights

    ALL_ATTENTION_FUNCTIONS.register("sdpa", interface)
    try:
        yield seen
    finally:
        ALL_ATTENTION_FUNCTIONS.register("sdpa", original)


def block_ranking(reads: torch.Tensor, layout: GatedLayout, order: str) -> torch.Tensor:
    """One score per prunable block from ``[2, tokens]`` reads."""
    every, decision = reads.double()
    if order == "decision":
        # The decision token reads few blocks, so most of its reads are zero.
        every = decision + 1e-9 * every / every.max().clamp_min(1e-9)
    starts = layout.block_starts.to(reads.device)
    offsets = torch.arange(layout.block_tokens, device=reads.device)
    return every[starts[:, None] + offsets].sum(1)


def _check(pipeline: GatedPipeline) -> None:
    gate = pipeline.stage.gate
    if gate is None:
        raise ValueError("pruning by reads needs a (fresh) gate")
    if gate.scorer is not None and bool(gate.scorer.readout.any()):
        raise ValueError("the gate is trained: its scores would bias the arms")


def _first_full_pass(
    pipeline: GatedPipeline, pack: Any
) -> tuple[Any, torch.Tensor, tuple[torch.Tensor, Branch]]:
    """The first stage's part of a recorded full pass: the prefix, the reads
    ``[2, tokens]`` averaged over every layer of both stages, and its output."""
    stage, link, layout = pipeline.stage, pipeline.link, pack.layout
    ends = _ends(pipeline, layout)
    with pipeline._context():
        source = stage.prefix(pipeline._ids(pack), layout)
        with recorded_reads(ends) as seen:
            branch = full_branch(layout)
            hidden, scores = stage.start(source, layout, branch)
    reads = torch.stack([*seen, hidden.new_zeros(2, layout.tokens).float()])
    total = torch.cat((reads.sum(0).flatten(), ends.new_tensor([len(seen)])))
    if link is not None:
        link.send(*pipeline._message(hidden, scores, branch))
        total = total + link.receive(torch.empty_like(total))[0]
    reads = total[:-1].view(2, -1) / total[-1]
    # Every query spreads one unit of attention over the keys it sees.
    if abs(float(reads[0].sum()) / layout.tokens - 1) > 0.02:
        raise FloatingPointError("the recorded reads do not add up")
    return source, reads, (hidden, branch)


def _last_full_pass(pipeline: GatedPipeline, pack: Any) -> tuple[torch.Tensor, Branch]:
    """The second stage's part; sends its layers' reads back."""
    with recorded_reads(_ends(pipeline, pack.layout)) as seen:
        out = _resume(pipeline, pack, pack.layout.lengths, pruned=False)
    total = torch.stack(seen).sum(0).flatten()
    pipeline.link.send(torch.cat((total, total.new_tensor([len(seen)]))))
    return out


def _ends(pipeline: GatedPipeline, layout: GatedLayout) -> torch.Tensor:
    return torch.tensor(layout.lengths, device=pipeline.device).cumsum(0) - 1


def _resume(
    pipeline: GatedPipeline, pack: Any, lengths: tuple[int, ...], *, pruned: bool
) -> tuple[torch.Tensor, Branch]:
    hidden, scores, branch = pipeline._receive(lengths, pruned=pruned)
    with pipeline._context():
        return pipeline.stage.resume(hidden, scores, pack.layout, branch), branch


@torch.no_grad()
def score_by_reads(
    pipeline: GatedPipeline,
    features: Sequence[dict[str, Any]],
    arms: Sequence[ReadArm],
    report: Callable[[int, int], None] | None = None,
    scorers: Mapping[str, BlockScorer] | None = None,
) -> dict[str, list[dict[str, Any]]] | None:
    """``{"full" or arm name: [{"logits", "kept_tokens"} per row]}`` on the last
    stage, None on the first. The last stage sends its layers' reads back before
    the first can choose a pack's blocks. ``scorers`` rank the ``predicted``
    arms' blocks on the first stage; they add nothing to attention."""
    _check(pipeline)
    if len({a.name for a in arms}) != len(arms):
        raise ValueError("the arms repeat")
    stage, link = pipeline.stage, pipeline.link
    scorers = scorers or {}
    wanted = {a.scorer for a in arms if a.order == "predicted"}
    if stage.first and wanted - scorers.keys():
        raise ValueError("predicted arms need a scorer")
    row_of = {id(f): i for i, f in enumerate(features)}
    if len(row_of) != len(features):
        raise ValueError("the same row was passed twice")
    out: dict[str, list[Any]] = {
        name: [None] * len(features) for name in ("full", *(a.name for a in arms))
    }

    def read_out(name: str, pack: Any, hidden: torch.Tensor, branch: Branch) -> None:
        with pipeline._context():
            logits = stage.readout(hidden, branch).float().cpu()
        for row, values, kept in zip(pack.rows, logits, branch.lengths, strict=True):
            out[name][row_of[id(row)]] = {"logits": values, "kept_tokens": kept}

    packs = pipeline._packs(features, update=0)
    for done, pack in enumerate(packs, 1):
        layout, rows = pack.layout, len(pack.rows)
        layouts = {
            size: replace(layout, block_tokens=size)
            for size in {a.block_tokens for a in arms}
        }
        if stage.first:
            source, reads, full = _first_full_pass(pipeline, pack)
            if link is None:
                read_out("full", pack, *full)
            for arm in arms:
                sized = layouts[arm.block_tokens]
                if arm.order == "predicted":
                    ranking = scorers[arm.scorer](source.leaves[0][0], sized)
                else:
                    order = "all" if arm.order == "random" else arm.order
                    ranking = block_ranking(reads, sized, order)
                branch = pruned_branch(sized, ranking, [arm.policy] * rows)
                with pipeline._context():
                    hidden, scores = stage.start(source, layout, branch)
                if link is None:
                    read_out(arm.name, pack, hidden, branch)
                else:
                    link.send(*pipeline._message(hidden, scores, branch))
        else:
            read_out("full", pack, *_last_full_pass(pipeline, pack))
            for arm in arms:
                lengths = layouts[arm.block_tokens].kept_lengths([arm.policy] * rows)
                read_out(arm.name, pack, *_resume(pipeline, pack, lengths, pruned=True))
        if report is not None:
            report(done, len(packs))
    if link is not None:
        link.flush()
    return out if stage.last else None


@dataclass
class ReadExample:
    """One pack: the gate layer's states ``[tokens, D]`` and each prunable
    block's reads by all later tokens."""

    layout: GatedLayout
    hidden: torch.Tensor
    reads: torch.Tensor


@torch.no_grad()
def collect(
    pipeline: GatedPipeline, features: Sequence[dict[str, Any]]
) -> list[ReadExample] | None:
    """Every pack's example, in host memory, on the first stage; None on the
    last."""
    _check(pipeline)
    out = []
    for pack in pipeline._packs(features, update=0):
        if not pipeline.stage.first:
            _last_full_pass(pipeline, pack)
            continue
        source, reads, _ = _first_full_pass(pipeline, pack)
        ranking = block_ranking(reads, pack.layout, "all")
        out.append(
            ReadExample(pack.layout, source.leaves[0][0].cpu(), ranking.float().cpu())
        )
    if pipeline.link is not None:
        pipeline.link.flush()
    return out if pipeline.stage.first else None


def _segments(layout: GatedLayout, device: Any) -> tuple[torch.Tensor, int]:
    """Each prunable block's segment, and the number of segments."""
    sizes = [n for row in layout.row_segments for n in row]
    index = torch.arange(len(sizes)).repeat_interleave(torch.tensor(sizes))
    return index.to(device), len(sizes)


def read_targets(example: ReadExample, target: str, rate: float) -> torch.Tensor:
    """A distribution over each segment's blocks: their ``share`` of its reads,
    or equal weight on the blocks its ``top`` ``rate`` keeps."""
    reads = example.reads
    if target == "top":
        policies = [KeepPolicy(rate=rate)] * len(example.layout.lengths)
        reads = example.layout.select_blocks(reads, policies).float()
    elif target != "share":
        raise ValueError(f"unknown target {target}")
    segment, count = _segments(example.layout, reads.device)
    total = reads.new_zeros(count).index_add_(0, segment, reads)
    return reads / total.clamp_min(1e-20)[segment]


def read_loss(
    scores: torch.Tensor, targets: torch.Tensor, layout: GatedLayout
) -> torch.Tensor:
    """Cross-entropy between each segment's targets and the softmax of its
    scores, averaged over segments: only order within a segment matters."""
    segment, count = _segments(layout, scores.device)
    top = scores.new_full((count,), -torch.inf)
    top = top.scatter_reduce(0, segment, scores.detach(), "amax")
    shifted = scores - top[segment]
    total = scores.new_zeros(count).index_add(0, segment, shifted.exp())
    return (targets * (total.log()[segment] - shifted)).sum() / count


def fit(
    scorer: BlockScorer,
    examples: Sequence[ReadExample],
    *,
    target: str,
    lr: float,
    epochs: int,
    rate: float = 0.25,
    seed: int = 0,
) -> list[float]:
    """Train ``scorer`` in place to rank blocks by their reads, one pack a step
    with a short warmup and a linearly falling learning rate; returns each
    epoch's mean loss."""
    device = scorer.readout.device
    # Scores are normalized; the softmax needs its own sharpness.
    sharpness = torch.zeros((), device=device, requires_grad=True)
    optimizer = torch.optim.AdamW(
        [*scorer.parameters(), sharpness], lr=lr, weight_decay=0.0
    )
    used = [e for e in examples if e.layout.blocks]
    steps = epochs * len(used)
    warmup = max(1, steps // 20)
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda i: min((i + 1) / warmup, 1 - i / steps)
    )
    generator = torch.Generator().manual_seed(seed)
    scorer.train()
    history = []
    for _ in range(epochs):
        total = torch.zeros((), device=device)
        for i in torch.randperm(len(used), generator=generator).tolist():
            example = used[i]
            scores = scorer(example.hidden.to(device), example.layout)
            targets = read_targets(example, target, rate).to(device)
            loss = read_loss(scores * sharpness.exp(), targets, example.layout)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(scorer.parameters(), 1.0)
            optimizer.step()
            scorer.advance()
            schedule.step()
            total += loss.detach()
        history.append(float(total) / len(used))
    return history


@torch.no_grad()
def captured(
    rank: Callable[[ReadExample], torch.Tensor],
    examples: Sequence[ReadExample],
    policy: KeepPolicy,
) -> float:
    """The share of all reads of prunable blocks that fall on the blocks kept
    when ``rank`` scores them, averaged over packs."""
    shares = []
    for example in examples:
        if not example.layout.blocks:
            continue
        ranking = rank(example)
        policies = [policy] * len(example.layout.lengths)
        keep = example.layout.select_blocks(ranking, policies).cpu()
        shares.append(float(example.reads[keep].sum() / example.reads.sum()))
    return sum(shares) / len(shares)

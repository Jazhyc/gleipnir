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
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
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
from gleipnir.training.token_gate import GatedLayout, KeepPolicy

ORDERS = ("all", "decision", "random")


@dataclass(frozen=True)
class ReadArm:
    """Keep ``rate`` of each segment's blocks: those read most by ``all`` tokens
    or by the ``decision`` token (ties go to the reads of all), or ``random``."""

    order: str
    block_tokens: int
    rate: float
    min_tokens: int = 512

    def __post_init__(self) -> None:
        if self.order not in ORDERS:
            raise ValueError(f"order must be one of {ORDERS}")

    @property
    def name(self) -> str:
        return f"{self.order}-b{self.block_tokens}-r{self.rate}"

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


@torch.no_grad()
def score_by_reads(
    pipeline: GatedPipeline,
    features: Sequence[dict[str, Any]],
    arms: Sequence[ReadArm],
    report: Callable[[int, int], None] | None = None,
) -> dict[str, list[dict[str, Any]]] | None:
    """``{"full" or arm name: [{"logits", "kept_tokens"} per row]}`` on the last
    stage, None on the first. The last stage sends its layers' reads back before
    the first can choose a pack's blocks."""
    _check(pipeline)
    if len({a.name for a in arms}) != len(arms):
        raise ValueError("the arms repeat")
    stage, link, device = pipeline.stage, pipeline.link, pipeline.device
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

    def upper(name: str, pack: Any, lengths: tuple[int, ...], pruned: bool) -> None:
        hidden, scores, branch = pipeline._receive(lengths, pruned=pruned)
        with pipeline._context():
            hidden = stage.resume(hidden, scores, pack.layout, branch)
        read_out(name, pack, hidden, branch)

    packs = pipeline._packs(features, update=0)
    for done, pack in enumerate(packs, 1):
        layout, rows = pack.layout, len(pack.rows)
        ends = torch.tensor(layout.lengths, device=device).cumsum(0) - 1
        layouts = {
            size: replace(layout, block_tokens=size)
            for size in {a.block_tokens for a in arms}
        }
        if stage.first:
            with pipeline._context():
                source = stage.prefix(pipeline._ids(pack), layout)
                with recorded_reads(ends) as seen:
                    branch = full_branch(layout)
                    hidden, scores = stage.start(source, layout, branch)
            reads = torch.stack([*seen, hidden.new_zeros(2, layout.tokens).float()])
            total = torch.cat((reads.sum(0).flatten(), ends.new_tensor([len(seen)])))
            if link is None:
                read_out("full", pack, hidden, branch)
            else:
                link.send(*pipeline._message(hidden, scores, branch))
                total = total + link.receive(torch.empty_like(total))[0]
            reads = total[:-1].view(2, -1) / total[-1]
            # Every query spreads one unit of attention over the keys it sees.
            if abs(float(reads[0].sum()) / layout.tokens - 1) > 0.02:
                raise FloatingPointError("the recorded reads do not add up")
            for arm in arms:
                sized = layouts[arm.block_tokens]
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
            with recorded_reads(ends) as seen:
                upper("full", pack, layout.lengths, False)
            total = torch.stack(seen).sum(0).flatten()
            link.send(torch.cat((total, total.new_tensor([len(seen)]))))
            for arm in arms:
                lengths = layouts[arm.block_tokens].kept_lengths([arm.policy] * rows)
                upper(arm.name, pack, lengths, True)
        if report is not None:
            report(done, len(packs))
    if link is not None:
        link.flush()
    return out if stage.last else None

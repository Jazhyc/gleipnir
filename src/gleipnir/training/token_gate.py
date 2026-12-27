"""Learned token pruning (TokenGate, arXiv:2610.26754) for packed monitors.

A small scorer reads each trajectory token at an early layer; only the best
blocks of every fixed segment go on to the later layers, and the block scores
bias the later attention logits, which is how the task loss trains the scorer.
This module is model-independent: spans, per-segment selection, the scorer, the
per-layer attention gains and a reference gated attention. The Qwen 4 forward
is in :mod:`gleipnir.training.backends.qwen4_token_gate`.

Two departures from the paper keep a growing trajectory's cache reusable:

- blocks compete only within their segment, never with later text;
- the score has a fixed scale (a bounded function of the raw score) instead of
  an RMS over the whole input.

Selection works on whole blocks of four tokens, aligned to the row start,
because Qwen 4's sparse attention reads keys in those units.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property

import torch
import torch.nn.functional as F
from torch import nn

SCORE_LIMIT = 8.0
SCORE_EPS = 1e-6  # on the variance, as in the paper: at most a 1000x gain
SCORE_MEMORY = 0.9  # of the running mean square, per update
STATE_MEMORY = 0.98  # of the final states' running moments, per update
STATE_FLOOR = 0.01  # of the mean variance, added to every dimension's


@dataclass(frozen=True)
class KeepPolicy:
    """How much of each segment to keep: a ``rate`` of its blocks, or every
    block scoring above ``threshold`` (at most ``max_rate`` of the segment).

    ``min_tokens`` is a floor on the first segment only: a floor that looked at
    the whole row would change earlier choices as the row grows.

    ``order="random"`` ranks blocks by a fixed random draw instead of their
    score: the baseline a gate must beat at equal tokens kept.
    """

    rate: float | None = None
    threshold: float | None = None
    max_rate: float = 1.0
    min_tokens: int = 0
    order: str = "score"

    def __post_init__(self) -> None:
        if (self.rate is None) == (self.threshold is None):
            raise ValueError("set exactly one of rate and threshold")
        for name in ("rate", "max_rate"):
            value = getattr(self, name)
            if value is not None and not 0.0 < value <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")
        if self.threshold is not None and not math.isfinite(self.threshold):
            raise ValueError("threshold must be finite")
        if self.min_tokens < 0:
            raise ValueError("min_tokens must not be negative")
        if self.order not in ("score", "random"):
            raise ValueError("order must be 'score' or 'random'")
        if self.order == "random" and self.rate is None:
            raise ValueError("random blocks are kept by rate")


def sample_keep_rates(
    rows: int, *, seed: int, update: int, pack: int, low: float, high: float
) -> list[float]:
    """One log-uniform keep rate per row; every rank draws the same ones."""
    if not 0.0 < low <= high <= 1.0:
        raise ValueError("keep rates need 0 < low <= high <= 1")
    generator = random.Random(f"token-gate:{seed}:{update}:{pack}")
    return [
        math.exp(generator.uniform(math.log(low), math.log(high))) for _ in range(rows)
    ]


def trajectory_span(
    ids: Sequence[int], head: Sequence[int], tail: Sequence[int]
) -> tuple[int, int]:
    """The prunable span of ``ids``, given its instruction (through the opening
    tag) and its ending (from the closing tag) tokenized on their own.

    Tokenizing the parts apart may differ from the whole by the tokens that
    straddle a boundary, so up to two tokens may disagree at each end; the span
    then starts and ends inside the trajectory, never in the protected text.
    """

    def shared(a: Sequence[int], b: Sequence[int]) -> int:
        count = 0
        for x, y in zip(a, b, strict=False):
            if x != y:
                break
            count += 1
        return count

    if shared(ids, head) < len(head) - 2:
        raise ValueError("the row does not start with the instruction tokens")
    if shared(ids[::-1], tail[::-1]) < len(tail) - 2:
        raise ValueError("the row does not end with the closing tokens")
    start, end = len(head), len(ids) - len(tail)
    if start > end:
        raise ValueError("the instruction and ending overlap")
    return start, end


@dataclass(frozen=True)
class GatedLayout:
    """Packed rows with their prunable spans (row-relative ``[start, end)``)."""

    lengths: tuple[int, ...]
    spans: tuple[tuple[int, int], ...]
    segment_tokens: int = 2048
    block_tokens: int = 4

    def __post_init__(self) -> None:
        if len(self.lengths) != len(self.spans) or not self.lengths:
            raise ValueError("one span per packed row is required")
        if self.block_tokens < 1 or self.segment_tokens % self.block_tokens:
            raise ValueError("segments must hold whole blocks")
        for length, (start, end) in zip(self.lengths, self.spans, strict=True):
            if not 0 <= start <= end < length:
                raise ValueError("a span must end before the row's decision token")

    @cached_property
    def row_segments(self) -> tuple[tuple[int, ...], ...]:
        """Prunable blocks in each segment of each row."""
        per_segment = self.segment_tokens // self.block_tokens
        out = []
        for start, end in self.spans:
            blocks = self._blocks(start, end)
            full, rest = divmod(len(blocks), per_segment)
            out.append((per_segment,) * full + ((rest,) if rest else ()))
        return tuple(out)

    def _blocks(self, start: int, end: int) -> range:
        """Blocks that lie entirely inside the span; the others are protected."""
        first = -(-start // self.block_tokens)
        return range(first, max(first, end // self.block_tokens))

    @cached_property
    def block_starts(self) -> torch.Tensor:
        """Packed position of every prunable block's first token."""
        starts: list[int] = []
        offset = 0
        for length, (start, end) in zip(self.lengths, self.spans, strict=True):
            starts.extend(
                offset + b * self.block_tokens for b in self._blocks(start, end)
            )
            offset += length
        return torch.tensor(starts, dtype=torch.long)

    @property
    def blocks(self) -> int:
        return int(self.block_starts.numel())

    @property
    def tokens(self) -> int:
        return sum(self.lengths)

    def keep_counts(self, policies: Sequence[KeepPolicy]) -> list[list[int]]:
        """The most blocks each segment may keep under its row's policy."""
        if len(policies) != len(self.lengths):
            raise ValueError("one keep policy per packed row is required")
        out = []
        for segments, policy in zip(self.row_segments, policies, strict=True):
            share = policy.max_rate if policy.rate is None else policy.rate
            # The tolerance keeps 0.1 * 50 at 5 blocks, not 6.
            counts = [min(n, math.ceil(share * n - 1e-9)) for n in segments]
            if counts:
                floor = -(-policy.min_tokens // self.block_tokens)
                counts[0] = max(counts[0], min(segments[0], floor))
            out.append(counts)
        return out

    def kept_lengths(self, policies: Sequence[KeepPolicy]) -> tuple[int, ...]:
        """Row lengths after pruning by rate, known without any score."""
        if any(p.rate is None for p in policies):
            raise ValueError("threshold selection has no length known in advance")
        return tuple(
            length - self.block_tokens * (sum(segments) - sum(counts))
            for length, segments, counts in zip(
                self.lengths, self.row_segments, self.keep_counts(policies), strict=True
            )
        )

    def select_blocks(
        self, scores: torch.Tensor, policies: Sequence[KeepPolicy]
    ) -> torch.Tensor:
        """Which prunable blocks stay (bool, one per block). Ties go to the
        earliest block."""
        if scores.shape != (self.blocks,):
            raise ValueError("one score per prunable block is required")
        device = scores.device
        if not self.blocks:
            return torch.zeros(0, dtype=torch.bool, device=device)
        if any(p.order == "random" for p in policies):
            # Seeded per row, so a growing row keeps its earlier draws.
            drawn = [
                torch.rand(sum(row), generator=torch.Generator().manual_seed(0))
                for row in self.row_segments
            ]
            blocks = torch.tensor([sum(row) for row in self.row_segments])
            swap = torch.tensor([p.order == "random" for p in policies])
            scores = torch.where(
                swap.repeat_interleave(blocks).to(device),
                torch.cat(drawn).to(device, scores.dtype),
                scores.detach(),
            )
        sizes = [n for row in self.row_segments for n in row]
        counts = [n for row in self.keep_counts(policies) for n in row]
        segments = torch.repeat_interleave(
            torch.arange(len(sizes)), torch.tensor(sizes)
        ).to(device)
        columns = torch.cat([torch.arange(n) for n in sizes]).to(device)
        table = scores.detach().new_full((len(sizes), max(sizes)), -torch.inf)
        table[segments, columns] = scores.detach()
        order = table.argsort(dim=1, descending=True, stable=True)
        rank = torch.empty_like(order).scatter_(
            1, order, torch.arange(max(sizes), device=device).expand_as(order)
        )
        limit = torch.tensor(counts, device=device)
        keep = rank[segments, columns] < limit[segments]
        if all(p.rate is not None for p in policies):
            return keep
        # Blocks inside the first segment's floor stay whatever they score.
        thresholds, floors = [], []
        for row, policy in zip(self.row_segments, policies, strict=True):
            cut = -math.inf if policy.threshold is None else policy.threshold
            floor = -(-policy.min_tokens // self.block_tokens)
            thresholds += [cut] * len(row)
            floors += [floor if i == 0 else 0 for i in range(len(row))]
        cut = torch.tensor(thresholds, dtype=scores.dtype, device=device)[segments]
        floor = torch.tensor(floors, device=device)[segments]
        above = scores.detach() > cut
        return keep & (above | (rank[segments, columns] < floor))

    def kept_tokens(
        self, keep: torch.Tensor, *, count: int | None = None
    ) -> torch.Tensor:
        """Packed positions that survive, ascending. A known ``count`` avoids
        reading the number of survivors back from the device."""
        mask = torch.ones(self.tokens, dtype=torch.bool, device=keep.device)
        starts = self.block_starts.to(keep.device)
        offsets = torch.arange(self.block_tokens, device=keep.device)
        mask[(starts[:, None] + offsets).flatten()] = keep.repeat_interleave(
            self.block_tokens
        )
        if count is None:
            return mask.nonzero().flatten()
        return mask.to(torch.uint8).argsort(descending=True, stable=True)[:count]

    def token_scores(self, scores: torch.Tensor) -> torch.Tensor:
        """Each packed token's block score; protected tokens get zero."""
        starts = self.block_starts.to(scores.device)
        offsets = torch.arange(self.block_tokens, device=scores.device)
        return scores.new_zeros(self.tokens).index_put(
            ((starts[:, None] + offsets).flatten(),),
            scores.repeat_interleave(self.block_tokens),
        )


def bounded(raw: torch.Tensor, limit: float = SCORE_LIMIT) -> torch.Tensor:
    """A fixed, order-preserving scale: linear near zero, within ``±limit``."""
    return raw / torch.sqrt(1.0 + (raw / limit) ** 2)


class BlockScorer(nn.Module):
    """A SwiGLU that scores tokens, averaged over each block (FP32).

    It starts as a copy of the gate layer's shared expert with a zero readout,
    so every score is zero and the attention bias has no effect at first.

    Scores are centred and divided by their spread, so that a small readout
    already biases attention by about one logit spread; without it the gate
    gets almost no gradient. The paper divides by the root mean square over the
    input and does not centre, which lets an offset shared by all blocks crowd
    out their differences. Here both are running values over training updates,
    constant within an update and after training, so later text cannot change
    earlier choices. Protected tokens score 0, the average block's score.
    With ``centred`` off the running mean stays zero, so scores are divided by
    their root mean square alone.

    ``strength`` multiplies the scores that later layers add to attention, not
    the choice of blocks. It is 1 unless a trained scorer is faded in, or 0 to
    choose blocks and leave attention alone.
    """

    centred = True

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = nn.Linear(hidden, intermediate, bias=False)
        self.readout = nn.Parameter(torch.zeros(intermediate))
        self.register_buffer("mean", torch.zeros(()))
        self.register_buffer("mean_square", torch.zeros(()))
        self.register_buffer("updates", torch.zeros(()))
        self.register_buffer("strength", torch.ones(()))
        self._seen: list[torch.Tensor] = []

    @classmethod
    def from_mlp(cls, gate: torch.Tensor, up: torch.Tensor) -> BlockScorer:
        scorer = cls(gate.shape[1], gate.shape[0]).to(gate.device, torch.float32)
        with torch.no_grad():
            scorer.gate_proj.weight.copy_(gate)
            scorer.up_proj.weight.copy_(up)
        return scorer

    @classmethod
    def widened(cls, scorer: BlockScorer, intermediate: int) -> BlockScorer:
        """A scorer with more features: ``scorer``'s, then random ones whose
        weights have the same spread."""
        old, hidden = scorer.gate_proj.weight.shape
        if intermediate <= old:
            raise ValueError("a widened scorer needs more features")
        wide = cls(hidden, intermediate).to(scorer.readout.device, torch.float32)
        wide.centred = scorer.centred
        with torch.no_grad():
            for name in ("gate_proj", "up_proj"):
                source = getattr(scorer, name).weight
                weight = getattr(wide, name).weight
                weight.normal_(std=float(source.std()))
                weight[:old] = source
            wide.readout[:old] = scorer.readout
        return wide

    def raw(self, rows: torch.Tensor, layout: GatedLayout) -> torch.Tensor:
        """``[blocks, block tokens, D]`` -> one unscaled score per block."""
        features = F.silu(self.gate_proj(rows)) * self.up_proj(rows)
        return (features @ self.readout).mean(1)

    def forward(self, hidden: torch.Tensor, layout: GatedLayout) -> torch.Tensor:
        """``hidden [T, D]`` -> one bounded score per prunable block."""
        starts = layout.block_starts.to(hidden.device)
        offsets = torch.arange(layout.block_tokens, device=hidden.device)
        with torch.autocast(hidden.device.type, enabled=False):
            raw = self.raw(hidden[starts[:, None] + offsets].float(), layout)
            if self.training and torch.is_grad_enabled():
                seen = raw.detach()
                count = seen.new_tensor(len(raw))
                self._seen.append(torch.stack([seen.sum(), seen.square().sum(), count]))
            return bounded((raw - self.mean) * torch.rsqrt(self.variance + SCORE_EPS))

    @property
    def variance(self) -> torch.Tensor:
        return (self.mean_square - self.mean.square()).clamp_min(0)

    def _load_from_state_dict(self, state: dict, prefix: str, *rest) -> None:
        # Gates saved before centring divided by the root mean square alone.
        state.setdefault(f"{prefix}mean", torch.zeros(()))
        state.setdefault(f"{prefix}strength", torch.ones(()))
        super()._load_from_state_dict(state, prefix, *rest)

    @torch.no_grad()
    def advance(self) -> None:
        """Fold the scores seen since the last call into the running scale."""
        if not self._seen:
            return
        total, squares, count = torch.stack(self._seen).sum(0)
        self._seen.clear()
        if count > 0:
            memory = torch.clamp(self.updates / (self.updates + 1), max=SCORE_MEMORY)
            if self.centred:
                self.mean.lerp_(total / count, 1 - memory)
            self.mean_square.lerp_(squares / count, 1 - memory)
            self.updates += 1


class SegmentScorer(BlockScorer):
    """A :class:`BlockScorer` that also lets the blocks of a segment see each
    other: a small transformer over each segment's blocks adds to their scores.

    It never looks past the segment, so a finished segment's choice still does
    not change when the row grows.
    """

    def __init__(
        self,
        hidden: int,
        intermediate: int,
        *,
        blocks: int,
        width: int = 256,
        heads: int = 4,
        depth: int = 2,
    ) -> None:
        super().__init__(hidden, intermediate)
        self.reduce = nn.Linear(hidden, width, bias=False)
        self.place = nn.Parameter(torch.zeros(blocks, width))
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.mix = nn.TransformerEncoder(
            layer, depth, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.context_readout = nn.Parameter(torch.zeros(width))

    @classmethod
    def around(cls, scorer: BlockScorer, blocks: int, **options: int) -> SegmentScorer:
        """``scorer`` with context for segments of up to ``blocks`` blocks; it
        gives ``scorer``'s scores until trained."""
        intermediate, hidden = scorer.gate_proj.weight.shape
        out = cls(hidden, intermediate, blocks=blocks, **options)
        out = out.to(scorer.readout.device, torch.float32)
        out.centred = scorer.centred
        missing = out.load_state_dict(scorer.state_dict(), strict=False)
        if missing.unexpected_keys:
            raise ValueError(f"unexpected tensors: {missing.unexpected_keys}")
        return out

    def raw(self, rows: torch.Tensor, layout: GatedLayout) -> torch.Tensor:
        alone = super().raw(rows, layout)
        if not layout.blocks:
            return alone
        sizes = [n for row in layout.row_segments for n in row]
        lengths = torch.tensor(sizes, device=rows.device)
        there = torch.arange(max(sizes), device=rows.device) < lengths[:, None]
        # Token states vary in size; attention should not follow that.
        scale = torch.rsqrt(rows.square().mean(-1, keepdim=True) + SCORE_EPS)
        seen = self.reduce(rows * scale).mean(1)
        table = seen.new_zeros(*there.shape, seen.shape[-1])
        table[there] = seen
        mixed = self.mix(
            table + self.place[: there.shape[1]], src_key_padding_mask=~there
        )
        return alone + mixed[there] @ self.context_readout


class StateMatch:
    """How far each pruned row's final state is from its full-context state.

    The full pass is the target and gets no gradient from this. Each dimension
    is divided by its variance over training rows, so a few large dimensions
    cannot dominate: 0 is a perfect match and about 2 is another row's state.
    The variance is a running value, constant within an update. The first
    update only measures it.
    """

    def __init__(self) -> None:
        self.updates = 0
        self.mean = self.mean_square = torch.zeros(())
        self._seen: list[torch.Tensor] = []

    @property
    def variance(self) -> torch.Tensor:
        return (self.mean_square - self.mean.square()).clamp_min(0)

    def target(self, states: torch.Tensor) -> torch.Tensor:
        """Take the full pass's ``[rows, D]`` states as targets."""
        states = states.detach().float()
        self._seen.append(states)
        return states

    def loss(self, states: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """The mean over a pack's rows."""
        error = (states.float() - target).square()
        if self.updates == 0:
            return 0.0 * error.mean()
        variance = self.variance
        # A nearly constant dimension must not get an enormous weight.
        return (error / (variance + STATE_FLOOR * variance.mean())).mean()

    @torch.no_grad()
    def advance(self) -> None:
        if not self._seen:
            return
        states = torch.cat(self._seen)
        self._seen.clear()
        memory = min(self.updates / (self.updates + 1), STATE_MEMORY)
        mean, square = states.mean(0), states.square().mean(0)
        self.mean = memory * self.mean.to(mean) + (1 - memory) * mean
        self.mean_square = memory * self.mean_square.to(mean) + (1 - memory) * square
        self.updates += 1


def _inverse_softplus(value: float) -> float:
    return value + math.log(-math.expm1(-value))


class AttentionGate(nn.Module):
    """One attention layer's per-head gain on the score and temperature."""

    def __init__(self, heads: int, logit_scale: float) -> None:
        super().__init__()
        self.raw_gain = nn.Parameter(
            torch.full((heads,), _inverse_softplus(logit_scale))
        )
        self.raw_temperature = nn.Parameter(
            torch.full((heads,), _inverse_softplus(1.0))
        )

    def forward(self, cooling: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(gain [H], temperature [H, queries])``."""
        with torch.autocast(cooling.device.type, enabled=False):
            return (
                F.softplus(self.raw_gain),
                F.softplus(self.raw_temperature)[:, None] * cooling[None],
            )


def cooling(ranks: torch.Tensor, positions: torch.Tensor, budget: int) -> torch.Tensor:
    """``log m / log p``: keys a query can read after and before pruning.

    A sparse layer never reads more than ``budget`` keys, so both counts stop
    there; without pruning the ratio is one.
    """
    kept = (ranks + 1).clamp(2, max(2, budget)).float()
    original = (positions + 1).clamp(2, max(2, budget)).float()
    return kept.log() / original.log()


REFERENCE_MAX_TOKENS = 4096


def reference_gated_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    indices: torch.Tensor,
    scale: float,
    gain: torch.Tensor,
    scores: torch.Tensor,
    temperature: torch.Tensor,
) -> torch.Tensor:
    """Sparse attention with gated logits, as plain torch: query ``i`` of head
    ``h`` sees key ``j`` at ``temperature[h, i] q.k scale + gain[h] scores[j]``.

    ``query [1, H, S, D]``, ``key``/``value [1, KV, S, D]``, ``indices
    [1, S, n]`` (-1 for none), ``gain [H]``, ``scores [S]``, ``temperature
    [H, S]``; returns ``[1, S, H, D]``. Quadratic in memory: an oracle for the GPU
    kernels, not a training path for long rows.
    """
    heads, tokens = query.shape[1], key.shape[2]
    if tokens > REFERENCE_MAX_TOKENS:
        raise ValueError("the reference gated attention is for short packs only")
    index = indices[0].long()
    index = torch.where((index >= 0) & (index < tokens), index, tokens)
    mask = torch.zeros(
        index.shape[0], tokens + 1, dtype=torch.bool, device=index.device
    ).scatter_(1, index, True)[:, :tokens]
    repeats = heads // key.shape[1]
    with torch.autocast(query.device.type, enabled=False):
        q = query[0].float() * temperature[..., None]
        k = key[0].float().repeat_interleave(repeats, 0)
        v = value[0].float().repeat_interleave(repeats, 0)
        logits = q @ k.transpose(-1, -2) * scale
        logits = logits + (gain[:, None] * scores)[:, None]
        weights = logits.masked_fill(~mask, -torch.inf).softmax(-1)
        return (weights @ v).transpose(0, 1)[None].to(query.dtype)


GATE_CHANNELS = 32  # the TileLang backward tiles heads in multiples of 32


def _two_parts(x: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, ...]:
    """``x`` as a sum of two values of ``dtype``. The first carries the whole
    gradient; the second, a rounding correction, none."""
    high = x.to(dtype)
    return high, (x.detach() - high.detach().to(x.dtype)).to(dtype)


def gate_channels(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    scale: float,
    gain: torch.Tensor,
    scores: torch.Tensor,
    temperature: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Gated attention as ordinary attention with a wider head.

    The bias ``gain[h] scores[j]`` is a product of a query-side and a key-side
    number, so it fits in extra channels of ``q`` and ``k``; any kernel then
    computes it, and its gradient, without changes. Both numbers are split in
    two BF16 parts (four channels), so the bias is exact to about 2^-16. Scores
    are measured from their maximum: a common shift changes no attention
    weight, but attention gathers on high scores, where the kernels' BF16
    rounding would otherwise swamp the gain's gradient. The
    value gets zero channels; callers drop them from the output. Shapes are
    ``[1, H, S, D]``, queries and keys of possibly different lengths.
    """
    heads, queries = query.shape[1:3]
    groups, keys = key.shape[1:3]
    dtype = query.dtype
    with torch.autocast(query.device.type, enabled=False):
        a_high, a_low = _two_parts(
            (gain / scale)[:, None].expand(heads, queries), dtype
        )
        centred = scores - scores.detach().max()
        s_high, s_low = _two_parts(centred[None].expand(groups, keys), dtype)
        zero_q = query.new_zeros(1, heads, queries, GATE_CHANNELS - 4)
        zero_k = key.new_zeros(1, groups, keys, GATE_CHANNELS - 4)
        wide_q = torch.stack((a_high, a_high, a_low, a_low), -1)[None]
        wide_k = torch.stack((s_high, s_low, s_high, s_low), -1)[None]
        warm = (query.float() * temperature[None, ..., None]).to(dtype)
        return (
            torch.cat((warm, wide_q, zero_q), -1),
            torch.cat((key, wide_k, zero_k), -1),
            torch.cat((value, value.new_zeros(1, groups, keys, GATE_CHANNELS)), -1),
        )

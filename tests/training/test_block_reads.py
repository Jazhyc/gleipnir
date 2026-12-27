"""Reads recorded through the attention backward, and pruning by them."""

from dataclasses import replace

import pytest
import torch

from tests.helpers import token_gate as tiny

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")

from gleipnir.training import block_reads  # noqa: E402
from gleipnir.training.backends import qwen4_token_gate as gated  # noqa: E402
from gleipnir.training.block_reads import ReadArm  # noqa: E402
from gleipnir.training.gated_pipeline import (  # noqa: E402
    GatedPipeline,
    GateTraining,
)
from gleipnir.training.token_gate import GatedLayout, KeepPolicy  # noqa: E402

ARMS = tiny.READ_ARMS


def _stage(random=False):
    model = tiny.adapted_model()
    return gated.GatedStage(model, tiny.token_gate(model, random=random))


def _pipeline(stage):
    settings = GateTraining(max_packed_tokens=130, min_tokens=0, segment_tokens=16)
    return GatedPipeline(
        stage, tiny.loss, settings, gated=True, stream_dtype=torch.float32
    )


def test_reads_are_the_attention_weights():
    """Against weights computed directly from the kernel's own inputs."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    heads, key_heads, tokens, width = 4, 2, 12, 8
    torch.manual_seed(0)
    query = torch.randn(1, heads, tokens, width)
    key, value = torch.randn(2, 1, key_heads, tokens, width)
    allowed = torch.rand(tokens, tokens).tril() > 0.3
    allowed |= torch.eye(tokens, dtype=torch.bool)

    class Attention(torch.nn.Module):
        num_key_value_groups = heads // key_heads
        is_causal = False

    decisions = torch.tensor([4, 11])
    with torch.no_grad(), block_reads.recorded_reads(decisions) as seen:
        output, _ = ALL_ATTENTION_FUNCTIONS["sdpa"](
            Attention(), query, key, value, allowed[None, None], scaling=0.3
        )
    logits = query @ key.repeat_interleave(2, 1).mT * 0.3
    weights = logits.masked_fill(~allowed, -torch.inf).softmax(-1)[0].mean(0)
    assert not output.requires_grad
    assert output.shape == (1, tokens, heads, width)
    want = torch.stack((weights.sum(0), weights[decisions].sum(0)))
    torch.testing.assert_close(seen[0], want)


def test_ranking_sums_blocks_and_breaks_the_decision_tokens_ties():
    layout = GatedLayout((13,), ((0, 12),), segment_tokens=12)
    reads = torch.zeros(2, 13)
    reads[0, :12] = torch.arange(12.0)
    reads[1, 2] = 0.5
    every = block_reads.block_ranking(reads, layout, "all")
    assert every.tolist() == [6, 22, 38]
    decision = block_reads.block_ranking(reads, layout, "decision")
    assert decision.argsort(descending=True).tolist() == [0, 2, 1]


def test_arms_match_separate_pruned_passes():
    stage = _stage()
    features = tiny.features()
    with tiny.runtime():
        scored = block_reads.score_by_reads(_pipeline(stage), features, ARMS)
        full = _pipeline(stage).score(features, [None])[0]
        # Four-token random blocks are the pipeline's own baseline.
        random = _pipeline(stage).score(
            features, [KeepPolicy(rate=0.5, order="random")]
        )
    assert list(scored) == ["full", *(a.name for a in ARMS)]
    for got, want in ((scored["full"], full), (scored["random-b4-r0.5"], random[0])):
        for a, b in zip(got, want, strict=True):
            assert a["kept_tokens"] == b["kept_tokens"]
            torch.testing.assert_close(a["logits"], b["logits"], atol=1e-6, rtol=1e-5)
    row = {name: rows[3] for name, rows in scored.items()}
    # Row 3 prunes tokens 10-82 in segments of 16: blocks 12-80 of four tokens
    # (4 of 16 tokens kept at least per segment), 16-80 of eight.
    layout = GatedLayout((90,), ((10, 82),), segment_tokens=16)
    for arm in ARMS:
        sized = replace(layout, block_tokens=arm.block_tokens)
        assert row[arm.name]["kept_tokens"] == sized.kept_lengths([arm.policy])[0] < 90
    logits = [row[a.name]["logits"] for a in ARMS if a.block_tokens == 4]
    assert all((a - logits[-1]).abs().max() > 1e-4 for a in logits[:-1])


def test_kept_blocks_are_the_ones_read_most(monkeypatch):
    kept = []
    original = block_reads.pruned_branch

    def record(layout, ranking, policies):
        kept.append((ranking, layout.select_blocks(ranking, policies)))
        return original(layout, ranking, policies)

    monkeypatch.setattr(block_reads, "pruned_branch", record)
    with tiny.runtime():
        block_reads.score_by_reads(_pipeline(_stage()), tiny.features(), ARMS[:1])
    for ranking, keep in kept:
        assert ranking.min() >= 0 and ranking.max() > 0
        assert ranking[keep].mean() > ranking[~keep].mean()


def test_a_trained_gate_is_refused():
    with tiny.runtime(), pytest.raises(ValueError, match="trained"):
        block_reads.score_by_reads(_pipeline(_stage(True)), tiny.features(), ARMS)
    with pytest.raises(ValueError, match="order"):
        ReadArm("score", 4, 0.5)


def _example(tokens=96, seed=0):
    """Reads that depend on one direction of the states, plus noise."""
    generator = torch.Generator().manual_seed(seed)
    layout = GatedLayout((tokens + 1,), ((0, tokens),), segment_tokens=32)
    hidden = torch.randn(tokens + 1, 16, generator=generator)
    signal = hidden[:tokens, 3].view(-1, 4).mean(1)
    return block_reads.ReadExample(layout, hidden, (3 * signal).exp())


def test_read_loss_is_lowest_at_the_targets_and_ignores_offsets():
    example = _example()
    shares = block_reads.read_targets(example, "share", 0.25)
    # Three segments of eight blocks.
    torch.testing.assert_close(shares.view(3, 8).sum(1), torch.ones(3))
    top = block_reads.read_targets(example, "top", 0.25).view(3, 8)
    assert (top > 0).sum(1).tolist() == [2, 2, 2] and top.max() == 0.5
    offsets = torch.tensor([1.0, -4.0, 30.0]).repeat_interleave(8)
    at = block_reads.read_loss(shares.log(), shares, example.layout)
    moved = block_reads.read_loss(shares.log() + offsets, shares, example.layout)
    entropy = -(shares * shares.log()).sum() / 3
    torch.testing.assert_close(at, entropy)
    torch.testing.assert_close(moved, at, atol=1e-5, rtol=1e-5)
    noise = shares.log() + torch.randn(24, generator=torch.Generator().manual_seed(1))
    assert block_reads.read_loss(noise, shares, example.layout) > at


@pytest.mark.parametrize("target", ["share", "top"])
def test_fit_learns_blocks_it_has_not_seen(target):
    from gleipnir.training.token_gate import BlockScorer

    torch.manual_seed(0)
    scorer = BlockScorer(16, 32)
    scorer.centred = False
    policy = KeepPolicy(rate=0.25)
    unseen = [_example(seed=s) for s in range(100, 110)]
    examples = [_example(seed=s) for s in range(40)]
    losses = block_reads.fit(scorer, examples, target=target, lr=1e-2, epochs=6)
    scorer.eval()
    found = block_reads.captured(lambda e: scorer(e.hidden, e.layout), unseen, policy)
    best = block_reads.captured(lambda e: e.reads, unseen, policy)
    chance = block_reads.captured(
        lambda e: e.reads, unseen, KeepPolicy(rate=0.25, order="random")
    )
    assert losses[-1] < losses[0]
    assert found > chance + 0.6 * (best - chance)


def test_predicted_arms_use_the_scorer_only_to_choose():
    """A scorer that reproduces the reads must reproduce the "all" arm."""
    from dataclasses import replace as changed

    pipeline, features = _pipeline(_stage()), tiny.features()
    arm = ReadArm("all", 4, 0.5, min_tokens=0)
    predicted = changed(arm, order="predicted", scorer="x")
    with tiny.runtime():
        examples = block_reads.collect(pipeline, features)
        assert [e.layout for e in examples] == [
            p.layout for p in pipeline._packs(features, 0)
        ]
        known = {e.layout: e for e in examples}

        def scorer(hidden, layout):
            torch.testing.assert_close(hidden, known[layout].hidden)
            return known[layout].reads

        scored = block_reads.score_by_reads(
            pipeline, features, [arm, predicted], scorers={"x": scorer}
        )
        with pytest.raises(ValueError, match="scorer"):
            block_reads.score_by_reads(pipeline, features, [predicted])
    for a, b in zip(scored[arm.name], scored[predicted.name], strict=True):
        assert torch.equal(a["logits"], b["logits"])


def _pairs(seed):
    """Reads that depend on another block of the segment: a block is read when
    its value agrees with the mean of its segment's, which it cannot see."""
    generator = torch.Generator().manual_seed(seed)
    layout = GatedLayout((97,), ((0, 96),), segment_tokens=32)
    hidden = torch.randn(97, 16, generator=generator)
    side = (torch.rand(3, generator=generator) > 0.5).float() * 4 - 2
    hidden[:96, 5] = side.repeat_interleave(32)
    hidden[:96, 5] *= torch.arange(96) % 32 < 4  # only its first block says so
    signal = hidden[:96, 3].view(-1, 4).mean(1) * side.repeat_interleave(8)
    return block_reads.ReadExample(layout, hidden, (3 * signal).exp())


def test_only_the_segment_scorer_learns_what_other_blocks_decide():
    from gleipnir.training.token_gate import BlockScorer, SegmentScorer

    torch.manual_seed(0)
    base = BlockScorer(16, 32)
    context = SegmentScorer.around(base, 8, width=32, heads=2, depth=1)
    policy = KeepPolicy(rate=0.25)
    examples, unseen = (
        [_pairs(s) for s in range(200)],
        [_pairs(s) for s in range(300, 330)],
    )
    found = []
    for scorer in (base, context):
        block_reads.fit(scorer, examples, target="share", lr=1e-2, epochs=5)
        scorer.eval()
        found.append(
            block_reads.captured(
                lambda e, model=scorer: model(e.hidden, e.layout), unseen, policy
            )
        )
    best = block_reads.captured(lambda e: e.reads, unseen, policy)
    assert found[1] > found[0] + 0.3 * (best - found[0])


def test_a_later_gate_layer_reads_only_the_layers_above_it():
    model, features = tiny.adapted_model(), tiny.features()
    arms = [ReadArm("all", 4, 0.5, min_tokens=0)]
    scored, states = [], []
    for layer in (tiny.LAYER, 5):
        stage = gated.GatedStage(model, gated.Qwen4TokenGate(model, layer))
        with tiny.runtime():
            states.append(block_reads.collect(_pipeline(stage), features))
            scored.append(block_reads.score_by_reads(_pipeline(stage), features, arms))
    for a, b in zip(scored[0]["full"], scored[1]["full"], strict=True):
        torch.testing.assert_close(a["logits"], b["logits"], atol=1e-6, rtol=1e-5)
    for a, b in zip(*states, strict=True):
        # Layer 7 holds the only attention above either gate.
        torch.testing.assert_close(a.reads, b.reads, atol=1e-6, rtol=1e-4)
        assert not torch.allclose(a.hidden, b.hidden)
    pairs = zip(scored[0][arms[0].name], scored[1][arms[0].name], strict=True)
    assert any(not torch.allclose(a["logits"], b["logits"]) for a, b in pairs)

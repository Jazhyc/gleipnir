"""TokenGate selection, scorer and reference attention (no model)."""

import math

import pytest
import torch

from gleipnir.training.token_gate import (
    SCORE_EPS,
    STATE_FLOOR,
    BlockScorer,
    GatedLayout,
    KeepPolicy,
    StateMatch,
    bounded,
    cooling,
    gate_channels,
    reference_gated_attention,
    sample_keep_rates,
    trajectory_span,
)


def _layout():
    # Row 0: blocks 2..12 are prunable (span 6..53); row 1: none; row 2: 1..3.
    return GatedLayout((60, 7, 20), ((6, 53), (3, 3), (4, 16)), segment_tokens=16)


def test_only_whole_blocks_inside_the_span_are_prunable():
    layout = _layout()
    assert layout.row_segments == ((4, 4, 3), (), (3,))
    starts = layout.block_starts.tolist()
    assert starts == [4 * b for b in range(2, 13)] + [67 + 4 * b for b in (1, 2, 3)]


def test_selection_keeps_the_best_blocks_of_each_segment():
    layout = _layout()
    scores = torch.randn(layout.blocks, generator=torch.Generator().manual_seed(0))
    policies = [KeepPolicy(rate=0.5), KeepPolicy(rate=0.5), KeepPolicy(rate=0.1)]
    keep = layout.select_blocks(scores, policies)
    start = 0
    for size, count in zip((4, 4, 3, 3), (2, 2, 2, 1), strict=True):
        window = scores[start : start + size]
        want = set(window.topk(count).indices.tolist())
        assert set(keep[start : start + size].nonzero().flatten().tolist()) == want
        start += size
    kept = layout.kept_tokens(keep)
    lengths = layout.kept_lengths(policies)
    assert lengths == (60 - 4 * 5, 7, 20 - 4 * 2) and sum(lengths) == len(kept)
    assert torch.equal(kept, layout.kept_tokens(keep, count=len(kept)))
    protected = torch.ones(87, dtype=torch.bool)
    for s in layout.block_starts.tolist():
        protected[s : s + 4] = False
    assert set(protected.nonzero().flatten().tolist()) <= set(kept.tolist())
    # Whole blocks leave, so every kept token keeps its offset in its block.
    row = kept[kept < 60]
    assert torch.equal(row % 4, torch.arange(len(row)) % 4)


def test_ties_go_to_the_earliest_blocks():
    keep = _layout().select_blocks(torch.zeros(14), [KeepPolicy(rate=0.5)] * 3)
    assert keep[:4].tolist() == [True, True, False, False]


def test_threshold_selection_respects_its_cap_and_floor():
    layout = GatedLayout((40,), ((0, 32),), segment_tokens=16)
    scores = torch.tensor([3.0, 2.0, 1.0, -1.0, -5.0, -4.0, -3.0, -2.0])
    keep = layout.select_blocks(scores, [KeepPolicy(threshold=0.0)])
    assert keep.tolist() == [True] * 3 + [False] * 5
    keep = layout.select_blocks(scores, [KeepPolicy(threshold=0.0, max_rate=0.5)])
    assert keep.tolist() == [True] * 2 + [False] * 6
    keep = layout.select_blocks(scores, [KeepPolicy(threshold=9.0, min_tokens=8)])
    assert keep.tolist() == [True] * 2 + [False] * 6
    with pytest.raises(ValueError, match="no length known"):
        layout.kept_lengths([KeepPolicy(threshold=0.0)])


@pytest.mark.parametrize(
    "policy",
    [
        KeepPolicy(rate=0.3, min_tokens=12),
        KeepPolicy(threshold=0.2, max_rate=0.6, min_tokens=12),
    ],
)
def test_finished_segments_keep_their_choice_as_the_row_grows(policy):
    scores = torch.randn(40, generator=torch.Generator().manual_seed(1))
    previous = None
    for blocks in range(8, 41):
        layout = GatedLayout((4 * blocks + 5,), ((0, 4 * blocks),), segment_tokens=32)
        keep = layout.select_blocks(scores[:blocks], [policy]).tolist()
        if previous is not None:
            finished = 8 * (len(previous) // 8)
            assert keep[:finished] == previous[:finished]
        previous = keep


def test_policies_and_layouts_refuse_bad_settings():
    for bad in ({}, {"rate": 0.0}, {"rate": 1.1}, {"rate": 0.5, "threshold": 0.0}):
        with pytest.raises(ValueError):
            KeepPolicy(**bad)
    with pytest.raises(ValueError, match="decision token"):
        GatedLayout((8,), ((0, 8),))
    with pytest.raises(ValueError, match="whole blocks"):
        GatedLayout((8,), ((0, 4),), segment_tokens=6)


def test_sampled_rates_repeat_and_are_log_uniform():
    kwargs = {"seed": 3, "low": 0.01, "high": 0.5}
    rates = sample_keep_rates(4000, update=1, pack=0, **kwargs)
    assert rates == sample_keep_rates(4000, update=1, pack=0, **kwargs)
    assert rates != sample_keep_rates(4000, update=2, pack=0, **kwargs)
    assert 0.01 <= min(rates) and max(rates) <= 0.5
    middle = sum(r < math.sqrt(0.01 * 0.5) for r in rates) / len(rates)
    assert abs(middle - 0.5) < 0.03


def test_span_tolerates_tokens_that_straddle_the_envelope():
    head, tail = [1, 2, 3, 4], [7, 8, 9]
    assert trajectory_span([1, 2, 3, 4, 5, 5, 7, 8, 9], head, tail) == (4, 6)
    assert trajectory_span([1, 2, 3, 40, 5, 70, 8, 9], head, tail) == (4, 5)
    with pytest.raises(ValueError, match="instruction"):
        trajectory_span([9, 9, 9, 4, 5, 7, 8, 9], head, tail)
    with pytest.raises(ValueError, match="closing"):
        trajectory_span([1, 2, 3, 4, 5, 1, 1, 1], [1, 2, 3, 4], [6, 7, 8])


def test_scorer_starts_at_zero_and_learns_through_its_readout():
    layout = _layout()
    scorer = BlockScorer(6, 10)
    hidden = torch.randn(87, 6)
    scores = scorer(hidden, layout)
    assert scores.shape == (14,) and not scores.any()
    scores.sum().backward()
    assert scorer.readout.grad.abs().sum() > 0
    torch.nn.init.normal_(scorer.readout)
    whole = layout.token_scores(scorer(hidden, layout))
    first = layout.block_starts[0]
    assert torch.equal(whole[first : first + 4], whole[first].expand(4))
    assert whole[:first].eq(0).all()
    empty = GatedLayout((9,), ((2, 2),))
    assert scorer(torch.randn(9, 6), empty).shape == (0,)


def test_bounded_scores_keep_their_order_within_the_limit():
    raw = torch.linspace(-1e3, 1e3, 201)
    out = bounded(raw)
    assert out.diff().gt(0).all() and out.abs().max() <= 8
    torch.testing.assert_close(bounded(torch.tensor(0.01)), torch.tensor(0.01))


def test_cooling_is_one_without_pruning_and_past_the_key_budget():
    positions = torch.arange(5000)
    assert cooling(positions, positions, 2048).eq(1).all()
    ranks = torch.tensor([0, 9, 2999])
    out = cooling(ranks, torch.tensor([0, 99, 4999]), 2048)
    torch.testing.assert_close(out, torch.tensor([1.0, 0.5, 1.0]))


def test_reference_attention_matches_a_per_query_loop():
    generator = torch.Generator().manual_seed(0)
    q = torch.randn(1, 4, 6, 8, generator=generator)
    k = torch.randn(1, 2, 6, 8, generator=generator)
    v = torch.randn(1, 2, 6, 8, generator=generator)
    gain = torch.rand(4, generator=generator) * 3
    scores = torch.randn(6, generator=generator)
    heat = torch.rand(4, 6, generator=generator) + 0.5
    indices = torch.tensor([[[i, i // 2 if i > 1 else -1, -1] for i in range(6)]])
    out = reference_gated_attention(q, k, v, indices, 0.3, gain, scores, heat)
    for h in range(4):
        for i in range(6):
            keys = sorted({x for x in indices[0, i].tolist() if x >= 0})
            logits = torch.stack(
                [
                    heat[h, i] * (q[0, h, i] @ k[0, h // 2, j]) * 0.3
                    + gain[h] * scores[j]
                    for j in keys
                ]
            )
            want = logits.softmax(0) @ v[0, h // 2, keys]
            torch.testing.assert_close(out[0, i, h], want, atol=1e-6, rtol=1e-5)


def test_gate_channels_match_the_reference_in_bf16_with_gradients():
    from gleipnir.kernels.tilelang_qsa import _qsa_sparse_gqa_reference

    generator = torch.Generator().manual_seed(0)
    tokens, scale = 48, 0.125
    raw = [
        torch.randn(1, heads, tokens, 64, generator=generator).bfloat16()
        for heads in (4, 2, 2)
    ]
    # Realistic sizes: scores near their limit and gains of several units.
    gate = [
        torch.rand(4, generator=generator) * 9 + 1,
        torch.randn(tokens, generator=generator).clamp(-2, 2) * 4,
        torch.ones(4, tokens),
    ]
    indices = torch.arange(tokens).expand(1, tokens, tokens).clone()
    indices[0][indices[0] > torch.arange(tokens)[:, None]] = -1
    weight = torch.randn(1, tokens, 4, 64, generator=generator)

    def run(kernel):
        leaves = [x.clone().requires_grad_() for x in (*raw, *gate)]
        out = kernel(*leaves[:3], *leaves[3:])
        (out.float() * weight).sum().backward()
        return out.detach().float(), [x.grad.float() for x in leaves]

    def channels(q, k, v, gain, scores, heat):
        wide = gate_channels(q, k, v, scale, gain, scores, heat)
        out = _qsa_sparse_gqa_reference(
            *(x.transpose(1, 2) for x in wide), indices, scale=scale
        )
        assert not out[..., 64:].any()
        return out[..., :64]

    got, got_grads = run(channels)
    want, want_grads = run(
        lambda q, k, v, *g: reference_gated_attention(q, k, v, indices, scale, *g)
    )
    torch.testing.assert_close(got, want, atol=2e-2, rtol=2e-2)
    for name, a, b in zip(
        ("q", "k", "v", "gain", "scores", "heat"), got_grads, want_grads, strict=True
    ):
        assert (a - b).norm() < 2e-2 * b.norm(), name


def test_random_order_ignores_scores_and_keeps_the_same_amount():
    layout = GatedLayout((41, 61), ((0, 40), (0, 60)), 16, 4)
    scored = [KeepPolicy(rate=0.5)] * 2
    drawn = [KeepPolicy(rate=0.5, order="random")] * 2
    a, b = torch.randn(layout.blocks), torch.randn(layout.blocks)
    keep = layout.select_blocks(a, drawn)
    assert torch.equal(keep, layout.select_blocks(b, drawn))
    assert keep.sum() == layout.select_blocks(a, scored).sum()
    longer = GatedLayout((61,), ((0, 60),), 16, 4)
    grown = longer.select_blocks(a[: longer.blocks], drawn[:1])
    assert torch.equal(grown[:8], keep[:8]), "finished segments keep their blocks"
    mixed = layout.select_blocks(a, [scored[0], drawn[1]])
    assert torch.equal(mixed[:10], layout.select_blocks(a, scored)[:10])
    assert torch.equal(mixed[10:], keep[10:])
    with pytest.raises(ValueError):
        KeepPolicy(threshold=0.0, order="random")


def test_scores_are_scaled_by_a_running_size_that_stays_fixed_afterwards():
    torch.manual_seed(0)  # a small draw is damped by SCORE_EPS
    layout = GatedLayout((41,), ((0, 40),), 16, 4)
    scorer = BlockScorer(6, 10)
    torch.nn.init.normal_(scorer.readout, std=1e-2)
    hidden = torch.randn(41, 6)
    for _ in range(30):
        first = scorer(hidden, layout)
        assert torch.equal(first, scorer(hidden, layout)), "fixed within an update"
        scorer.advance()
    scores = scorer(hidden, layout)
    assert 0.8 < scores.square().mean().sqrt() < 1.2
    scorer._seen.clear()
    before = scorer.mean_square.clone()
    with torch.no_grad():
        scorer(hidden * 9, layout)
    scorer.advance()
    assert torch.equal(before, scorer.mean_square), "scoring does not move it"
    copy = BlockScorer(6, 10)
    copy.load_state_dict(scorer.state_dict())
    longer = GatedLayout((61,), ((0, 60),), 16, 4)
    grown = copy(torch.cat([hidden[:40], torch.randn(21, 6) * 5]), longer)
    torch.testing.assert_close(grown[:10], scores[:10])


def test_uncentred_scores_are_divided_by_the_running_size_alone():
    layout = _layout()
    generator = torch.Generator().manual_seed(0)
    gate, up = (torch.randn(16, 8, generator=generator) for _ in range(2))
    scorer = BlockScorer.from_mlp(gate, up)
    scorer.centred = False
    with torch.no_grad():
        scorer.readout.fill_(0.1)
    hidden = torch.randn(87, 8, generator=generator)
    scorer(hidden, layout)
    scorer.advance()
    assert scorer.mean == 0 and scorer.mean_square > 0
    rows = hidden[(layout.block_starts[:, None] + torch.arange(4)).flatten()]
    features = torch.nn.functional.silu(rows @ gate.T) * (rows @ up.T)
    raw = (features @ scorer.readout).view(-1, 4).mean(1).detach()
    torch.testing.assert_close(scorer.mean_square, raw.square().mean())
    want = bounded(raw / (scorer.mean_square + SCORE_EPS).sqrt())
    torch.testing.assert_close(scorer(hidden, layout).detach(), want)


def test_centred_scores_ignore_a_shared_offset_and_old_gates_still_load():
    torch.manual_seed(0)
    layout = GatedLayout((41,), ((0, 40),), 16, 4)
    hidden = torch.randn(41, 6)
    scorer = BlockScorer(6, 10)
    with torch.no_grad():
        scorer.readout.normal_()
        # A large offset: one feature that is the same for every token.
        hidden[:, 0] = 30.0
    for _ in range(40):
        scorer(hidden, layout)
        scorer.advance()
    assert scorer.mean.abs() > scorer.variance.sqrt()
    scores = scorer(hidden, layout)
    assert scores.mean().abs() < 0.2 and 0.7 < scores.std() < 1.3
    old = {k: v for k, v in scorer.state_dict().items() if k != "mean"}
    loaded = BlockScorer(6, 10)
    loaded.load_state_dict(old)
    assert loaded.mean == 0
    torch.testing.assert_close(loaded.variance, scorer.mean_square)


def test_state_match_is_measured_in_the_rows_own_spread():
    generator = torch.Generator().manual_seed(0)
    scale = torch.tensor([1.0, 100.0, 0.01, 1.0])
    rows = torch.randn(4000, 4, generator=generator) * scale + 5
    match = StateMatch()
    other = rows.roll(1, 0)
    assert match.loss(other, match.target(rows)) == 0, "the first update measures"
    match.advance()
    assert match.updates == 1 and match.loss(rows, rows) == 0
    match = StateMatch()
    even = rows / scale
    match.target(even)
    match.advance()
    assert match.loss(even.roll(1, 0), even) == pytest.approx(
        2 / (1 + STATE_FLOOR), rel=0.1
    )
    before = match.variance.clone()
    match.target(even * 3)
    torch.testing.assert_close(match.variance, before)  # constant until advance
    pruned = even.clone().requires_grad_()
    full = (even + 1).requires_grad_()
    match.loss(pruned, match.target(full)).backward()
    assert full.grad is None and pruned.grad.abs().sum() > 0


def test_state_match_gives_large_dimensions_no_extra_weight():
    rows = torch.randn(4000, 2, generator=torch.Generator().manual_seed(1))
    rows = rows * torch.tensor([1.0, 5.0])
    match = StateMatch()
    match.target(rows)
    match.advance()
    parts = []
    for column in range(2):
        moved = rows.clone()
        moved[:, column] += rows[:, column].std()
        parts.append(match.loss(moved, rows))
    assert parts[0] == pytest.approx(parts[1].item(), rel=0.2)


def _trained(kind):
    from gleipnir.training.token_gate import BlockScorer, SegmentScorer

    torch.manual_seed(0)
    scorer = BlockScorer(16, 8)
    torch.nn.init.normal_(scorer.readout)
    if kind == "wide":
        scorer = BlockScorer.widened(scorer, 24)
    if kind == "segment":
        scorer = SegmentScorer.around(scorer, 4, width=16, heads=2)
    return scorer


@pytest.mark.parametrize("kind", ["wide", "segment"])
def test_stronger_scorers_start_from_the_scorer_they_extend(kind):
    layout = GatedLayout((40,), ((3, 37),), segment_tokens=16)
    hidden = torch.randn(40, 16)
    want = _trained("token").eval()(hidden, layout)
    # An untrained scale multiplies scores, and rounding, by a thousand.
    got = _trained(kind).eval()(hidden, layout)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


def test_segment_scorer_ignores_other_segments_rows_and_later_text():
    scorer = _trained("segment").eval()
    torch.nn.init.normal_(scorer.context_readout)
    torch.nn.init.normal_(scorer.place)
    hidden = torch.randn(41, 16)
    alone = GatedLayout((41,), ((0, 40),), segment_tokens=16)  # 4, 4 and 2 blocks
    scores = scorer(hidden, alone)
    assert not torch.allclose(scores, _trained("token").eval()(hidden, alone))
    # The row grows: finished segments keep their scores.
    longer = GatedLayout((61,), ((0, 60),), segment_tokens=16)
    grown = scorer(torch.cat((hidden[:40], torch.randn(21, 16))), longer)
    torch.testing.assert_close(grown[:8], scores[:8])
    assert not torch.allclose(grown[8:10], scores[8:])
    # Packing behind another row, one without anything to prune included.
    packed = GatedLayout((9, 5, 41), ((0, 8), (2, 2), (0, 40)), segment_tokens=16)
    together = scorer(torch.cat((torch.randn(14, 16), hidden)), packed)
    torch.testing.assert_close(together[2:], scores)
    # Inside a segment a block's score depends on the others.
    changed = hidden.clone()
    changed[12:16] += 3
    moved = (scorer(changed, alone) - scores).abs() > 1e-6
    assert moved[:4].all() and not moved[4:].any()
    empty = GatedLayout((9,), ((4, 4),), segment_tokens=16)
    assert scorer(torch.randn(9, 16), empty).shape == (0,)

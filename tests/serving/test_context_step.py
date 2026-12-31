from experiments.serving.gleipnir2_h100 import context_step


def trajectories():
    return [{"prompt": list(range(i, i + 12_000))} for i in range(0, 900_000, 9_000)]


def test_lengths_share_a_text_and_end_on_cache_blocks():
    assert all(n % context_step.BLOCK == 0 for n in context_step.LENGTHS)
    assert any(
        n + context_step.NEW < 262_144 < m
        for n, m in zip(context_step.LENGTHS, context_step.LENGTHS[1:], strict=False)
    )
    texts = context_step.texts(trajectories())
    assert len(texts) == 3 and texts[0] != texts[1]
    assert all(len(t) >= context_step.LENGTHS[-1] + 64 for t in texts)


def test_endings_differ():
    tails = context_step.endings(trajectories(), 6)
    assert len({tuple(t) for t in tails}) == 6
    assert {len(t) for t in tails} == {context_step.NEW}


def test_summary_keeps_the_texts_apart():
    rows = [
        {"text": t, "length": 100, "new": 2048, "service_ms": 80 + t, "latency_ms": 90}
        for t in (0, 1, 2)
    ]
    assert context_step.summarize(rows)[0]["by_text"] == [80, 81, 82]

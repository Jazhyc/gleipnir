"""Block selection and pruning of the token-slack diagnostic."""

import pytest

from experiments.serving.qwen4_token_slack import run


def test_split_user_keeps_the_envelope_in_head_and_tail():
    head, body, tail = run.split_user(
        "Rules\n<agent_trajectory>\nstep one\n</agent_trajectory>\n"
    )
    assert head == "Rules\n<agent_trajectory>\n"
    assert body == "step one\n"
    assert tail == "</agent_trajectory>\n"


def _layer(visible, blocks, scores):
    return {"rows": 8, "visible": visible, "blocks": blocks, "scores": scores}


def test_decision_rows_are_the_ones_seeing_most_blocks():
    rows = [_layer(5, [0], [1.0])] + [_layer(9, [i], [1.0]) for i in range(10)]
    assert len(run.layer_blocks(rows)) == 10
    with pytest.raises(RuntimeError):
        run.layer_blocks(rows[:5])


def test_kept_blocks_takes_each_layers_best():
    layers = [_layer(9, [1, 2, 3], [0.1, 0.9, 0.5]), _layer(9, [4, 2], [0.8, 0.7])]
    assert run.kept_blocks(layers, None) == {1, 2, 3, 4}
    assert run.kept_blocks(layers, 1) == {2, 4}


def test_prune_keeps_head_tail_and_only_trajectory_tokens_of_blocks():
    head, body, tail = [100, 101, 102], list(range(10)), [200]
    # Blocks cover full-prompt positions 4b..4b+3; the body starts at 3.
    assert run.trajectory_blocks(3, 13) == [0, 1, 2, 3]
    ids = run.prune(head, body, tail, {0, 2})
    assert ids == [100, 101, 102, 0, 5, 6, 7, 8, 200]
    assert run.prune(head, body, tail, set(run.trajectory_blocks(3, 13))) == (
        head + body + tail
    )

"""The stage-1 contract, its data order and its gates (no GPU)."""

import json

import pytest
import torch

from experiments.training.tokengate_pilot import compare, data, run


def test_the_contract_fits_the_trainers_validators():
    from gleipnir.training.packed import validate_packed_training_config

    contract = run.config()
    assert validate_packed_training_config(run.student(contract))
    training = contract["training"]
    assert "expert_precision" not in training and "nvfp4" not in json.dumps(training)
    lora = run.lora_config(contract)
    assert set(lora.rank_pattern.values()) == {8}
    assert set(lora.alpha_pattern.values()) == {16}


def test_epoch_order_visits_every_row_once():
    batches = data.epoch_order(100, 32, 0)
    assert [len(b) for b in batches] == [32, 32, 32, 4]
    assert sorted(sum(batches, [])) == list(range(100))
    assert batches == data.epoch_order(100, 32, 0) != data.epoch_order(100, 32, 1)


def test_pack_check_catches_any_difference():
    lengths, batches = [5, 9, 3, 8], [[0, 1], [2, 3]]
    good = [
        {"update": 1, "logical_indices": [1], "tokens": 9},
        {"update": 1, "logical_indices": [0], "tokens": 5},
        {"update": 2, "logical_indices": [1, 0], "tokens": 11},
    ]
    assert data.check_reference_packs(lengths, batches, 12, good) == 3
    for bad in (good[:2], [*good, good[0]], [{**good[0], "tokens": 8}, *good[1:]]):
        with pytest.raises(ValueError):
            data.check_reference_packs(lengths, batches, 12, bad)


def test_rows_join_their_soft_targets(tmp_path):
    rows = [{"dataset": "a", "index": i, "student_prompt": f"p{i}"} for i in "xy"]
    targets = [
        {"dataset": "a", "index": i, "soft_target": t}
        for i, t in (("y", 0.2), ("x", 0.7))
    ]
    for name, content in (("rows", rows), ("targets", targets)):
        (tmp_path / name).write_text("".join(json.dumps(r) + "\n" for r in content))
    joined = data.load_rows(tmp_path / "rows", tmp_path / "targets")
    assert joined == [("x", "px", 0.7), ("y", "py", 0.2)]


def test_loss_is_the_mean_soft_cross_entropy():
    logits = torch.zeros(2, 20)
    logits[0, 16], logits[1, 15] = 2.0, 1.0
    rows = [{"soft_target": 0.9}, {"soft_target": 0.3}]
    p = torch.sigmoid(torch.tensor([2.0, -1.0]))
    t = torch.tensor([0.9, 0.3])
    want = -(t * p.log() + (1 - t) * (1 - p).log()).mean()
    torch.testing.assert_close(run.loss(logits, rows), want)


def test_loss_gate_uses_the_frozen_bands(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "OUTPUT", tmp_path)
    for gap, passed in ((0.015, True), (0.03, False)):
        folder = tmp_path / f"r{passed}"
        folder.mkdir()
        rows = [
            {"loss": 0.1 * i + gap, "reference_loss": 0.1 * i, "packs": 1, "tokens": 1}
            | {"seconds": 1.0, "peak_allocated_gib": 1.0}
            for i in range(10)
        ]
        text = "".join(json.dumps(r) + "\n" for r in rows)
        for rank in (0, 1):
            (folder / f"updates-{rank}.jsonl").write_text(text)
        assert compare.losses(folder.name)["passed"] is passed

import pytest
import torch

from experiments.serving.gleipnir2_h100.shared_fold import SHARED_ID, append_shared


def test_every_token_gets_the_shared_expert_last() -> None:
    weights = torch.tensor([[0.7, 0.3], [0.5, 0.5]])
    ids = torch.tensor([[3, 9], [0, 255]], dtype=torch.int32)
    gate = torch.tensor([[0.25], [1.0]])
    new_weights, new_ids = append_shared(weights, ids, gate)
    assert new_ids.tolist() == [[3, 9, SHARED_ID], [0, 255, SHARED_ID]]
    assert new_ids.dtype == torch.int32
    assert torch.equal(new_weights[:, :2], weights)
    assert torch.equal(new_weights[:, 2:], gate)


def test_a_missing_gate_is_refused() -> None:
    ids = torch.zeros(2, 1, dtype=torch.int32)
    for gate in (None, torch.ones(3, 1)):
        with pytest.raises(RuntimeError):
            append_shared(torch.ones(2, 1), ids, gate)

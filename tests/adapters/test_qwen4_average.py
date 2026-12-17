"""The stacked Qwen 4 adapter's updates are the exact average of its sources'."""

import json

import pytest
import torch

from gleipnir.adapters import qwen4_average, qwen4_merge

PREFIX = "base_model.model.model.layers.0"
E, R, ER, H, MID = 4, 3, 2, 8, 5  # experts, dense and expert rank, hidden, intermediate


def _config():
    return {
        "peft_type": "LORA",
        "bias": "none",
        "r": R,
        "lora_alpha": 2 * R,
        "rank_pattern": {"mlp.experts.gate_up_proj": ER, "mlp.experts.down_proj": ER},
        "alpha_pattern": {
            "mlp.experts.gate_up_proj": 2.0 * ER,
            "mlp.experts.down_proj": 2.0 * ER,
        },
        "target_modules": ["q_proj"],
        "target_parameters": ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        "use_rslora": False,
        "use_dora": False,
    }


def _adapter(seed):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    return {
        f"{PREFIX}.self_attn.q_proj.lora_A.weight": r(R, H),
        f"{PREFIX}.self_attn.q_proj.lora_B.weight": r(H, R),
        # gate_up [E, 2I, H] and down [E, H, I], PEFT's nested wrappers.
        f"{PREFIX}.mlp.experts.base_layer.lora_A.weight": r(E * ER, H),
        f"{PREFIX}.mlp.experts.base_layer.lora_B.weight": r(2 * MID, ER * E),
        f"{PREFIX}.mlp.experts.lora_A.weight": r(E * ER, MID),
        f"{PREFIX}.mlp.experts.lora_B.weight": r(H, ER * E),
    }


def _deltas(tensors, config):
    """Every module's update as the merge computes it."""
    dense, experts, scales = qwen4_merge.plan_updates(tensors, config)
    out = {k: (b.double() @ a.double()) * s for k, (a, b, s) in dense.items()}
    weights = {
        "gate_up_proj": torch.zeros(E, 2 * MID, H),
        "down_proj": torch.zeros(E, H, MID),
    }
    for module, pairs in experts.items():
        for a, b in pairs:
            name = "gate_up_proj" if a.shape[1] == H else "down_proj"
            scale = scales[f"mlp.experts.{name}"]
            out[f"{module}.{name}"] = qwen4_merge.expert_delta(
                weights[name], a.double(), b.double(), scale
            ).double()
    return out


def test_stacked_adapter_is_the_exact_average(tmp_path):
    from safetensors.torch import save_file

    sources = []
    for seed in range(3):
        path = tmp_path / f"s{seed}"
        path.mkdir()
        save_file(_adapter(seed), str(path / qwen4_average.WEIGHTS))
        (path / qwen4_average.CONFIG).write_text(json.dumps(_config()))
        sources.append(path)
    receipt = qwen4_average.build(sources, tmp_path / "avg")
    # FP32 factors: B / 3 rounds once (the 4B build measured 2.2e-8).
    assert receipt["max_relative_update_error"] < 1e-6
    assert receipt["r"] == 3 * R and receipt["lora_alpha"] == 6 * R
    assert set(receipt["rank_pattern"].values()) == {3 * ER}
    from safetensors.torch import load_file

    stacked = load_file(str(tmp_path / "avg" / qwen4_average.WEIGHTS))
    config = json.loads((tmp_path / "avg" / qwen4_average.CONFIG).read_text())
    qwen4_merge.check_config(config)
    expected = [_deltas(_adapter(s), _config()) for s in range(3)]
    actual = _deltas(stacked, config)
    assert set(actual) == set(expected[0]) and len(actual) == 3
    for key, value in actual.items():
        mean = sum(e[key] for e in expected) / 3
        assert torch.allclose(value, mean, rtol=1e-5, atol=1e-6), key


def test_different_ranks_refuse_to_average():
    other = _config()
    other["rank_pattern"] = {k: 4 for k in other["rank_pattern"]}
    with pytest.raises(ValueError, match="rank_pattern"):
        qwen4_average.averaged_config([_config(), other])

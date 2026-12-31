"""Layout pieces of the NVFP4 expert export (the quantizer itself needs a GPU)."""

import re

import torch

from gleipnir.adapters import qwen4_nvfp4 as ex


def test_unswizzle_inverts_the_blocked_scale_layout():
    rows, k = 300, 256  # rows not a multiple of 128: padded tiles
    tiles = -(-rows // 128)
    plain = torch.arange(rows * (k // 16), dtype=torch.int32).reshape(rows, k // 16)
    words = torch.full((tiles * (k // 64) * 128, 4), -1, dtype=torch.int32)
    for p in range(rows):
        for g in range(k // 64):
            word = ((p // 128) * (k // 64) + g) * 128 + (p % 32) * 4 + (p % 128) // 32
            words[word] = plain[p, g * 4 : g * 4 + 4]
    assert torch.equal(ex.unswizzle(words.reshape(-1), rows, k), plain)


def test_dequantize_reads_low_nibble_first_with_sign_bit():
    # Codes 0x1 (0.5) then 0xA (-1.0) in one byte; block scale 2, global 4.
    packed = torch.tensor([[0xA1] + [0] * 7], dtype=torch.uint8)
    scale = torch.tensor([[2.0]]).to(torch.float8_e4m3fn)
    out = ex.dequantize(packed, scale, torch.tensor([4.0]))
    assert out[0, :2].tolist() == [0.25, -0.5]
    assert out.shape == (1, 16)


def test_expert_tensors_split_gate_before_up_and_invert_activation_scales():
    e, inter, hidden = 2, 4, 32
    gate_up = {
        "packed": torch.arange(e * 2 * inter * hidden // 2)
        .reshape(e, 2 * inter, -1)
        .to(torch.uint8),
        "scale": torch.zeros(e, 2 * inter, hidden // 16, dtype=torch.float8_e4m3fn),
        "global": torch.tensor([10.0]),
    }
    down = {
        "packed": torch.zeros(e, hidden, inter // 2, dtype=torch.uint8),
        "scale": torch.zeros(e, hidden, 1, dtype=torch.float8_e4m3fn),
        "global": torch.tensor([20.0]),
    }
    out = ex.expert_tensors("m.layers.3.mlp.experts", gate_up, down, [16.0, 128.0])
    assert torch.equal(
        out["m.layers.3.mlp.experts.1.gate_proj.weight_packed"],
        gate_up["packed"][1, :inter],
    )
    assert torch.equal(
        out["m.layers.3.mlp.experts.1.up_proj.weight_packed"],
        gate_up["packed"][1, inter:],
    )
    assert out["m.layers.3.mlp.experts.0.up_proj.input_global_scale"].item() == 168.0
    assert out["m.layers.3.mlp.experts.0.down_proj.input_global_scale"].item() == 21.0
    assert out["m.layers.3.mlp.experts.0.down_proj.weight_global_scale"].item() == 20.0
    assert len(out) == e * 3 * 4


def test_config_targets_match_expert_modules_only():
    config = ex.quantization_config(layers=40, experts=256)
    patterns = [
        t.removeprefix("re:")
        for t in config["config_groups"]["routed_experts"]["targets"]
    ]
    hit = lambda name: any(re.match(p, name) for p in patterns)  # noqa: E731
    assert hit("model.language_model.layers.39.mlp.experts.255.down_proj")
    assert hit("model.language_model.layers.0.mlp.experts.0.gate_proj")
    assert not hit("model.language_model.layers.0.mlp.shared_expert.gate_proj")
    assert not hit("model.language_model.layers.40.mlp.experts.0.up_proj")
    assert ex.layer_index("model.language_model.layers.12.mlp.experts") == 12


def test_the_draft_heads_layer_0_is_not_the_language_models():
    names = ("gate_up_proj", "down_proj")
    model = [
        f"model.language_model.layers.{i}.mlp.experts.{n}"
        for i in (10, 2, 0)
        for n in names
    ]
    other = [f"mtp.layers.0.mlp.experts.{n}" for n in names]
    other += ["model.language_model.layers.0.mlp.shared_expert.down_proj.weight"]
    found = ex.fused_experts([*other, *model])
    assert [ex.layer_index(prefix) for prefix in found] == [0, 2, 10]
    assert sorted(k for keys in found.values() for k in keys) == sorted(model)

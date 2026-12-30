"""The block-FP8 export, on a tiny checkpoint."""

import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from gleipnir.adapters import qwen4_fp8 as fp8

EXPERTS, INTER, HIDDEN, RANK = 2, 128, 256, 2
MODULE = "model.language_model.layers.0.mlp.experts"
DENSE = "model.language_model.layers.0.self_attn.q_proj.weight"
SOURCE = "base_model.model.model.layers.0."


def write(folder, shards):
    folder.mkdir()
    weight_map = {}
    for name, tensors in shards.items():
        save_file(tensors, str(folder / name), metadata={"format": "pt"})
        weight_map.update({key: name for key in tensors})
    (folder / fp8.INDEX).write_text(json.dumps({"weight_map": weight_map}))


def split(gate_up, down):
    out = {}
    for e in range(EXPERTS):
        parts = {"gate": gate_up[e, :INTER], "up": gate_up[e, INTER:], "down": down[e]}
        for name, weight in parts.items():
            values, scale = fp8.quantize_blocks(weight)
            out[f"{MODULE}.{e}.{name}_proj.weight"] = values.contiguous()
            out[f"{MODULE}.{e}.{name}_proj.weight_scale_inv"] = scale.contiguous()
    return out


@pytest.fixture
def folders(tmp_path):
    torch.manual_seed(0)
    gate_up = torch.randn(EXPERTS, 2 * INTER, HIDDEN).to(torch.bfloat16)
    down = torch.randn(EXPERTS, HIDDEN, INTER).to(torch.bfloat16)
    dense = torch.randn(HIDDEN, HIDDEN).to(torch.bfloat16)
    other = {"lm_head.weight": torch.randn(4, HIDDEN).to(torch.bfloat16)}
    write(
        tmp_path / "base",
        {
            "a.safetensors": {
                f"{MODULE}.gate_up_proj": gate_up,
                f"{MODULE}.down_proj": down,
                DENSE: dense,
                **other,
            }
        },
    )
    # One layer's experts spread over two shards, as in Qwen's checkpoint.
    quantized = split(gate_up, down)
    keys = sorted(quantized)
    write(
        tmp_path / "fp8",
        {
            "x.safetensors": {k: quantized[k] for k in keys[::2]} | {DENSE: dense},
            "y.safetensors": {k: quantized[k] for k in keys[1::2]} | other,
        },
    )
    (tmp_path / "fp8" / "config.json").write_text("{}")
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    r = EXPERTS * RANK
    factors = {
        f"{SOURCE}self_attn.q_proj.lora_A.weight": torch.randn(RANK, HIDDEN),
        f"{SOURCE}self_attn.q_proj.lora_B.weight": torch.randn(HIDDEN, RANK),
        f"{SOURCE}mlp.experts.lora_A.weight": torch.randn(r, HIDDEN),
        f"{SOURCE}mlp.experts.lora_B.weight": torch.randn(2 * INTER, r),
        f"{SOURCE}mlp.experts.base_layer.lora_A.weight": torch.randn(r, INTER),
        f"{SOURCE}mlp.experts.base_layer.lora_B.weight": torch.randn(HIDDEN, r),
    }
    save_file(factors, str(adapter / "adapter_model.safetensors"))
    targets = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    (adapter / "adapter_config.json").write_text(
        json.dumps(
            {
                "peft_type": "LORA",
                "r": RANK,
                "lora_alpha": 2 * RANK,
                "target_parameters": targets,
            }
        )
    )
    return tmp_path, gate_up, down, dense, factors


def test_quantize_round_trip_and_extremes():
    weight = torch.randn(256, 384)
    weight[0, 0] = 9.0
    weight[128:, 128:256] = 0
    values, scale = fp8.quantize_blocks(weight)
    assert scale.shape == (2, 3)
    restored = fp8.dequantize_blocks(values, scale)
    assert torch.isfinite(restored).all()
    assert restored[0, 0] == pytest.approx(9.0)
    assert not restored[128:, 128:256].any()
    # E4M3 keeps 4 significant bits; small values fall below its range.
    error = (restored - weight).abs()
    limit = (
        weight.abs() / 16
        + scale.repeat_interleave(128, 0).repeat_interleave(128, 1) * 2.0**-9
    )
    assert (error <= limit).all()
    with pytest.raises(ValueError):
        fp8.quantize_blocks(torch.zeros(100, 128))
    with pytest.raises(ValueError):
        fp8.quantize_blocks(torch.full((128, 128), float("nan")))


def test_export_merges_experts_in_fp32_and_dense_in_bf16(folders):
    root, gate_up, down, dense, factors = folders
    receipt = fp8.export(
        root / "base", root / "fp8", root / "adapter", root / "out", "cpu"
    )
    out = {}
    for name in ("x", "y"):
        out |= load_file(str(root / "out" / f"{name}.safetensors"))
    reference = {}
    for name in ("x", "y"):
        reference |= load_file(str(root / "fp8" / f"{name}.safetensors"))
    assert out.keys() == reference.keys()
    for key, tensor in reference.items():
        assert (out[key].dtype, out[key].shape) == (tensor.dtype, tensor.shape)

    def merged(weight, prefix):
        a = factors[f"{SOURCE}{prefix}.lora_A.weight"].reshape(EXPERTS, RANK, -1)
        b = factors[f"{SOURCE}{prefix}.lora_B.weight"]
        b = b.reshape(b.shape[0], RANK, EXPERTS).permute(2, 0, 1)
        return weight.float() + 2 * (b @ a)

    want = split(merged(gate_up, "mlp.experts"), merged(down, "mlp.experts.base_layer"))
    for key, tensor in want.items():
        assert torch.equal(out[key].float(), tensor.float()), key
        assert not torch.equal(out[key].float(), reference[key].float())
    a = factors[f"{SOURCE}self_attn.q_proj.lora_A.weight"]
    b = factors[f"{SOURCE}self_attn.q_proj.lora_B.weight"]
    assert torch.equal(out[DENSE], (dense.float() + 2 * (b @ a)).to(torch.bfloat16))
    assert torch.equal(out["lm_head.weight"], reference["lm_head.weight"])
    assert receipt["dense_updates"] == 1
    assert receipt["expert_tensors"] == EXPERTS * 6
    for record in receipt["experts"].values():
        assert record["update_kept"] == pytest.approx(1, abs=0.05)
    assert (root / "out" / "config.json").exists()


def test_export_rejects_a_mismatched_base(folders):
    root, *_ = folders
    path = root / "base" / "a.safetensors"
    tensors = load_file(str(path))
    tensors[DENSE] = tensors[DENSE] + 1
    save_file(tensors, str(path))
    with pytest.raises(ValueError, match="differ"):
        fp8.export(root / "base", root / "fp8", root / "adapter", root / "out", "cpu")


def test_export_quantizes_the_projections_from_fp32(folders):
    root, _, _, dense, factors = folders
    name = DENSE.removesuffix(".weight")
    config = {"quantization_config": {"modules_to_not_convert": ["lm_head", name]}}
    (root / "fp8" / "config.json").write_text(json.dumps(config))
    receipt = fp8.export(
        root / "base",
        root / "fp8",
        root / "adapter",
        root / "out",
        "cpu",
        projections=True,
    )
    out = load_file(str(root / "out" / "x.safetensors"))
    a = factors[f"{SOURCE}self_attn.q_proj.lora_A.weight"]
    b = factors[f"{SOURCE}self_attn.q_proj.lora_B.weight"]
    values, scale = fp8.quantize_blocks(dense.float() + 2 * (b @ a))
    assert torch.equal(out[DENSE].float(), values.float())
    assert torch.equal(out[f"{name}.weight_scale_inv"], scale)
    index = json.loads((root / "out" / fp8.INDEX).read_text())["weight_map"]
    assert index[f"{name}.weight_scale_inv"] == index[DENSE] == "x.safetensors"
    written = json.loads((root / "out" / "config.json").read_text())
    assert written["quantization_config"]["modules_to_not_convert"] == ["lm_head"]
    assert list(receipt["projections"]) == [name]
    assert receipt["projections"][name]["relative_error"] < 0.05

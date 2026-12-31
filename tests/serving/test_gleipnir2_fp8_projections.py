"""FP8 projections beside NVFP4 experts, on a two-layer stand-in."""

import json

import pytest

torch = pytest.importorskip("torch")
from safetensors.torch import load_file, save_file  # noqa: E402

from experiments.release_serving.gleipnir2.stacks import weights_format  # noqa: E402
from experiments.serving.gleipnir2_h100.export_fp8_projections import (  # noqa: E402
    INDEX,
    export,
)
from gleipnir.adapters.qwen4_fp8 import quantize_blocks  # noqa: E402

P = "model.language_model.layers"
SHAPES = {
    f"{P}.0.linear_attn.in_proj_qkv": (256, 128),
    f"{P}.0.linear_attn.in_proj_z": (128, 128),
    f"{P}.0.linear_attn.out_proj": (128, 256),
    f"{P}.1.self_attn.q_proj": (128, 128),
    f"{P}.1.self_attn.k_proj": (128, 128),
    f"{P}.1.self_attn.v_proj": (128, 128),
    f"{P}.1.self_attn.o_proj": (128, 128),
}


def write(folder, shards, config):
    folder.mkdir()
    homes = {}
    for shard, tensors in shards.items():
        save_file(tensors, str(folder / shard), metadata={"format": "pt"})
        homes |= {key: shard for key in tensors}
    (folder / INDEX).write_text(json.dumps({"weight_map": homes}))
    (folder / "config.json").write_text(json.dumps(config))


@pytest.fixture
def checkpoints(tmp_path):
    torch.manual_seed(0)
    weights = {f"{n}.weight": torch.randn(s).bfloat16() for n, s in SHAPES.items()}
    a = {k: v for k, v in weights.items() if ".0." in k} | {"norm": torch.ones(4)}
    b = {k: v for k, v in weights.items() if ".1." in k}
    config = {
        "text_config": {"num_hidden_layers": 2},
        "quantization_config": {"config_groups": {"routed_experts": {}}},
    }
    shards = {"a.safetensors": a, "b.safetensors": b}
    write(
        tmp_path / "source", {**shards, "c.safetensors": {"x": torch.ones(2)}}, config
    )
    blocks = {}
    for name in SHAPES:
        values, scale = quantize_blocks(weights[f"{name}.weight"])
        blocks |= {f"{name}.weight": values, f"{name}.weight_scale_inv": scale}
    write(tmp_path / "fp8", {"m.safetensors": blocks}, {})
    amax = {
        f"language_model.model.layers.{m}": 64.0
        for m in ("0.linear_attn.in_proj_qkvz", "0.linear_attn.out_proj")
        + ("1.self_attn.qkv_proj", "1.self_attn.o_proj")
    }
    (tmp_path / "scales.json").write_text(json.dumps({"amax": amax}))
    return tmp_path, weights, blocks


def check_index(folder):
    homes = json.loads((folder / INDEX).read_text())["weight_map"]
    held = {k: f.name for f in folder.glob("*.safetensors") for k in load_file(str(f))}
    assert homes == held
    config = json.loads((folder / "config.json").read_text())
    assert weights_format(config) == "nvfp4"
    return config["quantization_config"]["config_groups"]["dense_projections"]


def test_block_projections_are_the_h100s(checkpoints):
    root, _, blocks = checkpoints
    receipt = export(root / "source", root / "out", fp8=root / "fp8")
    assert receipt["relative_error"].keys() == SHAPES.keys()
    group = check_index(root / "out")
    assert group["weights"]["block_structure"] == [128, 128]
    done = load_file(str(root / "out/a.safetensors"))
    name = f"{P}.0.linear_attn.in_proj_z"
    assert torch.equal(done[f"{name}.weight"], blocks[f"{name}.weight"])
    assert torch.equal(done[f"{name}.weight_scale"], blocks[f"{name}.weight_scale_inv"])
    assert "norm" in done
    link = root / "out/c.safetensors"
    assert link.stat().st_ino == (root / "source/c.safetensors").stat().st_ino


def test_static_projections(checkpoints):
    root, weights, _ = checkpoints
    export(root / "source", root / "out", scales=root / "scales.json")
    assert check_index(root / "out")["input_activations"]["dynamic"] is False
    done = load_file(str(root / "out/b.safetensors"))
    name = f"{P}.1.self_attn.k_proj"
    back = done[f"{name}.weight"].float() * done[f"{name}.weight_scale"]
    assert done[f"{name}.weight_scale"].shape == (128, 1)
    assert (back - weights[f"{name}.weight"].float()).abs().max() < 0.15
    assert done[f"{name}.input_scale"].item() == pytest.approx(64 / 448)


def test_refuses_another_models_projections(checkpoints):
    root, _, blocks = checkpoints
    other = {k: v.flip(0) if v.ndim == 2 else v for k, v in blocks.items()}
    save_file(other, str(root / "fp8/m.safetensors"))
    with pytest.raises(ValueError, match="not this model's"):
        export(root / "source", root / "out", fp8=root / "fp8")

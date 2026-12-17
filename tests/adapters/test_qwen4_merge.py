"""The Qwen 4 merge against PEFT's own merge, on the pinned tiny checkpoint."""

from __future__ import annotations

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
peft = pytest.importorskip("peft")

from gleipnir.adapters import qwen4_merge  # noqa: E402

REVISION = "63b032856688b3841b0d968ef6ff6a2fab6c48dc"
DENSE = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]


@pytest.fixture(scope="module")
def snapshot():
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(
        "tiny-random/qwen4-moe", "model.safetensors", revision=REVISION
    )
    if not isinstance(path, str):
        pytest.skip("needs the cached tiny-random/qwen4-moe checkpoint")
    from pathlib import Path

    return Path(path).parent


def _model(snapshot):
    from transformers import AutoModelForCausalLM

    return AutoModelForCausalLM.from_pretrained(snapshot, dtype=torch.float32).eval()


@pytest.fixture(scope="module")
def adapted(snapshot, tmp_path_factory):
    """A PEFT adapter in the trainer's layout with random (nonzero) factors."""
    model = _model(snapshot)
    config = peft.LoraConfig(
        r=8,
        lora_alpha=16,
        target_modules=DENSE,
        target_parameters=list(qwen4_merge.EXPERT_PARAMETERS),
        rank_pattern={p: 2 for p in qwen4_merge.EXPERT_PARAMETERS},
        alpha_pattern={p: 4.0 for p in qwen4_merge.EXPERT_PARAMETERS},
        exclude_modules=".*(visual|vision_tower|merger|patch_embed).*",
        task_type="CAUSAL_LM",
    )
    model = peft.get_peft_model(model, config)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "lora_" in name:
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator) * 0.05
                )
    path = tmp_path_factory.mktemp("adapter")
    model.save_pretrained(path)
    return model, path


def test_merge_matches_peft(snapshot, adapted, tmp_path):
    from safetensors.torch import load_file

    model, adapter = adapted
    keys = load_file(str(adapter / qwen4_merge.WEIGHTS)).keys()
    assert any(k.endswith("mlp.experts.base_layer.lora_A.weight") for k in keys)
    report = qwen4_merge.merge_checkpoint(snapshot, adapter, tmp_path / "merged")
    assert report["expert_updates"] > 0 and report["dense_updates"] > 0

    # PEFT's merge of the same adapter (FP32), mapped to checkpoint keys.
    import copy

    reference = copy.deepcopy(model).merge_and_unload().state_dict()
    base = load_file(str(snapshot / "model.safetensors"))
    merged = load_file(str(tmp_path / "merged" / "model.safetensors"))
    assert merged.keys() == base.keys()
    changed = 0
    for key, tensor in merged.items():
        causal = key.replace("model.language_model.", "model.", 1)
        if causal not in reference or torch.equal(tensor, base[key]):
            continue
        changed += 1
        want = reference[causal].to(tensor.dtype)
        # One rounding of the same FP32 sum: at most one unit in the last place.
        gap = (tensor.float() - want.float()).abs()
        ulp = want.float().abs().clamp_min(1e-30) * 2.0**-7
        assert bool((gap <= ulp).all()), key
    assert changed == report["changed_tensors"]


def test_merged_checkpoint_reproduces_the_adapted_model(snapshot, adapted, tmp_path):
    model, adapter = adapted
    qwen4_merge.merge_checkpoint(snapshot, adapter, tmp_path / "merged")
    merged = _model(tmp_path / "merged")
    ids = torch.randint(0, 1000, (1, 50), generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        want = model(input_ids=ids).logits
        got = merged(input_ids=ids).logits
        base = _model(snapshot)(input_ids=ids).logits
    effect = (want - base).norm() / base.norm()
    error = (got - want).norm() / want.norm()
    assert effect > 1e-2
    assert error < 0.05 * effect


def test_unused_or_unknown_adapter_tensors_are_refused(adapted, tmp_path):
    _, adapter = adapted
    config = json.loads((adapter / "adapter_config.json").read_text())
    with pytest.raises(ValueError, match="target parameters"):
        qwen4_merge.check_config({**config, "target_parameters": ["mlp.gate.weight"]})
    with pytest.raises(ValueError, match="use_dora"):
        qwen4_merge.check_config({**config, "use_dora": True})
    tensors = {"base_model.model.model.layers.0.x.lora_A.weight": torch.zeros(8, 2)}
    with pytest.raises(ValueError, match="missing LoRA B"):
        qwen4_merge.plan_updates(tensors, config)

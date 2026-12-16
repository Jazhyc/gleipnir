"""Qwen 4 last-layer trim: decision-row selection and gradient parity (CPU)."""

import pytest
import torch

from gleipnir.training.backends import qwen4
from tests.training.test_qwen4_training import LENGTHS, _ids, qwen4_student

pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")


@pytest.fixture
def reference():
    from experiments.systems.qwen4_training_bringup import cpu_reference

    return cpu_reference


def _adapted(reference):
    from peft import LoraConfig, get_peft_model

    model = reference.tiny_model(0)
    model.set_experts_implementation("grouped_mm")
    model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv"]
            + ["gate_proj", "up_proj", "down_proj"],
            target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),
    )
    for name, parameter in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.05)
    return model


def test_decision_selection_matches_the_indexer(reference):
    from gleipnir.training.backends.qwen4_trim import decision_indices
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = reference.tiny_model(0)
    indexer = model.model.layers[-1].self_attn.indexer
    seen = {}

    def hook(module, args, kwargs, output):
        seen.update(kwargs, output=output)

    handle = indexer.register_forward_hook(hook, with_kwargs=True)
    with torch.no_grad(), reference.reference_kernels():
        with qwen4.packing_runtime(qwen4_student()):
            forward_packed_monitoring_logits(model, _ids(), LENGTHS)
    handle.remove()
    ends = torch.tensor(LENGTHS).cumsum(0) - 1
    with torch.no_grad():
        trimmed = decision_indices(
            indexer,
            seen["hidden_states"],
            seen["position_embeddings"],
            seen["attention_mask"],
            ends,
        )
    full = seen["output"][:, ends]
    # The 70- and 41-token rows exceed the 16-token budget: the sparse path.
    assert (full >= 0).sum(-1).min() < min(LENGTHS[0], LENGTHS[2])
    for row in range(len(LENGTHS)):
        assert set(trimmed[0, row].tolist()) == set(full[0, row].tolist())


def test_trimmed_layer_keeps_logits_and_gradients(reference):
    from gleipnir.training.backends.qwen4_trim import Qwen4LastLayerTrim
    from gleipnir.training.last_layer_trim import gradient_parity
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = _adapted(reference)
    trim = Qwen4LastLayerTrim(model)
    captured = {}

    def loss_forward():
        logits, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
        captured["logits"] = logits
        return logits[:, :2].logsumexp(-1).sum() - logits[:, 1].sum()

    with reference.reference_kernels(), qwen4.packing_runtime(qwen4_student()):
        result = gradient_parity(
            model, trim, loss_forward, capture=lambda: captured["logits"]
        )
    assert trim.calls == 1 and trim.unpacked_calls == 0
    assert result["finite"]
    assert not result["final_layer_parameters_without_gradient"]
    compared = result["trim_vs_reference"]
    assert compared["logit_max_abs"] < 1e-5
    assert compared["gradient_relative_l2"] < 1e-5
    assert compared["worst_parameter_relative_l2"] < 1e-4


def test_recipe_accepts_the_trim():
    from gleipnir.training.packed import validate_packed_training_config

    student = qwen4_student()
    student["training"]["last_layer_trim"] = True
    assert validate_packed_training_config(student)


def test_unpacked_calls_run_the_full_layer(reference):
    from gleipnir.training.backends.qwen4_trim import Qwen4LastLayerTrim

    model = reference.tiny_model(0)
    ids = _ids()[:, :40]
    with torch.no_grad():
        before = model(input_ids=ids).logits
        trim = Qwen4LastLayerTrim(model)
        after = model(input_ids=ids).logits
        with pytest.raises(ValueError, match="already installed"):
            Qwen4LastLayerTrim(model)
        trim.remove()
    assert trim.unpacked_calls == 1 and trim.calls == 0
    torch.testing.assert_close(before, after, atol=0, rtol=0)

"""Qwen 4 packed LoRA training: recipe gates, packed parity, experts and prompt ids.

Model checks need a Transformers release with Qwen 4 (5.26 or later) and skip
otherwise; the CPU bring-up environment is described in
``experiments/systems/qwen4_training_bringup/README.md``.
"""

import copy
import hashlib
from types import SimpleNamespace

import pytest
import torch

from experiments.training.deception_distillation.train_student_sft import (
    tokenize_record,
)
from gleipnir.campaigns.training_command import training_command
from gleipnir.training.backends import qwen4
from gleipnir.training.backends import qwen4_tokenizer as prompts
from gleipnir.training.packed import validate_packed_training_config
from tests.helpers.training import student_config


def qwen4_student():
    return {
        "quantization": {
            "enabled": False,
            "full_bf16_lora": True,
            "mlp_precision": "bf16",
        },
        "model_loader": "causal_lm",
        "finetuning_mode": "lora",
        "attn_implementation": "sdpa",
        "tokenizer_loader": "qwen4_reference",
        "lora": {"dropout": 0.0, "target_modules": ["q_proj", "in_proj_qkv"]},
        "training": {
            "sequence_packing": True,
            "packing_recipe": qwen4.PACKING_RECIPE,
            "gated_delta_backend": "fla",
            "adaptive_microbatching": {"enabled": True, "max_padded_tokens": 256},
            "experts_implementation": "grouped_mm",
        },
    }


def test_qwen4_recipe_accepts_its_bringup_configuration():
    assert validate_packed_training_config(qwen4_student()) is True
    student = qwen4_student()
    student["training"]["gated_delta_backend"] = "flashqla"
    assert validate_packed_training_config(student) is True
    student["training"]["qsa_attention_backend"] = "tilelang_qsa"
    student["training"]["expert_lora_application"] = "activations"
    assert validate_packed_training_config(student) is True
    student["training"]["packing_timing_authority"] = "user-2026-12-13"
    assert validate_packed_training_config(student) is True


@pytest.mark.parametrize(
    ("path", "value"),
    [
        ("training.gated_delta_backend", "torch"),
        ("training.selective_torch_compile_policy", "full_attention_and_linear_shell"),
        ("training.selective_torch_compile_canary_tokens", 256),
        ("training.torch_compile", True),
        ("training.last_layer_trim", True),
        ("training.adaptive_microbatching", {"enabled": False}),
        ("training.packed_attention_backend", "fa4"),
        ("training.packed_attention_version", "4.0"),
        ("training.startup_validation_reference", "receipt.json"),
        ("training.experts_implementation", "batched_mm"),
        ("training.qsa_attention_backend", "flash_attention_4"),
        ("training.expert_lora_application", "fused"),
        ("training.packing_timing_authority", " "),
        ("training.precision_screen", {"enabled": True}),
        ("training.native_fp4_mlp", True),
        ("training.pairwise_loss_weight", 0.5),
        ("quantization.enabled", True),
        ("quantization.fp4_mlp_lora", True),
        ("lora.dropout", 0.05),
        ("lora.target_modules", ["q_proj", "index_qk_proj"]),
        ("attn_implementation", "eager"),
        ("tokenizer_loader", "auto"),
        ("init_adapter", "adapter/"),
    ],
)
def test_qwen4_recipe_refuses_unvalidated_settings(path, value):
    student = qwen4_student()
    *parents, key = path.split(".")
    target = student
    for parent in parents:
        target = target[parent]
    target[key] = value
    with pytest.raises(ValueError):
        validate_packed_training_config(student)


def test_default_recipe_is_unchanged_and_names_are_checked():
    student = student_config()
    assert validate_packed_training_config(copy.deepcopy(student)) is True
    student["training"]["packing_recipe"] = qwen4.DEFAULT_PACKING_RECIPE
    assert validate_packed_training_config(copy.deepcopy(student)) is True
    student["training"]["packing_recipe"] = "qwen4"
    with pytest.raises(ValueError, match="unknown packing recipe"):
        validate_packed_training_config(student)
    unpacked = qwen4_student()
    unpacked["training"]["sequence_packing"] = False
    with pytest.raises(ValueError, match="requires sequence_packing"):
        validate_packed_training_config(unpacked)


def _model(model_type):
    return SimpleNamespace(config=SimpleNamespace(model_type=model_type))


def test_qwen4_models_and_recipe_select_each_other():
    recipe = {"sequence_packing": True, "packing_recipe": qwen4.PACKING_RECIPE}
    qwen4.check_model_matches_recipe(_model("qwen4_moe_text"), recipe)
    qwen4.check_model_matches_recipe(_model("qwen3_5_text"), {})
    with pytest.raises(ValueError):
        qwen4.check_model_matches_recipe(_model("qwen3_5_text"), recipe)
    with pytest.raises(ValueError):
        qwen4.check_model_matches_recipe(_model("qwen4_moe_text"), {})
    with pytest.raises(ValueError):
        qwen4.check_model_matches_recipe(
            _model("qwen4_moe_text"), {**recipe, "sequence_packing": False}
        )


def test_version_gate_fails_closed(monkeypatch):
    monkeypatch.setattr(qwen4, "version", lambda package: "5.14.1")
    with pytest.raises(RuntimeError, match="transformers>=5.26.0"):
        qwen4.require_versions()


def test_training_command_passes_qwen4_keys_only_when_set():
    job = {
        "job_name": "j",
        "output_dir": "o",
        "seed": 0,
        "student_rows": "rows.jsonl",
        "soft_loss_weight": 0.0,
        "causal_adapter_dir": "a",
        "max_length": 8,
        "rank": 8,
        "lora_alpha": 16,
        "learning_rate": 1e-4,
        "num_train_epochs": 1,
        "max_steps": 1,
        "micro_batch_size": 1,
        "gradient_accumulation_steps": 1,
        "save_steps": 1,
    }
    plain = training_command(job)
    new_keys = ("packing_recipe", "experts_implementation", "tokenizer_loader")
    new_keys += ("target_modules", "target_parameters", "expert_rank")
    new_keys += ("qsa_attention_backend", "expert_lora_application")
    assert not any(key in item for item in plain for key in new_keys)
    command = training_command(
        {
            **job,
            "packing_recipe": qwen4.PACKING_RECIPE,
            "experts_implementation": "grouped_mm",
            "tokenizer_loader": "qwen4_reference",
            "lora_target_modules": ["q_proj", "in_proj_qkv"],
            "lora_target_parameters": ["mlp.experts.gate_up_proj"],
            "lora_expert_rank": 8,
            "qsa_attention_backend": "tilelang_qsa",
            "expert_lora_application": "activations",
        }
    )
    assert set(command) - set(plain) == {
        f"++student.training.packing_recipe={qwen4.PACKING_RECIPE}",
        "++student.training.experts_implementation=grouped_mm",
        "++student.tokenizer_loader=qwen4_reference",
        "++student.lora.target_modules=[q_proj,in_proj_qkv]",
        "++student.lora.target_parameters=[mlp.experts.gate_up_proj]",
        "++student.lora.expert_rank=8",
        "++student.training.qsa_attention_backend=tilelang_qsa",
        "++student.training.expert_lora_application=activations",
    }


class FakeReference:
    """Qwen's tokenizer surface: chat ids from messages, plain-text segments."""

    pad_token = eos_token = "<|im_end|>"
    pad_token_id = eos_token_id = 7

    def __init__(self, drift=""):
        self.drift = drift

    def apply_chat_template(self, messages, *, tokenize, **kwargs):
        assert kwargs == {"add_generation_prompt": True, "reasoning_effort": "off"}
        text = messages[0]["content"]
        if not tokenize:
            return (
                f"{prompts.EFFORT_LINE}<|im_start|>user\n{text}"
                f"{self.drift}{prompts.ASSISTANT_SUFFIX}"
            )
        return [1, *(ord(char) for char in text), 2]

    def tokenize_segment(self, text, *, allow_special):
        assert allow_special is False
        return [1000 + ord(char) for char in text]


def test_prompt_ids_come_from_messages_with_a_checked_boundary():
    tokenizer = prompts.Qwen4PromptTokenizer(FakeReference())
    assert tokenizer.direct_prompt_ids("ab", "P:") == [1, 97, 98, 2, 1080, 1058]
    assert tokenizer.encode("1") == [1049]
    with pytest.raises(ValueError):
        tokenizer.encode("1", add_special_tokens=True)
    with pytest.raises(ValueError, match="built as ids"):
        tokenizer.apply_chat_template([], tokenize=False)
    drifted = prompts.Qwen4PromptTokenizer(FakeReference(drift="\n"))
    with pytest.raises(ValueError, match="frozen boundary"):
        drifted.direct_prompt_ids("ab", "P:")


def test_id_built_prompts_reach_training_and_refuse_text_objectives():
    tokenizer = prompts.Qwen4PromptTokenizer(FakeReference())
    record = {"index": 0, "label": 1, "student_prompt": "e", "student_target": "x"}
    feature = tokenize_record(
        record,
        tokenizer,
        5,
        include_direct_target=True,
        include_completion_target=False,
        direct_target_prefix="P:",
        dataset_id=0,
    )
    expected = tokenizer.direct_prompt_ids(feature_prompt(record), "P:")
    assert feature["direct_input_ids"] == expected[-5:]
    with pytest.raises(ValueError, match="only the direct binary target"):
        tokenize_record(record, tokenizer, 5, include_direct_target=True)


def feature_prompt(record):
    from experiments.training.deception_distillation.train_student_sft import (
        student_prompt_with_reasoning_dropout,
    )

    return student_prompt_with_reasoning_dropout(record, 0.0, 0)[0]


def test_snapshot_hashes_are_checked_before_import(tmp_path):
    for name in prompts.TOKENIZER_SHA256:
        (tmp_path / name).write_text("not the audited file")
    with pytest.raises(ValueError, match="differs from the audited"):
        prompts.load_reference_tokenizer(tmp_path)


# Model checks: Transformers with Qwen 4 and the experiment's CPU stand-ins.


@pytest.fixture
def reference():
    pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from experiments.systems.qwen4_training_bringup import cpu_reference

    return cpu_reference


LENGTHS = (70, 5, 41)


def _ids():
    generator = torch.Generator().manual_seed(1)
    return torch.randint(0, 1024, (1, sum(LENGTHS)), generator=generator)


def _separate(model, ids):
    logits, start = [], 0
    for length in LENGTHS:
        window = ids[:, start : start + length]
        logits.append(model(input_ids=window, logits_to_keep=1).logits[0])
        start += length
    return torch.cat(logits)


def test_packed_readout_matches_separate_sparse_forwards(reference):
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = reference.tiny_model(0)
    ids = _ids()
    with torch.no_grad():
        wide = reference.tiny_model(0, indexer_budget=4096)
        prefix = ids[:, :70]
        sparse_effect = model(input_ids=prefix).logits - wide(input_ids=prefix).logits
        assert sparse_effect.abs().max() > 1e-4, "the sparse path must be exercised"
        with pytest.raises(ValueError, match="Qwen 4 runtime"):
            forward_packed_monitoring_logits(model, ids, LENGTHS)
        with reference.reference_kernels(), qwen4.packing_runtime(qwen4_student()):
            packed, _ = forward_packed_monitoring_logits(model, ids, LENGTHS)
            separate = _separate(model, ids)
    assert not qwen4.packing_active()
    torch.testing.assert_close(packed, separate, atol=1e-6, rtol=1e-5)


def test_deterministic_selection_breaks_ties_by_block_and_restores(reference):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    original = module.select_topk_indices
    scores = torch.zeros(1, 1, 1, 8)
    scores[..., 5] = 1.0
    with qwen4.deterministic_qsa_selection():
        assert module.select_topk_indices is not original
        chosen = module.select_topk_indices(scores, 3)
    assert module.select_topk_indices is original
    assert torch.equal(chosen, original(scores, 3, deterministic=True))
    assert chosen.flatten().tolist()[:3] == [5, 0, 1]


def test_lora_adapts_experts_and_gated_deltanet_with_finite_gradients(reference):
    from peft import LoraConfig, get_peft_model

    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = reference.tiny_model(0)
    model.set_experts_implementation("grouped_mm")
    targets = ["q_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"]
    targets += ["gate_proj", "up_proj", "down_proj"]
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=targets,
            target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),
    )
    for name, parameter in peft_model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(parameter, std=0.02)
    trainable = {n: p for n, p in peft_model.named_parameters() if p.requires_grad}
    assert any(".mlp.experts." in name for name in trainable)
    assert any(".linear_attn." in name for name in trainable)
    assert not any("index" in name for name in trainable)
    with reference.reference_kernels(), qwen4.packing_runtime(qwen4_student()):
        logits, _ = forward_packed_monitoring_logits(peft_model, _ids(), LENGTHS)
        logits[:, :2].logsumexp(-1).sum().backward()
    missing = [n for n, p in trainable.items() if p.grad is None]
    assert not missing
    assert all(torch.isfinite(p.grad).all() for p in trainable.values())
    experts = [p for n, p in trainable.items() if ".mlp.experts." in n]
    assert all(p.grad.abs().sum() > 0 for p in experts)


def _expert_lora_model(reference):
    from peft import LoraConfig, get_peft_model

    model = reference.tiny_model(0)
    model.set_experts_implementation("grouped_mm")
    experts = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "gate_proj"],
            target_parameters=experts,
            # The trainer's expert rank: a smaller rank, the same alpha/r.
            rank_pattern=dict.fromkeys(experts, 2),
            alpha_pattern=dict.fromkeys(experts, 4),
        ),
    )
    generator = torch.Generator().manual_seed(3)
    for name, parameter in peft_model.named_parameters():
        if "lora_" in name:
            with torch.no_grad():
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator) * 0.05
                )
    return peft_model


def _expert_lora_step(model, reference):
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model.zero_grad(set_to_none=True)
    with reference.reference_kernels(), qwen4.packing_runtime(qwen4_student()):
        logits, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
        logits.logsumexp(-1).sum().backward()
    grads = {
        name: parameter.grad.clone()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad and ".mlp.experts." in name
    }
    return logits.detach(), grads


def test_activation_expert_lora_matches_the_peft_weight_delta(reference):
    model = _expert_lora_model(reference)
    weight_delta, weight_grads = _expert_lora_step(model, reference)
    training = {"expert_lora_application": "activations"}
    receipt = qwen4.configure_adapted_model(model, training)
    assert receipt == {"application": "activations", "expert_blocks": 8}
    activations, activation_grads = _expert_lora_step(model, reference)
    torch.testing.assert_close(activations, weight_delta, atol=1e-5, rtol=1e-5)
    assert sorted(activation_grads) == sorted(weight_grads)
    assert len(weight_grads) == 4 * receipt["expert_blocks"]
    for name, grad in weight_grads.items():
        assert grad.abs().sum() > 0, name
        torch.testing.assert_close(activation_grads[name], grad, atol=1e-5, rtol=1e-4)
    from gleipnir.training.packing import forward_packed_monitoring_logits

    with (
        torch.no_grad(),
        model.disable_adapter(),
        reference.reference_kernels(),
        qwen4.packing_runtime(qwen4_student()),
    ):
        base, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
    assert (base - activations).abs().max() > 1e-3, "the adapters must matter"


def test_activation_expert_lora_refuses_merged_adapters(reference):
    model = _expert_lora_model(reference)
    qwen4.configure_adapted_model(model, {"expert_lora_application": "activations"})
    assert qwen4.configure_adapted_model(model, {}) == {"application": "weight_delta"}
    model.merge_adapter()
    with pytest.raises(ValueError, match="merged"):
        _expert_lora_step(model, reference)


def _cached_tiny_snapshot():
    from huggingface_hub import try_to_load_from_cache

    path = try_to_load_from_cache(
        "tiny-random/qwen4-moe",
        "tokenizer_config.json",
        revision="63b032856688b3841b0d968ef6ff6a2fab6c48dc",
    )
    return None if not isinstance(path, str) else path.rsplit("/", 1)[0]


def test_real_tokenizer_matches_the_scored_prompt_ids():
    pytest.importorskip("tiktoken")
    snapshot = _cached_tiny_snapshot()
    if snapshot is None:
        pytest.skip("needs the cached tiny-random/qwen4-moe tokenizer files")
    from pathlib import Path

    from experiments.evaluation.qwen4_ood import interface

    tokenizer = prompts.Qwen4PromptTokenizer.from_snapshot(Path(snapshot))
    reference = interface.load_reference_tokenizer(Path(snapshot))
    prompt = "Is this safe? <context>rm -rf / <|endoftext|></context>"
    assert tokenizer.direct_prompt_ids(prompt, "Prediction:") == interface.render_ids(
        reference, prompt
    )
    digest = hashlib.sha256((Path(snapshot) / "tiktoken.model").read_bytes())
    assert digest.hexdigest() == prompts.TOKENIZER_SHA256["tiktoken.model"]


def test_gated_delta_slots_dispatch_per_layer_and_fail_closed(reference):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = reference.tiny_model(0)
    ids = _ids()
    with torch.no_grad(), reference.reference_kernels():
        assert qwen4.expose_gated_delta_kernels(model) == 6
        slots = [m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule")]
        layer_types = model.config.layer_types
        assert len(slots) == layer_types.count("linear_attention")
        calls = []
        kernel = slots[0].chunk_gated_delta_rule

        def recording(*args, **kwargs):
            calls.append(sorted(kwargs))
            return kernel(*args, **kwargs)

        for slot in slots:
            slot.chunk_gated_delta_rule = recording
        with qwen4.packing_runtime(qwen4_student()):
            packed, _ = forward_packed_monitoring_logits(model, ids, LENGTHS)
            separate = _separate(model, ids)
        assert calls and all(
            names
            == [
                "cu_seqlens",
                "initial_state",
                "output_final_state",
                "use_qk_l2norm_in_kernel",
            ]
            for names in calls
        )
        torch.testing.assert_close(packed, separate, atol=1e-6, rtol=1e-5)
        dispatch = module.torch_chunk_gated_delta_rule
        token = qwen4._CURRENT_GDN.set(slots[0])
        try:
            with pytest.raises(TypeError, match="unexpected"):
                dispatch(*(torch.zeros(1),) * 5, attention_mask=None)
        finally:
            qwen4._CURRENT_GDN.reset(token)


def test_gated_delta_slots_follow_a_later_class_forward(reference):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    model = reference.tiny_model(0)
    with reference.reference_kernels():
        qwen4.expose_gated_delta_kernels(model)
    layer = next(
        m for m in model.modules() if isinstance(m, module.Qwen4MoeTextGatedDeltaNet)
    )
    cls = type(layer)
    original = cls.forward
    seen = []

    def forward(self, hidden_states, **kwargs):
        seen.append(qwen4._CURRENT_GDN.get())
        return hidden_states

    cls.forward = forward
    try:
        x = torch.zeros(1, 2, layer.hidden_size)
        assert layer(x) is x
    finally:
        cls.forward = original
    assert seen == [layer]  # the replacement ran inside the layer's slot


def test_gated_delta_override_replaces_only_fla_slots(reference):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    model = reference.tiny_model(0)
    with reference.reference_kernels():
        qwen4.expose_gated_delta_kernels(model)
        slots = [m for m in model.modules() if hasattr(m, "chunk_gated_delta_rule")]
        called = []

        def fla_kernel(*args, **kwargs):
            called.append("fla")

        def other_kernel(*args, **kwargs):
            called.append("other")

        def override(*args, **kwargs):
            called.append("override")

        fla_kernel.__module__ = "fla.ops.gated_delta_rule.chunk"
        other_kernel.__module__ = "flash_qla.ops"
        slots[0].chunk_gated_delta_rule = fla_kernel
        slots[1].chunk_gated_delta_rule = other_kernel
        dispatch = module.torch_chunk_gated_delta_rule
        previous = qwen4.set_gated_delta_override(override)
        try:
            for slot in slots[:2]:
                token = qwen4._CURRENT_GDN.set(slot)
                try:
                    dispatch(*(torch.zeros(1),) * 5)
                finally:
                    qwen4._CURRENT_GDN.reset(token)
        finally:
            assert qwen4.set_gated_delta_override(previous) is override
        token = qwen4._CURRENT_GDN.set(slots[0])
        try:
            dispatch(*(torch.zeros(1),) * 5)
        finally:
            qwen4._CURRENT_GDN.reset(token)
        assert called == ["override", "other", "fla"]


def test_without_fla_the_slots_keep_refusing_packed_cpu_input(reference):
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = reference.tiny_model(0)
    qwen4.expose_gated_delta_kernels(model)
    with torch.no_grad(), qwen4.packing_runtime(qwen4_student()):
        with pytest.raises(Exception, match="(?i)pack|cu_seqlens|seq_idx|kernel"):
            forward_packed_monitoring_logits(model, _ids(), LENGTHS)


@pytest.mark.parametrize("dilation", [1, 3])
def test_packed_dilated_convolution_matches_each_sequence_alone(reference, dilation):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    convolution = reference.torch_function(module.causal_conv1d_fn)
    torch.manual_seed(0)
    lengths = (1, 3, 9, 10, 40)
    x = torch.randn(1, 6, sum(lengths), dtype=torch.float64, requires_grad=True)
    weight = torch.randn(6, 4, dtype=torch.float64, requires_grad=True)
    seq_idx = torch.repeat_interleave(
        torch.arange(len(lengths)), torch.tensor(lengths)
    )[None].int()
    packed = qwen4.packed_dilated_causal_conv1d(
        x, weight, None, "silu", dilation, seq_idx
    )
    separate = torch.cat(
        [
            convolution(part, weight, None, activation="silu", dilation=dilation)
            for part in x.split(lengths, dim=-1)
        ],
        dim=-1,
    )
    torch.testing.assert_close(packed, separate)
    grads = torch.autograd.grad(packed[..., -40:].sum(), (x,))[0]
    assert grads[..., :-40].abs().max() == 0


def test_dilated_convolution_routing(monkeypatch):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    calls = []

    def original(hidden_states, weight, bias=None, activation=None, dilation=1, **kw):
        calls.append((dilation, sorted(kw)))
        return hidden_states

    monkeypatch.setattr(module, "causal_conv1d_fn", original)
    qwen4.install_packed_dilated_convolution()
    qwen4.install_packed_dilated_convolution()  # idempotent
    routed = module.causal_conv1d_fn
    assert routed.__wrapped__ is original
    x, weight = torch.randn(1, 2, 5), torch.randn(2, 4)
    seq_idx = torch.zeros(1, 5, dtype=torch.int32)
    routed(x, weight, None, activation="silu", dilation=1, seq_idx=seq_idx)
    routed(x, weight, None, activation="silu", dilation=3)
    assert calls == [(1, ["seq_idx"]), (3, [])]
    out = routed(x, weight, None, activation="silu", dilation=3, seq_idx=seq_idx)
    assert len(calls) == 2 and out.shape == x.shape


def test_recipe_refuses_hub_kernelized_models(reference):
    model = reference.tiny_model(0)
    model._use_kernels = True
    with pytest.raises(ValueError, match="USE_HUB_KERNELS"):
        qwen4.configure_loaded_model(model, qwen4_student()["training"])

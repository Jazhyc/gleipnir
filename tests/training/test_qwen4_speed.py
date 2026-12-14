"""Qwen 4 speed options: recipe gates, kernels' CPU paths, and model parity.

The GPU kernels (Triton, FlexAttention compiled, TileLang) are checked on a
B200 against FP32 references in ``experiments/systems/qwen4_training_profile``;
here their CPU paths run the same math on the tiny random Qwen 4 model.
"""

import copy
import math

import pytest
import torch

from gleipnir.campaigns.training_command import training_command
from gleipnir.kernels import flex_qsa, qwen4_experts, qwen4_indexer
from gleipnir.training.backends import qwen4, qwen4_speed
from gleipnir.training.packed import validate_packed_training_config
from tests.training.test_qwen4_training import LENGTHS, _ids, qwen4_student

SPEED = {
    "qsa_attention_backend": "flex_tilelang",
    "expert_lora_application": "fused_activations",
    "hyper_connections": "compiled",
    "qsa_indexer": "fused",
    "residual_stream_dtype": "model_dtype",
}


def test_recipe_accepts_the_speed_options_and_refuses_unknown_values():
    student = qwen4_student()
    student["training"].update(SPEED)
    assert validate_packed_training_config(student) is True
    for key, value in [
        ("hyper_connections", "triton"),
        ("qsa_indexer", "fast"),
        ("residual_stream_dtype", "fp8"),
        ("qsa_attention_backend", "flex"),
    ]:
        bad = copy.deepcopy(student)
        bad["training"][key] = value
        with pytest.raises(ValueError, match=key):
            validate_packed_training_config(bad)
    bad = copy.deepcopy(student)
    bad["training"]["experts_implementation"] = "eager"
    with pytest.raises(ValueError, match="needs grouped_mm"):
        validate_packed_training_config(bad)


def test_defaults_keep_the_bringup_recipe():
    assert qwen4_speed.failures({}) == []
    assert qwen4_speed.hyper_connections({}) == "eager"
    assert qwen4_speed.qsa_indexer({}) == "reference"
    assert qwen4_speed.residual_stream_dtype({}) == "autocast"


def test_training_command_passes_the_speed_options():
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
    assert not any(key in item for item in plain for key in SPEED)
    command = training_command({**job, **SPEED})
    for key, value in SPEED.items():
        assert f"++student.training.{key}={value}" in command


def test_exact_topk_matches_the_stable_sort_with_ties_and_masks():
    generator = torch.Generator().manual_seed(0)
    scores = torch.randint(-3, 4, (3, 5, 64), generator=generator).float()
    scores[0, 0, ::3] = float("-inf")
    scores[1, 1] = float("-inf")
    scores[2, 2, :5] = -0.0
    for budget in (1, 7, 64, 100):
        values, order = scores.sort(dim=-1, descending=True, stable=True)
        k = min(budget, scores.shape[-1])
        expected = order[..., :k].masked_fill(values[..., :k] == float("-inf"), -1)
        got = qwen4_indexer.select_topk_indices(scores, budget)
        assert torch.equal(got, expected), budget


def test_reference_scores_are_the_model_formula():
    generator = torch.Generator().manual_seed(1)
    q = torch.randn(1, 6, 4, 32, generator=generator).bfloat16()
    k = torch.randn(1, 3, 32, generator=generator).bfloat16()
    expected = torch.matmul(q.float(), k.float().transpose(-1, -2).unsqueeze(1))
    expected = expected.relu().sum(dim=-2) / math.sqrt(32)
    torch.testing.assert_close(qwen4_indexer.relu_head_sum_scores(q, k), expected)


def _gather_attention(q, k, v, indices, scale):
    """Per-query softmax over exactly the selected keys (FP64)."""
    batch, heads, length, dim = q.shape
    groups = heads // k.shape[1]
    out = torch.zeros(batch, length, heads, dim, dtype=torch.float64)
    for b in range(batch):
        for t in range(length):
            chosen = indices[b, t]
            chosen = chosen[(chosen >= 0) & (chosen < k.shape[2])].long()
            for h in range(heads):
                keys = k[b, h // groups, chosen].double()
                weights = (q[b, h, t].double() @ keys.T * scale).softmax(-1)
                out[b, t, h] = weights @ v[b, h // groups, chosen].double()
    return out


def _qsa_case(length=200, budget=48):
    generator = torch.Generator().manual_seed(2)
    q = torch.randn(1, 4, length, 16, generator=generator)
    k = torch.randn(1, 2, length, 16, generator=generator)
    v = torch.randn(1, 2, length, 16, generator=generator)
    indices = torch.full((1, length, budget + 2), -1, dtype=torch.int32)
    for t in range(length):
        if t < budget:
            picked = torch.arange(t + 1)
        else:
            picked = torch.randperm(t + 1, generator=generator)[:budget]
        indices[0, t, : picked.numel()] = picked.to(torch.int32)
    return q, k, v, indices


def test_block_mask_runs_exactly_the_selected_keys():
    from torch.nn.attention.flex_attention import flex_attention

    q, k, v, indices = _qsa_case()
    mask, bitmap = flex_qsa.qsa_block_mask(indices, k.shape[2])
    assert bitmap[0, :200, :200].sum() == (indices >= 0).sum()
    assert int(mask.full_kv_num_blocks.sum()) >= 0
    out = flex_attention(q, k, v, block_mask=mask, scale=0.25, enable_gqa=True)
    expected = _gather_attention(q, k, v, indices, 0.25)
    torch.testing.assert_close(
        out.transpose(1, 2).double(), expected, atol=1e-5, rtol=0
    )


def test_hybrid_qsa_chooses_by_cost_and_passes_tilelang_layouts(monkeypatch):
    from torch.nn.attention.flex_attention import flex_attention

    monkeypatch.setattr(flex_qsa, "_flex", lambda *_: flex_attention)
    q, k, v, indices = _qsa_case()
    calls = []

    def sparse(query, key, value, sub_indices, *, scale):
        calls.append((query.shape, key.shape, sub_indices is indices))
        return torch.zeros(query.shape)

    stats: dict[str, int] = {}
    out = flex_qsa.hybrid_qsa(q, k, v, indices, 0.25, sparse_fn=sparse, stats=stats)
    assert stats == {"flex_calls": 1} and not calls
    expected = _gather_attention(q, k, v, indices, 0.25)
    torch.testing.assert_close(out.double(), expected, atol=1e-5, rtol=0)
    monkeypatch.setattr(flex_qsa, "FLEX_US_PER_TILE", 1e9)
    cache: dict[int, object] = {}
    flex_qsa.hybrid_qsa(q, k, v, indices, 0.25, sparse_fn=sparse, cache=cache)
    flex_qsa.hybrid_qsa(q, k, v, indices, 0.25, sparse_fn=sparse, cache=cache)
    assert calls == [((1, 200, 4, 16), (1, 200, 2, 16), True)] * 2
    assert len(cache) == 1 and next(iter(cache.values()))[1] is None


def _expert_case(experts=6, tokens=40, hidden=24, inter=16, rank=3, top_k=2):
    generator = torch.Generator().manual_seed(4)

    def randn(*shape):
        return torch.randn(*shape, generator=generator, dtype=torch.float64)

    x = randn(tokens, hidden).requires_grad_()
    logits = randn(tokens, experts)
    logits[:, 1] = -1e9  # one expert receives no tokens
    weights, index = logits.softmax(-1).topk(top_k, dim=-1)
    weights = weights.detach().requires_grad_()
    gate_up, down = randn(experts, 2 * inter, hidden), randn(experts, hidden, inter)
    factors = [
        randn(experts, hidden, rank).requires_grad_(),
        randn(experts, rank, 2 * inter).requires_grad_(),
        randn(experts, inter, rank).requires_grad_(),
        randn(experts, rank, hidden).requires_grad_(),
    ]
    return x, index, weights, gate_up, down, factors


def test_fused_experts_match_a_per_token_loop_in_value_and_gradient():
    x, index, weights, gate_up, down, (a1, b1, a2, b2) = _expert_case()
    s1, s2 = 0.5, 2.0
    out = qwen4_experts.ExpertsLoRA.apply(
        x, index, weights, gate_up, down, a1, b1, a2, b2, s1, s2
    )
    grad = torch.randn(out.shape, dtype=out.dtype, generator=torch.Generator())
    got = torch.autograd.grad((out * grad).sum(), [x, weights, a1, b1, a2, b2])

    expected = torch.zeros_like(out)
    for n in range(x.shape[0]):
        for j in range(index.shape[1]):
            e = int(index[n, j])
            h = x[n] @ gate_up[e].T + s1 * (x[n] @ a1[e]) @ b1[e]
            gate, up = h.chunk(2)
            act = torch.nn.functional.silu(gate) * up
            y = act @ down[e].T + s2 * (act @ a2[e]) @ b2[e]
            expected = expected.index_add(
                0, torch.tensor([n]), (weights[n, j] * y)[None]
            )
    want = torch.autograd.grad((expected * grad).sum(), [x, weights, a1, b1, a2, b2])
    torch.testing.assert_close(out, expected)
    for name, g, w in zip(
        ["x", "weights", "a1", "b1", "a2", "b2"], got, want, strict=True
    ):
        torch.testing.assert_close(g, w, msg=name)
    assert got[3][1].abs().sum() == 0  # the expert without tokens


@pytest.fixture
def reference():
    pytest.importorskip("transformers.models.qwen4_moe.modeling_qwen4_moe")
    from experiments.systems.qwen4_training_bringup import cpu_reference

    return cpu_reference


def _step(model, reference, training, *, checkpoint=False):
    from gleipnir.training.packing import forward_packed_monitoring_logits

    student = qwen4_student()
    student["training"].update(training)
    model.zero_grad(set_to_none=True)
    if checkpoint:
        model.train()
    with reference.reference_kernels(), qwen4.packing_runtime(student) as runtime:
        logits, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
        logits.logsumexp(-1).sum().backward()
    grads = {
        n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
    }
    return logits.detach(), grads, runtime


def _lora_model(reference):
    from peft import LoraConfig, get_peft_model

    model = reference.tiny_model(0)
    model.set_experts_implementation("grouped_mm")
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=["q_proj", "in_proj_qkv", "gate_proj"],
            target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),
    )
    generator = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for name, parameter in peft_model.named_parameters():
            if "lora_" in name:
                parameter.copy_(
                    torch.randn(parameter.shape, generator=generator) * 0.05
                )
    return peft_model


def _assert_same_step(got, want):
    torch.testing.assert_close(got[0], want[0], atol=1e-5, rtol=1e-5)
    assert sorted(got[1]) == sorted(want[1])
    for name, grad in want[1].items():
        torch.testing.assert_close(got[1][name], grad, atol=1e-5, rtol=1e-4, msg=name)


def test_fused_experts_match_peft_in_the_model(reference):
    model = _lora_model(reference)
    baseline = _step(model, reference, {})
    receipt = qwen4.configure_adapted_model(
        model, {"expert_lora_application": "fused_activations"}
    )
    assert receipt["application"] == "fused_activations"
    _assert_same_step(_step(model, reference, {}), baseline)


def test_fused_indexer_and_functional_hyper_connections_match_under_checkpointing(
    reference, monkeypatch
):
    model = _lora_model(reference)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    baseline = _step(model, reference, {}, checkpoint=True)
    calls = []
    for layer in model.base_model.model.model.layers:
        original = layer._gradient_checkpointing_func

        def counting(*args, _original=original, **kwargs):
            calls.append(1)
            return _original(*args, **kwargs)

        layer._gradient_checkpointing_func = counting
    # Compiling is the GPU path; the same functions run eagerly here.
    real = qwen4_speed.compiled_hyper_connections
    monkeypatch.setattr(
        qwen4_speed,
        "compiled_hyper_connections",
        lambda compile=True: real(compile=False),
    )
    options = {"hyper_connections": "compiled", "qsa_indexer": "fused"}
    got = _step(model, reference, options, checkpoint=True)
    _assert_same_step(got, baseline)
    layers = len(model.base_model.model.model.layers)
    assert len(calls) == layers, "every decoder layer must stay checkpointed"
    stats = got[2]["speed_options"]["qsa_indexer_stats"]
    attention_layers = len(qwen4.text_config(model).layer_types) - qwen4.text_config(
        model
    ).layer_types.count("linear_attention")
    assert stats == {"computed": attention_layers, "replayed": attention_layers}


def test_model_dtype_stream_keeps_bf16_under_autocast(reference):
    model = reference.tiny_model(0).to(torch.bfloat16)
    seen = {}

    def record(module, args, kwargs):
        seen.setdefault(module.layer_idx, args[0].dtype if args else None)

    layers = model.model.layers
    for index, layer in enumerate(layers):
        layer.layer_idx = index
    handles = [
        layer.register_forward_pre_hook(record, with_kwargs=True) for layer in layers
    ]
    try:
        with (
            qwen4_speed.model_dtype_residual_stream(),
            torch.autocast("cpu", dtype=torch.bfloat16),
            torch.no_grad(),
        ):
            model(input_ids=_ids()[:, :40])
    finally:
        for handle in handles:
            handle.remove()
    assert set(seen.values()) == {torch.bfloat16}

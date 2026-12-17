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
from gleipnir.kernels import flex_qsa, lora_linear, qwen4_experts, qwen4_indexer
from gleipnir.training.backends import qwen4, qwen4_speed
from gleipnir.training.packed import validate_packed_training_config
from tests.training.test_qwen4_training import LENGTHS, _ids, qwen4_student

SPEED = {
    "qsa_attention_backend": "flex_tilelang",
    "expert_lora_application": "fused_activations",
    "hyper_connections": "compiled",
    "qsa_indexer": "fused",
    "residual_stream_dtype": "model_dtype",
    "dense_lora": "fused",
    "gated_norm": "compiled",
    "rms_norm": "compiled",
    "rotary": "compiled",
    "gated_delta_conv": "split",
    "gated_delta_kernel": "cudnn",
    "expert_gemm": "quack",
    "gc": "frozen",
    "router": "quack",
    "ple": "compiled",
    "moe_combine": "compiled",
}
SPEED_FUSED_HC = {**SPEED, "hyper_connections": "fused"}


def test_recipe_accepts_the_speed_options_and_refuses_unknown_values():
    student = qwen4_student()
    student["training"].update(SPEED)
    assert validate_packed_training_config(student) is True
    for key, value in [
        ("hyper_connections", "triton"),
        ("qsa_indexer", "fast"),
        ("residual_stream_dtype", "fp8"),
        ("dense_lora", "triton"),
        ("qsa_attention_backend", "flex"),
        ("gated_norm", "triton"),
        ("rms_norm", "triton"),
        ("rotary", "triton"),
        ("gated_delta_conv", "joint"),
        ("gated_delta_kernel", "flashqla"),
        ("expert_gemm", "cutlass"),
        ("gc", "off"),
        ("router", "tilelang"),
        ("ple", "triton"),
        ("moe_combine", "fused"),
    ]:
        bad = copy.deepcopy(student)
        bad["training"][key] = value
        with pytest.raises(ValueError, match=key):
            validate_packed_training_config(bad)
    bad = copy.deepcopy(student)
    bad["training"]["gated_delta_backend"] = "flashqla"
    with pytest.raises(ValueError, match="gated_delta_kernel"):
        validate_packed_training_config(bad)
    bad = copy.deepcopy(student)
    bad["training"]["expert_lora_application"] = "weight_delta"
    with pytest.raises(ValueError, match="expert_gemm"):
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
    assert qwen4_speed.gated_delta_kernel({}) == "fla"


def test_nvfp4_experts_need_the_concatenated_quack_path():
    assert qwen4_speed.expert_precision({}) == "bf16"
    ready = {"expert_lora_application": "fused_concat", "expert_gemm": "quack"}
    assert qwen4_speed.failures({**ready, "expert_precision": "nvfp4_forward"}) == []
    assert qwen4_speed.failures({**ready, "expert_precision": "nvfp4"}) == []
    assert qwen4_speed.failures({**ready, "expert_precision": "fp4"}) == [
        "training.expert_precision='fp4'"
    ]
    found = qwen4_speed.failures(
        {**ready, "expert_gemm": "torch", "expert_precision": "nvfp4_forward"}
    )
    assert any("needs expert_lora_application" in item for item in found)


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
    assert not any(
        item.startswith(f"++student.training.{key}=") for item in plain for key in SPEED
    )
    command = training_command({**job, **SPEED})
    for key, value in SPEED.items():
        assert f"++student.training.{key}={value}" in command


def test_split_gated_delta_conv_keeps_transformers_forward_off_cuda(reference):
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = reference.tiny_model(0)
    with torch.no_grad(), reference.reference_kernels():
        with qwen4.packing_runtime(qwen4_student()):
            want, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
            with qwen4_speed.split_gated_delta_conv() as stats:
                got, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
    assert stats["split"] == 0 and stats["original"] > 0
    assert torch.equal(got, want)


def test_compiled_ple_matches_transformers_on_packed_rows(reference):
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = reference.tiny_model(0)
    with torch.no_grad(), reference.reference_kernels():
        with qwen4.packing_runtime(qwen4_student()):
            want, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
            with qwen4_speed.compiled_ple(compile=False) as stats:
                got, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
    assert stats["fused"] > 0 and stats["original"] == 0
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)


def test_fused_hyper_connections_match_the_compiled_functions(reference):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    from gleipnir.training.packing import forward_packed_monitoring_logits

    def step(model, fused):
        model.zero_grad(set_to_none=True)
        with reference.reference_kernels(), qwen4.packing_runtime(qwen4_student()):
            with qwen4_speed.compiled_hyper_connections(
                compile=False, fused=fused
            ) as hc:
                logits, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
                logits.float().pow(2).sum().backward()
        grads = {
            n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None
        }
        return logits.detach(), grads, hc

    model = reference.tiny_model(0)
    for m in model.modules():
        if isinstance(m, module.Qwen4MoeTextGatedResidual):
            m.requires_grad_(False)
    want, want_grads, _ = step(model, False)
    got, got_grads, hc = step(model, True)
    assert hc["calls"]["fused"] > 0
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-4)
    assert got_grads.keys() == want_grads.keys()
    for name, grad in want_grads.items():
        torch.testing.assert_close(got_grads[name], grad, rtol=1e-3, atol=1e-4)


def test_compiled_moe_combine_matches_transformers(reference):
    from gleipnir.training.packing import forward_packed_monitoring_logits

    model = reference.tiny_model(0)
    with torch.no_grad(), reference.reference_kernels():
        with qwen4.packing_runtime(qwen4_student()):
            want, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
            with qwen4_speed.compiled_moe_combine(compile=False) as stats:
                got, _ = forward_packed_monitoring_logits(model, _ids(), LENGTHS)
    assert stats["calls"] > 0
    torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_compiled_ple_needs_the_model_dtype_stream():
    student = qwen4_student()
    student["training"].update(
        {**SPEED, "residual_stream_dtype": "autocast", "ple": "compiled"}
    )
    with pytest.raises(ValueError, match="needs residual_stream_dtype"):
        validate_packed_training_config(student)


def test_recipe_accepts_the_query_blocked_qsa_backend():
    student = qwen4_student()
    student["training"].update({**SPEED, "qsa_attention_backend": "fa4_qblock"})
    assert validate_packed_training_config(student) is True


def test_topk_of_logits_then_softmax_equals_the_renormalized_router():
    torch.manual_seed(0)
    logits = torch.randn(64, 256, dtype=torch.float64) * 3
    probs = torch.softmax(logits, -1)
    values, indices = torch.topk(probs, 8, -1)
    values = values / values.sum(-1, keepdim=True)
    top_logits, top_indices = torch.topk(logits, 8, -1)
    assert torch.equal(top_indices, indices)
    torch.testing.assert_close(torch.softmax(top_logits, -1), values)


def test_quack_router_falls_back_off_cuda():
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    config = type(
        "C",
        (),
        {
            "num_experts_per_tok": 2,
            "num_experts": 6,
            "norm_topk_prob": True,
            "hidden_size": 8,
        },
    )()
    router = module.Qwen4MoeTextTopKRouter(config)
    torch.nn.init.normal_(router.weight)
    hidden = torch.randn(5, 8)
    expected = router(hidden)
    with qwen4_speed.quack_router() as stats:
        got = router(hidden)
    assert stats == {"calls": 0, "fallbacks": 1}
    for a, b in zip(got, expected, strict=True):
        torch.testing.assert_close(a, b)
    assert module.Qwen4MoeTextTopKRouter.forward is not None


def test_frozen_gc_freezes_once_at_the_first_optimizer_step():
    import gc

    weight = torch.nn.Parameter(torch.ones(2))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    try:
        with qwen4_speed.frozen_gc() as stats:
            assert stats["frozen_objects"] is None
            weight.grad = torch.ones(2)
            optimizer.step()
            frozen = stats["frozen_objects"]
            assert frozen > 0 and gc.get_freeze_count() > 0
            optimizer.step()
            assert stats["frozen_objects"] == frozen
        assert gc.get_freeze_count() == 0
    finally:
        gc.unfreeze()


def test_rms_norm_function_matches_the_module(reference):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    model = reference.tiny_model(0)
    norms = [m for m in model.modules() if isinstance(m, module.Qwen4MoeTextRMSNorm)]
    assert {m.group_size is None for m in norms} == {True, False}
    generator = torch.Generator().manual_seed(3)
    for norm in norms:
        with torch.no_grad():
            norm.weight.normal_(0, 0.1, generator=generator)
        x = torch.randn(2, 5, norm.weight.shape[0], generator=generator)
        x = x.to(torch.bfloat16)
        want = norm(x)
        with qwen4_speed.compiled_rms_norm(compile=False):
            got = norm(x)
        assert torch.equal(got, want)


def test_compression_indices_match_transformers_on_packed_rows(reference, monkeypatch):
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    from gleipnir.training.packing import forward_packed_monitoring_logits

    calls = []
    original = module.select_compression_indices

    def recording(scores, attention_mask, budget, group_size, **kwargs):
        calls.append((scores.clone(), attention_mask.clone(), budget, group_size))
        return original(scores, attention_mask, budget, group_size, **kwargs)

    monkeypatch.setattr(module, "select_compression_indices", recording)
    model = reference.tiny_model(0)
    with torch.no_grad(), reference.reference_kernels():
        with qwen4.packing_runtime(qwen4_student()):
            forward_packed_monitoring_logits(model, _ids(), LENGTHS)
    assert calls
    # Transformers' selection with the exact top-k, as the fused indexer runs it.
    monkeypatch.setattr(
        module,
        "select_topk_indices",
        lambda scores, budget, **_: qwen4_indexer.select_topk_indices(scores, budget),
    )
    for scores, mask, budget, group_size in calls:
        want = original(scores, mask, budget, group_size)
        got = qwen4_indexer.select_compression_indices(scores, mask, budget, group_size)
        assert torch.equal(got, want)
        unordered = qwen4_indexer.select_compression_indices(
            scores, mask, budget, group_size, ordered=False
        )
        assert torch.equal(unordered.sort(-1).values, want.sort(-1).values)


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


def test_concatenated_experts_match_the_fused_function(monkeypatch):
    x, index, weights, gate_up, down, (a1, b1, a2, b2) = _expert_case()
    s1, s2 = 0.5, 2.0
    out = qwen4_experts.ExpertsLoRA.apply(
        x, index, weights, gate_up, down, a1, b1, a2, b2, s1, s2
    )
    grad = torch.randn(out.shape, dtype=out.dtype, generator=torch.Generator())
    inputs = [x, weights, a1, b1, a2, b2]
    want = torch.autograd.grad((out * grad).sum(), inputs)

    class Experts(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_up_proj = torch.nn.Parameter(gate_up.detach().clone(), False)
            self.down_proj = torch.nn.Parameter(down.detach().clone(), False)

    experts = Experts()
    w1cat, w2cat = qwen4_experts.concat_buffers(experts, a1.shape[-1])
    # The frozen weights now live in the buffers, as views.
    assert experts.gate_up_proj.data_ptr() == w1cat.data_ptr()
    torch.testing.assert_close(experts.down_proj, down)
    assert qwen4_experts.concat_buffers(experts, a1.shape[-1])[0] is w1cat
    got_out = qwen4_experts.ExpertsLoRACat.apply(
        x, index, weights, w1cat, w2cat, a1, b1, a2, b2, s1, s2
    )
    got = torch.autograd.grad((got_out * grad).sum(), inputs)
    torch.testing.assert_close(got_out, out)
    for name, g, w in zip(
        ["x", "weights", "a1", "b1", "a2", "b2"], got, want, strict=True
    ):
        torch.testing.assert_close(g, w, msg=name)
    lean_out = qwen4_experts.ExpertsLoRACat.apply(
        x, index, weights, w1cat, w2cat, a1, b1, a2, b2, s1, s2, True
    )
    lean = torch.autograd.grad((lean_out * grad).sum(), inputs)
    torch.testing.assert_close(lean_out, out)
    for name, g, w in zip(
        ["x", "weights", "a1", "b1", "a2", "b2"], lean, want, strict=True
    ):
        torch.testing.assert_close(g, w, msg=f"lean {name}")
    # A changed factor reaches the buffers on the next call.
    b1_new = (b1.detach() * 3).requires_grad_()
    again = qwen4_experts.ExpertsLoRACat.apply(
        x, index, weights, w1cat, w2cat, a1, b1_new, a2, b2, s1, s2
    )
    fused = qwen4_experts.ExpertsLoRA.apply(
        x, index, weights, gate_up, down, a1, b1_new, a2, b2, s1, s2
    )
    torch.testing.assert_close(again, fused)
    # Through the module entry point the buffers follow in-place updates.
    gate = (a1.detach().clone(), b1.detach().clone(), s1)
    down_f = (a2.detach().clone(), b2.detach().clone(), s2)
    first = qwen4_experts.experts_forward_concat(
        experts, gate, down_f, x.detach(), index, weights.detach()
    )
    with torch.no_grad():
        gate[1].mul_(3)
    second = qwen4_experts.experts_forward_concat(
        experts, gate, down_f, x.detach(), index, weights.detach()
    )
    torch.testing.assert_close(first, out.detach())
    torch.testing.assert_close(second, fused.detach())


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


RECIPE_TARGETS = [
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


def _lora_model(reference, targets=("q_proj", "in_proj_qkv", "gate_proj")):
    from peft import LoraConfig, get_peft_model

    model = reference.tiny_model(0)
    model.set_experts_implementation("grouped_mm")
    peft_model = get_peft_model(
        model,
        LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.0,
            target_modules=list(targets),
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


def test_concatenated_experts_match_peft_in_the_model(reference):
    model = _lora_model(reference)
    baseline = _step(model, reference, {})
    receipt = qwen4.configure_adapted_model(
        model, {"expert_lora_application": "fused_concat"}
    )
    assert receipt["application"] == "fused_concat"
    _assert_same_step(_step(model, reference, {}), baseline)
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
    assert stats == {
        "computed": attention_layers,
        "replayed": attention_layers,
        "ordered": True,
    }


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


def test_fused_lora_linear_matches_the_lora_formula_in_value_and_gradient():
    generator = torch.Generator().manual_seed(5)

    def randn(*shape, grad=False):
        tensor = torch.randn(*shape, generator=generator, dtype=torch.float64)
        return tensor.requires_grad_(grad)

    x = randn(2, 7, 12, grad=True)
    weight, bias = randn(10, 12), randn(10)
    lora_a, lora_b = randn(4, 12, grad=True), randn(10, 4, grad=True)
    out = lora_linear.LoRALinear.apply(
        x, weight, bias, lora_a, lora_b, lora_a.detach(), lora_b.detach(), 0.5
    )
    expected = x @ weight.T + bias + 0.5 * (x @ lora_a.T) @ lora_b.T
    torch.testing.assert_close(out, expected)
    grad = randn(*out.shape)
    got = torch.autograd.grad((out * grad).sum(), [x, lora_a, lora_b])
    want = torch.autograd.grad((expected * grad).sum(), [x, lora_a, lora_b])
    for name, g, w in zip(["x", "A", "B"], got, want, strict=True):
        torch.testing.assert_close(g, w, msg=name)


def test_bf16_copies_follow_the_master_version():
    module = torch.nn.Module()
    master = torch.nn.Parameter(torch.randn(3, 4))
    first = lora_linear.bf16_copy(module, "lora_A", master)
    assert first.dtype is torch.bfloat16
    assert lora_linear.bf16_copy(module, "lora_A", master) is first
    with torch.no_grad():
        master.add_(1.0)  # an optimizer step
    second = lora_linear.bf16_copy(module, "lora_A", master)
    assert second is not first
    torch.testing.assert_close(second, master.detach().bfloat16())


def test_fused_dense_lora_leaves_cpu_calls_to_peft(reference):
    model = _lora_model(reference)
    baseline = _step(model, reference, {})
    got = _step(model, reference, {"dense_lora": "fused"})
    _assert_same_step(got, baseline)
    calls = got[2]["speed_options"]["dense_lora_calls"]
    assert calls["fused"] == 0 and calls["peft"] > 0


def test_grouped_lora_linear_matches_each_member_with_an_unused_output():
    generator = torch.Generator().manual_seed(6)

    def randn(*shape, grad=False):
        tensor = torch.randn(*shape, generator=generator, dtype=torch.float64)
        return tensor.requires_grad_(grad)

    x = randn(2, 5, 12, grad=True)
    outs, ranks, scales = (7, 3, 2), (4, 2, 4), (0.5, 2.0, 1.0)
    weights = [randn(o, 12) for o in outs]
    lora_as = [randn(k, 12, grad=True) for k in ranks]
    lora_bs = [randn(o, k, grad=True) for o, k in zip(outs, ranks, strict=True)]
    masters = [t for pair in zip(lora_as, lora_bs, strict=True) for t in pair]
    got = lora_linear.GroupLoRALinear.apply(
        x,
        torch.cat(weights),
        torch.cat([a.detach() for a in lora_as]),
        (outs, ranks, scales),
        *masters,
        *[b.detach() for b in lora_bs],
    )
    want = [
        x @ w.T + s * (x @ a.T) @ b.T
        for w, a, b, s in zip(weights, lora_as, lora_bs, scales, strict=True)
    ]
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w)
    grads = [randn(*w.shape) for w in want[:2]]
    inputs = [x, *masters]
    g_got = torch.autograd.grad(
        sum((o * g).sum() for o, g in zip(got[:2], grads, strict=True)), inputs
    )
    g_want = torch.autograd.grad(
        sum((o * g).sum() for o, g in zip(want[:2], grads, strict=True)),
        inputs,
        allow_unused=True,
    )
    for index, (g, w) in enumerate(zip(g_got, g_want, strict=True)):
        torch.testing.assert_close(
            g, torch.zeros_like(g) if w is None else w, msg=str(index)
        )


def test_projection_groups_share_one_base_weight(reference):
    model = _lora_model(reference, RECIPE_TARGETS)
    before = {
        n: p.detach().clone() for n, p in model.named_parameters() if "base_layer" in n
    }
    counts = lora_linear.install_projection_groups(model)
    assert all(count > 0 for count in counts.values()), counts
    groups = {
        id(m._gleipnir_group): m._gleipnir_group
        for m in model.modules()
        if getattr(m, "_gleipnir_group", None) is not None
    }
    for group in groups.values():
        for member in group.members:
            weight = member.base_layer.weight
            assert weight.untyped_storage().data_ptr() == (
                group.weight.untyped_storage().data_ptr()
            )
    for name, parameter in model.named_parameters():
        if name in before:
            torch.testing.assert_close(parameter, before[name])
    baseline = _step(model, reference, {})
    assert _step(model, reference, {"dense_lora": "grouped"})[0].isfinite().all()
    torch.testing.assert_close(
        _step(model, reference, {"dense_lora": "grouped"})[0], baseline[0]
    )

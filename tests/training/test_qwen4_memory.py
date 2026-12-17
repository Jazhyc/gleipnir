from types import SimpleNamespace

import pytest
import torch

from gleipnir.campaigns.training_command import training_command
from gleipnir.training.backends import qwen4_memory
from tests.training.test_qwen4_speed import (
    _assert_same_step,
    _lora_model,
    _step,
    reference,  # noqa: F401  (fixture)
)


class FakeMemory:
    def __init__(self):
        self.now = 0
        self.top = 0

    def allocated(self):
        return self.now

    def peak(self):
        return self.top

    def reset_peak(self):
        self.top = self.now


def _layers():
    kinds = ["linear_attention", "linear_attention", "indexed_attention"] * 2
    layers = []
    for i, kind in enumerate(kinds):
        experts = SimpleNamespace()
        layers.append(
            SimpleNamespace(
                layer_type=kind,
                ple=object() if i == 1 else None,
                gradient_checkpointing=True,
                mlp=SimpleNamespace(experts=SimpleNamespace(base_layer=experts)),
                _experts=experts,
            )
        )
    return layers


def _options(**overrides):
    options = qwen4_memory.stored_layers(
        {
            "stored_layers": {
                "reserve_gib": 0,
                "base_bytes_per_token": 10,
                "lean_layer_bytes_per_token": {
                    "linear_attention": 4,
                    "indexed_attention": 2,
                },
                "learn_min_tokens": 1,
                **overrides,
            }
        }
    )
    return options


def test_planner_learns_the_base_then_stores_layers_in_priority_order():
    layers, memory = _layers(), FakeMemory()
    planner = qwen4_memory.StoredLayerPlanner(layers, _options(), 1000, memory)
    memory.now = 100
    assert planner.plan(20) == []  # the first pack measures the base
    assert all(layer.gradient_checkpointing for layer in layers)
    memory.top = 100 + 12 * 20  # 12 bytes/token, above the configured 10
    planner.backward_done()
    # Budget: 1000 - 100 - 12 * 20 = 660 bytes; costs 80 (GDN), 40 (QSA).
    stored = planner.plan(20)
    assert planner.base == 12
    # The PLE layer first, then sparse attention, then Gated DeltaNet.
    assert stored == [1, 2, 5, 0, 3, 4]
    assert not any(layer.gradient_checkpointing for layer in layers)
    assert all(layer._experts._gleipnir_lean for layer in layers)
    memory.top = memory.now + 12 * 20 + 400  # stored layers used as predicted
    planner.backward_done()
    stored = planner.plan(60)
    # Budget 1000 - 100 - 720 = 180: PLE layer (240) does not fit; QSA (120) does.
    assert stored == [2]
    assert layers[1].gradient_checkpointing and not layers[2].gradient_checkpointing
    assert not layers[1]._experts._gleipnir_lean
    assert planner.stats["stored_layers"] == [0, 6, 1]


def test_planner_raises_layer_costs_after_an_underestimate():
    layers, memory = _layers(), FakeMemory()
    planner = qwen4_memory.StoredLayerPlanner(layers, _options(), 1000, memory)
    planner.plan(10)
    memory.top = 100  # base 10 bytes/token
    planner.backward_done()
    stored = planner.plan(10)
    used = sum(planner.cost[i] * 10 for i in stored)
    memory.top = memory.now + 100 + 2 * used  # stored layers took twice the estimate
    planner.backward_done()
    planner.plan(10)
    assert planner.scale == pytest.approx(2.0)
    assert planner.stats["max_peak_bytes"] == 100 + 2 * used


def test_a_forward_without_backward_teaches_nothing():
    layers, memory = _layers(), FakeMemory()
    planner = qwen4_memory.StoredLayerPlanner(layers, _options(), 1000, memory)
    planner.plan(20)
    memory.top = 10**9
    assert planner.plan(20) == []  # no backward_done: nothing measured
    assert not planner.measured_base and planner.stats["records"] == []


def test_short_forwards_teach_the_planner_nothing():
    layers, memory = _layers(), FakeMemory()
    options = _options(learn_min_tokens=100)
    planner = qwen4_memory.StoredLayerPlanner(layers, options, 10**6, memory)
    memory.now = 100
    assert planner.plan(4) == []
    memory.top = 100 + 10**5  # a short forward's backward
    planner.backward_done()
    assert planner.plan(200) == []  # still no measured base
    assert planner.base == 10
    memory.top = 100 + 11 * 200
    planner.backward_done()
    assert planner.plan(200)
    assert planner.base == 11


def test_stored_layers_options_validate():
    assert qwen4_memory.stored_layers({}) is None
    assert qwen4_memory.stored_layers({"stored_layers": True})["reserve_gib"] == 10.0
    with pytest.raises(ValueError, match="unknown"):
        qwen4_memory.stored_layers({"stored_layers": {"reserve": 1}})
    training = {"stored_layers": True, "gradient_checkpointing": True}
    assert "fused_concat" in qwen4_memory.failures(training)[0]
    training["expert_lora_application"] = "fused_concat"
    assert qwen4_memory.failures(training) == []
    training["stored_layers"] = {"lean_experts": False}
    training["gradient_checkpointing"] = False
    assert qwen4_memory.failures(training) == [
        "training.stored_layers needs gradient_checkpointing"
    ]


def test_host_ngram_table_gives_the_same_embeddings(reference):  # noqa: F811
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    model = reference.tiny_model(0)
    (table,) = [
        m for m in model.modules() if isinstance(m, module.Qwen4MoeTextNGramEmbedding)
    ]
    ids = torch.tensor([[1, 2, 3, 4, 5]])
    with torch.no_grad():
        want = table(ids, None)
    assert qwen4_memory.failures({"ngram_table": "disk"})
    assert qwen4_memory.install_host_ngram_table(model) == 1
    assert isinstance(table.ngram_embedding, qwen4_memory.HostTableEmbedding)
    assert qwen4_memory.install_host_ngram_table(model) == 1  # idempotent
    # The table is no parameter: a device move would leave it on the host.
    assert all("ngram_embedding.table" not in n for n, _ in model.named_parameters())
    assert table.ngram_embedding.weight.numel() == 0
    with torch.no_grad():
        torch.testing.assert_close(table(ids, None), want, rtol=0, atol=0)


def test_training_command_flattens_stored_layers():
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
        "stored_layers": {
            "reserve_gib": 12,
            "lean_layer_bytes_per_token": {"linear_attention": 1.5e5},
        },
    }
    command = training_command(job)
    assert "++student.training.stored_layers.reserve_gib=12" in command
    assert (
        "++student.training.stored_layers.lean_layer_bytes_per_token."
        "linear_attention=150000.0" in command
    )


def test_stored_layers_give_the_checkpointed_step(reference):  # noqa: F811
    from gleipnir.training.backends import qwen4

    model = _lora_model(reference)
    model.gradient_checkpointing_enable({"use_reentrant": False})
    qwen4.configure_adapted_model(model, {"expert_lora_application": "fused_concat"})
    baseline = _step(model, reference, {}, checkpoint=True)
    memory = FakeMemory()
    stats = qwen4_memory.install_stored_layer_planner(
        model, _options(), memory=memory, capacity=10**12
    )
    _step(model, reference, {}, checkpoint=True)  # measures the base
    layers = model.base_model.model.model.layers
    got = _step(model, reference, {}, checkpoint=True)
    assert stats["stored_layers"] == [0, len(layers)]
    assert len(stats["records"]) == 2  # each backward reported its peak
    assert not any(layer.gradient_checkpointing for layer in layers)
    _assert_same_step(got, baseline)
    from gleipnir.training.packing import forward_packed_monitoring_logits
    from tests.training.test_qwen4_training import LENGTHS, _ids, qwen4_student

    model.eval()
    with (
        torch.no_grad(),
        reference.reference_kernels(),
        qwen4.packing_runtime(qwen4_student()),
    ):
        forward_packed_monitoring_logits(model, _ids(), LENGTHS)
    assert stats["packs"] == 2  # an eval forward plans nothing

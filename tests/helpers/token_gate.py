"""A tiny adapted Qwen 4 with a TokenGate, shared by the gate's model tests."""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from gleipnir.training.block_reads import ReadArm

LAYER = 3
LENGTHS = (70, 9, 41, 90)
SPANS = ((6, 61), (4, 4), (5, 33), (10, 82))
READ_ARMS = tuple(
    ReadArm(order, size, 0.5, min_tokens=0)
    for size in (4, 8)
    for order in ("all", "decision", "random")
)


def adapted_model():
    from peft import LoraConfig, get_peft_model

    from experiments.systems.qwen4_training_bringup import cpu_reference

    model = cpu_reference.tiny_model(0)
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


def token_gate(model, *, random=True):
    from gleipnir.training.backends.qwen4_token_gate import Qwen4TokenGate

    gate = Qwen4TokenGate(model, LAYER)
    if random:
        # The tiny model's MLP inputs are small; this gives scores of order one.
        torch.nn.init.normal_(gate.scorer.readout, std=0.6)
    return gate


def features():
    generator = torch.Generator().manual_seed(1)
    return [
        {
            "direct_input_ids": torch.randint(
                0, 1000, (length,), generator=generator
            ).tolist(),
            "prunable_span": span,
            "soft_target": target,
        }
        for length, span, target in zip(
            LENGTHS, SPANS, (0.9, 0.2, 0.6, 0.1), strict=True
        )
    ]


def loss(logits, rows):
    targets = torch.tensor([r["soft_target"] for r in rows])
    margins = logits[:, 1].float() - logits[:, 0].float()
    return F.binary_cross_entropy_with_logits(margins, targets)


@contextmanager
def runtime():
    from experiments.systems.qwen4_training_bringup import cpu_reference
    from gleipnir.training.backends import qwen4
    from gleipnir.training.backends.qwen4_token_gate import gated_attention
    from tests.training.test_qwen4_training import qwen4_student

    with (
        cpu_reference.reference_kernels(),
        qwen4.packing_runtime(qwen4_student()),
        gated_attention() as stats,
    ):
        yield stats

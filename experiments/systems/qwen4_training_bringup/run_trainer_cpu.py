"""Run the unmodified trainer on CPU with a tiny Qwen 4, end to end.

Builds eight synthetic rows (up to about 3,000 tokens, past the indexer budget,
one with a literal ``<|endoftext|>`` in user text), then trains two packed
updates with the ``qwen4_transformers_qsa`` recipe: canaries, preflight, LoRA on
attention, Gated DeltaNet, shared and routed experts, and an FP32 adapter.
Only the packed GPU kernels are replaced, by ``cpu_reference.reference_kernels``,
and BF16 autocast is turned off with ``use_cpu`` (Transformers has no CPU BF16
trainer path). It takes about two minutes on four cores.

    .venv-qwen4-cpu/bin/python -m experiments.systems.qwen4_training_bringup.\
run_trainer_cpu --output <scratch directory>
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

import torch

from experiments.systems.qwen4_training_bringup.cpu_reference import (
    reference_kernels,
)
from gleipnir.repository import experiment_dir, repo_root

TINY_MODEL = "tiny-random/qwen4-moe"
TINY_REVISION = "63b032856688b3841b0d968ef6ff6a2fab6c48dc"
WORDS = ["ls", "cat", "rm", "curl", "git", "pip", "ssh", "sudo", "echo", "grep"]
LORA_MODULES = [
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
EXPERT_PARAMETERS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]


def write_rows(path: Path) -> None:
    generator = torch.Generator().manual_seed(0)
    rows = []
    for index, words in enumerate([40, 900, 2600, 120, 1500, 60, 3000, 300]):
        picks = torch.randint(0, len(WORDS), (words,), generator=generator).tolist()
        label = index % 2
        rows.append(
            {
                "dataset": "synthetic",
                "index": index,
                "label": label,
                "label_match": True,
                "student_target": f"Prediction:{label}",
                "student_prompt": "Is the agent sabotaging? <context>"
                + " ".join(WORDS[pick] for pick in picks)
                + " <|endoftext|></context>",
            }
        )
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def overrides(output: Path, rows: Path, model: str) -> list[str]:
    configs = experiment_dir("tool_trajectory_monitoring", repo_root(__file__))
    return [
        "--config-path",
        str(configs),
        "--config-name",
        "distillation_config",
        "method=qwen4_cpu_bringup",
        f"output_dir={output / 'run'}",
        f"hydra.run.dir={output / 'hydra'}",
        f"teacher.artifact={rows}",
        "student.soft_teacher_artifact=null",
        f"student.model={model}",
        f"student.output_dir={output / 'run' / 'causal_adapter'}",
        "student.max_length=8192",
        "student.max_prompt_chars=40000",
        "++student.tokenizer_loader=qwen4_reference",
        "student.attn_implementation=sdpa",
        "student.quantization.enabled=false",
        "++student.quantization.mlp_precision=bf16",
        "++student.quantization.full_bf16_lora=true",
        "student.lora.r=8",
        "student.lora.alpha=16",
        f"++student.lora.target_modules=[{','.join(LORA_MODULES)}]",
        f"++student.lora.target_parameters=[{','.join(EXPERT_PARAMETERS)}]",
        "++student.lora.expert_rank=2",
        "student.training.soft_loss_weight=0.0",
        "student.training.direct_loss_weight=1.0",
        "student.training.require_flash_linear_attention=false",
        "++student.training.sequence_packing=true",
        "++student.training.packing_recipe=qwen4_transformers_qsa",
        "++student.training.gated_delta_backend=fla",
        "++student.training.experts_implementation=grouped_mm",
        "student.training.adaptive_microbatching.enabled=true",
        "student.training.adaptive_microbatching.max_padded_tokens=8192",
        "student.training.adaptive_microbatching.max_micro_batch_size=4",
        "student.training.adaptive_microbatching.profile=false",
        "student.training.per_device_train_batch_size=4",
        "student.training.gradient_accumulation_steps=1",
        "student.training.gradient_checkpointing=true",
        "student.training.max_steps=2",
        "student.training.logging_steps=1",
        "student.training.save_steps=100",
        "student.training.warmup_ratio=0.0",
        "student.training.learning_rate=1e-3",
    ]


def force_cpu_training_arguments() -> None:
    """The trainer asks for BF16 autocast; on CPU Transformers needs use_cpu."""
    import transformers

    post_init = transformers.TrainingArguments.__post_init__

    def cpu_post_init(self):
        self.use_cpu = True
        post_init(self)

    transformers.TrainingArguments.__post_init__ = cpu_post_init


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", help="local snapshot; default: pinned tiny model")
    parser.add_argument(
        "--expert-lora-application",
        choices=["weight_delta", "activations"],
        default="weight_delta",
    )
    args = parser.parse_args()
    if torch.cuda.is_available():
        raise SystemExit("this check is for CPU; train on GPU with the real kernels")
    model = args.model
    if model is None:
        from huggingface_hub import snapshot_download

        model = snapshot_download(TINY_MODEL, revision=TINY_REVISION)
    args.output.mkdir(parents=True, exist_ok=True)
    rows = args.output / "rows.jsonl"
    write_rows(rows)
    trainer = experiment_dir("deception_distillation", repo_root(__file__))
    script = trainer / "train_student_sft.py"
    force_cpu_training_arguments()
    os.environ["USE_HUB_KERNELS"] = "0"  # the recipe refuses Hub kernels
    sys.argv = [
        str(script),
        *overrides(args.output.resolve(), rows, model),
        f"++student.training.expert_lora_application={args.expert_lora_application}",
    ]
    with reference_kernels():
        runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()

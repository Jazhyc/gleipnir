"""Freeze the Qwen4-35B-A3B GPU bring-up jobs from the 4B packed benchmark.

The jobs copy the frozen 4B ``budget-16k`` job and its 32-row preflight (same
320 rows, Kimi soft targets, selection, seed, LR, dense rank and logical batch)
and change only what Qwen 4 needs: the model, the Qwen 4 reference tokenizer,
the opt-in packing recipe, LoRA targets that include the Gated DeltaNet
projections and the fused experts (expert rank 8), every decoder layer
checkpointed (non-reentrant), and no selective compile. The arms add one
change each: Gated DeltaNet on FLA (the baseline) or on FlashQLA behind the
model canary; then, on FLA (FlashQLA was not kept), QSA on ART's TileLang
sparse kernel, then also expert LoRA applied to activations instead of PEFT's
weight delta.

    python -m experiments.systems.qwen4_training_bringup.prepare
"""

from __future__ import annotations

import itertools
import json
from pathlib import Path

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
SOURCE = ROOT / "results/b200_adaptive_microbatching"
OUTPUT = ROOT / "results/qwen4_training_bringup"
REMOTE = Path("/workspace/gleipnir/results/qwen4_training_bringup")
MODEL = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SOURCE_JOB = "budget-16k"
DENSE_TARGETS = [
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
EXPERT_TARGETS = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"]
EXPERT_RANK = 8
# Given 2026-12-13 after the FLA preflight's parity gap was traced to BF16
# kernel noise amplified by expert routing: run the ten updates and judge the
# losses. Isolation checks stay exact.
TIMING_AUTHORITY = "user-2026-12-13-moe-bf16-kernel-noise-judge-ten-update-losses"
# Each arm adds one change to the arm before it.
ARMS = {
    "fla": {"gated_delta_backend": "fla"},
    "flashqla": {"gated_delta_backend": "flashqla"},
    # FlashQLA was not faster than FLA (36.5 vs 34.5 s), so the later arms
    # build on FLA, as the selection rule asks.
    "fla-tilelang": {
        "gated_delta_backend": "fla",
        "qsa_attention_backend": "tilelang_qsa",
    },
    "fla-tilelang-actlora": {
        "gated_delta_backend": "fla",
        "qsa_attention_backend": "tilelang_qsa",
        "expert_lora_application": "activations",
    },
}
# Qwen3.5 settings with no meaning for this recipe.
DROPPED = (
    "selective_torch_compile_backend",
    "selective_torch_compile_mode",
    "selective_torch_compile_dynamic",
    "allow_unspec_int_on_nn_module",
    "eager_attention_interface",
    "triton_version",
    "fla_disable_backend_dispatch",
)


def qwen4_job(job: dict, prefix: str, arm: str) -> dict:
    out = REMOTE / prefix / arm
    job = {k: v for k, v in job.items() if k not in DROPPED}
    return {
        **job,
        "job_name": f"{prefix}-{arm}",
        "model": MODEL,
        "model_revision": REVISION,
        "tokenizer_loader": "qwen4_reference",
        "sequence_packing": True,
        "packing_recipe": "qwen4_transformers_qsa",
        "experts_implementation": "grouped_mm",
        **ARMS[arm],
        # FlashQLA's model canary records strict parity but, like the packing
        # canary above, accepts finite results (MoE routing noise).
        "gated_delta_parity_policy": "selected_finite"
        if ARMS[arm]["gated_delta_backend"] == "flashqla"
        else "strict",
        "full_bf16_lora": True,
        "lora_target_modules": DENSE_TARGETS,
        "lora_target_parameters": EXPERT_TARGETS,
        "lora_expert_rank": EXPERT_RANK,
        "selective_torch_compile_policy": "none",
        "selective_torch_compile_canary_tokens": 0,
        "gradient_checkpointing": True,
        "gradient_checkpointing_policy": "all",
        "gradient_checkpointing_layer_indices": None,
        "nonreentrant_checkpointing": True,
        "require_causal_conv1d": True,
        "packing_timing_authority": TIMING_AUTHORITY,
        "output_dir": str(out),
        "causal_adapter_dir": str(out / "causal_adapter"),
        "model_dir": str(out / "model"),
        "hydra_log_dir": "logs/runpod/qwen4_training_bringup/hydra",
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, prefix in (("preflight_jobs", "preflight"), ("jobs", "runs")):
        rows = [
            json.loads(line)
            for line in (SOURCE / f"{name}.jsonl").read_text().splitlines()
            if line
        ]
        source = [r for r in rows if r["job_name"].endswith(SOURCE_JOB)]
        if len(source) != 1:
            raise ValueError(f"expected one {SOURCE_JOB} job in {name}")
        text = "".join(
            json.dumps(qwen4_job(row, prefix, arm), sort_keys=True) + "\n"
            for row, arm in itertools.product(source, ARMS)
        )
        path = OUTPUT / f"{name}.jsonl"
        path.write_text(text)
        print(f"wrote {path} ({len(ARMS)} jobs)")


if __name__ == "__main__":
    main()

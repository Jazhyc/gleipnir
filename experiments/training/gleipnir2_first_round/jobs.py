"""Trainer jobs of the first Gleipnir 2 round, derived from frozen sources.

Every arm starts from the Qwen 4 bring-up's selected arm (``runs-fla-tilelang``:
model, tokenizer, recipe, LoRA targets and ranks, packing and checkpointing)
and takes the data, objective and schedule of the seed-0 Gleipnir 1 4B
campaign (``teacher-disagreement-delta000-sdpa04``: all 7,836 strict-filtered
rows, Kimi K3 soft targets, one epoch at logical batch 32). The ``fast``
recipe adds the speed decision's options
(docs/decisions/systems/qwen4_training_speed_recipe.md); ``fast_nvfp4`` adds
NVFP4 routed-expert GEMMs to it; ``bringup`` keeps the bring-up's kernels.
Only the arm's seed and learning rate differ otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
HERE = Path(__file__).resolve().parent
CONFIG = HERE / "config.json"
BRINGUP_JOBS = ROOT / "results/qwen4_training_bringup/jobs.jsonl"
BRINGUP_JOB = "runs-fla-tilelang"
OUTPUT = ROOT / "results/gleipnir2_first_round"
LOGS = ROOT / "logs/runpod/gleipnir2_first_round"

# The speed decision's recipe (docs/decisions/systems/qwen4_training_speed_recipe.md).
FAST = {
    "residual_stream_dtype": "model_dtype",
    "hyper_connections": "fused",
    "qsa_indexer": "fused",
    "qsa_attention_backend": "fa4_qblock",
    "gated_delta_kernel": "cudnn",
    "gated_delta_conv": "split",
    "expert_lora_application": "fused_concat",
    "dense_lora": "fused",
    "gated_norm": "compiled",
    "rms_norm": "compiled",
    "router": "quack",
    "ple": "compiled",
    "moe_combine": "compiled",
    "expert_gemm": "quack",
    "ngram_table": "host",
    "stored_layers": True,
}


def config() -> dict[str, Any]:
    return json.loads(CONFIG.read_text())


def bringup_job() -> dict[str, Any]:
    rows = [json.loads(line) for line in BRINGUP_JOBS.read_text().splitlines() if line]
    (job,) = [row for row in rows if row["job_name"] == BRINGUP_JOB]
    return job


def job(arm: str, overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """The arm's trainer job; ``overrides`` (for example the SDPA fallback of
    the bring-up recipe) are recorded with it."""
    contract = config()
    spec = contract["arms"][arm]
    if spec["recipe"] == "average":
        raise ValueError(f"{arm} is built from {spec['sources']}, not trained")
    data = contract["training"]
    out = OUTPUT / arm
    result = {
        **bringup_job(),
        "job_name": f"gleipnir2-{arm}",
        "data_scope": "monitoring_only",
        "deception_rows": 0,
        "student_rows": str(ROOT / data["student_rows"]),
        "student_rows_sha256": data["student_rows_sha256"],
        "soft_targets": str(ROOT / data["soft_targets"]),
        "soft_targets_sha256": data["soft_targets_sha256"],
        "train_rows": data["rows"],
        "train_sampling_strategy": "random",
        "selection_manifest": None,
        "selection_sha256": None,
        "num_train_epochs": 1.0,
        "max_steps": -1,
        "save_steps": 1_000_000,
        "completion_loss_weight": 0.0,
        "soft_loss_weight": 1.0,
        "direct_loss_weight": 0.0,
        "learning_rate": spec["learning_rate"],
        "seed": spec["seed"],
        "adaptive_microbatching": {
            "enabled": True,
            "max_micro_batch_size": 8,
            "max_padded_tokens": 16384,
            "profile": False,
        },
        "output_dir": str(out),
        "causal_adapter_dir": str(out / "causal_adapter"),
        "model_dir": str(out / "model"),
        "hydra_log_dir": str((LOGS / "hydra").relative_to(ROOT)),
    }
    if spec["recipe"] == "fast":
        result.update(FAST)
    elif spec["recipe"] == "fast_nvfp4":
        result.update(FAST, expert_precision="nvfp4")
    elif spec["recipe"] != "bringup":
        raise ValueError(f"unknown recipe {spec['recipe']!r}")
    result.update(overrides or {})
    return result

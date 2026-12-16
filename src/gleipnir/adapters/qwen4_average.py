"""Exact weight average of same-recipe Qwen 4 LoRA adapters, as one LoRA.

For adapters i = 1..n with the same ranks, alphas and targets, the averaged
update of every module is (1/n) sum_i s B_i A_i. Stacking the A_i along the
rank and the B_i / n along B's rank axis gives a rank n*r LoRA whose update
is exactly that average when alpha is n*alpha (scaling s unchanged); the
Gleipnir 4B release average was built the same way
(``experiments/training/seed_average``).

Qwen 4's routed experts hold every expert's factors in one tensor pair (PEFT
``ParamWrapper``, see :func:`gleipnir.adapters.qwen4_merge.expert_delta`):
``A [E*r, in]`` with expert-major rows and ``B [out, r*E]`` with rank-major
columns. They are stacked per expert, so each expert's rank becomes n*r.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

WEIGHTS = "adapter_model.safetensors"
CONFIG = "adapter_config.json"
EXPERT_SUFFIXES = (".mlp.experts", ".mlp.experts.base_layer")


def _is_expert(key: str) -> bool:
    module = key.split(".lora_")[0]
    return module.endswith(EXPERT_SUFFIXES)


def averaged_config(configs: list[dict[str, Any]]) -> dict[str, Any]:
    """The stacked adapter's config: every rank and alpha times n."""
    base = configs[0]
    for config in configs[1:]:
        for field in (
            "r",
            "lora_alpha",
            "rank_pattern",
            "alpha_pattern",
            "use_rslora",
            "use_dora",
            "bias",
            "peft_type",
        ):
            if config.get(field) != base.get(field):
                raise ValueError(f"adapter config field differs: {field}")
        for field in ("target_modules", "target_parameters"):
            # PEFT serializes these sets in arbitrary order.
            if set(config.get(field) or []) != set(base.get(field) or []):
                raise ValueError(f"adapter config field differs: {field}")
    if base.get("use_rslora") or base.get("use_dora"):
        raise ValueError("only plain LoRA scaling averages exactly")
    if set(base.get("rank_pattern") or {}) != set(base.get("alpha_pattern") or {}):
        raise ValueError("every rank override needs its alpha override")
    n = len(configs)
    return {
        **base,
        "r": base["r"] * n,
        "lora_alpha": base["lora_alpha"] * n,
        "rank_pattern": {k: v * n for k, v in (base.get("rank_pattern") or {}).items()},
        "alpha_pattern": {
            k: v * n for k, v in (base.get("alpha_pattern") or {}).items()
        },
    }


def expert_rank(config: dict[str, Any]) -> int:
    ranks = set((config.get("rank_pattern") or {}).values())
    if len(ranks) != 1:
        raise ValueError(f"expected one routed-expert rank, got {sorted(ranks)}")
    return int(ranks.pop())


def stack(tensors: list[dict[str, Any]], expert_r: int) -> dict[str, Any]:
    """Stacked FP32 factors of ``n`` adapters (``expert_r``: each adapter's
    per-expert rank)."""
    import torch

    keys = set(tensors[0])
    if any(set(t) != keys for t in tensors):
        raise ValueError("adapters have different tensor keys")
    n = len(tensors)
    out = {}
    for key in sorted(keys):
        parts = [t[key].float() for t in tensors]
        if ".lora_A." in key:
            if _is_expert(key):
                rows, inp = parts[0].shape
                experts = rows // expert_r
                if experts * expert_r != rows:
                    raise ValueError(f"{key}: {rows} rows are not experts x rank")
                blocks = [p.reshape(experts, expert_r, inp) for p in parts]
                out[key] = torch.cat(blocks, dim=1).reshape(-1, inp)
            else:
                out[key] = torch.cat(parts, dim=0)
        elif ".lora_B." in key:
            if _is_expert(key):
                width, cols = parts[0].shape
                experts = cols // expert_r
                if experts * expert_r != cols:
                    raise ValueError(f"{key}: {cols} columns are not rank x experts")
                blocks = [(p / n).reshape(width, expert_r, experts) for p in parts]
                out[key] = torch.cat(blocks, dim=1).reshape(width, -1)
            else:
                out[key] = torch.cat([p / n for p in parts], dim=1)
        else:
            raise ValueError(f"non-LoRA tensor cannot be averaged exactly: {key}")
    return out


def _update(tensors: dict[str, Any], module: str, rank: int | None, scale: float):
    """One module's FP64 update: ``[out, in]`` dense, ``[E, out, in]`` experts
    (the layout of ``qwen4_merge.expert_delta``)."""
    import torch

    a = tensors[f"{module}.lora_A.weight"].double()
    b = tensors[f"{module}.lora_B.weight"].double()
    if rank is None:
        return scale * (b @ a)
    experts = a.shape[0] // rank
    a = a.reshape(experts, rank, a.shape[1])
    b = b.reshape(b.shape[0], rank, experts)
    return scale * torch.einsum("o r e, e r i -> e o i", b, a)


def check(
    sources: list[dict[str, Any]],
    stacked: dict[str, Any],
    config: dict[str, Any],
    stacked_config: dict[str, Any],
    device: str = "cpu",
) -> float:
    """Largest relative error of any module's stacked update against the
    explicit FP64 average of the sources' updates."""
    expert_r, expert_alpha = expert_rank(config), None
    alphas = set((config.get("alpha_pattern") or {}).values())
    if alphas:
        (expert_alpha,) = alphas
    stacked_r = expert_rank(stacked_config)
    worst = 0.0
    for module in sorted({k.split(".lora_")[0] for k in stacked}):
        expert = module.endswith(EXPERT_SUFFIXES)
        rank, scale = (
            (expert_r, expert_alpha / expert_r)
            if expert
            else (None, config["lora_alpha"] / config["r"])
        )

        def moved(t: dict[str, Any], m: str = module) -> dict[str, Any]:
            return {
                k: t[k].to(device)
                for k in (f"{m}.lora_A.weight", f"{m}.lora_B.weight")
            }

        expected = sum(_update(moved(t), module, rank, scale) for t in sources) / len(
            sources
        )
        actual = _update(moved(stacked), module, stacked_r if expert else None, scale)
        error = float((actual - expected).norm() / expected.norm().clamp_min(1e-30))
        worst = max(worst, error)
        del expected, actual
    return worst


def build(sources: list[Path], destination: Path, device: str = "cpu") -> dict:
    """Write the stacked FP32 adapter to ``destination`` and return a receipt
    (raises unless every module's update is the exact average)."""
    import torch
    from safetensors.torch import load_file, save_file

    if destination.exists():
        raise ValueError(f"refuse to overwrite {destination}")
    configs = [json.loads((s / CONFIG).read_text()) for s in sources]
    tensors = [load_file(str(s / WEIGHTS)) for s in sources]
    if any(t.dtype != torch.float32 for ts in tensors for t in ts.values()):
        raise ValueError("FP32 masters are required")
    config = averaged_config(configs)
    stacked = stack(tensors, expert_rank(configs[0]))
    worst = check(tensors, stacked, configs[0], config, device)
    if worst > 1e-6:
        raise ValueError(f"stacked adapter is not the exact average: {worst}")
    destination.mkdir(parents=True)
    for path in sources[0].iterdir():
        if path.is_file() and path.name not in {
            WEIGHTS,
            CONFIG,
            "training_metadata.json",
        }:
            shutil.copy2(path, destination / path.name)
    (destination / CONFIG).write_text(json.dumps(config, indent=2) + "\n")
    save_file(stacked, str(destination / WEIGHTS), metadata={"format": "pt"})
    return {
        "sources": [str(s) for s in sources],
        "modules": len({k.split(".lora_")[0] for k in stacked}),
        "max_relative_update_error": worst,
        "r": config["r"],
        "lora_alpha": config["lora_alpha"],
        "rank_pattern": config["rank_pattern"],
        "alpha_pattern": config["alpha_pattern"],
    }

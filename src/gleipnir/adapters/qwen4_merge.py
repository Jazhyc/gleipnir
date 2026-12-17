"""Merge a trained Qwen 4 LoRA adapter into a BF16 serving checkpoint.

The trainer adapts ``Qwen4ForCausalLM`` (keys ``base_model.model.model.…``);
the checkpoint vLLM loads is the multimodal layout (``model.language_model.…``)
with the routed experts stored fused, ``gate_up_proj [E, 2I, H]`` and
``down_proj [E, H, I]``. Dense targets merge as ``W + (α/r)·B A``. The experts
are PEFT ``target_parameters`` (nested ``ParamWrapper``\\s, ``…mlp.experts`` and
``…mlp.experts.base_layer``) whose factors stack the experts, ``A [E·r, in]``
and ``B [out, r·E]``, merged per expert with PEFT's own formula and the
``alpha_pattern``/``rank_pattern`` scale. Every update is accumulated in FP32
and rounded to BF16 once; every adapter tensor must be used exactly once.
Shards are rewritten one at a time, so memory stays near one shard.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any

SOURCE_PREFIX = "base_model.model.model."
DESTINATION_PREFIX = "model.language_model."
EXPERT_PARAMETERS = ("mlp.experts.gate_up_proj", "mlp.experts.down_proj")
WEIGHTS = "adapter_model.safetensors"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_config(config: dict[str, Any]) -> None:
    if config.get("peft_type") != "LORA" or config.get("bias", "none") != "none":
        raise ValueError("merge requires a bias-free LoRA adapter")
    for flag in (
        "use_dora",
        "use_rslora",
        "use_qalora",
        "use_bdlora",
        "fan_in_fan_out",
    ):
        if config.get(flag):
            raise ValueError(f"unsupported merge variant: {flag}")
    for field in ("modules_to_save", "layer_replication", "trainable_token_indices"):
        if config.get(field):
            raise ValueError(f"unsupported merge field: {field}")
    params = set(config.get("target_parameters") or ())
    if not params <= set(EXPERT_PARAMETERS):
        raise ValueError(f"unsupported target parameters: {sorted(params)}")
    for field in ("rank_pattern", "alpha_pattern"):
        if set(config.get(field) or {}) - params:
            raise ValueError(f"{field} names modules other than the experts")


def destination(module: str) -> str:
    if not module.startswith(SOURCE_PREFIX):
        raise ValueError(f"unexpected adapter key: {module}")
    return DESTINATION_PREFIX + module.removeprefix(SOURCE_PREFIX)


def plan_updates(
    tensors: dict[str, Any], config: dict[str, Any]
) -> tuple[dict[str, tuple[Any, Any, float]], dict[str, list[tuple[Any, Any]]], dict]:
    """Dense ``{weight key: (A, B, scale)}``, expert ``{module: [(A, B), …]}``
    (each pair's parameter is found by shape at merge time) and the scale of
    each expert parameter (``alpha_pattern / rank_pattern``, else ``α/r``)."""
    dense: dict[str, tuple[Any, Any, float]] = {}
    experts: dict[str, list[tuple[Any, Any]]] = {}
    used: set[str] = set()
    r, alpha = int(config["r"]), float(config["lora_alpha"])
    ranks, alphas = config.get("rank_pattern") or {}, config.get("alpha_pattern") or {}
    for key in tensors:
        if not key.endswith(".lora_A.weight"):
            continue
        module = key.removesuffix(".lora_A.weight")
        other = module + ".lora_B.weight"
        if other not in tensors:
            raise ValueError(f"missing LoRA B tensor for {module}")
        a, b = tensors[key], tensors[other]
        used |= {key, other}
        if module.endswith((".mlp.experts", ".mlp.experts.base_layer")):
            parent = module.removesuffix(".base_layer")
            experts.setdefault(destination(parent), []).append((a, b))
            continue
        if a.shape[0] != r or b.shape[1] != r:
            raise ValueError(f"{module}: rank {a.shape[0]} differs from r={r}")
        dense[destination(module) + ".weight"] = (a, b, alpha / r)
    if used != set(tensors):
        raise ValueError(f"unused adapter tensors: {sorted(set(tensors) - used)[:5]}")
    for module, pairs in experts.items():
        if len(pairs) > len(config.get("target_parameters") or ()):
            raise ValueError(f"{module}: more factor pairs than target parameters")
    scales = {
        name: float(alphas.get(name, alpha)) / int(ranks.get(name, r))
        for name in config.get("target_parameters") or ()
    }
    return dense, experts, scales


def expert_delta(weight: Any, a: Any, b: Any, scale: float) -> Any:
    """PEFT ``ParamWrapper.get_delta_weight`` for a ``[E, out, in]`` parameter."""
    import torch

    experts, out, inp = weight.shape
    a = a.float().reshape(experts, -1, inp)  # e r i
    b = b.float().reshape(out, -1, experts)  # o r e
    return torch.einsum("o r e, e r i -> e o i", b, a).mul_(scale)


def merge_checkpoint(
    base: Path, adapter: Path, output: Path, device: str = "cpu"
) -> dict[str, Any]:
    """``device`` runs the FP32 update arithmetic (``cuda`` is much faster than
    the CPU; matmuls stay full FP32, never TF32)."""
    import torch

    started = time.time()
    allow_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _merge(base, adapter, output, torch.device(device), started)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = allow_tf32


def _merge(
    base: Path, adapter: Path, output: Path, device: Any, started: float
) -> dict:
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    base, adapter, output = Path(base), Path(adapter), Path(output)
    config = json.loads((adapter / "adapter_config.json").read_text())
    check_config(config)
    tensors = load_file(str(adapter / WEIGHTS))
    dense, experts, scales = plan_updates(tensors, config)
    index_path = base / "model.safetensors.index.json"
    if index_path.exists():
        shards = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    else:
        shards = ["model.safetensors"]
    if output.exists():
        shutil.rmtree(output)
    output.mkdir(parents=True)
    for item in base.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, output / item.name)
    remaining_dense, remaining_experts = set(dense), set(experts)
    changed, shard_sha = 0, {}
    for shard in shards:
        tensors_out: dict[str, Any] = {}
        touched = False
        with safe_open(str(base / shard), framework="pt") as source:
            metadata = source.metadata() or {"format": "pt"}
            for key in source.keys():
                tensor = source.get_tensor(key)
                if key in dense:
                    a, b, scale = dense[key]
                    if tuple(tensor.shape) != (b.shape[0], a.shape[1]):
                        raise ValueError(f"{key}: shape {tuple(tensor.shape)} mismatch")
                    a, b = a.to(device), b.to(device)
                    update = (b.float() @ a.float()) * scale
                    tensor = (tensor.to(device).float() + update).to(tensor.dtype).cpu()
                    remaining_dense.discard(key)
                    changed += 1
                    touched = True
                else:
                    module, _, name = key.rpartition(".")
                    if module in experts and f"mlp.experts.{name}" in scales:
                        e, o, i = tensor.shape
                        # A [E·r, in] and B [out, r·E] of this parameter.
                        hits = [
                            (a, b)
                            for a, b in experts[module]
                            if a.shape[0] % e == 0
                            and a.shape[1] == i
                            and tuple(b.shape) == (o, a.shape[0])
                        ]
                        if len(hits) != 1:
                            raise ValueError(
                                f"{key}: {len(hits)} matching factor pairs"
                            )
                        a, b = hits[0]
                        delta = expert_delta(
                            tensor,
                            a.to(device),
                            b.to(device),
                            scales[f"mlp.experts.{name}"],
                        )
                        merged = tensor.to(device).float() + delta
                        tensor = merged.to(tensor.dtype).cpu()
                        del merged, delta
                        experts[module] = [p for p in experts[module] if p[0] is not a]
                        if not experts[module]:
                            remaining_experts.discard(module)
                        changed += 1
                        touched = True
                tensors_out[key] = tensor.contiguous()
        target = output / shard
        if touched:
            save_file(tensors_out, str(target), metadata=metadata)
        else:
            shutil.copy2(base / shard, target)
        shard_sha[shard] = file_sha256(target)
        del tensors_out
    if remaining_dense or remaining_experts:
        missing = sorted(remaining_dense | remaining_experts)[:5]
        raise ValueError(f"adapter updates found no checkpoint weight: {missing}")
    report = {
        "base": str(base),
        "adapter": str(adapter),
        "adapter_sha256": file_sha256(adapter / WEIGHTS),
        "adapter_config_sha256": file_sha256(adapter / "adapter_config.json"),
        "output": str(output),
        "changed_tensors": changed,
        "dense_updates": len(dense),
        "expert_updates": changed - len(dense),
        "scales": {"dense": float(config["lora_alpha"]) / int(config["r"]), **scales},
        "accumulation": "fp32, rounded once to the checkpoint dtype",
        "shards_sha256": shard_sha,
        "seconds": time.time() - started,
        "device": str(device),
        "torch": torch.__version__,
    }
    (output / "gleipnir_merge.json").write_text(json.dumps(report, indent=2) + "\n")
    return report

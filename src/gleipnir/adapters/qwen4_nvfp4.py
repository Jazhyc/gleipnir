"""NVFP4 routed experts for a merged Qwen 4 checkpoint, as vLLM loads them.

The merged checkpoint (``qwen4_merge``) keeps each layer's experts fused
(``mlp.experts.gate_up_proj [E, 2I, H]``, gate rows first, and
``mlp.experts.down_proj [E, H, I]``). This writes them in compressed-tensors'
``nvfp4-pack-quantized`` layout, one module per expert
(``mlp.experts.{e}.{gate,up,down}_proj``: ``weight_packed`` uint8 ``[out,
in/2]`` low nibble first, ``weight_scale`` E4M3 ``[out, in/16]``,
``weight_global_scale`` and ``input_global_scale`` FP32 ``[1]``), and leaves
every other tensor as it is.

The weights are quantized as NVFP4 training quantized them
(``gleipnir.kernels.nvfp4.quantize_weight`` with Four Over Six scales, one
tensor scale per layer and projection), and the activations get training's
fixed calibrated ``max |x|`` (``nvfp4_scales.json``). compressed-tensors
stores both global scales inverted: dequantized value = E2M1 x E4M3 scale /
global scale.

One difference from training stays: training multiplied NVFP4 activations by
the NVFP4 *base* weights and added the LoRA term in BF16, while this
quantizes the merged weights, so part of a small update can round away.
``delta_retention`` measures how much survives.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
ACTIVATION_TENSOR_MAX = 448.0 * 6.0  # plain NVFP4 for activations, as in training
FORMAT = "nvfp4-pack-quantized"


def unswizzle(scale: Any, rows: int, k: int) -> Any:
    """Row-major ``[rows, k/16]`` E4M3 scales from the 128x4 blocked layout
    ``nvfp4.quantize`` writes: the 4 scales of row ``p``'s 64-element group
    ``g`` sit at word ``((p // 128) * (k // 64) + g) * 128 + (p % 32) * 4 +
    (p % 128) // 32``."""
    blocked = scale.reshape(-1, k // 64, 32, 4, 4)  # tile, group, p%32, quarter, block
    plain = blocked.permute(0, 3, 2, 1, 4).reshape(-1, k // 16)
    return plain[:rows]


def dequantize(packed: Any, scale: Any, global_scale: Any) -> Any:
    """FP32 ``[out, in]`` from compressed-tensors NVFP4 tensors."""
    import torch

    table = torch.tensor(E2M1_VALUES, device=packed.device)
    low, high = packed & 0x0F, packed >> 4
    codes = torch.stack((low, high), dim=-1).reshape(packed.shape[0], -1).long()
    values = table[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    blocks = scale.float().repeat_interleave(16, dim=1)
    return values * blocks / global_scale.float()


def quantize_projection(weight: Any) -> dict[str, Any]:
    """``weight [E, out, in]`` BF16 (CUDA) as training quantizes it: packed
    ``[E, out, in/2]``, plain scales ``[E, out, in/16]`` and the inverted
    tensor scale ``[1]``."""
    from gleipnir.kernels import nvfp4

    experts, out, k = weight.shape
    done = nvfp4.quantize_weight(weight, four_over_six=True)
    scale = unswizzle(done.scale.reshape(-1), experts * out, k)
    return {
        "packed": done.q.reshape(experts, out, k // 2),
        "scale": scale.reshape(experts, out, k // 16),
        "global": (1.0 / done.per_tensor_scale).float().reshape(1),
    }


def input_global_scale(amax: float) -> float:
    """compressed-tensors' ``input_global_scale`` for a fixed activation
    ``max |x|`` (training's tensor scale ``amax / (448 * 6)``, inverted)."""
    return ACTIVATION_TENSOR_MAX / float(amax)


def expert_tensors(
    prefix: str, gate_up: dict[str, Any], down: dict[str, Any], amax: list[float]
) -> dict[str, Any]:
    """Per-expert compressed-tensors entries for one layer (``prefix`` ends
    with ``mlp.experts``); gate rows come before up rows in ``gate_up``."""
    import torch

    half = gate_up["packed"].shape[1] // 2
    inputs = (
        torch.tensor([input_global_scale(amax[0])], dtype=torch.float32),
        torch.tensor([input_global_scale(amax[1])], dtype=torch.float32),
    )
    out: dict[str, Any] = {}
    for e in range(gate_up["packed"].shape[0]):
        parts = {
            "gate_proj": (gate_up, slice(0, half), inputs[0]),
            "up_proj": (gate_up, slice(half, 2 * half), inputs[0]),
            "down_proj": (down, slice(None), inputs[1]),
        }
        for name, (source, rows, input_scale) in parts.items():
            key = f"{prefix}.{e}.{name}"
            out[f"{key}.weight_packed"] = source["packed"][e, rows].contiguous()
            out[f"{key}.weight_scale"] = source["scale"][e, rows].contiguous()
            out[f"{key}.weight_global_scale"] = source["global"].clone()
            out[f"{key}.input_global_scale"] = input_scale.clone()
    return out


def quantization_config(layers: int, experts: int) -> dict[str, Any]:
    """compressed-tensors config: NVFP4 weights and activations (group 16,
    E4M3 scales, dynamic local activation scales) on the routed experts only,
    targets spelled as Red Hat's NVFP4 Qwen 4 checkpoint spells them."""
    layer = "|".join(str(i) for i in range(layers))
    expert = "|".join(str(i) for i in range(experts))
    targets = [
        rf"re:^model\.language_model\.layers\.(?:{layer})\.mlp\.experts\.(?:{expert})"
        rf"\.{name}\Z"
        for name in ("up_proj", "gate_proj", "down_proj")
    ]
    fp4 = {"num_bits": 4, "type": "float", "symmetric": True, "group_size": 16}
    return {
        "quant_method": "compressed-tensors",
        "format": FORMAT,
        "quantization_status": "compressed",
        "config_groups": {
            "routed_experts": {
                "targets": targets,
                "weights": {
                    **fp4,
                    "strategy": "tensor_group",
                    "dynamic": False,
                    "scale_dtype": "torch.float8_e4m3fn",
                },
                "input_activations": {
                    **fp4,
                    "strategy": "tensor_group",
                    "dynamic": "local",
                    "scale_dtype": "torch.float8_e4m3fn",
                },
                "output_activations": None,
                "format": FORMAT,
            }
        },
        "ignore": [],
        "kv_cache_scheme": None,
        "sparsity_config": {},
        "transform_config": {},
    }


def layer_index(key: str) -> int:
    match = re.search(r"\.layers\.(\d+)\.mlp\.experts\.", key + ".")
    if match is None:
        raise ValueError(f"no layer index in {key}")
    return int(match.group(1))


def fused_experts(keys: Iterable[str]) -> dict[str, list[str]]:
    """The language model's fused expert tensors by ``...layers.N.mlp.experts``
    prefix, in layer order. The draft (MTP) head's own ``mtp.layers.0`` is left out:
    it stays as it is, since scoring never runs it."""
    found: dict[str, list[str]] = {}
    for key in keys:
        prefix, _, name = key.rpartition(".")
        if (
            key.startswith("model.language_model.layers.")
            and prefix.endswith(".mlp.experts")
            and name in ("gate_up_proj", "down_proj")
        ):
            found.setdefault(prefix, []).append(key)
    return dict(sorted(found.items(), key=lambda item: layer_index(item[0])))


def delta_retention(
    merged: Any, delta: Any, quantized: dict[str, Any]
) -> dict[str, float]:
    """How much of a LoRA update survives NVFP4 on the merged weights: the
    change between the quantized merged weights and the quantized base
    (merged minus update) against the update itself. ``kept`` is their
    projection ratio (1: all of it, 0: none), ``cosine`` their alignment."""
    import torch

    base = quantize_projection((merged.float() - delta).to(merged.dtype))
    with_update = torch.stack(
        [
            dequantize(
                quantized["packed"][e], quantized["scale"][e], quantized["global"]
            )
            for e in range(merged.shape[0])
        ]
    )
    without = torch.stack(
        [
            dequantize(base["packed"][e], base["scale"][e], base["global"])
            for e in range(merged.shape[0])
        ]
    )
    change = (with_update - without).flatten()
    target = delta.float().flatten()
    dot = float(change @ target)
    norm = float(target @ target)
    return {
        "kept": dot / norm if norm else 0.0,
        "cosine": dot / (float(change.norm()) * norm**0.5) if norm else 0.0,
        "delta_rms": (norm / target.numel()) ** 0.5,
        "weight_rms": float(merged.float().pow(2).mean().sqrt()),
    }


def export(
    merged: Path, adapter: Path, scales_path: Path, output: Path, device: str = "cuda"
) -> dict[str, Any]:
    """Write ``output``: ``merged`` with NVFP4 routed experts. Returns a
    receipt (per-layer scales, update retention, a reconstruction check)."""
    import shutil

    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from gleipnir.adapters.qwen4_merge import WEIGHTS, expert_delta, plan_updates

    merged, output = Path(merged), Path(output)
    output.mkdir(parents=True, exist_ok=False)
    scales = json.loads(Path(scales_path).read_text())["calibration"]["amax"]
    adapter_config = json.loads((Path(adapter) / "adapter_config.json").read_text())
    _, expert_pairs, expert_scales = plan_updates(
        load_file(str(Path(adapter) / WEIGHTS)), adapter_config
    )
    index = json.loads((merged / "model.safetensors.index.json").read_text())
    weight_map: dict[str, str] = {}
    total = 0
    layers: dict[int, dict[str, Any]] = {}
    config = json.loads((merged / "config.json").read_text())
    text = config.get("text_config", config)
    n_layers, n_experts = int(text["num_hidden_layers"]), int(text["num_experts"])
    if len(scales) != n_layers:
        raise ValueError(f"{len(scales)} activation scales for {n_layers} layers")
    experts = fused_experts(index["weight_map"])
    fused = {key for keys in experts.values() for key in keys}
    # Every other tensor keeps its shard; each layer's experts get their own.
    for shard in sorted(set(index["weight_map"].values())):
        tensors: dict[str, Any] = {}
        with safe_open(str(merged / shard), framework="pt") as source:
            metadata = source.metadata() or {"format": "pt"}
            for key in source.keys():
                if key not in fused:
                    tensors[key] = source.get_tensor(key)
        save_file(tensors, str(output / shard), metadata=metadata)
        total += sum(t.numel() * t.element_size() for t in tensors.values())
        weight_map.update({key: shard for key in tensors})
    for prefix in experts:
        layer = layer_index(prefix)
        record: dict[str, Any] = {"activation_amax": scales[layer]}
        quantized = {}
        for name in ("gate_up_proj", "down_proj"):
            key = f"{prefix}.{name}"
            with safe_open(
                str(merged / index["weight_map"][key]), framework="pt"
            ) as source:
                weight = source.get_tensor(key).to(device)
            quantized[name] = quantize_projection(weight)
            check = dequantize(
                quantized[name]["packed"][0],
                quantized[name]["scale"][0],
                quantized[name]["global"],
            )
            error = (check - weight[0].float()).norm() / weight[0].float().norm()
            entry: dict[str, Any] = {
                "relative_error_expert0": float(error),
                "weight_global_scale": float(quantized[name]["global"]),
            }
            pairs = [
                (a, b)
                for a, b in expert_pairs.get(prefix, [])
                if a.shape[1] == weight.shape[2]
                and tuple(b.shape) == (weight.shape[1], a.shape[0])
            ]
            if len(pairs) == 1:
                a, b = pairs[0]
                delta = expert_delta(
                    weight,
                    a.to(device),
                    b.to(device),
                    expert_scales[f"mlp.experts.{name}"],
                )
                entry["retention"] = delta_retention(weight, delta, quantized[name])
                del delta
            record[name] = entry
            del weight
        layers[layer] = record
        entries = expert_tensors(
            prefix, quantized["gate_up_proj"], quantized["down_proj"], scales[layer]
        )
        tensors = {k: v.cpu() for k, v in entries.items()}
        shard = f"model-nvfp4-experts-{layer:02d}.safetensors"
        save_file(tensors, str(output / shard), metadata={"format": "pt"})
        total += sum(t.numel() * t.element_size() for t in tensors.values())
        weight_map.update({key: shard for key in tensors})
        del quantized, entries, tensors
        if device == "cuda":
            torch.cuda.empty_cache()
    if len(layers) != n_layers:
        raise ValueError(f"quantized {len(layers)} expert layers of {n_layers}")
    (output / "model.safetensors.index.json").write_text(
        json.dumps(
            {"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2
        )
        + "\n"
    )
    config["quantization_config"] = quantization_config(n_layers, n_experts)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    for path in merged.iterdir():
        if (
            path.is_file()
            and not path.name.endswith(".safetensors")
            and path.name
            not in (
                "config.json",
                "model.safetensors.index.json",
            )
        ):
            shutil.copy2(path, output / path.name)
    return {"layers": [layers[i] for i in range(n_layers)]}

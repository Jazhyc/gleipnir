#!/usr/bin/env python3
"""FP8 dense projections beside NVFP4 experts, for a B200 or B300.

Takes the NVFP4-experts export, whose Gated DeltaNet and attention projections are
still BF16, and replaces those (the modules ``export_projections.py`` makes NVFP4):

* ``--fp8 DIR``: the 128x128-block tensors of the H100's checkpoint, unchanged, with
  activation scales computed per request;
* ``--scales FILE``: one weight scale per output channel and one fixed activation
  scale per module, from ``calibrate_projections.py``'s ranges.

Files without a projection are hard-linked.

    python -m experiments.serving.gleipnir2_h100.export_fp8_projections \\
        --source EXPERTS --fp8 FP8_CHECKPOINT --output OUT
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from typing import Any

from experiments.serving.qwen4_latency.export_projections import (
    GROUPS,
    PREFIX,
    _find,
    group_config,
)

INDEX = "model.safetensors.index.json"
FP8_MAX = 448.0


def config_group(static: bool) -> dict[str, Any]:
    """compressed-tensors group with the NVFP4 projections' targets."""
    fp8 = {"num_bits": 8, "type": "float", "symmetric": True}
    if static:
        weights = {**fp8, "strategy": "channel", "dynamic": False}
        inputs = {**fp8, "strategy": "tensor", "dynamic": False}
    else:
        shape = {"strategy": "block", "block_structure": [128, 128]}
        weights = {**fp8, **shape, "dynamic": False}
        inputs = {**fp8, "strategy": "group", "group_size": 128, "dynamic": True}
    return {
        "targets": group_config()["targets"],
        "weights": weights,
        "input_activations": inputs,
        "output_activations": None,
        "format": "float-quantized",
    }


def quantize_channels(weight: Any) -> tuple[Any, Any]:
    """``[N, K]`` weights as E4M3 values and ``[N, 1]`` scales."""
    import torch

    x = weight.float()
    scale = x.abs().amax(1, keepdim=True).div(FP8_MAX).clamp_min(1e-12)
    values = (x / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return values, scale


def export(
    source: Path, output: Path, fp8: Path | None = None, scales: Path | None = None
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    if (fp8 is None) == (scales is None):
        raise ValueError("give either the FP8 checkpoint or the activation ranges")
    index = json.loads((source / INDEX).read_text())
    homes = dict(index["weight_map"])
    config = json.loads((source / "config.json").read_text())
    groups = config["quantization_config"]["config_groups"]
    if "dense_projections" in groups:
        raise ValueError("the source's projections are already quantized")
    layers = config.get("text_config", config)["num_hidden_layers"]
    modules = {}
    for layer in range(layers):
        for module, pieces in GROUPS.items():
            names = [f"{PREFIX}.{layer}.{piece}" for piece in pieces]
            present = [f"{n}.weight" in homes for n in names]
            if any(present) and not all(present):
                raise ValueError(f"layer {layer} {module} is incomplete")
            if all(present):
                modules[layer, module] = names
    if len(modules) != 2 * layers:  # one mixer a layer, each with two
        raise ValueError(f"{len(modules)} fused projections in {layers} layers")
    touched = {homes[f"{n}.weight"] for names in modules.values() for n in names}

    amax = json.loads(scales.read_text())["amax"] if scales else {}
    blocks = json.loads((fp8 / INDEX).read_text())["weight_map"] if fp8 else {}

    def block(key: str) -> Any:
        with safe_open(str(fp8 / blocks[key]), framework="pt") as handle:
            return handle.get_tensor(key)

    output.mkdir(parents=True, exist_ok=False)
    for item in source.iterdir():
        if item.name in touched or item.name in ("config.json", INDEX):
            continue
        if item.is_file():
            os.link(item, output / item.name)
        else:
            shutil.copytree(item, output / item.name)

    errors = {}
    owner = {name: key for key, names in modules.items() for name in names}
    for shard in sorted(touched):
        with safe_open(str(source / shard), framework="pt") as handle:
            metadata = handle.metadata() or {"format": "pt"}
            tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        for name in [n for n in owner if homes[f"{n}.weight"] == shard]:
            weight = tensors.pop(f"{name}.weight")
            if weight.dtype != torch.bfloat16:
                raise ValueError(f"{name} is {weight.dtype}, not BF16")
            if fp8:
                values = block(f"{name}.weight")
                scale = block(f"{name}.weight_scale_inv")
                rows = scale.repeat_interleave(128, 0).repeat_interleave(128, 1)
                parts = {"weight": values, "weight_scale": scale}
            else:
                values, scale = quantize_channels(weight)
                rows = scale
                limit = amax[_find(amax, *owner[name])]
                parts = {
                    "weight": values,
                    "weight_scale": scale,
                    "input_scale": torch.tensor([limit / FP8_MAX]),
                }
            if values.dtype != torch.float8_e4m3fn or values.shape != weight.shape:
                raise ValueError(f"{name}: {values.dtype} {tuple(values.shape)}")
            exact = weight.float()
            errors[name] = float((values.float() * rows - exact).norm() / exact.norm())
            if errors[name] > 0.05:
                raise ValueError(f"{name}: not this model's weights ({errors[name]})")
            del homes[f"{name}.weight"]
            for suffix, value in parts.items():
                tensors[f"{name}.{suffix}"] = value.contiguous().clone()
                homes[f"{name}.{suffix}"] = shard
        save_file(tensors, str(output / shard), metadata=metadata)

    index["weight_map"] = dict(sorted(homes.items()))
    (output / INDEX).write_text(json.dumps(index, indent=2) + "\n")
    groups["dense_projections"] = config_group(static=scales is not None)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    receipt = {
        "source": str(source),
        "projections": "static" if scales else "block",
        "relative_error": errors,
    }
    (output / "projections_receipt.json").write_text(
        json.dumps(receipt, indent=1) + "\n"
    )
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument("--fp8", type=Path)
    kind.add_argument("--scales", type=Path)
    args = parser.parse_args()
    errors = export(args.source, args.output, args.fp8, args.scales)["relative_error"]
    values = errors.values()
    print(
        json.dumps({"projections": len(errors), "errors": [min(values), max(values)]})
    )


if __name__ == "__main__":
    main()

"""Add NVFP4 dense projections to the NVFP4-experts export: the Gated DeltaNet
input (``in_proj_qkv``/``in_proj_z``) and output projections and the
attention QKV/O projections of the 40 language-model layers, quantized with
training's NVFP4 weight quantizer (Four Over Six) and static activation scales
from ``calibrate_projections.py``. Pieces vLLM fuses (qkv+z, q+k+v) share one
tensor scale, as the experts' gate and up do. Unchanged shards are hard-linked.

    python -m experiments.serving.qwen4_latency.export_projections \\
        --source /root/merged/nvfp4-lr5e-5-s2-fp4experts \\
        --scales scales.json --output /root/merged/nvfp4-lr5e-5-s2-fp4proj
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

PREFIX = "model.language_model.layers"
# vLLM module (calibration key suffix) -> checkpoint pieces sharing its input.
GROUPS = {
    "linear_attn.in_proj_qkvz": ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z"),
    "linear_attn.out_proj": ("linear_attn.out_proj",),
    "self_attn.qkv_proj": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "self_attn.o_proj": ("self_attn.o_proj",),
}


def group_config() -> dict:
    """compressed-tensors group for the dense projections (as the experts')."""
    from gleipnir.adapters.qwen4_nvfp4 import FORMAT

    names = sorted({p.rpartition(".")[2] for pieces in GROUPS.values() for p in pieces})
    target = (
        rf"re:^model\.language_model\.layers\.\d+\.(?:linear_attn|self_attn)\."
        rf"(?:{'|'.join(names)})\Z"
    )
    fp4 = {"num_bits": 4, "type": "float", "symmetric": True, "group_size": 16}
    return {
        "targets": [target],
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--scales", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    from gleipnir.adapters.qwen4_nvfp4 import (
        dequantize,
        input_global_scale,
        quantize_projection,
    )

    amax = json.loads(args.scales.read_text())["amax"]
    index = json.loads((args.source / "model.safetensors.index.json").read_text())
    weight_map = dict(index["weight_map"])
    pattern = re.compile(rf"^{re.escape(PREFIX)}\.(\d+)\.(.+)\.weight$")
    jobs: dict[tuple[int, str], list[str]] = {}
    for key in weight_map:
        match = pattern.match(key)
        if not match:
            continue
        layer, piece = int(match.group(1)), match.group(2)
        for module, pieces in GROUPS.items():
            if piece in pieces:
                jobs.setdefault((layer, module), []).append(key)
    for (layer, module), keys in jobs.items():
        order = [f"{PREFIX}.{layer}.{p}.weight" for p in GROUPS[module]]
        if sorted(keys) != sorted(order):
            raise ValueError(f"layer {layer} {module}: {keys}")
    touched = {weight_map[k] for keys in jobs.values() for k in keys}

    args.output.mkdir(parents=True, exist_ok=False)
    for item in args.source.iterdir():
        if item.name in touched or item.name in ("config.json",):
            continue
        if item.name == "model.safetensors.index.json":
            continue
        target = args.output / item.name
        if item.is_file():
            os.link(item, target)
        else:
            shutil.copytree(item, target)

    receipt = {"groups": {}, "source": str(args.source), "scales": str(args.scales)}
    for shard in sorted(touched):
        tensors = {}
        with safe_open(str(args.source / shard), framework="pt") as source:
            metadata = source.metadata() or {"format": "pt"}
            for key in source.keys():
                tensors[key] = source.get_tensor(key)
        for (layer, module), _ in sorted(jobs.items()):
            order = [f"{PREFIX}.{layer}.{p}.weight" for p in GROUPS[module]]
            if not all(weight_map[k] == shard for k in order):
                if any(weight_map[k] == shard for k in order):
                    raise ValueError(f"layer {layer} {module} spans shards")
                continue
            weights = [tensors.pop(k).to("cuda") for k in order]
            fused = torch.cat(weights, dim=0)
            done = quantize_projection(fused.unsqueeze(0))
            check = dequantize(done["packed"][0], done["scale"][0], done["global"])
            error = (check - fused.float()).norm() / fused.float().norm()
            scale_key = f"{PREFIX}.{layer}.{module}"
            act = torch.tensor(
                [input_global_scale(amax[_find(amax, layer, module)])],
                dtype=torch.float32,
            )
            start = 0
            for key, weight in zip(order, weights, strict=True):
                rows = slice(start, start + weight.shape[0])
                start += weight.shape[0]
                base = key.removesuffix(".weight")
                tensors[f"{base}.weight_packed"] = (
                    done["packed"][0, rows].cpu().contiguous()
                )
                tensors[f"{base}.weight_scale"] = (
                    done["scale"][0, rows].cpu().contiguous()
                )
                tensors[f"{base}.weight_global_scale"] = done["global"].cpu().clone()
                tensors[f"{base}.input_global_scale"] = act.clone()
                del weight_map[key]
                for suffix in (
                    "weight_packed",
                    "weight_scale",
                    "weight_global_scale",
                    "input_global_scale",
                ):
                    weight_map[f"{base}.{suffix}"] = shard
            receipt["groups"][scale_key] = {
                "relative_error": float(error),
                "input_global_scale": float(act),
            }
        save_file(tensors, str(args.output / shard), metadata=metadata)

    index["weight_map"] = dict(sorted(weight_map.items()))
    (args.output / "model.safetensors.index.json").write_text(
        json.dumps(index, indent=2) + "\n"
    )
    config = json.loads((args.source / "config.json").read_text())
    config["quantization_config"]["config_groups"]["dense_projections"] = group_config()
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    errors = [g["relative_error"] for g in receipt["groups"].values()]
    receipt["relative_error_range"] = [min(errors), max(errors)]
    (args.output / "projections_receipt.json").write_text(
        json.dumps(receipt, indent=1) + "\n"
    )
    print(
        json.dumps(
            {"groups": len(errors), "error_range": receipt["relative_error_range"]}
        )
    )


def _find(amax: dict, layer: int, module: str) -> str:
    """The calibration key of one vLLM module (its prefix differs by model class)."""
    found = [k for k in amax if k.endswith(f"layers.{layer}.{module}")]
    if len(found) != 1:
        raise KeyError(f"no single calibration for layer {layer} {module}: {found}")
    return found[0]


if __name__ == "__main__":
    main()

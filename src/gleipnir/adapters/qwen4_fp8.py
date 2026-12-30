"""Merge a Qwen 4 adapter straight into the block-FP8 checkpoint layout.

Qwen's official FP8 checkpoint stores each routed expert as its own
``mlp.experts.{e}.{gate,up,down}_proj`` with an E4M3 ``weight`` and an FP32
``weight_scale_inv`` per 128x128 block (value = weight x scale, despite the
name), the n-gram table in FP8, and everything else in BF16. ``export`` writes
the adapted model in that layout, one shard at a time:

* routed experts: BF16 base plus the adapter's update in FP32, quantized once
  (no BF16 merge in between, whose rounding loses much of these small updates);
* dense modules the adapter changes: merged as ``qwen4_merge`` merges them;
* everything else, the draft (MTP) layer included: Qwen's FP8 tensors, unchanged.

The block scale is ``max |w| / 448``. On the unadapted BF16 experts that gives
about 97% of Qwen's own bytes, with scales within 0.33%: what quantizing from
weights more precise than the published BF16 ones would leave.
"""

from __future__ import annotations

import json
import re
import shutil
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

BLOCK = 128
E4M3_MAX = 448.0
EXPERT_KEY = re.compile(
    r"^(model\.language_model\.layers\.(\d+)\.mlp\.experts)\.(\d+)\."
    r"(gate|up|down)_proj\.(weight|weight_scale_inv)$"
)
INDEX = "model.safetensors.index.json"


def quantize_blocks(weight: Any) -> tuple[Any, Any]:
    """``[..., N, K]`` weights as E4M3 values and ``[..., N/128, K/128]`` scales."""
    import torch

    *lead, n, k = weight.shape
    if n % BLOCK or k % BLOCK:
        raise ValueError(f"shape {tuple(weight.shape)} is not made of 128x128 blocks")
    x = weight.float().reshape(*lead, n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    if not torch.isfinite(x).all():
        raise ValueError("non-finite weights")
    scale = x.abs().amax((-3, -1), keepdim=True).div(E4M3_MAX).clamp_min(1e-12)
    # E4M3 has no infinity: anything rounded past 448 would become NaN.
    values = (x / scale).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
    return values.reshape(*lead, n, k), scale[..., 0, :, 0]


def dequantize_blocks(values: Any, scale: Any) -> Any:
    *lead, n, k = values.shape
    x = values.float().reshape(*lead, n // BLOCK, BLOCK, k // BLOCK, BLOCK)
    return (x * scale[..., :, None, :, None]).reshape(*lead, n, k)


class _Checkpoint:
    """Tensors of a sharded checkpoint by name."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.weight_map = json.loads((self.folder / INDEX).read_text())["weight_map"]

    def get(self, key: str) -> Any:
        from safetensors import safe_open

        with safe_open(str(self.folder / self.weight_map[key]), framework="pt") as f:
            return f.get_tensor(key)


class _Experts:
    """Quantized experts of each layer, computed once and freed when written."""

    def __init__(
        self, base: _Checkpoint, pairs: dict, scales: dict, device: Any
    ) -> None:
        self.base, self.pairs, self.scales, self.device = base, pairs, scales, device
        self.ready: dict[tuple[str, str], list[Any]] = {}
        self.records: dict[str, dict[str, Any]] = {}
        self.unused = {(module, id(a)) for module, ab in pairs.items() for a, _ in ab}

    def _quantize(self, module: str, name: str) -> list[Any]:
        from gleipnir.adapters.qwen4_merge import expert_delta

        weight = self.base.get(f"{module}.{name}").to(self.device).float()
        hits = [
            (a, b)
            for a, b in self.pairs.get(module, [])
            if a.shape[1] == weight.shape[2]
            and tuple(b.shape) == (weight.shape[1], a.shape[0])
        ]
        if len(hits) != 1:
            raise ValueError(f"{module}.{name}: {len(hits)} matching factor pairs")
        a, b = hits[0]
        self.unused.discard((module, id(a)))
        delta = expert_delta(
            weight,
            a.to(self.device),
            b.to(self.device),
            self.scales[f"mlp.experts.{name}"],
        )
        plain = dequantize_blocks(*quantize_blocks(weight))
        merged = weight.add_(delta)
        values, scale = quantize_blocks(merged)
        stored = dequantize_blocks(values, scale)
        self.records[f"{module}.{name}"] = {
            "relative_error": float((stored - merged).norm() / merged.norm()),
            # Share of the update that survives rounding, along its direction.
            "update_kept": float(
                ((stored - plain) * delta).sum() / delta.square().sum().clamp_min(1e-30)
            ),
        }
        experts = values.shape[0]
        # [tensors, keys left to write]
        return [values.cpu(), scale.cpu(), experts * (4 if name != "down_proj" else 2)]

    def take(self, module: str, expert: int, proj: str, kind: str) -> Any:
        name = "down_proj" if proj == "down" else "gate_up_proj"
        entry = self.ready.get((module, name))
        if entry is None:
            entry = self.ready[module, name] = self._quantize(module, name)
        tensor = entry[0 if kind == "weight" else 1][expert]
        if name == "gate_up_proj":  # gate rows first
            tensor = tensor.chunk(2)[0 if proj == "gate" else 1]
        entry[2] -= 1
        if entry[2] == 0:
            del self.ready[module, name]
        return tensor.clone().contiguous()


def _shards(checkpoint: _Checkpoint) -> Iterator[str]:
    yield from sorted(set(checkpoint.weight_map.values()))


def export(
    base: Path, fp8: Path, adapter: Path, output: Path, device: str = "cuda"
) -> dict[str, Any]:
    """Write the adapted checkpoint to ``output``; returns a receipt. ``base`` is
    the BF16 checkpoint the adapter was trained on and ``fp8`` Qwen's FP8 one."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file, save_file

    from gleipnir.adapters.qwen4_merge import (
        WEIGHTS,
        check_config,
        file_sha256,
        plan_updates,
    )

    started = time.time()
    base, fp8, adapter, output = map(Path, (base, fp8, adapter, output))
    config = json.loads((adapter / "adapter_config.json").read_text())
    check_config(config)
    dense, pairs, scales = plan_updates(load_file(str(adapter / WEIGHTS)), config)
    source, target = _Checkpoint(base), _Checkpoint(fp8)
    experts = _Experts(source, pairs, scales, torch.device(device))
    output.mkdir(parents=True, exist_ok=False)
    for item in fp8.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, output / item.name)
    remaining, sha, written = set(dense), {}, 0
    for shard in _shards(target):
        tensors: dict[str, Any] = {}
        with safe_open(str(fp8 / shard), framework="pt") as handle:
            metadata = handle.metadata() or {"format": "pt"}
            for key in handle.keys():
                match = EXPERT_KEY.match(key)
                if match:
                    module, _, expert, proj, kind = match.groups()
                    like = handle.get_slice(key)
                    tensor = experts.take(module, int(expert), proj, kind)
                    if list(tensor.shape) != list(like.get_shape()):
                        raise ValueError(f"{key}: shape {tuple(tensor.shape)}")
                    written += 1
                else:
                    tensor = handle.get_tensor(key)
                    if key in dense:
                        weight = source.get(key)
                        if not torch.equal(weight, tensor):
                            raise ValueError(f"{key}: the two checkpoints differ")
                        a, b, scale = (
                            x.to(device) if hasattr(x, "to") else x for x in dense[key]
                        )
                        update = (b.float() @ a.float()) * scale
                        merged = weight.to(device).float() + update
                        tensor = merged.to(weight.dtype).cpu()
                        remaining.discard(key)
                tensors[key] = tensor.contiguous()
        save_file(tensors, str(output / shard), metadata=metadata)
        sha[shard] = file_sha256(output / shard)
        del tensors
    if remaining or experts.unused or experts.ready:
        raise ValueError(
            f"unapplied updates: {sorted(remaining)[:3]}, {len(experts.unused)} expert "
            f"pairs; {len(experts.ready)} expert tensors written in part"
        )
    receipt = {
        "base": str(base),
        "fp8": str(fp8),
        "adapter_sha256": file_sha256(adapter / WEIGHTS),
        "format": "fp8 128x128 block scales, max/448, FP32 update rounded once",
        "dense_updates": len(dense),
        "expert_tensors": written,
        "experts": experts.records,
        "shards_sha256": sha,
        "seconds": time.time() - started,
        "torch": torch.__version__,
    }
    (output / "gleipnir_fp8_export.json").write_text(
        json.dumps(receipt, indent=1) + "\n"
    )
    return receipt

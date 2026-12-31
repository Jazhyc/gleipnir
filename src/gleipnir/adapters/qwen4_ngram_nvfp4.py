"""Store a Qwen 4 checkpoint's n-gram table in NVFP4, as vLLM 0.36 reads it.

vLLM keeps the packed rows in memory and decodes only the rows a prompt looks
up, straight to BF16 (``ple_embedding_dtype: "nvfp4"`` in the text config).
Decoding is plain arithmetic, so this needs no FP4 tensor cores. The table is
quantized from the BF16 checkpoint, not from the FP8 copy: value = E2M1 x E4M3
block scale (16 values) x one FP32 table scale. Each block takes the better of
``max / 6`` and ``max / 4`` (Four Over Six), as the project's NVFP4 weights do.
The adapter never changes this table.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any

from gleipnir.adapters.qwen4_fp8 import INDEX

GROUP = 16
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
SHARD_KEY = re.compile(r"^(.*\.ngram_embedding)\.shard_(\d+)\.weight$")


def _codes(x: Any) -> Any:
    """Nearest E2M1 code (sign in bit 3), ties to the even code."""
    import torch

    levels = torch.tensor(E2M1, device=x.device)
    middle = (levels[1:] + levels[:-1]) / 2
    magnitude = x.abs()
    code = torch.bucketize(magnitude, middle)  # a tie goes down
    tie = (code < 7) & (magnitude == middle[code.clamp(max=6)]) & (code % 2 == 1)
    return (code + tie).to(torch.uint8) | ((x < 0).to(torch.uint8) << 3)


def _values(codes: Any) -> Any:
    import torch

    levels = torch.tensor(E2M1, device=codes.device)
    value = levels[(codes & 7).long()]
    return torch.where(codes >= 8, -value, value)


def quantize_rows(rows: Any, table_scale: float) -> tuple[Any, Any]:
    """Packed ``[N, D/2]`` bytes (even value in the low nibble) and ``[N, D/16]``
    E4M3 block scales."""
    import torch

    n, d = rows.shape
    x = rows.float().reshape(n, d // GROUP, GROUP)
    amax = x.abs().amax(-1, keepdim=True)
    best: tuple[Any, Any, Any] | None = None
    for top in (6.0, 4.0):
        scale = (amax / top / table_scale).clamp(2.0**-9, 448.0)
        scale = scale.to(torch.float8_e4m3fn)
        step = scale.float() * table_scale
        codes = _codes((x / step).clamp(-6.0, 6.0))
        error = (_values(codes) * step - x).square().sum(-1, keepdim=True)
        if best is None:
            best = (scale.float(), codes, error)
        else:
            better = error < best[2]
            best = (
                torch.where(better, scale.float(), best[0]),
                torch.where(better, codes, best[1]),
                torch.where(better, error, best[2]),
            )
    codes = best[1].reshape(n, d)
    packed = codes[:, 0::2] | (codes[:, 1::2] << 4)
    return packed, best[0].reshape(n, d // GROUP).to(torch.float8_e4m3fn)


def dequantize_rows(packed: Any, scale: Any, table_scale: float) -> Any:
    import torch

    codes = torch.stack((packed & 0xF, packed >> 4), -1).reshape(len(packed), -1)
    return _values(codes) * scale.float().repeat_interleave(GROUP, 1) * table_scale


def export(source: Path, base: Path, output: Path, device: str = "cuda") -> dict:
    """``source`` with its table replaced by an NVFP4 one made from ``base`` (the
    BF16 checkpoint). ``source`` is a block-FP8 export, or an NVFP4 one, whose table
    is still BF16 and may serve as ``base``. Other shards are hard-linked."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file

    source, base, output = Path(source), Path(base), Path(output)
    index = json.loads((source / INDEX).read_text())
    base_map = json.loads((base / INDEX).read_text())["weight_map"]
    keys = sorted(k for k in index["weight_map"] if SHARD_KEY.match(k))
    if not keys:
        raise ValueError("no n-gram table shards in the source")
    prefix = SHARD_KEY.match(keys[0])[1]

    def rows(key: str) -> Any:
        with safe_open(str(base / base_map[key]), framework="pt") as handle:
            return handle.get_tensor(key).to(device)

    amax = max(float(rows(key).abs().max()) for key in keys)
    # The largest value is then exactly 6 x 448 x table_scale.
    table_scale = float(torch.tensor(amax / (6 * 448), dtype=torch.float32))
    output.mkdir(parents=True, exist_ok=False)
    touched = {index["weight_map"][k] for k in keys}
    # The table's scale replaces the FP8 one, or goes beside the first rows.
    old_scale, new_scale = f"{prefix}.weight_scale", f"{prefix}.weight_scale_2"
    scale_home = index["weight_map"].get(old_scale, index["weight_map"][keys[0]])
    touched.add(scale_home)
    weight_map = {
        k: v for k, v in index["weight_map"].items() if k != old_scale and k not in keys
    }
    for item in source.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, output / item.name)
        elif item.name not in touched and item.suffix == ".safetensors":
            os.link(item, output / item.name)
    error = total = 0.0
    for shard in sorted(touched):
        tensors: dict[str, Any] = {}
        with safe_open(str(source / shard), framework="pt") as handle:
            metadata = handle.metadata() or {"format": "pt"}
            for key in handle.keys():
                if key == old_scale:
                    continue
                if SHARD_KEY.match(key):
                    x = rows(key)
                    packed, scale = quantize_rows(x, table_scale)
                    diff = dequantize_rows(packed, scale, table_scale) - x.float()
                    error += float(diff.double().square().sum())
                    total += float(x.double().square().sum())
                    tensors[key] = packed.cpu().contiguous()
                    tensors[key + "_scale"] = scale.cpu().contiguous()
                else:
                    tensors[key] = handle.get_tensor(key)
        if shard == scale_home:
            tensors[new_scale] = torch.tensor([table_scale], dtype=torch.float32)
        save_file(tensors, str(output / shard), metadata=metadata)
        weight_map.update({key: shard for key in tensors})
    index["weight_map"] = weight_map
    (output / INDEX).write_text(json.dumps(index, indent=2) + "\n")
    config = json.loads((output / "config.json").read_text())
    config.get("text_config", config)["ple_embedding_dtype"] = "nvfp4"
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    receipt = {
        "source": str(source),
        "base": str(base),
        "table_scale": table_scale,
        "relative_error": (error / total) ** 0.5,
        "shards": len(keys),
    }
    (output / "gleipnir_ngram_nvfp4.json").write_text(
        json.dumps(receipt, indent=1) + "\n"
    )
    return receipt


if __name__ == "__main__":
    import sys

    print(json.dumps(export(*map(Path, sys.argv[1:4]))))

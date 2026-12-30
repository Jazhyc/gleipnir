#!/usr/bin/env python3
"""Tune vLLM's Triton block-FP8 expert kernel on one layer's real weights.

vLLM ships no H100 file for this shape (256 experts, 512 wide) and its other
files stop at 4,096 tokens. This sweeps the tile settings at served prompt
lengths and writes ``<output>/E=256,N=512,device_name=...json``, which
``VLLM_TUNED_CONFIG_FOLDER=<output>`` makes the engine read. It reports whether
each choice reproduces the default setting's output bit for bit.

    python -m experiments.serving.gleipnir2_h100.tune_experts MODEL OUTPUT
"""

from __future__ import annotations

import json
import sys
import time
from itertools import product
from pathlib import Path

LENGTHS = (512, 2048, 4096, 8192, 12288, 16384, 24576, 32768)
SWEEP = (4096, 12288)  # full grid here; the best few are timed at every length
GRID = {
    "BLOCK_SIZE_M": (32, 64, 128),
    "BLOCK_SIZE_N": (64, 128, 256),
    "BLOCK_SIZE_K": (64, 128),
    "GROUP_SIZE_M": (1, 8, 16, 32, 64),
    "num_warps": (4, 8),
    "num_stages": (2, 3, 4),
}


def main() -> None:
    import torch
    from safetensors import safe_open
    from vllm.model_executor.layers.fused_moe import fused_moe, override_config
    from vllm.model_executor.layers.fused_moe.config import FusedMoEQuantConfig

    model, output = Path(sys.argv[1]), Path(sys.argv[2])
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads((model / "config.json").read_text())
    config = config.get("text_config", config)
    experts, topk = config["num_experts"], config["num_experts_per_tok"]
    where = json.loads((model / "model.safetensors.index.json").read_text())
    where, handles = where["weight_map"], {}

    def read(expert: int, name: str) -> torch.Tensor:
        key = f"model.language_model.layers.20.mlp.experts.{expert}.{name}"
        file = where[key]
        if file not in handles:
            handles[file] = safe_open(str(model / file), framework="pt")
        return handles[file].get_tensor(key)

    def stack(*parts: str) -> torch.Tensor:
        rows = [torch.cat([read(e, p) for p in parts]) for e in range(experts)]
        return torch.stack(rows).cuda().contiguous()

    w1 = stack("gate_proj.weight", "up_proj.weight")
    w2 = stack("down_proj.weight")
    s1 = stack("gate_proj.weight_scale_inv", "up_proj.weight_scale_inv")
    s2 = stack("down_proj.weight_scale_inv")
    quant = FusedMoEQuantConfig.make(
        quant_dtype=torch.float8_e4m3fn,
        w1_scale=s1.float(),
        w2_scale=s2.float(),
        block_shape=[128, 128],
    )
    torch.manual_seed(0)
    # Uneven routing: a few experts take many of the tokens, as in real prompts.
    popularity = torch.randn(experts, device="cuda")
    inputs = {}
    for length in LENGTHS:
        x = torch.randn(length, config["hidden_size"], device="cuda").bfloat16()
        logits = popularity + torch.randn(length, experts, device="cuda")
        weights, ids = logits.softmax(-1).topk(topk)
        inputs[length] = (x, weights.float(), ids.int())

    def run(setting: dict | None, length: int):
        x, weights, ids = inputs[length]
        with override_config(setting):
            return fused_moe.fused_experts(
                x.clone(), w1, w2, weights, ids, quant_config=quant
            )

    def measure(setting: dict | None, length: int, repeats: int) -> float:
        run(setting, length)
        times = []
        for _ in range(repeats):
            start, end = (torch.cuda.Event(enable_timing=True) for _ in "ab")
            start.record()
            run(setting, length)
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        return sorted(times)[len(times) // 2]

    began, rows = time.time(), []
    default = {n: measure(None, n, 15) for n in LENGTHS}
    print("default ms", {n: round(t, 3) for n, t in default.items()}, flush=True)
    for values in product(*GRID.values()):
        setting = dict(zip(GRID, values, strict=True))
        try:
            ratio = [measure(setting, n, 5) / default[n] for n in SWEEP]
        except Exception as error:  # noqa: BLE001 (a tile the kernel cannot build)
            print("skip", setting, type(error).__name__, flush=True)
            continue
        rows.append((sum(ratio), ratio, setting))
    rows.sort(key=lambda row: row[0])
    print(f"swept {len(rows)} settings in {time.time() - began:.0f} s")
    for _, ratio, setting in rows[:12]:
        print([round(r, 3) for r in ratio], setting)
    finalists = [setting for _, _, setting in rows[:16]]
    tuned = {}
    for length in LENGTHS:
        timed = [(measure(s, length, 25), i) for i, s in enumerate(finalists)]
        ms, best = min(timed)
        same = torch.equal(run(None, length), run(finalists[best], length))
        print(length, f"{default[length]:.3f} -> {ms:.3f} ms, bit-equal {same}")
        if ms < default[length]:
            tuned[str(length)] = finalists[best]
        else:
            tuned[str(length)] = fused_moe.get_default_config(
                length, experts, 512, 2048, topk, "fp8_w8a8", [128, 128]
            )
    name = torch.cuda.get_device_name().replace(" ", "_")
    file = f"E={experts},N=512,device_name={name},dtype=fp8_w8a8"
    path = output / f"{file},block_shape=[128,128].json"
    path.write_text(json.dumps(tuned, indent=1) + "\n")
    print("wrote", path)


if __name__ == "__main__":
    main()

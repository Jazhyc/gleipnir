"""Launch recipe of the H100 serving stack (vLLM 0.31 on Hopper).

The stock pooling recipe (`experiments/release_serving/stock_vllm.py`) plus:
FP8 per-channel projections through vLLM's online quantization
(`gleipnir.serving.h100_server.FP8_TARGETS`, on the GEMM `FP8_KERNEL` picks), the
lean GDN prefill host path (`gleipnir.serving.h100_worker.H100Worker`),
Gigatoken tokenization, CUDA graphs to 4,096 (4B) / 2,048 (27B) tokens and
32,768-token chunks, with BF16 FA3 attention. Measured in
`experiments/serving/h100_serving`; the release image serves it on an H100
(`experiments/release_serving/serve.py`).

Callers pass the stock command, so the recipe stays defined in one place.
"""

from __future__ import annotations

import json
from pathlib import Path

# GPUs the stack was measured on (`nvidia-smi` names).
VALIDATED_GPUS = ("NVIDIA H100 80GB HBM3",)
WORKER = "gleipnir.serving.h100_worker.H100Worker"
CHUNK_TOKENS = 32768
NATIVE_POSITIONS = 262144
YARN_FACTOR = 4
YARN_POSITIONS = NATIVE_POSITIONS * YARN_FACTOR
# CUDA graphs: the release's 4B sizes up to this many tokens.
GRAPH_CAPS = {"4b": 4096, "27b": 2048}
# vLLM 0.31 profiles graph memory with a scratch cache of
# min(max_num_seqs, largest capture size) blocks. A 27B block spans all 64
# layers' GDN state, so 2,048-wide capture without a request cap ran out of
# memory on 80 GB (fast02, 2026-12-08). 128 is the evaluation client's
# concurrency; outputs are unaffected.
MAX_NUM_SEQS = {"27b": 128}
# FP8 GEMM per model (`h100_server --fp8-kernel`). CUTLASS races on the 27B's
# MLP gate_up shape, so the 27B runs torch's rowwise kernel; the 4B never
# drifted on CUTLASS, which serves it 8% faster (user, 2026-12-11;
# docs/findings/serving/h100_fp8_warm_start_race.md).
FP8_KERNEL = {"4b": "cutlass", "27b": "torch"}


def graph_sizes(model: str, sizes: tuple[int, ...]) -> list[int]:
    return [n for n in sizes if n <= GRAPH_CAPS[model]]


def fast_command(model: str, stock: list[str], sizes: list[int]) -> list[str]:
    """``stock``: the stock command with the serving interpreter first."""
    from gleipnir.serving.h100_server import FP8_TARGETS, KERNEL_FLAG

    requests = (
        ["--max-num-seqs", str(MAX_NUM_SEQS[model])] if model in MAX_NUM_SEQS else []
    )
    compilation = {
        "cudagraph_capture_sizes": sizes,
        "pass_config": {"fuse_norm_quant": True, "fuse_act_quant": True},
    }
    return [
        stock[0],
        "-m",
        "gleipnir.serving.h100_server",
        *stock[1:],
        "--max-num-batched-tokens",
        str(CHUNK_TOKENS),
        *requests,
        "--compilation-config",
        json.dumps(compilation),
        "--worker-cls",
        WORKER,
        "--quantization",
        "online",
        "--quantization-config",
        json.dumps({"targets": FP8_TARGETS}),
        KERNEL_FLAG,
        FP8_KERNEL[model],
    ]


def yarn_command(command: list[str], model_path: Path) -> list[str]:
    """Qwen's static YaRN x4 over the native 262,144 positions (1,048,576).

    Only RoPE changes; `--max-model-len` is left to the caller. The
    checkpoint's own RoPE parameters (mRoPE sections, partial rotary) are kept
    and extended, and vLLM 0.31 wants the scaled limit as
    `max_position_embeddings`, as in `experiments/b200_context_million`.
    """
    text = json.loads((model_path / "config.json").read_text())["text_config"]
    rope = dict(text["rope_parameters"])
    if rope.get("rope_type") != "default" or (
        text["max_position_embeddings"] != NATIVE_POSITIONS
    ):
        raise ValueError("checkpoint RoPE contract changed")
    rope.update(
        rope_type="yarn",
        factor=float(YARN_FACTOR),
        original_max_position_embeddings=NATIVE_POSITIONS,
    )
    command = command.copy()
    index = command.index("--hf-overrides") + 1
    overrides = json.loads(command[index])
    overrides["text_config"].update(
        rope_parameters=rope, max_position_embeddings=YARN_POSITIONS
    )
    command[index] = json.dumps(overrides)
    return command


def receipt_problems(model: str, h100: dict, tokenizer: dict) -> tuple[int, list[str]]:
    """FP8 projection count and what the stack's load receipts show missing."""
    from gleipnir.serving.h100_server import FP8_KERNELS

    expected = FP8_KERNELS[FP8_KERNEL[model]]

    methods = h100.get("projection_methods", {})
    fp8 = sum(n for k, n in methods.items() if k.endswith("Fp8PtpcOnlineLinearMethod"))
    kernels = h100.get("fp8_kernels", {})
    gates = sum(n for k, n in methods.items() if ":in_proj_ba:" in k)
    problems = [
        message
        for failed, message in (
            (h100.get("lean_gdn_calls") != 1, "lean GDN path never ran"),
            (not h100.get("fresh_branch_seen"), "fresh GDN branch never ran"),
            (tokenizer.get("native", 0) < 1, "Gigatoken never tokenized"),
            (fp8 != sum(methods.values()) - gates, "a large projection is not FP8"),
            (
                fp8 > 0 and kernels != {expected: fp8},
                f"FP8 projections not all on {expected}: {kernels}",
            ),
        )
        if failed
    ]
    return fp8, problems

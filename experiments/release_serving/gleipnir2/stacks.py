"""What the version 2 image runs on each GPU: patches, settings and weights.

Hopper GPUs (H100, H200) serve block-FP8 weights with the stack of
docs/findings/serving/gleipnir2_h100_serving.md; Blackwell GPUs (B200, B300)
serve NVFP4 experts and FP8 projections with the one of
experiments/serving/qwen4_latency/adopted_stack.json. Both edit some of the same
vLLM files, so the image holds a patched vLLM for each (``vllm_trees.py``).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LATENCY = HERE.parents[1] / "serving" / "qwen4_latency"
# CUDA graphs save up to a third of the time of prompts under about 8K tokens;
# longer ones gain nothing on an H100. A prompt is padded up to the next size; none
# is below 256, which every evaluated prompt reaches and each size adds to the startup.
GRAPH_TOKENS = [
    256, *range(320, 513, 64), *range(640, 1025, 128), *range(1280, 8193, 256)
]  # fmt: skip


@dataclass(frozen=True)
class Stack:
    name: str
    gpus: tuple[str, ...]
    weights: str  # what weights_format() calls the checkpoint it needs
    patches: tuple[str, ...]  # names in qwen4_latency/patches.py
    graphs: dict[str, Any]
    args: tuple[str, ...]
    host_table_gib: int  # host memory the n-gram table takes
    environment: dict[str, str] = field(default_factory=dict)


HOPPER = Stack(
    name="hopper",
    gpus=("H100", "H200"),
    weights="fp8",
    patches=(
        "gated_norm_strided_gate",
        "qsa_grouped_hopper",
        "trim_last_layer_defer_residual",
        "hc_hopper",
        "qsa_threshold_select",
        "qwen4_fast_tokenize",
    ),
    graphs={
        "prefill_cudagraph_capture_token_sizes": GRAPH_TOKENS,
        "max_prefill_cudagraph_capture_tokens": GRAPH_TOKENS[-1],
    },
    args=(
        "--moe-backend", "deep_gemm",
        # The n-gram table stays in host memory (19 GiB), which leaves the GPU room
        # for about twice as many cached tokens.
        "--engram-config", '{"cpu_offload": true}',
    ),
    host_table_gib=19,
    environment={"GLEIPNIR_HC": "fp8up"},
)  # fmt: skip

# The adopted patches of the B300, without the three that
# gleipnir.serving.long_prompts replaces for both stacks (hash_packed_tokens,
# pack_ids_once_check, pack_ids_once_send).
BLACKWELL = Stack(
    name="blackwell",
    gpus=("B200", "B300"),
    weights="nvfp4",
    patches=(
        "gated_norm_strided_gate",
        "trim_qsa_rows",
        "qsa_direct_late",
        "qsa_fp8_query_gate_view",
        "qwen4_fast_tokenize",
        "cutedsl_fold_shared",
        "defer_residual",
        "hc_fp8",
        "nvfp4_from_mix",
        "qsa_fused_select",
        "share_checkpoint_metadata",
        "lazy_conv_tables_0_36",
        "lazy_conv_tables_fallback",
        "engine_direct_io",
        "output_event_spin",
        "late_sampler_writes",
        "triton_short_launch",
        "gdn_cp_from_2048",
    ),
    graphs=json.loads((LATENCY / "graphs_32k_fine.json").read_text()),
    args=(
        "--moe-backend", "flashinfer_cutedsl",
        # As adopted: 180 GB and more leave room for the table (NVFP4, 11 GiB).
        "--engram-config", '{"cpu_offload": false}',
    ),
    host_table_gib=0,
    environment={
        "GLEIPNIR_QSA_KERNEL": "lean",
        "GLEIPNIR_EXPERT_FP8": str(HERE / "blackwell_expert_ranges.json"),
        "GLEIPNIR_EXPERT_FINALIZE": "1",
        "GLEIPNIR_HC_FP4": "1",
        "GLEIPNIR_SHARED_SCALES": str(HERE / "blackwell_shared_scales.json"),
        "VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS": "trtllm_batch_decode_mla",
        # About a B300's speed on long prompts (102K at 1M tokens, 188K at 10K).
        "GLEIPNIR_SCHEDULER_SPEED": "150000",
    },
)  # fmt: skip
STACKS = (HOPPER, BLACKWELL)


def stack_for(gpu: str) -> Stack | None:
    """The stack for a GPU's name as nvidia-smi prints it. Whole words only: a
    GH200 or GB200 is another machine (Arm host)."""
    words = set(re.findall(r"\w+", gpu.upper()))
    return next((s for s in STACKS if words & set(s.gpus)), None)


def weights_format(config: dict[str, Any]) -> str:
    """``fp8``, ``nvfp4`` or ``unknown``, from a checkpoint's config.json."""
    text = config.get("text_config") or {}
    found = config.get("quantization_config") or text.get("quantization_config") or {}
    if "dense_projections" in found.get("config_groups", {}):  # and the experts
        return "nvfp4"
    return "fp8" if "modules_to_not_convert" in found else "unknown"

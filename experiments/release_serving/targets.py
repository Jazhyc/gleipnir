"""Release targets: one validated optimized-serving configuration per model.

Each target replays the server command recorded by the run that produced the
model's published optimized scores, on the same merged-checkpoint path (it is
part of the compiler-cache key), and is validated against that run's rows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Served context. The recorded runs used 32,768; that limit with native RoPE
# replays them unchanged. CONTEXT_LIMIT is the checkpoints' native RoPE range;
# YARN_CONTEXT is Qwen's static YaRN x4 over it, the image's default since 1.3,
# which both MXFP8 envelope receipts cover.
RECORDED_CONTEXT = 32768
CONTEXT_LIMIT = 262144
YARN_CONTEXT = 4 * CONTEXT_LIMIT

# 4B CUDA graph sizes (image 1.0). vLLM pads a step to the next size.
# - Up to 256: vLLM's defaults, which the recorded command already captured.
# - 257 to 768: every multiple of 32 and the size one below it. Below 768
#   rows the scores depend on whether the row count is a multiple of 32, so
#   these sizes keep each padded step on its side of that switch and every
#   score at one request at a time is bit-identical to the recorded command.
# - Above: the 27B sizes to 2,048 (1,535 keeps the FP4 producer of 1,281 to
#   1,535 rows) and four sizes to 4,096.
# Measured in experiments/serving/serving_concurrency (fast_g4096e). The switch at
# multiples of 32 was observed on this software stack only: repeat the
# bit-identity check at concurrency 1 on every rebuild.
GRAPH_SIZES_4B = (
    *(1, 2, 4),
    *range(8, 257, 8),
    *(n for k in range(9, 25) for n in (32 * k - 1, 32 * k)),
    *(896, 1024, 1280, 1535, 1536, 1792, 2048, 2560, 3072, 3584, 4096),
)


@dataclass(frozen=True)
class LongContext:
    """The hash-bound MXFP8 envelope receipt that permits contexts beyond 32K.

    ``receipt_env`` names the worker environment variable that carries the
    receipt (4B ``LongContextWorker`` lineage); otherwise the receipt is bound
    under ``additional_key`` in ``--additional-config`` (27B ``QuantFullWorker``).
    """

    receipt: str
    receipt_sha256: str
    worker: tuple[str, str] | None = None
    sources: tuple[str, ...] = ()
    receipt_env: str | None = None
    additional_key: str | None = None


@dataclass(frozen=True)
class Target:
    key: str
    version: str
    adapter_repo: str
    merged_repo: str
    # Recorded optimized server receipt and merged-checkpoint identity.
    server_receipt: str
    merged_artifact: str
    # How the campaign built its environment: the 4B used the selected
    # optimized default; the 27B used the BF16 launch environment.
    launch: str
    # (workload, recorded optimized rows, recorded macro pAUROC@20) per split.
    validation: dict[str, tuple[str, str, float]]
    # How the target raises the MXFP8 length bound beyond the recorded 32K.
    long_context: LongContext
    # Opt-in prefix caching: served worker -> its prefix-cached twin, whose
    # mixin masks the flag during the production audit. Empty: flags only.
    prefix_workers: dict[str, str] = field(default_factory=dict)
    # CUDA graph capture sizes that the image adds to the recorded command.
    # Empty: the recorded command already sets its sizes (27B, up to 2,048).
    graph_sizes: tuple[int, ...] = ()

    @property
    def merged_path(self) -> Path:
        import json

        return Path(
            json.loads((ROOT / self.merged_artifact).read_text())["destination"]
        )


TARGETS = {
    "4b": Target(
        key="4b",
        version="v0.4",
        adapter_repo="Jazhyc/Gleipnir-4B-LoRA",
        merged_repo="Jazhyc/Gleipnir-4B-BF16",
        server_receipt="results/qad-v02-optimized01/server.json",
        merged_artifact="results/qad-v02-optimized01/merged_artifact.json",
        launch="optimized",
        validation={
            "id": (
                "results/b200_optimized_id/id02/workload.json",
                "results/qad-v02-optimized01/evaluation/id.jsonl",
                0.9117,
            ),
            "ood": (
                "data/teacher-disagreement-strict-ood01/workload.jsonl",
                "results/qad-v02-optimized01/evaluation/ood.jsonl",
                0.7703,
            ),
        },
        # FastGatedTrimWorker is FastGdnWorker with LongContextWorker, which
        # raises the bound after validating the 1M envelope receipt.
        long_context=LongContext(
            receipt="results/b200_context_million/million01/native.json",
            receipt_sha256="c4f77178894708d3050ad4f70b3d225d47b96a936914725a2c4d8fc94ba2573b",
            worker=(
                "gleipnir.serving.stack.workers.gdn_fast.FastGdnWorker",
                "gleipnir.serving.stack.workers.gdn_fast.FastGatedTrimWorker",
            ),
            sources=(
                "src/gleipnir/serving/stack/workers/long_context.py",
                "src/gleipnir/serving/stack/long_context_envelope.py",
            ),
            receipt_env="GLEIPNIR_LONG_CONTEXT_VALIDATION",
        ),
        prefix_workers={
            "gleipnir.serving.stack.workers.gdn_fast.FastGdnWorker": (
                "gleipnir.serving.stack.workers.prefix_cache.PrefixCachedFastGdnWorker"
            ),
            "gleipnir.serving.stack.workers.gdn_fast.FastGatedTrimWorker": (
                "gleipnir.serving.stack.workers.prefix_cache.PrefixReplayWorker"
            ),
        },
        graph_sizes=GRAPH_SIZES_4B,
    ),
    "27b": Target(
        key="27b",
        version="v0.2",
        adapter_repo="Jazhyc/Gleipnir-27B-LoRA",
        merged_repo="Jazhyc/Gleipnir-27B-BF16",
        server_receipt="results/optimized_gap/opt27b_teacher_eu01/server.json",
        merged_artifact="results/qwen38-27b-s0-01/merged_artifact.json",
        launch="bf16_launch",
        validation={
            "id": (
                "data/optimized_gap/teacher_id_workload.jsonl",
                "results/optimized_gap/opt27b_teacher_id_eu01/id.jsonl",
                0.9444,
            ),
            "ood": (
                "data/optimized_gap/teacher_ood_workload.jsonl",
                "results/optimized_gap/opt27b_teacher_eu01/ood.jsonl",
                0.9508,
            ),
        },
        # QuantFullWorker raises the bound itself when this receipt is bound.
        long_context=LongContext(
            receipt="results/qwen38_27b_serving/mxfp8_envelope01.json",
            receipt_sha256="4a6bc4b2eea3d13308d7f03faf995f009ef281e2dde8e63ee1e068d0dbf1c2c9",
            additional_key="mxfp8_long_context",
        ),
    ),
}

# Align-mode prefix caching (docs/decisions/serving/prefix_cached_serving.md): opt-in
# only; cached scores drift from uncached by up to about 0.15.
PREFIX_CACHE_FLAGS = ["--enable-prefix-caching", "--mamba-cache-mode", "align"]
PREFIX_WORKER_SOURCE = "src/gleipnir/serving/stack/workers/prefix_cache.py"

# Diagnostic sources whose bytes differ between the two recorded stacks. The
# 4B restores its archived bytes at launch (``restore_diagnostic_sources``);
# the 27B was validated with the repository versions, saved at build time.
SHARED_DIAGNOSTIC_SOURCES = [
    "experiments/b200_attention_gdn_serving/fp4_gemm_tune.py",
    "experiments/b200_attention_gdn_serving/attention_fp4_canary.py",
    "experiments/b200_attention_gdn_serving/fp4_fusion_canary.py",
    "experiments/b200_attention_gdn_serving/fp4_prepare_canary.py",
]

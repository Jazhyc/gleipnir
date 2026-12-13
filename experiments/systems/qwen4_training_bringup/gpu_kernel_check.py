"""GPU kernel check on a tiny Qwen 4, before the real model is loaded.

With the real FLA and causal-conv1d kernels (through the Qwen 4 GDN slots) it
checks, per length set:

- packed logits against each sequence run alone;
- the GPU kernels against the per-segment references of ``cpu_reference``;
- that a loss on the last sequence leaves the other sequences' input gradients
  exactly zero.

Lengths straddle the convolution width, the 64-token GDN chunks and the
sparse-attention budget (16 for the tiny default, 2,048 as in Qwen 4).

    python -m experiments.systems.qwen4_training_bringup.gpu_kernel_check \
        --output results/qwen4_training_bringup/gpu_kernel_check.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from experiments.systems.qwen4_training_bringup.cpu_reference import (
    reference_kernels,
    tiny_model,
)
from gleipnir.training.backends import qwen4
from gleipnir.training.packing import forward_packed_monitoring_logits

CASES = [
    {"lengths": (70, 5, 41), "indexer_budget": 16},
    {"lengths": (1, 3, 63, 65, 127, 129), "indexer_budget": 16},
    {"lengths": (2047, 2049, 37), "indexer_budget": 2048},
]
# Real GDN head dims: the Triton kernels need at least 16, the tiny default is 8.
GPU_OVERRIDES = {
    "hidden_size": 64,
    "head_dim": 64,
    "linear_key_head_dim": 128,
    "linear_value_head_dim": 128,
}
# FP32 gates (Triton may use TF32 dot products); BF16 differences are recorded,
# not gated.
FP32_RELATIVE_TOLERANCE = 1e-2
STUDENT = {
    "training": {
        "experts_implementation": "grouped_mm",
        "adaptive_microbatching": {"max_padded_tokens": 16384},
    }
}


def _relative(actual: torch.Tensor, reference: torch.Tensor) -> float:
    error = torch.linalg.vector_norm((actual - reference).float())
    return float(error / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12))


def _separate(model, ids, lengths) -> torch.Tensor:
    logits, start = [], 0
    for length in lengths:
        window = ids[:, start : start + length]
        logits.append(model(input_ids=window, logits_to_keep=1).logits[0])
        start += length
    return torch.cat(logits)


def run_case(case: dict, dtype: torch.dtype) -> dict:
    lengths = case["lengths"]
    model = tiny_model(0, indexer_budget=case["indexer_budget"], **GPU_OVERRIDES).to(
        "cuda", dtype
    )
    model.set_experts_implementation("grouped_mm")
    # Only input gradients are checked. Frozen weights, as in training, also
    # avoid weight-gradient GEMMs that cuBLASLt refuses without split-K: one
    # output row (the width-1 shared-expert gate) over an odd token count.
    model.requires_grad_(False)
    slots = qwen4.expose_gated_delta_kernels(model)
    qwen4.install_packed_dilated_convolution()
    kernel = next(
        m.chunk_gated_delta_rule
        for m in model.modules()
        if hasattr(m, "chunk_gated_delta_rule")
    )
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1024, (1, sum(lengths)), generator=generator).cuda()
    with torch.no_grad():
        packed, _ = forward_packed_monitoring_logits(model, ids, lengths)
        separate = _separate(model, ids, lengths)
        with reference_kernels():
            reference, _ = forward_packed_monitoring_logits(model, ids, lengths)
    embeds = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    logits, _ = forward_packed_monitoring_logits(
        model, ids, lengths, inputs_embeds=embeds
    )
    logits[-1].float().logsumexp(-1).backward()
    others = embeds.grad[0, : sum(lengths[:-1])]
    own = embeds.grad[0, sum(lengths[:-1]) :]
    result = {
        "lengths": list(lengths),
        "indexer_budget": case["indexer_budget"],
        "dtype": str(dtype),
        "gated_delta_slots": slots,
        "slot_kernel": f"{kernel.__module__}.{kernel.__name__}",
        "finite": bool(
            torch.isfinite(packed).all() and torch.isfinite(embeds.grad).all()
        ),
        "packed_vs_separate_relative": _relative(packed, separate),
        "packed_vs_separate_max_abs": float((packed - separate).abs().max()),
        "kernels_vs_reference_relative": _relative(packed, reference),
        "cross_sequence_input_grad_max_abs": float(others.abs().max()),
        "own_sequence_input_grad_max_abs": float(own.abs().max()),
    }
    gated = dtype == torch.float32
    result["passed"] = (
        result["finite"]
        and result["slot_kernel"].startswith("fla.ops.")
        and result["cross_sequence_input_grad_max_abs"] == 0.0
        and result["own_sequence_input_grad_max_abs"] > 0.0
        and (
            not gated
            or max(
                result["packed_vs_separate_relative"],
                result["kernels_vs_reference_relative"],
            )
            <= FP32_RELATIVE_TOLERANCE
        )
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    import causal_conv1d
    import fla

    versions = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "fla": fla.__version__,
        "causal_conv1d": causal_conv1d.__version__,
        **qwen4.require_versions(),
    }
    results = []
    with qwen4.packing_runtime(STUDENT):
        for case in CASES:
            for dtype in (torch.float32, torch.bfloat16):
                results.append(run_case(case, dtype))
                print(json.dumps(results[-1]), flush=True)
    report = {
        "versions": versions,
        "fp32_relative_tolerance": FP32_RELATIVE_TOLERANCE,
        "cases": results,
        "passed": all(r["passed"] for r in results),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"gpu_kernel_check passed={report['passed']}", flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

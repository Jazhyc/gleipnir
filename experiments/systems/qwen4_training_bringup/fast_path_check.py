"""GPU check of the two Qwen 4 fast paths before they train the real model.

- ``tilelang_qsa``: ART's TileLang sparse attention against Transformers'
  masked SDPA, on a tiny Qwen 4 with the real attention geometry (16 query
  heads, 2 KV heads, head dim 256). Both run in BF16 and are scored against the
  same model in FP32; a loss on the last sequence must leave the other
  sequences' input gradients exactly zero.
- ``activations`` expert LoRA against PEFT's weight delta, on the tiny model's
  experts with a BF16 base and FP32 adapters (as in training), scored against
  an FP32 copy.
- Speed at real size: one QSA call (16,384 packed tokens, budget 2,048, the
  selection captured from the tiny model) and one real-size expert block
  (256 experts, 2,048 hidden, 512 intermediate, top 8, rank 8), forward and
  backward.

    python -m experiments.systems.qwen4_training_bringup.fast_path_check \
        --output results/qwen4_training_bringup/fast_path_check.json
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

from experiments.systems.qwen4_training_bringup.cpu_reference import tiny_model
from experiments.systems.qwen4_training_bringup.gpu_kernel_check import GPU_OVERRIDES
from gleipnir.training.backends import qwen4
from gleipnir.training.packing import forward_packed_monitoring_logits

ATTENTION_OVERRIDES = {
    **GPU_OVERRIDES,
    "num_attention_heads": 16,
    "num_key_value_heads": 2,
    "head_dim": 256,
    # Qwen 4's indexer: the rotary part of a 256-dim head (64) must fit it.
    "indexer_head_dim": 128,
}
QSA_CASES = [
    {"lengths": (1, 3), "indexer_budget": 16},
    {"lengths": (70, 5, 41), "indexer_budget": 16},
    {"lengths": (1, 3, 63, 65, 127, 129), "indexer_budget": 16},
    {"lengths": (2047, 2049, 37), "indexer_budget": 2048},
]
REAL_EXPERTS = {
    "hidden_size": 2048,
    "moe_intermediate_size": 512,
    "num_experts": 256,
    "num_experts_per_tok": 8,
}
EXPERT_RANK = 8
TIMED_TOKENS = 16384
# QSA is timed at the packs training builds: the first was the only shape
# timed before the GPU arms ran; single rows up to the longest training input
# (29,349 tokens) are where dense masked attention costs most.
QSA_TIMED_LENGTHS = ((8192, 4096, 4096), (16384,), (29349,))
MAX_PACKED_TOKENS = 32768
# A fast path may be at most this much further from FP32 than the path it
# replaces, plus an absolute floor for near-exact cases.
ERROR_RATIO = 1.5
ERROR_FLOOR = 1e-3


def _relative(actual: torch.Tensor, reference: torch.Tensor) -> float:
    error = torch.linalg.vector_norm((actual - reference).float())
    return float(error / torch.linalg.vector_norm(reference.float()).clamp_min(1e-12))


def _student(**training: Any) -> dict:
    return {
        "training": {
            "experts_implementation": "grouped_mm",
            "adaptive_microbatching": {"max_padded_tokens": MAX_PACKED_TOKENS},
            **training,
        }
    }


def _no_worse(fast: float, baseline: float) -> bool:
    return fast <= ERROR_RATIO * baseline + ERROR_FLOOR


def _timed(step: Callable[[], Any], repeats: int = 5) -> tuple[float, float]:
    """Median seconds of ``step`` after one warm-up, and its peak memory in GiB."""
    step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    seconds = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        step()
        torch.cuda.synchronize()
        seconds.append(time.perf_counter() - start)
    peak = (torch.cuda.max_memory_allocated() - base) / 2**30
    return sorted(seconds)[len(seconds) // 2], peak


def _packed_pass(
    model, ids, lengths, backend: str
) -> tuple[torch.Tensor, torch.Tensor]:
    embeds = model.get_input_embeddings()(ids).detach().requires_grad_(True)
    with qwen4.packing_runtime(_student(qsa_attention_backend=backend)):
        logits, _ = forward_packed_monitoring_logits(
            model, ids, lengths, inputs_embeds=embeds
        )
        logits[-1].float().logsumexp(-1).backward()
    return logits.detach().float(), embeds.grad.float()


def qsa_case(case: dict) -> dict:
    lengths = case["lengths"]
    reference_model = tiny_model(
        0, indexer_budget=case["indexer_budget"], **ATTENTION_OVERRIDES
    ).to("cuda")
    reference_model.set_experts_implementation("grouped_mm")
    reference_model.requires_grad_(False)
    model = copy.deepcopy(reference_model).to(torch.bfloat16)
    for candidate in (reference_model, model):
        qwen4.expose_gated_delta_kernels(candidate)
    qwen4.install_packed_dilated_convolution()
    generator = torch.Generator().manual_seed(1)
    ids = torch.randint(0, 1024, (1, sum(lengths)), generator=generator).cuda()
    fp32_logits, fp32_grad = _packed_pass(reference_model, ids, lengths, "sdpa")
    sdpa_logits, sdpa_grad = _packed_pass(model, ids, lengths, "sdpa")
    tile_logits, tile_grad = _packed_pass(model, ids, lengths, "tilelang_qsa")
    split = sum(lengths[:-1])
    result = {
        **case,
        "lengths": list(lengths),
        "finite": bool(
            torch.isfinite(tile_logits).all() and torch.isfinite(tile_grad).all()
        ),
        "sdpa_logits_vs_fp32": _relative(sdpa_logits, fp32_logits),
        "tilelang_logits_vs_fp32": _relative(tile_logits, fp32_logits),
        "sdpa_grad_vs_fp32": _relative(sdpa_grad, fp32_grad),
        "tilelang_grad_vs_fp32": _relative(tile_grad, fp32_grad),
        "tilelang_vs_sdpa_logits": _relative(tile_logits, sdpa_logits),
        "cross_sequence_input_grad_max_abs": float(tile_grad[0, :split].abs().max())
        if split
        else 0.0,
        "own_sequence_input_grad_max_abs": float(tile_grad[0, split:].abs().max()),
    }
    result["passed"] = (
        result["finite"]
        and result["cross_sequence_input_grad_max_abs"] == 0.0
        and result["own_sequence_input_grad_max_abs"] > 0.0
        and _no_worse(result["tilelang_logits_vs_fp32"], result["sdpa_logits_vs_fp32"])
        and _no_worse(result["tilelang_grad_vs_fp32"], result["sdpa_grad_vs_fp32"])
    )
    return result


def _capture_qsa_call(lengths: tuple[int, ...]) -> dict:
    """The first QSA call of a tiny model's packed forward over ``lengths``."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    model = tiny_model(0, indexer_budget=2048, **ATTENTION_OVERRIDES).to(
        "cuda", torch.bfloat16
    )
    model.set_experts_implementation("grouped_mm")
    qwen4.expose_gated_delta_kernels(model)
    qwen4.install_packed_dilated_convolution()
    ids = torch.randint(0, 1024, (1, sum(lengths)), device="cuda")
    captured: dict = {}
    with torch.no_grad(), qwen4.packing_runtime(_student(qsa_attention_backend="sdpa")):
        installed = ALL_ATTENTION_FUNCTIONS["sdpa"]

        def capture(module, query, key, value, attention_mask, **kwargs):
            if not captured and kwargs.get("indices") is not None:
                captured.update(
                    module=module,
                    query=query.clone(),
                    key=key.clone(),
                    value=value.clone(),
                    indices=kwargs["indices"].clone(),
                    scaling=kwargs["scaling"],
                )
            return installed(module, query, key, value, attention_mask, **kwargs)

        ALL_ATTENTION_FUNCTIONS.register("sdpa", capture)
        try:
            forward_packed_monitoring_logits(model, ids, lengths)
        finally:
            ALL_ATTENTION_FUNCTIONS.register("sdpa", installed)
    captured["lengths"] = list(lengths)
    return captured


def qsa_speed(lengths: tuple[int, ...]) -> dict:
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.masking_utils import build_attention_mask_from_topk

    from gleipnir.kernels.tilelang_qsa import qsa_sparse_gqa

    call = _capture_qsa_call(lengths)
    module, indices, scaling = call["module"], call["indices"], call["scaling"]
    generator = torch.Generator(device="cuda").manual_seed(2)
    shapes = {name: call[name].shape for name in ("query", "key", "value")}
    inputs = {
        name: torch.randn(
            shape, device="cuda", generator=generator, dtype=torch.bfloat16
        )
        for name, shape in shapes.items()
    }
    grad_output = torch.randn(
        (1, shapes["query"][2], shapes["query"][1], shapes["query"][3]),
        device="cuda",
        generator=generator,
        dtype=torch.bfloat16,
    )

    def build_mask() -> torch.Tensor:
        return build_attention_mask_from_topk(
            module.config,
            topk_indices=indices,
            query_states=inputs["query"],
            kv_length=inputs["key"].shape[-2],
        )

    prebuilt: list[torch.Tensor] = []

    def run(backend: str) -> tuple[torch.Tensor, ...]:
        q, k, v = (
            inputs[n].detach().requires_grad_(True) for n in ("query", "key", "value")
        )
        if backend in ("sdpa", "sdpa_prebuilt_mask"):
            mask = prebuilt[0] if backend == "sdpa_prebuilt_mask" else build_mask()
            output, _ = sdpa_attention_forward(module, q, k, v, mask, scaling=scaling)
        else:
            output = qsa_sparse_gqa(
                q.transpose(1, 2).contiguous(),
                k.transpose(1, 2).contiguous(),
                v.transpose(1, 2).contiguous(),
                indices,
                scale=scaling,
            )
        output.backward(grad_output)
        return output.detach(), q.grad, k.grad, v.grad

    sdpa = run("sdpa")
    tilelang = run("tilelang_qsa")
    sdpa_seconds, sdpa_peak = _timed(lambda: run("sdpa"))
    tile_seconds, tile_peak = _timed(lambda: run("tilelang_qsa"))
    mask_seconds, mask_peak = _timed(build_mask)
    prebuilt.append(build_mask())
    kernel_seconds, _ = _timed(lambda: run("sdpa_prebuilt_mask"))
    prebuilt.clear()
    valid = (indices >= 0).sum(-1).float()
    return {
        "tokens": sum(lengths),
        "lengths": call["lengths"],
        "mask_build_seconds": mask_seconds,
        "mask_build_peak_gib": mask_peak,
        "sdpa_prebuilt_mask_seconds": kernel_seconds,
        "selected_per_query_mean": float(valid.mean()),
        "selected_per_query_max": int(valid.max()),
        "sdpa_mask_seconds": sdpa_seconds,
        "tilelang_seconds": tile_seconds,
        "speedup": sdpa_seconds / tile_seconds,
        "sdpa_peak_gib": sdpa_peak,
        "tilelang_peak_gib": tile_peak,
        "tilelang_vs_sdpa_relative": {
            name: _relative(a, b)
            for name, a, b in zip(
                ("output", "dq", "dk", "dv"), tilelang, sdpa, strict=True
            )
        },
    }


def _expert_container(config: Any, seed: int) -> torch.nn.Module:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    torch.manual_seed(seed)
    container = torch.nn.Module()
    container.mlp = torch.nn.Module()
    container.mlp.experts = module.Qwen4MoeTextExperts(config)
    for parameter in container.mlp.experts.parameters():
        torch.nn.init.normal_(parameter, std=0.02)
    return container


def _adapted(container: torch.nn.Module, rank: int) -> Any:
    from peft import LoraConfig, get_peft_model

    model = get_peft_model(
        container,
        LoraConfig(
            r=rank,
            lora_alpha=2 * rank,
            lora_dropout=0.0,
            target_modules=[],
            target_parameters=["mlp.experts.gate_up_proj", "mlp.experts.down_proj"],
        ),
    )
    generator = torch.Generator().manual_seed(5)
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            with torch.no_grad():
                values = torch.randn(parameter.shape, generator=generator)
                parameter.copy_(values * (0.02 if "lora_A" in name else 0.002))
    return model


def _expert_config(**dims: Any) -> Any:
    from transformers.models.qwen4_moe.configuration_qwen4_moe import Qwen4MoeTextConfig

    config = Qwen4MoeTextConfig(hidden_act="silu", **dims)
    config._experts_implementation = "grouped_mm"
    return config


def _expert_pass(model, hidden, index, weights) -> tuple[torch.Tensor, dict]:
    model.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        output = model.base_model.model.mlp.experts(hidden, index, weights)
    output.float().square().mean().backward()
    grads = {
        name: parameter.grad.float()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }
    return output.detach().float(), grads


def _routing(config: Any, tokens: int, seed: int) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    hidden = torch.randn(
        tokens, config.hidden_size, device="cuda", generator=generator
    ).to(torch.bfloat16)
    logits = torch.randn(tokens, config.num_experts, device="cuda", generator=generator)
    weights, index = logits.softmax(-1).topk(config.num_experts_per_tok, dim=-1)
    return hidden, index, weights.to(torch.bfloat16)


def expert_parity() -> dict:
    config = _expert_config(
        hidden_size=64, moe_intermediate_size=32, num_experts=8, num_experts_per_tok=2
    )
    hidden, index, weights = _routing(config, 333, 3)
    reference = _adapted(_expert_container(config, 0).cuda(), EXPERT_RANK)
    model = copy.deepcopy(reference)
    model.base_model.model.mlp.experts.base_layer.base_layer.to(torch.bfloat16)
    reference_out, reference_grads = _expert_pass(
        reference, hidden.float(), index, weights.float()
    )
    delta_out, delta_grads = _expert_pass(model, hidden, index, weights)
    assert qwen4.install_activation_expert_lora(model) == 1
    act_out, act_grads = _expert_pass(model, hidden, index, weights)
    result = {
        "weight_delta_output_vs_fp32": _relative(delta_out, reference_out),
        "activations_output_vs_fp32": _relative(act_out, reference_out),
        "weight_delta_grad_vs_fp32_max": max(
            _relative(delta_grads[n], g) for n, g in reference_grads.items()
        ),
        "activations_grad_vs_fp32_max": max(
            _relative(act_grads[n], g) for n, g in reference_grads.items()
        ),
        "lora_output_share": _relative(
            reference_out,
            reference.base_model.model.mlp.experts.base_layer.base_layer(
                hidden.float(), index, weights.float()
            ).detach(),
        ),
    }
    result["finite"] = bool(
        torch.isfinite(act_out).all()
        and all(torch.isfinite(g).all() for g in act_grads.values())
    )
    result["passed"] = (
        result["finite"]
        and _no_worse(
            result["activations_output_vs_fp32"], result["weight_delta_output_vs_fp32"]
        )
        and _no_worse(
            result["activations_grad_vs_fp32_max"],
            result["weight_delta_grad_vs_fp32_max"],
        )
    )
    return result


def expert_speed() -> dict:
    config = _expert_config(**REAL_EXPERTS)
    hidden, index, weights = _routing(config, TIMED_TOKENS, 4)
    model = _adapted(
        _expert_container(config, 0).to("cuda", torch.bfloat16), EXPERT_RANK
    )
    for name, parameter in model.named_parameters():
        if "lora_" in name:
            parameter.data = parameter.data.float()
    delta_seconds, delta_peak = _timed(
        lambda: _expert_pass(model, hidden, index, weights)
    )
    qwen4.install_activation_expert_lora(model)
    act_seconds, act_peak = _timed(lambda: _expert_pass(model, hidden, index, weights))
    return {
        **REAL_EXPERTS,
        "rank": EXPERT_RANK,
        "tokens": TIMED_TOKENS,
        "weight_delta_seconds": delta_seconds,
        "activations_seconds": act_seconds,
        "speedup": delta_seconds / act_seconds,
        "weight_delta_peak_gib": delta_peak,
        "activations_peak_gib": act_peak,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from gleipnir.kernels import tilelang_qsa

    report: dict = {
        "versions": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(),
            "device": torch.cuda.get_device_name(),
            "tilelang": getattr(tilelang_qsa.tilelang, "__version__", None),
            "tilelang_qsa": tilelang_qsa.PROVENANCE,
            **qwen4.require_versions(),
        },
        "error_ratio": ERROR_RATIO,
        "error_floor": ERROR_FLOOR,
        "qsa_cases": [],
    }
    for case in QSA_CASES:
        report["qsa_cases"].append(qsa_case(case))
        print(json.dumps(report["qsa_cases"][-1]), flush=True)
    report["expert_parity"] = expert_parity()
    print(json.dumps(report["expert_parity"]), flush=True)
    report["qsa_speed"] = [qsa_speed(lengths) for lengths in QSA_TIMED_LENGTHS]
    print(json.dumps(report["qsa_speed"]), flush=True)
    report["expert_speed"] = expert_speed()
    print(json.dumps(report["expert_speed"]), flush=True)
    report["passed"] = (
        all(c["passed"] for c in report["qsa_cases"])
        and (report["expert_parity"]["passed"])
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(f"fast_path_check passed={report['passed']}", flush=True)
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()

"""Calibrate static NVFP4 activation scales for the dense projections (Gated
DeltaNet input/output, attention QKV/O) as training calibrated the experts'
(`calibrate_nvfp4_experts`): one eager pass over calibration prompts, the
observed ``max |x|`` per projection input, times 4 headroom rounded up to a
power of two. Calibration prompts are the longest of the 96 synthetic agent
trajectories (not an evaluation set). ``--shared`` calibrates the shared
expert's FC2 input instead, for ``shared_fold.py``; ``--experts`` every expert's
output, for ``expert_fp8.py`` (needs the ``*_fold_shared`` patches applied).

    python -m experiments.serving.qwen4_latency.calibrate_projections \\
        --model /root/merged/nvfp4-lr5e-5-s2-fp4experts --output scales.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
from functools import partial
from pathlib import Path

HEADROOM = 4.0
TARGETS = (
    "linear_attn.in_proj_qkvz",
    "linear_attn.out_proj",
    "self_attn.qkv_proj",
    "self_attn.o_proj",
)
SHARED_TARGETS = ("mlp.shared_expert.down_proj",)


def fixed_amax(observed: float) -> float:
    """Training's rule: ``2 ** ceil(log2(observed * headroom))``."""
    return 2.0 ** math.ceil(math.log2(max(observed, 1e-30) * HEADROOM))


def _install(model, targets=TARGETS):  # runs inside the engine
    import torch

    count = 0
    for name, module in model.named_modules():
        if name.endswith(targets) and ".mtp." not in f".{name}":

            def hook(mod, args):
                x = args[0]
                peak = x.detach().abs().amax().float()
                mod._gleipnir_amax = torch.maximum(mod._gleipnir_amax, peak)

            module._gleipnir_amax = torch.zeros((), device="cuda")
            module.register_forward_pre_hook(hook)
            count += 1
    return count


def _collect(model):  # runs inside the engine
    return {
        name: float(module._gleipnir_amax)
        for name, module in model.named_modules()
        if hasattr(module, "_gleipnir_amax")
    }


def _observe_experts(model):  # runs inside the engine, before the first call
    from experiments.serving.qwen4_latency import expert_fp8

    expert_fp8.observed = {}
    expert_fp8.install()


def _collect_experts(model):  # runs inside the engine
    from experiments.serving.qwen4_latency import expert_fp8

    found, expert_fp8.observed = expert_fp8.observed, None
    return {name: float(peak) for name, peak in found.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prompts", type=int, default=8)
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--experts", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")

    from vllm import LLM, SamplingParams

    from experiments.evaluation.qwen4_ood.agent_bench import agent_rows
    from experiments.evaluation.qwen4_ood.interface import load_reference_tokenizer

    tokenizer = load_reference_tokenizer(args.model)
    rows = sorted(agent_rows(tokenizer), key=lambda r: -len(r["prompt"]))
    prompts = [r["prompt"] for r in rows[: args.prompts]]
    llm = LLM(
        model=str(args.model),
        tokenizer=str(args.model),
        trust_remote_code=True,
        dtype="bfloat16",
        language_model_only=True,
        gpu_memory_utilization=0.9,
        max_model_len=32768,
        max_num_seqs=1,
        max_num_batched_tokens=32768,
        enable_prefix_caching=False,
        enforce_eager=True,
        kv_cache_dtype="nvfp4",
        attention_config={"indexer_kv_dtype": "fp8"},
        engram_config={"cpu_offload": False},
        # The backend whose expert outputs are observed (shared_fold needs it).
        **({"moe_backend": "flashinfer_cutedsl"} if args.experts else {}),
    )
    targets, expected = (SHARED_TARGETS, 40) if args.shared else (TARGETS, 80)
    if args.experts:
        hooked = expected = 40
        llm.apply_model(_observe_experts)
    else:
        hooked = llm.apply_model(partial(_install, targets=targets))[0]
    llm.generate(
        [{"prompt_token_ids": ids} for ids in prompts],
        SamplingParams(max_tokens=1, temperature=0.0),
        use_tqdm=False,
    )
    observed = llm.apply_model(_collect_experts if args.experts else _collect)[0]
    if len(observed) != hooked or hooked != expected or min(observed.values()) <= 0:
        raise RuntimeError(f"hooked {hooked} projections, observed {observed}")
    report = {
        "model": str(args.model),
        "prompts": [r["id"] for r in rows[: args.prompts]],
        "prompt_tokens": sum(len(p) for p in prompts),
        "headroom": HEADROOM,
        "observed": observed,
        "amax": {k: fixed_amax(v) for k, v in observed.items()},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: report[k] for k in ("prompt_tokens", "headroom")}))


if __name__ == "__main__":
    main()

"""Apply or revert the latency patches to the pinned vLLM (0.35.0rc1.dev879).

Each patch edits one installed file whose stock SHA-256 is audited, keeps a
``.stock`` copy beside it, and inserts a call into
``experiments.serving.qwen4_latency.kernels`` (so the repository must be on
``PYTHONPATH``, as for the canonical block selection).

    python -m experiments.serving.qwen4_latency.patches apply [NAME ...]
    python -m experiments.serving.qwen4_latency.patches revert [NAME ...]
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

PATCHES = {
    # The gated norm's input guard copied the strided gate every GDN layer.
    "gated_norm_strided_gate": {
        "file": "model_executor/layers/layernorm.py",
        "stock_sha256": "4665111402aa69bb0cf1152ab6b4c2225d985c62a3f72316c0fc4d67e2ad7154",  # noqa: E501
        "anchor": (
            "    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (\n"  # noqa: E501
            "        rmsnorm_fn,\n"
            "    )\n"
            "\n"
            "    return rmsnorm_fn(\n"
        ),
        "insert_before": (
            "    from experiments.serving.qwen4_latency.kernels import gated_norm_grouped\n"  # noqa: E501
            "\n"
            "    done = gated_norm_grouped(\n"
            "        x, z, weight, eps, group_size, norm_before_gate, activation\n"
            "    )\n"
            "    if done is not None:\n"
            "        return done\n"
        ),
    },
}

# vLLM calls FlashInfer's CuTe DSL NVFP4 MoE with its default atomic fused
# finalize, so repeated scores differ; ask for the deterministic two-stage one.
PATCHES["cutedsl_deterministic_finalize"] = {
    "file": "model_executor/layers/fused_moe/experts/flashinfer_cutedsl_moe.py",
    "stock_sha256": "1099280e510b4eaff067c95a151ca0d7d071aaa64194cea47d0293e8069dc520",  # noqa: E501
    "anchor": "            moe_output=output,\n",
    "replace": (
        "            moe_output=output,\n            use_fused_finalize=False,\n"
    ),
}

# FlashInfer QSA prefill groups GROUP_SIZE query rows per route; vLLM tuned 8
# on another model. Grouping changes accumulation order, so not bit-exact.
for _group in (4, 16):
    PATCHES[f"qsa_group_{_group}"] = {
        "file": "models/qwen4_exp/nvidia/ops/qsa_flashinfer.py",
        "stock_sha256": "2eaf1b04870b9b6283b40617e9b23b7904968cb48839bf4bfdb1ab778baf15e1",  # noqa: E501
        "anchor": "GROUP_SIZE = 8\n",
        "replace": f"GROUP_SIZE = {_group}\n",
    }

# vLLM runs FlashInfer's context-parallel GDN prefill from 8,192 tokens; on a
# B300 it costs less per token than the chunked path well below that.
for _tokens in (2048, 4096):
    PATCHES[f"gdn_cp_from_{_tokens}"] = {
        "file": "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
        "stock_sha256": "59eb5bc9e66507cc7495844eeb2ebfce4a08da119545c2d6ed3e54adc2b6b55f",  # noqa: E501
        "anchor": "_FI_GDN_PREFILL_CP_MIN_TOKENS = 8192\n",
        "replace": f"_FI_GDN_PREFILL_CP_MIN_TOKENS = {_tokens}\n",
    }


def patched(source: str, patch: dict) -> str:
    if source.count(patch["anchor"]) != 1:
        raise ValueError(f"{patch['file']}: anchor differs from the audited build")
    if "replace" in patch:
        return source.replace(patch["anchor"], patch["replace"])
    return source.replace(patch["anchor"], patch["insert_before"] + patch["anchor"])


def main() -> None:
    mode, names = sys.argv[1], sys.argv[2:] or list(PATCHES)
    root = Path(importlib.util.find_spec("vllm").origin).parent
    for name in names:
        patch = PATCHES[name]
        path = root / patch["file"]
        stock = path.with_name(path.name + ".stock")
        original = (stock if stock.is_file() else path).read_bytes()
        if hashlib.sha256(original).hexdigest() != patch["stock_sha256"]:
            raise ValueError(f"{patch['file']} is not the audited file")
        if mode == "revert":
            path.write_bytes(original)
            print(f"{name}: stock restored")
        elif mode == "apply":
            stock.write_bytes(original)
            path.write_text(patched(original.decode(), patch))
            print(f"{name}: applied {hashlib.sha256(path.read_bytes()).hexdigest()}")
        else:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

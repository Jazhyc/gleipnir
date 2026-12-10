"""Hopper serving worker for stock `vllm serve`: lean GDN host path + receipt.

Pass `--worker-cls gleipnir.serving.h100_worker.H100Worker`. After the stock
load it installs the lean GDN prefill host path (`gleipnir.serving.gdn_fast`,
unchanged FlashInfer kernels) on every linear-attention layer, counting the
layers from the served config. Whether a step's prefills all start from zero
state is read from a flag the GDN metadata builder sets from CPU tensors, so
it works with vLLM's V2 model runner, which keeps no per-step batch on the
runner. It writes a receipt to
`GLEIPNIR_H100_RECEIPT`: the GDN prefill backend, the quantization method of
every large projection, the GEMM kernel of each FP8 one, and whether the lean
path has run.

The FP8 recipe (`gleipnir.serving.h100_server.FP8_TARGETS`) is applied by
vLLM's own online quantization; this worker only records its coverage.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any

from vllm.v1.worker.gpu_worker import Worker

KINDS = {
    "attention": re.compile(r"\.self_attn\.(qkv_proj|o_proj)$"),
    "mlp": re.compile(r"\.mlp\.(gate_up_proj|down_proj)$"),
    "gdn": re.compile(r"\.linear_attn\.(in_proj_qkvz|in_proj_ba|out_proj)$"),
}


FRESH = "gleipnir_prefills_fresh"


def projection_kind(name: str) -> str | None:
    for kind, pattern in KINDS.items():
        if pattern.search(name):
            return f"{kind}:{name.rsplit('.', 1)[-1]}"
    return None


def prefills_fresh(common: Any, metadata: Any) -> bool:
    """Whether no prefill row in this step has GDN state from an earlier chunk.

    Uses only CPU tensors. A row's sequence length is at least its query
    length and at most `seq_lens_cpu_upper_bound`, so an upper bound no larger
    than the query length proves the row starts from zero state. An unknown or
    loose bound answers False, which selects the general (always exact) branch.
    """
    upper = getattr(common, "seq_lens_cpu_upper_bound", None)
    if upper is None or metadata.num_prefills == 0 or metadata.num_spec_decodes:
        return False
    start = metadata.num_decodes
    stop = start + metadata.num_prefills
    query = common.query_start_loc_cpu.diff()
    return bool((upper[start:stop] <= query[start:stop]).all())


def install_fresh_flag() -> None:
    """Tag every GDN metadata object with `prefills_fresh` when it is built."""
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder

    if getattr(GDNAttentionMetadataBuilder, "_gleipnir_fresh_flag", False):
        return
    original = GDNAttentionMetadataBuilder.build

    def build(self, common_prefix_len, common_attn_metadata, *args, **kwargs):
        metadata = original(
            self, common_prefix_len, common_attn_metadata, *args, **kwargs
        )
        setattr(metadata, FRESH, prefills_fresh(common_attn_metadata, metadata))
        return metadata

    GDNAttentionMetadataBuilder.build = build
    GDNAttentionMetadataBuilder._gleipnir_fresh_flag = True


class H100Worker(Worker):
    def load_model(self, *, load_dummy_weights: bool = False) -> None:
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            QwenGatedDeltaNetAttention,
        )

        from gleipnir.serving import gdn_fast

        super().load_model(load_dummy_weights=load_dummy_weights)
        model = self.model_runner.get_model()
        text = self.vllm_config.model_config.hf_text_config
        layers = [
            m for m in model.modules() if isinstance(m, QwenGatedDeltaNetAttention)
        ]
        expected = sum(kind == "linear_attention" for kind in text.layer_types)
        if not layers or len(layers) != expected:
            raise ValueError(f"lean GDN path expects {expected} GDN layers")
        backends = {m.gdn_prefill_backend for m in layers}
        if backends != {"flashinfer"}:
            raise ValueError(f"lean GDN path needs FlashInfer GDN, got {backends}")
        from vllm.forward_context import get_forward_context

        install_fresh_flag()
        prefix = layers[0].prefix

        def fresh(num_prefills: int) -> bool:
            # gdn_fast asks once per step; every GDN layer shares the metadata.
            metadata = get_forward_context().attn_metadata
            if isinstance(metadata, dict):
                metadata = metadata.get(prefix)
            result = bool(getattr(metadata, FRESH, False))
            if result and not self.h100_receipt["fresh_branch_seen"]:
                self.h100_receipt["fresh_branch_seen"] = True
                self._write_receipt()
            return result

        gdn_fast.install(layers, fresh)
        methods = Counter()
        kernels = Counter()
        for name, module in model.named_modules():
            kind = projection_kind(name)
            if kind is not None:
                methods[f"{kind}:{type(module.quant_method).__name__}"] += 1
                linear = getattr(module.quant_method, "fp8_linear", None)
                if linear is not None:
                    kernels[type(linear).__name__] += 1
        self.h100_receipt = {
            "worker_pid": os.getpid(),
            "gdn_layers": len(layers),
            "gdn_prefill_backend": "flashinfer",
            "projection_methods": dict(sorted(methods.items())),
            "fp8_kernels": dict(sorted(kernels.items())),
            "lean_gdn_calls": 0,
            "fresh_branch_seen": False,
        }
        self._write_receipt()
        original = gdn_fast.fast_core

        def counted(*args, **kwargs):
            if self.h100_receipt["lean_gdn_calls"] == 0:
                self.h100_receipt["lean_gdn_calls"] = 1
                self._write_receipt()
            return original(*args, **kwargs)

        gdn_fast.fast_core = counted

    def _write_receipt(self) -> None:
        path = os.environ.get("GLEIPNIR_H100_RECEIPT")
        if not path:
            return
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(self.h100_receipt, indent=2) + "\n")
        temporary.replace(target)

"""Hopper serving worker for stock `vllm serve`: lean GDN host path + receipt.

Pass `--worker-cls gleipnir.serving.h100_worker.H100Worker`. After the stock
load it installs the lean GDN prefill host path (`gleipnir.serving.gdn_fast`,
unchanged FlashInfer kernels) on every linear-attention layer, counting the
layers from the served config, and writes a receipt to
`GLEIPNIR_H100_RECEIPT`: the GDN prefill backend, the quantization method of
every large projection, and whether the lean path has run.

The FP8 recipe (`gleipnir.serving.h100_server.FP8_TARGETS`) is applied by
vLLM's own online quantization; this worker only records its coverage.
"""

from __future__ import annotations

import json
import os
import re
from collections import Counter
from pathlib import Path

from vllm.v1.worker.gpu_worker import Worker

KINDS = {
    "attention": re.compile(r"\.self_attn\.(qkv_proj|o_proj)$"),
    "mlp": re.compile(r"\.mlp\.(gate_up_proj|down_proj)$"),
    "gdn": re.compile(r"\.linear_attn\.(in_proj_qkvz|in_proj_ba|out_proj)$"),
}


def projection_kind(name: str) -> str | None:
    for kind, pattern in KINDS.items():
        if pattern.search(name):
            return f"{kind}:{name.rsplit('.', 1)[-1]}"
    return None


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
        runner = self.model_runner

        def fresh(num_prefills: int) -> bool:
            batch = runner.input_batch
            count = batch.num_reqs
            return (
                count == num_prefills
                and not batch.num_computed_tokens_cpu[:count].any()
            )

        gdn_fast.install(layers, fresh)
        methods = Counter()
        for name, module in model.named_modules():
            kind = projection_kind(name)
            if kind is not None:
                methods[f"{kind}:{type(module.quant_method).__name__}"] += 1
        self.h100_receipt = {
            "worker_pid": os.getpid(),
            "gdn_layers": len(layers),
            "gdn_prefill_backend": "flashinfer",
            "projection_methods": dict(sorted(methods.items())),
            "lean_gdn_calls": 0,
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

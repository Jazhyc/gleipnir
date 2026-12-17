"""Accuracy of the Qwen 4 last-layer trim against an FP32 reference (GPU).

Captures the final decoder layer's inputs on real packed ID prompts (base
model, the round-4 fast kernels), then runs that layer three ways: the full
BF16 layer, the trimmed BF16 layer, and the full layer in FP32 (Transformers'
stock code, eager experts). Reports, at the decision rows, each BF16 path's
error against FP32 in the layer output and the decision logits, and how often
the router's top-8 experts and the QSA selection differ.

    python -m experiments.systems.qwen4_training_profile.trim_check
"""

from __future__ import annotations

import copy
import inspect
import json
import os
import types

import torch

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
OUTPUT = ROOT / "results/qwen4_training_profile/trim_check.json"
ID_SET = ROOT / "data/id_cot_only_evaluation/prompts.jsonl"
TRAINING = {
    "sequence_packing": True,
    "gated_delta_backend": "fla",
    "adaptive_microbatching": {"enabled": True, "max_padded_tokens": 32768},
    "experts_implementation": "grouped_mm",
    "qsa_attention_backend": "fa4_qblock",
    "hyper_connections": "fused",
    "qsa_indexer": "fused",
    "residual_stream_dtype": "model_dtype",
    "gated_norm": "compiled",
    "rms_norm": "compiled",
    "router": "quack",
    "ple": "compiled",
    "moe_combine": "compiled",
    "expert_gemm": "quack",
}


def packs(tokenizer) -> dict[str, list[list[int]]]:
    from gleipnir.training.backends.qwen4_tokenizer import DECISION_PREFIX

    rows = [json.loads(line) for line in ID_SET.read_text().splitlines() if line]
    ids = [tokenizer.direct_prompt_ids(str(r["prompt"]), DECISION_PREFIX) for r in rows]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    short, total = [], 0
    for i in order:
        if total + len(ids[i]) > 16384 or len(short) == 12:
            break
        short.append(ids[i])
        total += len(ids[i])
    medium, total = [], 0
    for i in order[len(order) // 2 :]:
        if total + len(ids[i]) > 16384:
            break
        medium.append(ids[i])
        total += len(ids[i])
    return {"longest": [ids[order[-1]]], "short_pack": short, "medium_pack": medium}


def main() -> None:
    os.environ.setdefault("FLA_DISABLE_BACKEND_DISPATCH", "1")
    os.environ.setdefault("USE_HUB_KERNELS", "0")
    from transformers import AutoModelForCausalLM

    from experiments.training.gleipnir2_first_round.run import snapshot
    from gleipnir.training.backends import qwen4
    from gleipnir.training.backends.qwen4_tokenizer import Qwen4PromptTokenizer
    from gleipnir.training.backends.qwen4_trim import (
        _decoder_layers,
        trimmed_layer_forward,
    )
    from gleipnir.training.packing import _HOST_CUTS, PackedSequenceLayout

    tokenizer = Qwen4PromptTokenizer.from_snapshot(snapshot())
    model = AutoModelForCausalLM.from_pretrained(
        snapshot(), dtype=torch.bfloat16, attn_implementation="sdpa", device_map="cuda"
    ).eval()
    qwen4.configure_loaded_model(model, TRAINING)
    layers = _decoder_layers(model)
    layer = layers[-1]
    mixer = next(
        m.hyper_connection_mixer
        for m in model.modules()
        if hasattr(m, "hyper_connection_mixer")
    )
    head = model.get_output_embeddings()
    student = {"training": TRAINING}
    captured: dict = {}

    def capture(module, args, kwargs):
        captured["args"], captured["kwargs"] = args, dict(kwargs)

    def routes(store):
        return layer.mlp.gate.register_forward_hook(
            lambda m, a, out: store.__setitem__("router", out[2].detach())
        )

    mixer32 = copy.deepcopy(mixer).float()
    head32 = head.weight[[15, 16]].float()

    def logits(stream):
        with torch.autocast("cuda", enabled=False):
            return mixer32(stream.float()) @ head32.T

    report = {}
    for name, ids in packs(tokenizer).items():
        layout = PackedSequenceLayout(tuple(len(x) for x in ids))
        tensor = torch.tensor([[t for x in ids for t in x]], device="cuda")
        kwargs = layout.kernel_kwargs("cuda")
        positions = layout.decision_positions("cuda")
        handle = layer.register_forward_pre_hook(capture, with_kwargs=True)
        results = {}
        with torch.no_grad(), qwen4.packing_runtime(student):
            token = _HOST_CUTS.set((kwargs["cu_seq_lens_q"], layout.offsets))
            try:
                model(input_ids=tensor, logits_to_keep=positions, **kwargs)
                handle.remove()
                args, call = captured["args"], captured["kwargs"]
                for path in ("full", "trimmed"):
                    store = {}
                    hook = routes(store)
                    if path == "full":
                        out = layer(*args, **call)
                        router = store["router"].view(1, -1, 8)[:, positions]
                    else:
                        out = trimmed_layer_forward(layer, *args, **call)
                        router = store["router"].view(1, -1, 8)[:, : len(ids)]
                    hook.remove()
                    results[path] = (out[:, positions].float(), router[0])
            finally:
                _HOST_CUTS.reset(token)
        # FP32 reference: Transformers' stock layer outside the runtime.
        reference = copy.deepcopy(layer).float()
        experts = reference.mlp.experts
        # The class forward is wrapped by the experts-implementation dispatch;
        # the unwrapped one is the eager loop.
        experts.forward = types.MethodType(
            inspect.unwrap(type(experts).forward), experts
        )
        store = {}
        hook = reference.mlp.gate.register_forward_hook(
            lambda m, a, out, store=store: store.__setitem__("router", out[2].detach())
        )
        hidden = args[0].float()
        call32 = dict(call)
        call32["position_embeddings"] = tuple(
            x.float() for x in call["position_embeddings"]
        )
        with torch.no_grad():
            out32 = reference(hidden, **call32)[:, positions].float()
        hook.remove()
        router32 = store["router"].view(1, -1, 8)[0, positions]
        del reference
        torch.cuda.empty_cache()
        ref_logits = logits(out32)
        entry = {"tokens": layout.total_tokens, "sequences": len(ids)}
        for path, (out, router) in results.items():
            path_logits = logits(out)
            entry[path] = {
                "output_relative_l2_vs_fp32": float(
                    (out - out32).norm() / out32.norm()
                ),
                "decision_logit_max_abs_vs_fp32": float(
                    (path_logits - ref_logits).abs().max()
                ),
                "margin_max_abs_vs_fp32": float(
                    (
                        (path_logits[..., 1] - path_logits[..., 0])
                        - (ref_logits[..., 1] - ref_logits[..., 0])
                    )
                    .abs()
                    .max()
                ),
                "router_rows_differing_from_fp32": int(
                    sum(
                        set(a.tolist()) != set(b.tolist())
                        for a, b in zip(router, router32, strict=True)
                    )
                ),
            }
        full, trimmed = results["full"][0], results["trimmed"][0]
        entry["trimmed_vs_full_output_relative_l2"] = float(
            (trimmed - full).norm() / full.norm()
        )
        report[name] = entry
        print(name, json.dumps(entry), flush=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()

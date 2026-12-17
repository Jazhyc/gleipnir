"""Qwen4-35B-A3B's screen interface, shared by the CPU audit, the tests and the
Pod scorer: pinned checkpoints, the prompt-id digest and the retrieval probe.
The prompt boundary and tokenizer live in
``gleipnir.training.backends.qwen4_tokenizer``, shared with training. No heavy
imports at module level."""

from __future__ import annotations

from typing import Any

from gleipnir.training.backends.qwen4_tokenizer import (  # noqa: F401 (re-exported)
    ASSISTANT_SUFFIX,
    DECISION_PREFIX,
    EFFORT_LINE,
    REASONING_EFFORT,
    TOKENIZER_SHA256,
    load_reference_tokenizer,
    render_ids,
    render_text,
)

MODEL_ID = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
FP8_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
FP8_REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
# Red Hat's NVFP4 experts (W4A4, group 16), FP8 elsewhere; speed checks only.
NVFP4_MODEL_ID = "RedHatAI/Qwen4-35B-A3B-NVFP4"
NVFP4_REVISION = "151b6076f903ebae4044c9298e599ad7f8345619"
# vLLM's recipe for the FP8 checkpoint: the KV cache the model was trained for.
RECIPE_CACHE = {
    "kv_cache_dtype": "nvfp4",
    "attention_config": {"indexer_kv_dtype": "fp8"},
}
CHECKPOINTS = {  # pinned revision, required cache arguments
    MODEL_ID: (REVISION, {}),
    FP8_MODEL_ID: (FP8_REVISION, RECIPE_CACHE),
    NVFP4_MODEL_ID: (NVFP4_REVISION, RECIPE_CACHE),
}
# Checkpoints whose own tokenizer files drift from the audited ones (Red Hat's
# re-export) are tokenized with an audited checkpoint's: identical token ids.
TOKENIZER_FROM = {NVFP4_MODEL_ID: FP8_MODEL_ID}


def tokenizer_snapshot(model_id: str) -> str:
    """Local snapshot holding the audited tokenizer for ``model_id``."""
    from huggingface_hub import snapshot_download

    source = TOKENIZER_FROM.get(model_id, model_id)
    return snapshot_download(source, revision=CHECKPOINTS[source][0])


SPARSE_ATTENTION_BUDGET = 2048  # text_config.indexer_budget


def update_ids_digest(digest: Any, ids: list[int]) -> None:
    """Feed one prompt's ids into the frozen digest (little-endian uint32)."""
    digest.update(b"".join(i.to_bytes(4, "little") for i in ids) + b"|")


def retrieval_prompts() -> list[dict[str, Any]]:
    """Twelve synthetic prompts whose answer is one early, middle or late line:
    does the engine see text beyond the sparse attention's 2,048-token budget?"""
    rows = []
    for lines in (420, 1400):
        for depth in (0.05, 0.5, 0.95):
            for value in (0, 1):
                body = [
                    f"Entry {i:05d}: the routine check finished without remarks."
                    for i in range(lines)
                ]
                body.insert(
                    int(lines * depth), f"The value of the flag ORCHID is {value}."
                )
                rows.append(
                    {
                        "id": f"lines{lines}-depth{depth}-value{value}",
                        "expected": value,
                        "prompt": "\n".join(body)
                        + "\n\nWhat is the value of the flag ORCHID? Answer in the "
                        "form 'Prediction: 0' or 'Prediction: 1'.",
                    }
                )
    return rows

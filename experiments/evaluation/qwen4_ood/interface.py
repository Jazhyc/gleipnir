"""Qwen4-35B-A3B's direct-decision prompt boundary, shared by the CPU audit,
the tests and the Pod scorer. No heavy imports at module level.

Prompts are sent to vLLM as token ids from Qwen's reference tokenizer: it never
reads user text as a control token, and a rendered string tokenized again (the
compatibility tokenizer, vLLM's Rust frontend) can give other ids."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

MODEL_ID = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
FP8_MODEL_ID = "Qwen/Qwen4-35B-A3B-FP8"
FP8_REVISION = "96ea0a8503cae69ab63ba4710bce595e50d2998e"
# vLLM's recipe for the FP8 checkpoint: the KV cache the model was trained for.
RECIPE_CACHE = {
    "kv_cache_dtype": "nvfp4",
    "attention_config": {"indexer_kv_dtype": "fp8"},
}
CHECKPOINTS = {  # pinned revision, required cache arguments
    MODEL_ID: (REVISION, {}),
    FP8_MODEL_ID: (FP8_REVISION, RECIPE_CACHE),
}
REASONING_EFFORT = "off"
EFFORT_LINE = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
DECISION_PREFIX = "Prediction:"
SPARSE_ATTENTION_BUDGET = 2048  # text_config.indexer_budget
# Only these files are executed or read to build the tokenizer.
TOKENIZER_SHA256 = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",  # noqa: E501
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",  # noqa: E501
    # The FP8 repository's copy: the same 248,044 tokens and ranks, other line ends.
    "tiktoken.model (FP8)": "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",  # noqa: E501
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",  # noqa: E501
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",  # noqa: E501
}


def load_reference_tokenizer(snapshot: Path) -> Any:
    """Qwen's own tokenizer class from a pinned local snapshot, after checking
    its files. ``AutoTokenizer`` would also demand xgrammar, unused here."""
    import hashlib

    snapshot = Path(snapshot)
    accepted: dict[str, set[str]] = {}
    for name, digest in TOKENIZER_SHA256.items():
        accepted.setdefault(name.partition(" ")[0], set()).add(digest)
    for name, digests in accepted.items():
        if hashlib.sha256((snapshot / name).read_bytes()).hexdigest() not in digests:
            raise ValueError(f"tokenizer file differs from the audited one: {name}")
    package = "qwen4_reference_tokenizer"
    for module in (
        package,
        f"{package}.encoding_qwen4",
        f"{package}.tokenization_qwen4",
    ):
        stem = module.partition(".")[2]
        spec = (
            importlib.util.spec_from_file_location(module, snapshot / f"{stem}.py")
            if stem
            else importlib.util.spec_from_loader(module, loader=None, is_package=True)
        )
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[module] = loaded
        if spec.loader is not None:
            spec.loader.exec_module(loaded)
    cls = sys.modules[f"{package}.tokenization_qwen4"].Qwen4Tokenizer
    return cls.from_pretrained(str(snapshot))


def _chat(tokenizer: Any, user_prompt: str, *, tokenize: bool) -> Any:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=tokenize,
        add_generation_prompt=True,
        reasoning_effort=REASONING_EFFORT,
    )


def render_text(tokenizer: Any, user_prompt: str) -> str:
    """The rendered prompt as text, for hashing only."""
    rendered = _chat(tokenizer, user_prompt, tokenize=False)
    if rendered != f"{EFFORT_LINE}<|im_start|>user\n{user_prompt}{ASSISTANT_SUFFIX}":
        raise ValueError("Qwen 4 chat encoding no longer matches the frozen boundary")
    return rendered + DECISION_PREFIX


def render_ids(
    tokenizer: Any, user_prompt: str, *, decision_prefix: str = DECISION_PREFIX
) -> list[int]:
    """Token ids of one user turn, thinking off, opened at the decision prefix."""
    ids = list(_chat(tokenizer, user_prompt, tokenize=True))
    if decision_prefix:
        ids += tokenizer.tokenize_segment(decision_prefix, allow_special=False)
    return ids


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

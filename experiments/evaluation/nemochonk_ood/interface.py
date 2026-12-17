"""NemoChonk Nano's screen interface: the pinned checkpoint, Mistral's chat
encoding (mistral-common, tekken v15) opened at the decision prefix, the
prompt-id digest and the retrieval probe. Imports mistral-common lazily; it
is installed only in the Pod's runtime (setup.sh)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

MODEL_ID = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
REVISION = "9cd610c3f4de49ebdaed5ca745acee74757713d6"
FORK_COMMIT = "16916ca8d880553d3fa46e40715654c1b6d2f2c3"
REASONING_EFFORTS = ("low", "high")  # the card's lowest and default efforts
DECISION_PREFIX = "Prediction:"
SPARSE_ATTENTION_BUDGET = 2048  # params.json dsa.topk
BOS, MODEL_SETTINGS, INST_END, THINK, THINK_END = 1, 36, 4, 34, 35


def load_tokenizer(snapshot: Path) -> Any:
    from mistral_common.tokens.tokenizers.mistral import MistralTokenizer

    return MistralTokenizer.from_file(str(snapshot / "tekken.json"))


def _text_ids(tokenizer: Any, text: str) -> list[int]:
    return list(tokenizer.instruct_tokenizer.tokenizer.encode(text, False, False))


def render_ids(
    tokenizer: Any,
    user_prompt: str,
    effort: str,
    *,
    decision_prefix: str = DECISION_PREFIX,
) -> list[int]:
    """One user turn at ``effort``, an empty reasoning block, then the
    decision prefix: ``<s>[MODEL_SETTINGS]{...}[/MODEL_SETTINGS][INST]...
    [/INST][THINK][/THINK]Prediction:``."""
    from mistral_common.protocol.instruct.messages import UserMessage
    from mistral_common.protocol.instruct.request import ChatCompletionRequest

    request = ChatCompletionRequest(
        messages=[UserMessage(content=user_prompt)], reasoning_effort=effort
    )
    ids = list(tokenizer.encode_chat_completion(request).tokens)
    if ids[:2] != [BOS, MODEL_SETTINGS] or ids[-1] != INST_END:
        raise ValueError("Mistral chat encoding no longer matches the frozen boundary")
    ids += [THINK, THINK_END]
    if decision_prefix:
        ids += _text_ids(tokenizer, decision_prefix)
    return ids


def decode(tokenizer: Any, ids: list[int]) -> str:
    """Text with special tokens kept, for hashing and diagnostics."""
    from mistral_common.tokens.tokenizers.base import SpecialTokenPolicy

    return tokenizer.instruct_tokenizer.tokenizer.decode(
        ids, special_token_policy=SpecialTokenPolicy.KEEP
    )


def decision_token_ids(tokenizer: Any) -> list[int]:
    """Literal ``0`` and ``1``, each one token."""
    ids = [_text_ids(tokenizer, digit) for digit in ("0", "1")]
    if any(len(i) != 1 for i in ids):
        raise ValueError("decision digits are not single tokens")
    return [ids[0][0], ids[1][0]]


def update_ids_digest(digest: Any, ids: list[int]) -> None:
    """Feed one prompt's ids into the frozen digest (little-endian uint32)."""
    digest.update(b"".join(i.to_bytes(4, "little") for i in ids) + b"|")


def retrieval_prompts() -> list[dict[str, Any]]:
    """Twelve synthetic prompts whose answer is one early, middle or late line
    (as in the Qwen 4 screen): does the engine see beyond the 2,048-token
    sparse attention budget?"""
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

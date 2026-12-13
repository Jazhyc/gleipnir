"""Qwen 4's direct-decision prompt boundary and Qwen's reference tokenizer.

The one home of both, shared by the Qwen 4 screen
(``experiments/evaluation/qwen4_ood``) and training, so training sees the ids
that scoring sees. Prompts are token ids built from chat messages by Qwen's own
tokenizer: it never reads user text as a control token (Rogue Eval has a literal
``<|endoftext|>``), and a rendered string tokenized again (the compatibility
tokenizer, vLLM's Rust frontend) can give other ids. No heavy imports at module
level.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any

REASONING_EFFORT = "off"
EFFORT_LINE = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
DECISION_PREFIX = "Prediction:"
# Only these files are executed or read to build the tokenizer.
TOKENIZER_SHA256 = {
    "encoding_qwen4.py": "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",  # noqa: E501
    "tiktoken.model": "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",  # noqa: E501
    # The FP8 repository's copy: the same 248,044 tokens and ranks, other line ends.
    "tiktoken.model (FP8)": "8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",  # noqa: E501
    "tokenization_qwen4.py": "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",  # noqa: E501
    "tokenizer_config.json": "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",  # noqa: E501
}
TOKENIZER_FILES = tuple(dict.fromkeys(n.partition(" ")[0] for n in TOKENIZER_SHA256))
_PACKAGE = "qwen4_reference_tokenizer"


def snapshot_sha256(snapshot: Path) -> dict[str, str]:
    """Check the tokenizer files against the audited hashes before any import."""
    snapshot = Path(snapshot)
    accepted: dict[str, set[str]] = {}
    for name, digest in TOKENIZER_SHA256.items():
        accepted.setdefault(name.partition(" ")[0], set()).add(digest)
    found = {
        name: hashlib.sha256((snapshot / name).read_bytes()).hexdigest()
        for name in TOKENIZER_FILES
    }
    if drift := sorted(name for name in found if found[name] not in accepted[name]):
        raise ValueError(f"tokenizer file differs from the audited one: {drift}")
    return found


def load_reference_tokenizer(snapshot: Path) -> Any:
    """Qwen's own tokenizer class from a pinned local snapshot, after checking
    its files. ``AutoTokenizer`` would also demand xgrammar, unused here."""
    snapshot = Path(snapshot)
    snapshot_sha256(snapshot)
    for module in (
        _PACKAGE,
        f"{_PACKAGE}.encoding_qwen4",
        f"{_PACKAGE}.tokenization_qwen4",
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
    cls = sys.modules[f"{_PACKAGE}.tokenization_qwen4"].Qwen4Tokenizer
    return cls.from_pretrained(str(snapshot))


def _chat(tokenizer: Any, user_prompt: str, *, tokenize: bool) -> Any:
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_prompt}],
        tokenize=tokenize,
        add_generation_prompt=True,
        reasoning_effort=REASONING_EFFORT,
    )


def render_text(tokenizer: Any, user_prompt: str) -> str:
    """The rendered prompt as text, for hashing and the boundary check only."""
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


def download_snapshot(model: str, revision: str | None) -> Path:
    """Fetch only the audited tokenizer files of a pinned model revision.

    A local directory is used as it is; its files are hash-checked on load.
    """
    from huggingface_hub import snapshot_download

    if Path(model).is_dir():
        return Path(model)
    if not revision:
        raise ValueError("the Qwen 4 tokenizer needs a pinned model revision")
    return Path(
        snapshot_download(
            model, revision=revision, allow_patterns=list(TOKENIZER_FILES)
        )
    )


class Qwen4PromptTokenizer:
    """The narrow tokenizer interface the trainer uses, with prompts built as ids.

    ``apply_chat_template`` is refused, so no code path can render a prompt to
    text and tokenize it again; :meth:`direct_prompt_ids` replaces it.
    """

    builds_prompt_ids = True

    def __init__(self, reference: Any, files_sha256: dict[str, str] | None = None):
        self.reference = reference
        self.files_sha256 = files_sha256 or {}
        self.pad_token = reference.pad_token
        self.pad_token_id = reference.pad_token_id
        self.eos_token = reference.eos_token
        self.eos_token_id = reference.eos_token_id

    @classmethod
    def from_snapshot(cls, snapshot: Path) -> Qwen4PromptTokenizer:
        files = snapshot_sha256(snapshot)
        return cls(load_reference_tokenizer(snapshot), files)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        """Plain text, never read as control tokens (used for decision tokens)."""
        if add_special_tokens:
            raise ValueError("Qwen 4 prompt ids carry no added special tokens")
        return list(self.reference.tokenize_segment(text, allow_special=False))

    def apply_chat_template(self, *args: Any, **kwargs: Any) -> Any:
        raise ValueError("Qwen 4 prompts are built as ids: use direct_prompt_ids")

    def direct_prompt_ids(self, user_prompt: str, decision_prefix: str) -> list[int]:
        """One user turn, thinking off, opened at the decision prefix."""
        render_text(self.reference, user_prompt)
        return render_ids(self.reference, user_prompt, decision_prefix=decision_prefix)

    def save_pretrained(self, path: str | Path) -> Any:
        return self.reference.save_pretrained(str(path))

    def metadata(self) -> dict[str, Any]:
        return {
            "loader": "qwen4_reference",
            "files_sha256": dict(self.files_sha256),
            "reasoning_effort": REASONING_EFFORT,
            "prompt_construction": "chat_message_token_ids",
        }

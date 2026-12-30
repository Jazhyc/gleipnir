"""A Qwen 4 ``tokenizer.json`` for Gigatoken, checked against ``tiktoken.model``.

Qwen 4 ships its BPE vocabulary as ``tiktoken.model`` (the Qwen 3.5
vocabulary) with custom tokenizer code; Gigatoken 0.11.0 fails to load that
file (a Rust assertion), but loads Qwen 3.5's ``tokenizer.json``. This builds
the Qwen 4 equivalent from it: the same BPE model and pre-tokenizer, checked
token by token against the tiktoken ranks and split pattern; no normalizer
(Qwen 3.5's applies NFC, which Qwen 4's tokenizer does not); and Qwen 4's full
special-token table (276 slots, 243 of them reserved) in place of Qwen 3.5's
26 added tokens. ``ignore_merges`` is on: tiktoken takes a word that is in the
vocabulary whole, and 201 such words (加拿大, " szexf") can't be reached by
merges. It then checks Gigatoken against Qwen 4's tiktoken encoding
(``allowed_special="all"``, as the tokenizer's own ``encode``) on the 96
benchmark prompts, every special token, every vocabulary entry that is valid
UTF-8, and varied text: random slices, decomposed (NFD) Unicode, joined
vocabulary entries, inserted special and reserved-token literals.

    python -m experiments.serving.qwen4_latency.gigatoken_json \\
        --qwen35 <Qwen3.5-4B tokenizer.json> --model <Qwen 4 dir> --output <json>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import unicodedata
from pathlib import Path

# Qwen/Qwen3.5-4B at revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a
# (Apache-2.0), tokenizer.json.
QWEN35_REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
QWEN35_SHA256 = "5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42"


def byte_decoder() -> dict[str, int]:
    """GPT-2 byte-level alphabet: character to byte."""
    printable = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    chars = printable[:]
    extra = 0
    for byte in range(256):
        if byte not in printable:
            printable.append(byte)
            chars.append(256 + extra)
            extra += 1
    return {chr(c): b for b, c in zip(printable, chars, strict=True)}


def build(qwen35: Path, encoding) -> dict:
    raw = qwen35.read_bytes()
    if hashlib.sha256(raw).hexdigest() != QWEN35_SHA256:
        raise ValueError("Qwen 3.5 tokenizer.json differs from the pinned file")
    data = json.loads(raw)
    decode = byte_decoder()
    vocab = {
        bytes(decode[c] for c in token): rank
        for token, rank in data["model"]["vocab"].items()
    }
    if vocab != encoding._mergeable_ranks:
        raise ValueError("BPE vocabulary differs from tiktoken.model")
    split = data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    if split != encoding._pat_str:
        raise ValueError("pre-tokenizer pattern differs from Qwen 4's")
    data["normalizer"] = None
    data["model"]["ignore_merges"] = True
    data["added_tokens"] = [
        {
            "id": token_id,
            "content": content,
            "single_word": False,
            "lstrip": False,
            "rstrip": False,
            "normalized": False,
            "special": True,
        }
        for content, token_id in sorted(
            encoding._special_tokens.items(), key=lambda item: item[1]
        )
    ]
    return data


def vocabulary_texts(ranks: dict[bytes, int]) -> list[str]:
    """Every BPE vocabulary entry that is text on its own."""
    out = []
    for token in ranks:
        try:
            out.append(token.decode())
        except UnicodeDecodeError:
            continue
    return out


def texts_to_check(prompts: list[str], specials: list[str], seed: int = 0) -> list[str]:
    rng = random.Random(seed)
    out = list(prompts)
    out += [unicodedata.normalize("NFD", p) for p in prompts[:16]]
    out += [
        "café naïve Ångström é Å ﬁ ① ½ ﬀ",
        "emoji 👩‍💻🏳️‍🌈 and CJK 日本語のテキスト 한국어 \r\n\r\n\t  trailing   ",
    ]
    for _ in range(400):
        text = rng.choice(prompts)
        start = rng.randrange(len(text))
        piece = text[start : start + rng.randrange(1, 2000)]
        for _ in range(rng.randrange(4)):
            at = rng.randrange(len(piece) + 1)
            piece = piece[:at] + rng.choice(specials) + piece[at:]
        out.append(piece)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen35", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    import gigatoken

    from experiments.evaluation.qwen4_ood.agent_bench import agent_rows
    from experiments.evaluation.qwen4_ood.interface import load_reference_tokenizer

    reference = load_reference_tokenizer(args.model)
    encoding = reference.model  # Qwen 4's tiktoken.Encoding
    data = build(args.qwen35, encoding)
    args.output.write_text(json.dumps(data, ensure_ascii=False))
    fast = gigatoken.Tokenizer(str(args.output))

    def encode(text: str) -> list[int]:
        return fast.encode(text).tolist()

    rows = agent_rows(reference)
    if any(encode(r["text"]) != r["prompt"] for r in rows):
        raise ValueError("Gigatoken differs from the reference ids on a prompt")
    specials = sorted(encoding._special_tokens)
    if any(encode(s) != [encoding._special_tokens[s]] for s in specials):
        raise ValueError("Gigatoken encodes a special token differently")
    words = vocabulary_texts(encoding._mergeable_ranks)
    rng = random.Random(1)
    texts = texts_to_check([r["text"] for r in rows], specials) + words
    texts += ["".join(rng.choices(words, k=2000)) for _ in range(100)]
    bad = [t for t in texts if encode(t) != encoding.encode(t, allowed_special="all")]
    if bad:
        raise ValueError(f"Gigatoken differs from tiktoken on {len(bad)} texts")
    manifest = {
        "output_sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
        "qwen35_revision": QWEN35_REVISION,
        "qwen35_sha256": QWEN35_SHA256,
        "gigatoken": getattr(gigatoken, "__version__", None),
        "checked": {"prompts": len(rows), "specials": len(specials)}
        | {"vocabulary": len(words), "texts": len(texts)},
    }
    args.output.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, indent=1) + "\n"
    )
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()

"""Offline interface audit for Qwen4-35B-A3B on the frozen OOD prompts and the
96 agent trajectories: token counts, id digest, decision tokens and literal
control strings. Tokenizer files only; needs transformers and tiktoken."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from experiments.evaluation.qwen4_ood.interface import (
    MODEL_ID,
    REVISION,
    SPARSE_ATTENTION_BUDGET,
    load_reference_tokenizer,
    render_ids,
    render_text,
    retrieval_prompts,
    update_ids_digest,
)

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file()
)
INPUT = ROOT / "data/tool_trajectory_monitoring/teacher_ood_benchmark/prompts.jsonl"
QWEN_TOTAL, QWEN_MAX = 60_539_619, 30_382


def audit(snapshot: Path) -> dict:
    tokenizer = load_reference_tokenizer(snapshot)
    markers = [t for t in tokenizer.special_tokens if not t.startswith("<|reserved")]
    source, ids_digest, text_digest = (hashlib.sha256() for _ in range(3))
    lengths: list[tuple[int, str]] = []
    marked: dict[str, int] = {}
    with INPUT.open("rb") as handle:
        for line in handle:
            source.update(line)
            row = json.loads(line)
            ids = render_ids(tokenizer, row["prompt"])
            update_ids_digest(ids_digest, ids)
            text_digest.update(render_text(tokenizer, row["prompt"]).encode() + b"\0")
            lengths.append((len(ids), row["id"]))
            if any(marker in row["prompt"] for marker in markers):
                name = row["metadata"]["source_dataset"]
                marked[name] = marked.get(name, 0) + 1
    tokens = [n for n, _ in lengths]
    return {
        "model": MODEL_ID,
        "revision": REVISION,
        "input_sha256": source.hexdigest(),
        "rows": len(tokens),
        "token_ids_sha256": ids_digest.hexdigest(),
        "rendered_sha256": text_digest.hexdigest(),
        "total_tokens": sum(tokens),
        "max_tokens": max(tokens),
        "longest_id": max(lengths)[1],
        "qwen38": {"total_tokens": QWEN_TOTAL, "max_tokens": QWEN_MAX},
        "rows_over_sparse_attention_budget": sum(
            n > SPARSE_ATTENTION_BUDGET for n in tokens
        ),
        "decision_token_ids": [
            tokenizer.tokenize_segment(v, allow_special=False) for v in ("0", "1")
        ],
        "rows_with_literal_control_strings": marked,
        "retrieval_prompt_tokens": [
            len(render_ids(tokenizer, r["prompt"])) for r in retrieval_prompts()
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "snapshot", type=Path, help="directory with the tokenizer files"
    )
    report = audit(parser.parse_args().snapshot)
    out = ROOT / "results/qwen4_ood/interface_audit.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))

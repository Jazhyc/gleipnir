"""Build a patched vLLM package for each GPU family, next to the installed one.

    python -m experiments.release_serving.gleipnir2.vllm_trees OUTPUT

``OUTPUT/<stack>/vllm`` holds the stack's patched files and links to the installed
package for everything else. ``serve.py`` puts one of them first on ``PYTHONPATH``.
Each patch checks its stock file's SHA-256; the installed package is not changed.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import sys
from pathlib import Path

from experiments.evaluation.qwen4_ood import canonical_topk
from experiments.release_serving.gleipnir2.stacks import STACKS, Stack
from experiments.serving.qwen4_latency.patches import PATCHES, audited, patched

TOPK_FILE = "models/qwen4_exp/nvidia/ops/qsa_indexer.py"


def patched_files(stock: Path, stack: Stack) -> dict[str, str]:
    """Every file the stack changes, by its path inside the package."""
    source = (stock / TOPK_FILE).read_bytes()
    if hashlib.sha256(source).hexdigest() != canonical_topk.STOCK_SHA256:
        raise ValueError(f"{TOPK_FILE} is not the audited file")
    files = {TOPK_FILE: canonical_topk.patched_source(source.decode())}
    for name in stack.patches:
        patch = PATCHES[name]
        file = patch["file"]
        if file in files:  # a second patch would have to be combined with the first
            raise ValueError(f"{name}: another patch already changes {file}")
        source = (stock / file).read_bytes()
        if not audited(patch, hashlib.sha256(source).hexdigest()):
            raise ValueError(f"{name}: {file} is not the audited file")
        files[file] = patched(source.decode(), patch)
    for file, text in files.items():
        ast.parse(text, file)
    return files


def link_tree(stock: Path, output: Path, files: dict[str, str]) -> None:
    """``stock`` with ``files`` replaced: folders without a change are one link."""
    output.mkdir(parents=True)
    below: dict[str, dict[str, str]] = {}
    for path, text in files.items():
        first, _, rest = path.partition("/")
        if rest:
            below.setdefault(first, {})[rest] = text
        else:
            (output / first).write_text(text)
    for entry in stock.iterdir():
        if entry.name in below:
            link_tree(entry, output / entry.name, below.pop(entry.name))
        elif entry.name not in files and entry.name != "__pycache__":
            (output / entry.name).symlink_to(entry)
    if below:
        raise ValueError(f"not in {stock}: {sorted(below)}")


def main() -> None:
    output = Path(sys.argv[1])
    stock = Path(importlib.util.find_spec("vllm").origin).resolve().parent
    for stack in STACKS:
        files = patched_files(stock, stack)
        link_tree(stock, output / stack.name / "vllm", files)
        for file, text in sorted(files.items()):
            print(stack.name, hashlib.sha256(text.encode()).hexdigest(), file)


if __name__ == "__main__":
    main()

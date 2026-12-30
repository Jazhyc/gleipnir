"""Apply patches to a source tree of the pinned vLLM (no install, no GPU) and
check that every anchor, stock hash and the edited syntax hold.

    python -m experiments.serving.qwen4_latency.check_patches VLLM_ROOT [NAME ...]
"""

from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

from experiments.serving.qwen4_latency.patches import PATCHES, audited, patched


def main() -> None:
    root, names = Path(sys.argv[1]), sys.argv[2:] or list(PATCHES)
    failed = 0
    for name in names:
        patch = PATCHES[name]
        source = (root / patch["file"]).read_bytes()
        try:
            if not audited(patch, hashlib.sha256(source).hexdigest()):
                raise ValueError("not the audited file")
            ast.parse(patched(source.decode(), patch))
            print(f"{name}: ok")
        except (ValueError, SyntaxError) as error:
            failed += 1
            print(f"{name}: {error}")
    raise SystemExit(failed > 0)


if __name__ == "__main__":
    main()

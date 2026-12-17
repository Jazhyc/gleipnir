#!/usr/bin/env python3
"""Export a merged Gleipnir 2 35B checkpoint with NVFP4 routed experts.

    python -m experiments.serving.qwen4_nvfp4_experts.export \\
        --merged /root/merged/nvfp4-lr5e-5-s2 \\
        --adapter results/gleipnir2_first_round/nvfp4-lr5e-5-s2/causal_adapter \\
        --output /root/merged/nvfp4-lr5e-5-s2-fp4experts \\
        --receipt results/qwen4_nvfp4_experts/nvfp4-lr5e-5-s2/export.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from gleipnir.adapters.qwen4_nvfp4 import export
from gleipnir.repository import repo_root

ROOT = repo_root(__file__)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def git_commit() -> str | None:
    """HEAD of the checkout, or None where git is absent (synced Pods: pass
    ``GLEIPNIR_COMMIT`` there)."""
    try:
        done = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True
        )
    except FileNotFoundError:
        return None
    return done.stdout.strip() or None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--merged", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    scales = args.adapter / "nvfp4_scales.json"
    started = time.time()
    receipt = export(args.merged, args.adapter, scales, args.output)
    receipt.update(
        {
            "merged": str(args.merged),
            "merge_receipt": json.loads(
                (args.merged / "gleipnir_merge.json").read_text()
            )
            if (args.merged / "gleipnir_merge.json").exists()
            else None,
            "adapter_sha256": sha256(args.adapter / "adapter_model.safetensors"),
            "scales_sha256": sha256(scales),
            "output": str(args.output),
            "shards_sha256": {
                p.name: sha256(p) for p in sorted(args.output.glob("*.safetensors"))
            },
            "git_commit": os.environ.get("GLEIPNIR_COMMIT") or git_commit(),
            "seconds": time.time() - started,
        }
    )
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=1) + "\n")
    for i, layer in enumerate(receipt["layers"]):
        parts = []
        for name in ("gate_up_proj", "down_proj"):
            entry = layer[name]
            kept = entry.get("retention", {}).get("kept")
            parts.append(
                f"{name} err {entry['relative_error_expert0']:.3f}"
                + (f" kept {kept:.2f}" if kept is not None else "")
            )
        print(f"layer {i:2d}: " + "; ".join(parts), flush=True)


if __name__ == "__main__":
    main()

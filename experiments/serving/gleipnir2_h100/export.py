#!/usr/bin/env python3
"""Export Gleipnir 2 35B (seed 2) in Qwen's block-FP8 layout for an H100.

python -m experiments.serving.gleipnir2_h100.export --output ~/merged/s2-fp8

``--projections`` also stores the attention and GDN projections in block FP8.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
from pathlib import Path

from experiments.evaluation.qwen4_ood.interface import (
    FP8_MODEL_ID,
    FP8_REVISION,
    MODEL_ID,
    REVISION,
)
from gleipnir.adapters.qwen4_fp8 import export

ADAPTER = Path("results/gleipnir2_first_round/nvfp4-lr5e-5-s2/causal_adapter")
ADAPTER_SHA256 = "067dc98b9cb126bfe4ddf92fe212152b5108bb17a7784da2863306d2ade84994"


def main() -> None:
    from huggingface_hub import snapshot_download

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--adapter", type=Path, default=ADAPTER)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--receipt", type=Path, default=Path("results/gleipnir2_h100/export.json")
    )
    parser.add_argument("--projections", action="store_true")
    args = parser.parse_args()
    receipt = export(
        Path(snapshot_download(MODEL_ID, revision=REVISION)),
        Path(snapshot_download(FP8_MODEL_ID, revision=FP8_REVISION)),
        args.adapter,
        args.output,
        projections=args.projections,
    )
    if args.adapter == ADAPTER and receipt["adapter_sha256"] != ADAPTER_SHA256:
        raise ValueError("the adapter is not the release candidate's")
    receipt["git_commit"] = os.environ.get("GLEIPNIR_COMMIT")
    args.receipt.parent.mkdir(parents=True, exist_ok=True)
    args.receipt.write_text(json.dumps(receipt, indent=1) + "\n")
    for field in ("relative_error", "update_kept"):
        values = [record[field] for record in receipt["experts"].values()]
        print(field, "median", statistics.median(values), "min", min(values))
    if errors := [r["relative_error"] for r in receipt["projections"].values()]:
        print(f"projections {len(errors)}, relative error median",
              statistics.median(errors), "max", max(errors))  # fmt: skip
    print(f"EXPORT_DONE {receipt['seconds']:.0f}s", flush=True)


if __name__ == "__main__":
    main()

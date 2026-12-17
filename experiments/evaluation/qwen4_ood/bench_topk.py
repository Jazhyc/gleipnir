"""Time and compare the canonical block selection's two forms on the GPU.

For one prefill chunk of ``rows`` query tokens ending at each context length,
with causal visibility (row i sees ``(start + i + 1) // 4`` blocks), times the
stable sort and the threshold form and checks they choose the same blocks.

    python -m experiments.evaluation.qwen4_ood.bench_topk --output FILE
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from experiments.evaluation.qwen4_ood import canonical_topk as canon

BLOCK_TOPK = 512  # token budget 2048 / compress ratio 4
COMPRESS = 4
ROWS = 32_768  # max_num_batched_tokens of the scoring engine
CONTEXTS = (8_192, 32_768, 65_536, 131_072, 196_608)


def case(context: int, rows: int, repeats: int) -> dict:
    import torch

    rows = min(rows, context)
    start = context - rows
    width = context // COMPRESS
    generator = torch.Generator(device="cuda").manual_seed(context)
    logits = torch.randn(rows, width, device="cuda", generator=generator)
    # Coarse copies add exact ties at the k-th largest.
    logits[: rows // 4] = (logits[: rows // 4] * 4).round()
    visible = ((torch.arange(rows, device="cuda") + start + 1) // COMPRESS).to(
        torch.int32
    )
    result: dict = {"context": context, "rows": rows, "width": width}
    outs = {}
    for impl in ("sort", "threshold"):
        os.environ["GLEIPNIR_CANONICAL_TOPK"] = impl
        out = torch.empty(rows, BLOCK_TOPK, dtype=torch.int32, device="cuda")
        canon.canonical_topk(logits, visible, BLOCK_TOPK, out)  # warm-up
        begin, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        torch.cuda.synchronize()
        begin.record()
        for _ in range(repeats):
            canon.canonical_topk(logits, visible, BLOCK_TOPK, out)
        end.record()
        torch.cuda.synchronize()
        result[f"{impl}_ms"] = begin.elapsed_time(end) / repeats
        outs[impl] = out.clone()
    result["identical"] = bool(torch.equal(outs["sort"], outs["threshold"]))
    result["speedup"] = result["sort_ms"] / result["threshold_ms"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    import torch

    results = [case(c, ROWS, args.repeats) for c in CONTEXTS]
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "block_topk": BLOCK_TOPK,
        "cases": results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1) + "\n")
    for r in results:
        print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()

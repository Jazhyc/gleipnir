"""QSA block selection's top-k at long contexts: the current canonical path
(vLLM's gvr_2 top-k, then canonical_topk's Triton `settle` pass) against
FlashInfer's radix top-k with ``tie_break=SMALL`` (earliest index on ties, the
canonical rule) and ``deterministic=True``, then an ascending sort of the 512
chosen blocks with -1 padding last.

Rows are one indexer call's queries (1,024 tokens at the end of a context, so
visible blocks rise by one every four rows); widths are the blocks visible at
8K to 1M tokens. Two score kinds: fp32 Gaussians (few ties) and the same
rounded to bf16 (many ties). Each candidate must equal the canonical answer
(canonical_topk.threshold_select) exactly.

    python -m experiments.serving.qwen4_latency.bench_topk
"""

from __future__ import annotations

import json

KEEP = 512
ROWS = 1024


def main() -> None:
    import torch
    from flashinfer.topk import TopKTieBreak, top_k_ragged_transform
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer as stock

    from experiments.evaluation.qwen4_ood.canonical_topk import (
        settle_split,
        settle_ties,
        threshold_select,
    )

    stock.init_gvr2(32768)
    device = "cuda"

    def timed(fn, repeats: int = 20) -> float:
        fn()
        torch.cuda.synchronize()
        start, end = torch.cuda.Event(True), torch.cuda.Event(True)
        start.record()
        for _ in range(repeats):
            fn()
        end.record()
        torch.cuda.synchronize()
        return start.elapsed_time(end) / repeats * 1000  # µs

    results = []
    for blocks in (2048, 16384, 65536, 262144):
        width = blocks
        visible = (width - (ROWS - 1 - torch.arange(ROWS, device=device)) // 4).to(
            torch.int32
        )
        columns = torch.arange(width, device=device)
        hidden = columns >= visible[:, None].long()
        for kind in ("fp32", "bf16"):
            gen = torch.Generator(device=device).manual_seed(0)
            logits = torch.randn(ROWS, width, device=device, generator=gen)
            if kind == "bf16":
                logits = logits.to(torch.bfloat16).float()
            reference = torch.empty(ROWS, KEEP, dtype=torch.int32, device=device)
            threshold_select(
                logits.masked_fill(hidden, float("-inf")), hidden, KEEP, reference,
                columns,
            )  # fmt: skip

            current = torch.empty_like(reference)

            def run_current(out=current, logits=logits, visible=visible) -> None:
                stock._gvr2_topk(logits, visible, KEEP, out, True)
                settle_ties(logits, visible, KEEP, out)

            split = torch.empty_like(reference)

            def run_split(out=split, logits=logits, visible=visible) -> None:
                stock._gvr2_topk(logits, visible, KEEP, out, True)
                settle_split(logits, visible, KEEP, out)

            def gvr2_only(out=current, logits=logits, visible=visible) -> None:
                stock._gvr2_topk(logits, visible, KEEP, out, True)

            zeros = torch.zeros(ROWS, dtype=torch.int32, device=device)

            def run_radix(logits=logits, visible=visible, zeros=zeros) -> torch.Tensor:
                chosen = top_k_ragged_transform(
                    logits, zeros, visible, KEEP, deterministic=True,
                    tie_break=TopKTieBreak.SMALL,
                )  # fmt: skip
                # Ascending, -1 padding last.
                big = torch.iinfo(torch.int32).max
                ordered = torch.sort(chosen.masked_fill(chosen < 0, big), 1).values
                return ordered.masked_fill(ordered == big, -1)

            run_current()
            run_split()
            radix = run_radix()
            row = {
                "blocks": blocks,
                "tokens": blocks * 4,
                "scores": kind,
                "current_equal": bool(torch.equal(current, reference)),
                "radix_equal": bool(torch.equal(radix, reference)),
                "split_equal": bool(torch.equal(split, reference)),
                "current_us": timed(run_current),
                "gvr2_only_us": timed(gvr2_only),
                "radix_us": timed(run_radix),
                "split_us": timed(run_split),
            }
            results.append(row)
            print(json.dumps(row), flush=True)
            del logits, reference, current, radix, split
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()

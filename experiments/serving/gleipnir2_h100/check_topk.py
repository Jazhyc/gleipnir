#!/usr/bin/env python3
"""On the GPU: does the fast block selection equal the full stable sort?

Random scores with many ties at prefill shapes, stock top-k plus tie settling
against the sort, and the time of each."""

from __future__ import annotations

import os
import time


def main() -> None:
    import torch
    import vllm.platforms.cuda  # noqa: F401 (registers persistent_topk)

    from experiments.evaluation.qwen4_ood.canonical_topk import canonical_topk

    generator = torch.Generator("cuda").manual_seed(0)
    keep = 512
    for rows, width in ((2048, 512), (8192, 2048), (16384, 8192), (2048, 65536)):
        logits = torch.randn(rows, width, device="cuda", generator=generator)
        logits[: rows // 2] = (logits[: rows // 2] * 4).round() / 4  # ties
        visible = torch.randint(
            0, width + 1, (rows,), device="cuda", generator=generator
        ).int()
        got, seconds = {}, {}
        for mode, settle in (("sort", ""), ("stock", "triton"), ("stock", "split")):
            os.environ["GLEIPNIR_CANONICAL_TOPK"] = mode
            os.environ["GLEIPNIR_CANONICAL_SETTLE"] = settle or "split"
            name = settle or mode
            for _ in range(3):  # the first compiles
                out = torch.full((rows, keep), -7, dtype=torch.int32, device="cuda")
                torch.cuda.synchronize()
                before = time.perf_counter()
                canonical_topk(logits.clone(), visible, keep, out)
                torch.cuda.synchronize()
                seconds[name] = time.perf_counter() - before
            got[name] = out
        same = {n: bool(torch.equal(got[n], got["sort"])) for n in got}
        print(rows, width, same, {n: f"{1e3 * s:.2f} ms" for n, s in seconds.items()})
        if not all(same.values()):
            raise SystemExit("block selection differs from the sort")
    print("TOPK_OK")


if __name__ == "__main__":
    main()

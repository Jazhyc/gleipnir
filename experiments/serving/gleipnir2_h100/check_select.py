r"""``threshold_select`` against vLLM's scores, top-k and our tie settling on a
GPU: equal block ids, rows sent back to the stock path, and the time of each.

    [GLEIPNIR_SELECT_DUMP=FOLDER] python -m \
        experiments.serving.gleipnir2_h100.check_select

``topics`` keys come in runs of similar blocks, as in text; ``ties`` keys take
8 distinct values, so most rows overflow and must go back. FOLDER holds inputs
captured from the model by running it with the same variable set.
"""

from __future__ import annotations

import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch

from experiments.serving.gleipnir2_h100 import threshold_select as ours
from experiments.serving.gleipnir2_h100.check_hc import milliseconds

PAGE = 528
CASES = (  # context tokens, new rows, keys
    (32_768, 32_768, "random"),
    (65_536, 32_768, "topics"),
    (131_072, 32_768, "topics"),
    (262_144, 16_384, "topics"),
    (1_048_576, 8_192, "random"),
    (1_048_576, 8_192, "topics"),
    (262_144, 600, "topics"),
    (131_072, 1_024, "ties"),
)


def compare(q, keys, table, visible, tokens: int, label: str) -> dict:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_select_paged_prefill

    rows = q.shape[0]
    metadata = SimpleNamespace(
        num_decode_tokens=0, block_table=table, compress_ratio=4, max_seq_len=tokens
    )

    def stock(q, visible, start, out) -> None:
        n = q.shape[0]
        qsa_select_paged_prefill(
            q, keys, table, start, visible, 2048, 4, n, out, tokens
        )

    start = torch.tensor([0, rows], dtype=torch.int32, device="cuda")
    expected = torch.full((rows, 512), -7, dtype=torch.int32, device="cuda")
    got = torch.full_like(expected, -7)
    stock(q, visible, start, expected)
    again = ours.select(q, keys, metadata, visible, got, stock)
    line = {"tokens": tokens, "rows": rows, "keys": label, "again": again}
    line["equal"] = again is not None and torch.equal(expected, got)
    line["stock_ms"] = milliseconds(lambda: stock(q, visible, start, expected), 5)
    line["ours_ms"] = milliseconds(
        lambda: ours.select(q, keys, metadata, visible, got, stock), 5
    )
    return line


def synthetic(tokens: int, rows: int, kind: str) -> dict:
    g = torch.Generator("cuda").manual_seed(tokens + rows)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", generator=g)

    def pick(count, *shape):
        return torch.randint(0, count, shape, device="cuda", generator=g)

    pages = -(-tokens // 4 // PAGE)
    if kind == "random":
        keys, q = rand(pages * PAGE, 128), rand(rows, 4, 128)
    else:
        centres = rand(8 if kind == "ties" else 256, 128)
        run = 1 if kind == "ties" else 40
        topic = pick(len(centres), pages * PAGE // run + 1)
        keys = centres[topic.repeat_interleave(run)[: pages * PAGE]]
        q = 0.5 * centres[pick(len(centres), rows, 4)] + rand(rows, 4, 128)
        if kind == "topics":
            keys = keys + rand(*keys.shape)
    fp8 = torch.float8_e4m3fn
    keys = keys.view(pages, PAGE, 1, 128).to(fp8)
    table = torch.randperm(pages, device="cuda", generator=g).int()[None]
    visible = (torch.arange(tokens - rows, tokens, device="cuda") + 1).div(4).int()
    return compare((0.5 * q).to(fp8), keys, table, visible, tokens, kind)


def real(path: Path) -> dict:
    """Queries and keys of one layer on a long prompt (``dump``)."""
    saved = torch.load(path)
    q, keys, visible = (saved[k].cuda() for k in ("q", "keys", "visible"))
    table = torch.arange(len(keys), dtype=torch.int32, device="cuda")[None]
    return compare(q, keys, table, visible, saved["tokens"], path.stem)


def main() -> None:
    import vllm.platforms.cuda  # noqa: F401 (registers persistent_topk)

    os.environ["GLEIPNIR_CANONICAL_TOPK"] = "stock"
    os.environ["GLEIPNIR_CANONICAL_SETTLE"] = "split"
    ours.MIN_WIDTH = 4096
    ok = True
    folder = os.environ.get("GLEIPNIR_SELECT_DUMP")
    captured = sorted(Path(folder).glob("*.pt")) if folder else []
    runs = [partial(real, path) for path in captured]
    runs += [partial(synthetic, *arguments) for arguments in CASES]
    for run in runs:
        line = run()
        ok &= line["equal"]
        print(json.dumps(line), flush=True)
        torch.cuda.empty_cache()
    print("ALL_OK" if ok else "FAILED")
    raise SystemExit(not ok)


if __name__ == "__main__":
    main()

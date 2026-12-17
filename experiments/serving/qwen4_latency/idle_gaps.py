"""Where the GPU idles during one-request prefills, from stackless traces.

For each traced request: GPU busy time (union of kernels and copies), the
span from first to last kernel, and the idle gaps inside it. A gap counts as
host-bound when the next kernel's launch call (or its CUDA-graph launch)
returned after the GPU went idle: the GPU waited for the CPU. Each gap is
labelled by the kernel that ends it. Wall time comes from the unprofiled
timed passes (``timings.json``), so ``wall - span`` is the time outside the
kernels: request intake, scheduling, input preparation, sampling and return.

    python idle_gaps.py results/qwen4_latency/<trial>/idle
"""

from __future__ import annotations

import collections
import gzip
import json
import re
import statistics
import sys
from pathlib import Path

GPU = ("kernel", "gpu_memcpy", "gpu_memset")


def label(name: str) -> str:
    """Short kernel family name."""
    name = re.sub(r"^void ", "", name)
    name = re.sub(r"kernel_cutlass_kernel_|cudnn_kernel_cutlass_", "", name)
    return re.split(r"[<(]", name)[0][:70]


def gaps(path: Path) -> dict:
    events = [
        e for e in json.load(gzip.open(path))["traceEvents"] if e.get("ph") == "X"
    ]
    launches = {
        e["args"]["correlation"]: e["ts"] + e["dur"]
        for e in events
        if e.get("cat") == "cuda_runtime" and "correlation" in e.get("args", {})
    }
    gpu = sorted((e for e in events if e.get("cat") in GPU), key=lambda e: e["ts"])
    busy = span_end = 0.0
    host = other = 0.0
    by_next: collections.Counter = collections.Counter()
    for event in gpu:
        start, end = event["ts"], event["ts"] + event["dur"]
        if span_end and start > span_end:
            gap = start - span_end
            launched = launches.get(event["args"].get("correlation"))
            if launched is not None and launched > span_end:
                waited = min(gap, launched - span_end)
                host += waited
                other += gap - waited
                by_next[label(event["name"])] += waited
            else:
                other += gap
        busy += max(0.0, end - max(start, span_end)) if span_end else end - start
        span_end = max(span_end, end)
    span = span_end - gpu[0]["ts"]
    return {
        "busy": busy,
        "span": span,
        "host": host,
        "other": other,
        "by_next": by_next,
    }


def main() -> None:
    root = Path(sys.argv[1])
    walls = [
        r["median_ms"] for r in json.loads((root / "timings.json").read_text())["rows"]
    ]
    rows = []
    totals: collections.Counter = collections.Counter()
    for path in sorted(root.glob("prefill_*.pt.trace.json.gz")):
        _, index, tokens = path.name.split("_")[:3]
        index, tokens = int(index), int(tokens)
        g = gaps(path)
        wall = 1000 * walls[index]  # µs
        totals.update(g.pop("by_next"))
        rows.append(
            {"index": index, "tokens": tokens, "wall": wall, **g}
            | {"outside": wall - g["span"]}
        )
    rows.sort(key=lambda r: r["tokens"])
    # Kernel busy seconds per request index, for host_timeline.py --busy.
    (root / "busy.json").write_text(
        json.dumps({r["index"]: r["busy"] / 1e6 for r in rows}, indent=1) + "\n"
    )
    sums = {
        k: sum(r[k] for r in rows)
        for k in ("wall", "busy", "span", "host", "other", "outside")
    }
    print(f"{len(rows)} requests; totals in ms (share of wall):")
    for key, value in sums.items():
        print(f"  {key:8s} {value / 1000:8.1f}  {100 * value / sums['wall']:5.1f}%")
    print(
        "per request, µs (median): outside",
        round(statistics.median(r["outside"] for r in rows)),
        "host gaps",
        round(statistics.median(r["host"] for r in rows)),
        "other gaps",
        round(statistics.median(r["other"] for r in rows)),
    )
    bands = [(0, 4096), (4096, 8192), (8192, 16384), (16384, 1 << 20)]
    for lo, hi in bands:
        band = [r for r in rows if lo <= r["tokens"] < hi]
        if band:
            wall = sum(r["wall"] for r in band)
            idle = wall - sum(r["busy"] for r in band)
            print(
                f"  {lo:>6}-{hi:<7} idle {idle / 1000:5.1f} ms of {wall / 1000:6.1f} "
                f"({100 * idle / wall:4.1f}%, "
                f"{idle / len(band) / 1000:4.2f} ms/request)"
            )
            print(
                f"  {lo:>6}-{hi:<7} n={len(band):2d} wall {wall / 1000:7.1f} ms: "
                f"outside {100 * sum(r['outside'] for r in band) / wall:4.1f}%, "
                f"host gaps {100 * sum(r['host'] for r in band) / wall:4.1f}%, "
                f"other gaps {100 * sum(r['other'] for r in band) / wall:4.1f}%"
            )
    print("host-bound gaps by the kernel that ends them, ms:")
    for name, value in totals.most_common(12):
        print(f"  {value / 1000:7.2f}  {name}")


if __name__ == "__main__":
    main()

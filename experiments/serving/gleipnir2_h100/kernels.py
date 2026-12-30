#!/usr/bin/env python3
"""GPU time by kernel name over a trial's traces, largest first.

python -m experiments.serving.gleipnir2_h100.kernels results/gleipnir2_h100/base
"""

from __future__ import annotations

import gzip
import json
import re
import sys
from collections import Counter
from pathlib import Path


def main() -> None:
    for folder in sys.argv[1:]:
        time, calls = Counter(), Counter()
        for path in Path(folder, "profile").glob("*.pt.trace.json.gz"):
            for event in json.loads(gzip.open(path).read())["traceEvents"]:
                if event.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset"):
                    name = re.sub(r"\(anonymous namespace\)::", "", event["name"])
                    name = re.split(r"[<(]", name)[0][:90]
                    time[name] += event["dur"] / 1000
                    calls[name] += 1
        total = sum(time.values())
        print(f"== {folder}: {total:.1f} ms")
        for name, ms in time.most_common(28):
            print(f"{ms:8.2f} ms {100 * ms / total:5.1f}% {calls[name]:6d}  {name}")


if __name__ == "__main__":
    main()

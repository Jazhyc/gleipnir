"""Write the variants of the matching short tests from the calibration's log.

python -m experiments.training.tokengate_pilot.match_tests LOG OUTPUT

Three seeds with and without matching, alternating. The gate and the adapter
train together, from the ungated epoch's adapter, on the full runs' schedule.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from experiments.training.tokengate_pilot.gate_tests import balanced_weight

COMMON = {
    "matrices": "adamw",
    "matrix_lr": 1e-4,
    "lr": 1e-4,
    "adapter_lr": 5e-5,
    "schedule": "fade",
}
SEEDS = (1, 2, 3)
CALIBRATION = [{"name": "calibration", **COMMON, "match": 1e-6, "seed": 0}]


def variants(weight: float) -> list[dict]:
    out = []
    for seed in SEEDS:
        out.append({"name": f"plain-s{seed}", **COMMON, "seed": seed})
        out.append({"name": f"match-s{seed}", **COMMON, "seed": seed, "match": weight})
    return out


if __name__ == "__main__":
    log, output = map(Path, sys.argv[1:])
    found = variants(balanced_weight(log))
    output.write_text(json.dumps(found, indent=2) + "\n")
    print("match weight", found[1]["match"])

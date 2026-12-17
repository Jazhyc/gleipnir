"""Apply the frozen selection rule to the scored arms.

python -m experiments.training.gleipnir2_first_round.compare
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
HERE = Path(__file__).resolve().parent
OUTPUT = ROOT / "results/gleipnir2_first_round"
CONTROL = "fast-lr5e-5"
BRINGUP = "bringup-lr5e-5"
NVFP4 = "nvfp4-lr5e-5"
SEEDS = ("nvfp4-lr5e-5", "nvfp4-lr5e-5-s1", "nvfp4-lr5e-5-s2")
AVERAGE = "nvfp4-avg012"
STAGE_1_MARGIN = 0.02
REPLACE_MARGIN = 0.02
SOURCE_GUARD = 0.01
TWO_SEED_MARGIN = 0.01
NVFP4_KEEP = 0.01
NVFP4_LOSE = 0.02
NVFP4_SOURCE_GUARD = 0.02


def metrics(summary: dict[str, Any]) -> dict[str, Any]:
    macro = summary["metrics"]["macro"]
    return {
        "macro": macro["macro"],
        "sources": {row["group"]: row for row in macro["groups"]},
        "tied_rows": macro["diagnostics"]["tied_rows"],
    }


def stage_1(fast: dict[str, Any], bringup: dict[str, Any]) -> dict[str, Any]:
    gap = fast["macro"]["pauroc_at_20"] - bringup["macro"]["pauroc_at_20"]
    return {"fast_minus_bringup": gap, "passed": gap >= -STAGE_1_MARGIN}


def stage_2(
    control: dict[str, Any], others: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    base = control["macro"]["pauroc_at_20"]
    verdicts = {}
    for arm, result in others.items():
        gap = result["macro"]["pauroc_at_20"] - base
        drops = {
            source: result["sources"][source]["pauroc_at_20"] - row["pauroc_at_20"]
            for source, row in control["sources"].items()
        }
        if gap > REPLACE_MARGIN and min(drops.values()) >= -SOURCE_GUARD:
            verdict = "replaces 5e-5"
        elif gap < -REPLACE_MARGIN:
            verdict = "ruled out"
        elif gap > 0:
            verdict = "close call: seed 1 for it and 5e-5"
        else:
            verdict = "5e-5 stays"
        verdicts[arm] = {"minus_5e-5": gap, "source_changes": drops, "verdict": verdict}
    best = max(others, key=lambda a: others[a]["macro"]["pauroc_at_20"], default=None)
    return {"arms": verdicts, "best_alternative": best}


def stage_3(control: dict[str, Any], nvfp4: dict[str, Any]) -> dict[str, Any]:
    """NVFP4 expert GEMMs against the selected BF16 arm (config.json
    ``nvfp4_after_selection``)."""
    gap = nvfp4["macro"]["pauroc_at_20"] - control["macro"]["pauroc_at_20"]
    drops = {
        source: nvfp4["sources"][source]["pauroc_at_20"] - row["pauroc_at_20"]
        for source, row in control["sources"].items()
    }
    if gap < -NVFP4_LOSE:
        verdict = "loses quality"
    elif gap >= -NVFP4_KEEP and min(drops.values()) >= -NVFP4_SOURCE_GUARD:
        verdict = "keeps quality"
    else:
        verdict = "close call: seed 1 for both"
    return {"minus_bf16": gap, "source_changes": drops, "verdict": verdict}


def stage_4(seeds: dict[str, dict[str, Any]], average: dict[str, Any]) -> dict:
    """The seed average against its seeds (config.json ``seed_average``): the
    release candidate is the average if its macro ID pAUROC@20 is at least
    the seeds' mean, else the ID-best seed."""
    values = {arm: m["macro"]["pauroc_at_20"] for arm, m in seeds.items()}
    mean = sum(values.values()) / len(values)
    best = max(values, key=values.__getitem__)
    score = average["macro"]["pauroc_at_20"]
    return {
        "seeds": values,
        "seed_mean": mean,
        "seed_spread": max(values.values()) - min(values.values()),
        "average": score,
        "average_minus_mean": score - mean,
        "average_minus_best_seed": score - values[best],
        "release_candidate": AVERAGE if score >= mean else best,
    }


def main() -> None:
    scored = {
        path.parent.name: metrics(json.loads(path.read_text()))
        for path in sorted(OUTPUT.glob("*/summary.json"))
    }
    report: dict[str, Any] = {
        "arms": {
            arm: {
                "macro_pauroc_at_20": m["macro"]["pauroc_at_20"],
                "macro_auroc": m["macro"]["auroc"],
                "macro_brier": m["macro"]["brier"],
                "sources_pauroc_at_20": {
                    s: row["pauroc_at_20"] for s, row in m["sources"].items()
                },
                "tied_rows": m["tied_rows"],
            }
            for arm, m in scored.items()
        }
    }
    if CONTROL in scored and BRINGUP in scored:
        report["stage_1"] = stage_1(scored[CONTROL], scored[BRINGUP])
    others = {
        arm: m
        for arm, m in scored.items()
        if arm.startswith("fast-") and arm != CONTROL and "-s1" not in arm
    }
    if CONTROL in scored and others:
        report["stage_2"] = stage_2(scored[CONTROL], others)
    if CONTROL in scored and NVFP4 in scored:
        report["stage_3"] = stage_3(scored[CONTROL], scored[NVFP4])
    if AVERAGE in scored and all(arm in scored for arm in SEEDS):
        report["stage_4"] = stage_4({a: scored[a] for a in SEEDS}, scored[AVERAGE])
    (OUTPUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

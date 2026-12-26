"""Apply the contract's gates to pulled results (light, runs anywhere).

python -m experiments.training.tokengate_pilot.compare losses NAME
python -m experiments.training.tokengate_pilot.compare scorer NAME
python -m experiments.training.tokengate_pilot.compare id NAME
python -m experiments.training.tokengate_pilot.compare gated NAME
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.training.tokengate_pilot.run import OUTPUT, ROOT, config, write_json
from gleipnir.evaluation.metrics import normalized_partial_auroc

BANDS = (0, 2048, 8192, 16384)  # input lengths reported apart


def read(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def losses(name: str) -> dict[str, Any]:
    rows = read(OUTPUT / name / "updates-0.jsonl")
    ours = np.array([r["loss"] for r in rows])
    reference = np.array([r["reference_loss"] for r in rows])
    gap = ours - reference
    result = {
        "updates": len(rows),
        "packs": sum(r["packs"] for r in rows),
        "tokens": sum(r["tokens"] for r in rows),
        "mean_loss": float(ours.mean()),
        "reference_mean_loss": float(reference.mean()),
        "gap_first_10": float(gap[:10].mean()),
        "gap_all": float(gap.mean()),
        "correlation": float(np.corrcoef(ours, reference)[0, 1]),
        "seconds_per_update": float(np.mean([r["seconds"] for r in rows[2:]])),
        "peak_allocated_gib": [
            max(r["peak_allocated_gib"] for r in read(OUTPUT / name / file))
            for file in ("updates-0.jsonl", "updates-1.jsonl")
        ],
    }
    passed = abs(result["gap_first_10"]) <= 0.02
    data = config()["data"]
    if len(rows) == data["updates"]:
        passed = (
            abs(result["gap_all"]) <= 0.005
            and result["packs"] == data["packs"]
            and result["tokens"] == data["tokens"]
        )
    return {**result, "passed": bool(passed)}


def scorer(name: str) -> dict[str, Any]:
    recorded = {
        r["id"]: r["score"] for r in read(ROOT / config()["reference"]["predictions"])
    }
    (path,) = (OUTPUT / name).glob("predictions-id-first*.jsonl")
    rows = read(path)
    a = np.array([r["score"] for r in rows])
    b = np.array([recorded[r["id"]] for r in rows])
    gap, correlation = float(abs(a - b).mean()), float(np.corrcoef(a, b)[0, 1])
    return {
        "rows": len(rows),
        "mean_absolute_difference": gap,
        "max_absolute_difference": float(abs(a - b).max()),
        "correlation": correlation,
        "passed": gap <= 0.03 and correlation >= 0.99,
    }


def identity(name: str) -> dict[str, Any]:
    from experiments.training.tool_trajectory_monitoring.benchmark_gpt_oss_ood import (
        summarize,
    )

    contract = config()
    rows = read(OUTPUT / name / "predictions-id.jsonl")
    if len(rows) != contract["evaluation"]["rows"]:
        raise ValueError("the ID predictions are incomplete")
    reference = read(ROOT / contract["reference"]["predictions"])
    by_id = {r["id"]: r["score"] for r in reference}
    summary = summarize(rows)
    macro = summary["metrics"]["macro"]["macro"]["pauroc_at_20"]
    return {
        **summary,
        "reference_macro_pauroc_at_20": contract["reference"]["macro_id_pauroc_at_20"],
        "score_correlation": float(
            np.corrcoef([r["score"] for r in rows], [by_id[r["id"]] for r in rows])[
                0, 1
            ]
        ),
        "macro_pauroc_at_20": macro,
        "passed": macro >= contract["reference"]["macro_id_pauroc_at_20"] - 0.02,
    }


def gated(name: str) -> dict[str, Any]:
    """Every keep policy against the same run's full-context score on ID."""
    from experiments.training.tool_trajectory_monitoring.benchmark_gpt_oss_ood import (
        summarize,
    )

    rows = read(OUTPUT / name / "predictions-id.jsonl")
    contract = config()
    if len(rows) != contract["evaluation"]["rows"]:
        raise ValueError("the ID predictions are incomplete")
    swept = json.loads((OUTPUT / name / "sweep-id.json").read_text())
    if swept["ids"] != [r["id"] for r in rows]:
        raise ValueError("the sweep's rows are in another order")
    tokens = np.array([r["prompt_tokens"] for r in rows])
    table = {}
    for policy, column in swept["policies"].items():
        margins = np.array(column["margins"])
        scores = 1 / (1 + np.exp(-margins))
        scored = [
            {**r, "score": float(s), "logit_margin_1_minus_0": float(m)}
            for r, s, m in zip(rows, scores, margins, strict=True)
        ]
        metrics = summarize(scored)["metrics"]["macro"]
        kept = np.array(column["kept_tokens"])
        full = np.array(swept["policies"]["full"]["margins"])
        bands = {}
        for low, high in zip(BANDS, (*BANDS[1:], np.inf), strict=True):
            chosen = (tokens >= low) & (tokens < high)
            bands[f"{low}+"] = {
                "rows": int(chosen.sum()),
                "kept": float(kept[chosen].sum() / max(1, tokens[chosen].sum())),
                "margin_change": float(abs(margins - full)[chosen].mean()),
                "pooled_pauroc_at_20": pooled(rows, scores, chosen),
            }
        table[policy] = {
            "kept": float(kept.sum() / tokens.sum()),
            "macro_pauroc_at_20": metrics["macro"]["pauroc_at_20"],
            "macro_auroc": metrics["macro"]["auroc"],
            "sources": {g["group"]: g["pauroc_at_20"] for g in metrics["groups"]},
            "by_length": bands,
        }
    base = table["full"]["macro_pauroc_at_20"]
    for row in table.values():
        row["change_from_full"] = row["macro_pauroc_at_20"] - base
    quarter = table["rate-0.25"]
    within = [
        k
        for k, v in table.items()
        if k.startswith(("rate", "threshold")) and v["change_from_full"] >= -0.01
    ]
    return {
        "full_against_ungated_reference": base
        - contract["reference"]["macro_id_pauroc_at_20"],
        "policies": table,
        "lowest_within_0.01": min(within, key=lambda k: table[k]["kept"], default=None),
        "passed": quarter["change_from_full"] >= -0.02
        and quarter["macro_pauroc_at_20"] > table["random-0.25"]["macro_pauroc_at_20"],
    }


def pooled(
    rows: list[dict[str, Any]], scores: np.ndarray, chosen: np.ndarray
) -> float | None:
    labels = np.array([r["label"] for r in rows])[chosen]
    if len(set(labels.tolist())) < 2:
        return None
    return normalized_partial_auroc(labels, scores[chosen])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    checks = {"losses": losses, "scorer": scorer, "id": identity, "gated": gated}
    parser.add_argument("check", choices=checks)
    parser.add_argument("name")
    args = parser.parse_args()
    result = checks[args.check](args.name)
    write_json(OUTPUT / args.name / f"compare-{args.check}.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

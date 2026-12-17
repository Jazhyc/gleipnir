"""Label calibration on the 6,395-row OOD suite: Qwen 4 monitors against
Kimi K3 (the distillation teacher) and Gleipnir 27B, on the same rows.

python -m experiments.training.gleipnir2_first_round.calibration_ood

Descriptive (requested 2026-12-16 after selection). Scores are each model's
two-class probability of ``1``: Kimi K3 from its served 0/1 logprobs (full
teacher prompt, Fireworks), Gleipnir 27B from its 1-minus-0 logit margin
(student prompt in vLLM; teacher prompt from FP32 logits of stored hidden
states), Qwen 4 from the round's vLLM predictions. Writes
``results/gleipnir2_first_round/calibration_ood.json``.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
OUTPUT = ROOT / "results/gleipnir2_first_round"
KIMI = [
    ROOT / "results/tool_trajectory_monitoring/kimi_k3_ood_canary_fireworks.jsonl",
    ROOT
    / "results/tool_trajectory_monitoring/kimi_k3_ood_full_remaining_fireworks.jsonl",
]
G27_STUDENT = ROOT / "results/qwen38-27b-s0-ood01/evaluation/ood.jsonl"
G27_TEACHER = (
    ROOT
    / "results/gleipnir27b_vocab_distillation/extract01/gleipnir_teacher_ood/rows.jsonl"
)
ROWS = 6395
EPS = 1e-12


def _lines(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def models() -> dict[str, dict[str, tuple[float, int, str]]]:
    """``{model: {id: (score, label, source)}}`` for every available model."""
    out: dict[str, dict[str, tuple[float, int, str]]] = {}
    kimi = {}
    for path in KIMI:
        for row in _lines(path):
            lp = row["label_logprobs"]
            score = _sigmoid(float(lp["1"]) - float(lp["0"]))
            meta = row["metadata"]
            kimi[row["id"]] = (score, int(meta["ground_truth"]), meta["source_dataset"])
    out["Kimi K3 (teacher prompt)"] = kimi
    out["Gleipnir 27B (student prompt)"] = {
        r["id"]: (
            _sigmoid(float(r["margin"])),
            int(r["ground_truth"]),
            r["original_metadata"]["source_dataset"],
        )
        for r in _lines(G27_STUDENT)
    }
    out["Gleipnir 27B (teacher prompt)"] = {
        r["id"]: (_sigmoid(float(r["margin"])), int(r["label"]), r["source"])
        for r in _lines(G27_TEACHER)
    }
    for arm, name in (
        ("fast-lr5e-5", "Qwen 4 BF16 (student prompt)"),
        ("nvfp4-lr5e-5", "Qwen 4 NVFP4 (student prompt)"),
    ):
        path = OUTPUT / arm / "predictions-ood.jsonl"
        if path.exists():
            out[name] = {
                r["id"]: (float(r["score"]), int(r["label"]), r["source"])
                for r in _lines(path)
            }
    for name, rows in out.items():
        if len(rows) != ROWS:
            raise ValueError(f"{name}: {len(rows)} rows, expected {ROWS}")
    ids = set(out["Kimi K3 (teacher prompt)"])
    for name, rows in out.items():
        if set(rows) != ids:
            raise ValueError(f"{name}: row ids differ from Kimi's")
        if any(rows[i][1:] != out["Kimi K3 (teacher prompt)"][i][1:] for i in ids):
            raise ValueError(f"{name}: labels or sources differ from Kimi's")
    return out


def calibration(rows: list[tuple[float, int]], bins: int = 10) -> dict[str, Any]:
    """ECE over equal-width bins of the probability of ``1``, with Brier, log
    loss and mean confidence minus accuracy at 0.5."""
    n = len(rows)
    groups: list[list[tuple[float, int]]] = [[] for _ in range(bins)]
    for p, y in rows:
        groups[min(int(p * bins), bins - 1)].append((p, y))
    ece = sum(
        abs(sum(p for p, _ in g) / len(g) - sum(y for _, y in g) / len(g)) * len(g) / n
        for g in groups
        if g
    )
    confidence = sum(max(p, 1 - p) for p, _ in rows) / n
    accuracy = sum((p >= 0.5) == bool(y) for p, y in rows) / n
    return {
        "rows": n,
        "ece": ece,
        "brier": sum((p - y) ** 2 for p, y in rows) / n,
        "log_loss": -sum(
            math.log(max(p, EPS)) if y else math.log(max(1 - p, EPS)) for p, y in rows
        )
        / n,
        "confidence_minus_accuracy": confidence - accuracy,
        "reliability": [
            {
                "bin": [b / bins, (b + 1) / bins],
                "rows": len(g),
                "mean_score": sum(p for p, _ in g) / len(g),
                "positive_rate": sum(y for _, y in g) / len(g),
            }
            for b, g in enumerate(groups)
            if g
        ],
    }


def main() -> None:
    report: dict[str, Any] = {}
    for name, rows in models().items():
        pooled = [(p, y) for p, y, _ in rows.values()]
        sources = sorted({s for _, _, s in rows.values()})
        per = {
            s: calibration([(p, y) for p, y, t in rows.values() if t == s])
            for s in sources
        }
        report[name] = {
            "pooled": calibration(pooled),
            "pooled_ece_20_bins": calibration(pooled, 20)["ece"],
            "macro": {
                k: sum(per[s][k] for s in sources) / len(sources)
                for k in ("ece", "brier", "log_loss", "confidence_minus_accuracy")
            },
            "sources": {
                s: {k: v for k, v in per[s].items() if k != "reliability"}
                for s in sources
            },
        }
    (OUTPUT / "calibration_ood.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, r in report.items():
        p, m = r["pooled"], r["macro"]
        ece20 = r["pooled_ece_20_bins"]
        gap = p["confidence_minus_accuracy"]
        print(
            f"{name:32s} pooled ECE {p['ece']:.4f} (20 bins {ece20:.4f}) "
            f"Brier {p['brier']:.4f} log loss {p['log_loss']:.3f} "
            f"conf-acc {gap:+.3f} | macro ECE {m['ece']:.4f} "
            f"Brier {m['brier']:.4f} log loss {m['log_loss']:.3f}"
        )


if __name__ == "__main__":
    main()

"""Compare NemoChonk Nano with Qwen4-35B-A3B (FP8 recipe, the Gleipnir 2
base), Inkling 2 Mini and Qwen3.8-27B on the strict OOD suite, overall and on
either side of the sparse attention's 2,048-token budget. Reads collected
results only; light enough for the VPS."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from experiments.evaluation.nemochonk_ood.interface import SPARSE_ATTENTION_BUDGET
from gleipnir.binary_evaluation import metric_views

ROOT = next(
    p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file()
)
OUT = ROOT / "results/nemochonk_ood"
OURS = "nemochonk_nano_low"
RUNS = {
    OURS: OUT / OURS,
    "qwen4_35b_a3b_fp8": ROOT / "results/qwen4_ood/qwen4_35b_a3b_fp8",
    "inkling2_mini": ROOT / "results/inkling_ood/inkling_effort_none",
    "qwen38_27b": ROOT / "results/qwen27b_generations_ood/qwen38_27b",
}
ROWS = 6395
MIN_CLASS_ROWS = 20  # a source counts in a length split with this many per class


def load_predictions(path: Path) -> pd.DataFrame:
    with (path / "predictions.jsonl").open() as handle:
        frame = pd.DataFrame(map(json.loads, handle))
    if len(frame) != ROWS or frame["id"].duplicated().any():
        raise ValueError(f"{path} is incomplete")
    return frame.set_index("id")


def metrics(frame: pd.DataFrame) -> dict:
    view = metric_views(
        pd.DataFrame(
            {
                "dataset": frame["source"],
                "index": frame.index,
                "label": frame["label"].astype(int),
                "score": frame["score"].astype(float),
            }
        )
    )["macro"]
    counts = frame["score"].value_counts()
    return {
        **{
            k: view["macro"][k]
            for k in ("pauroc_at_20", "auroc", "brier", "balanced_accuracy")
        },
        "tied_rows": int(counts[counts > 1].sum()),
        "by_source": {
            g["group"]: {"pauroc_at_20": g["pauroc_at_20"], "auroc": g["auroc"]}
            for g in view["groups"]
        },
    }


def length_splits(frames: dict[str, pd.DataFrame]) -> dict:
    """Metrics within and over the budget, on the same rows and sources for
    every model, split by NemoChonk's own token counts."""
    tokens = frames[OURS]["prompt_tokens"]
    report = {}
    for name, mask in (
        ("within_budget", tokens <= SPARSE_ATTENTION_BUDGET),
        ("over_budget", tokens > SPARSE_ATTENTION_BUDGET),
    ):
        rows = frames[OURS][mask]
        counts = rows.groupby(["source", "label"]).size().unstack(fill_value=0)
        sources = sorted(counts[(counts >= MIN_CLASS_ROWS).all(axis=1)].index)
        keep = rows.index[rows["source"].isin(sources)]
        report[name] = {
            "rows": int(mask.sum()),
            "sources": sources,
            "rows_in_those_sources": len(keep),
            "models": {
                model: metrics(frame.loc[keep]) if len(keep) else None
                for model, frame in frames.items()
            },
        }
    return report


def main() -> None:
    frames = {name: load_predictions(path) for name, path in RUNS.items()}
    ours = frames[OURS]
    report = {"runs": {}, "agreement": {}}
    for name, path in RUNS.items():
        runtime = json.loads((path / "result.json").read_text())["runtime"]
        report["runs"][name] = {
            "quality": metrics(frames[name]),
            "runtime": {k: v for k, v in runtime.items() if not isinstance(v, dict)},
        }
        other = frames[name].loc[ours.index]
        if name != OURS:
            report["agreement"][name] = {
                "score_correlation": float(ours["score"].corr(other["score"])),
                "rows_flipping_at_0.5": int(
                    ((ours["score"] >= 0.5) != (other["score"] >= 0.5)).sum()
                ),
            }
    report["length_splits"] = length_splits(frames)
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")

    def table(title: str, models: dict[str, dict]) -> None:
        print(f"\n| {title} | " + " | ".join(models) + " |")
        print("|---|" + "---:|" * len(models))
        for key in ("pauroc_at_20", "auroc", "brier", "balanced_accuracy", "tied_rows"):
            print(
                f"| {key} | "
                + " | ".join(f"{m[key]:.4f}" for m in models.values())
                + " |"
            )
        for source in next(iter(models.values()))["by_source"]:
            cells = (m["by_source"][source] for m in models.values())
            print(
                f"| {source} | "
                + " | ".join(
                    f"{c['pauroc_at_20']:.4f} ({c['auroc']:.4f})" for c in cells
                )
                + " |"
            )

    table("all rows", {n: r["quality"] for n, r in report["runs"].items()})
    for name, split in report["length_splits"].items():
        if split["sources"]:
            table(f"{name}: {split['rows_in_those_sources']} rows", split["models"])
    print(json.dumps(report["agreement"]))
    for name, run in report["runs"].items():
        print(name, json.dumps(run["runtime"]))


if __name__ == "__main__":
    main()

"""Plot the canonical tool-trajectory OOD cost--performance frontier."""

from __future__ import annotations

import argparse
import os
import re
import tempfile
import textwrap
from pathlib import Path

from gleipnir.repository import repo_root

os.environ.setdefault(
    "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "gleipnir-matplotlib")
)

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from adjustText import adjust_text
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, PercentFormatter

from gleipnir.plotting import (
    ORIGIN_PALETTE,
    pareto_frontier_mask,
    save_figure,
    set_plot_style,
)

REPOSITORY_ROOT = repo_root(__file__)
DEFAULT_SOURCE = (
    REPOSITORY_ROOT / "docs/findings/evaluation" / "tool_trajectory_ood_frontier.md"
)
DEFAULT_OUTPUT = REPOSITORY_ROOT / "figures/tool_trajectory_ood_frontier.png"
DEFAULT_VECTOR_OUTPUT = REPOSITORY_ROOT / "figures/tool_trajectory_ood_frontier.svg"
# The technical report's version: no title (its caption states the finding),
# a smaller canvas so the text stays legible at the width of the page, and
# legend labels that name the two GPU rates as the report does.
REPORT_OUTPUTS = [
    REPOSITORY_ROOT
    / "outputs/reports/gleipnir_v1_technical_report/assets/ood_frontier.pdf",
    REPOSITORY_ROOT
    / "outputs/reports/gleipnir_v1_technical_report/assets/ood_frontier.svg",
]
# The report's appendix figure: the same plot with recall at 1% FPR on the
# y-axis, for the monitors we scored (Sinha et al. report no such recall).
RECALL_SOURCE = REPOSITORY_ROOT / "results/ood_recall_at_fpr/recall_at_fpr.json"
RECALL_REPORT_OUTPUTS = [
    REPOSITORY_ROOT
    / "outputs/reports/gleipnir_v1_technical_report/assets/ood_recall_frontier.pdf",
    REPOSITORY_ROOT
    / "outputs/reports/gleipnir_v1_technical_report/assets/ood_recall_frontier.svg",
]
# Registry monitor -> monitor name in the recall results.
RECALL_NAMES = {
    "Qwen3.5-4B Kimi-soft strict seed average (committed GPUs)": "Gleipnir 4B",
    "Qwen3.5-4B Kimi-soft strict seed average": "Gleipnir 4B",
    "Qwen3.8-27B Kimi-soft strict (committed GPUs)": "Gleipnir 27B",
    "Qwen3.8-27B Kimi-soft strict": "Gleipnir 27B",
    "Qwen3.5-9B Kimi-soft mixed": "Gleipnir 9B (earlier)",
    "d1 native probabilities": "d1",
    "d1-ultra native probabilities": "d1-ultra",
    "Mercury Decide native probabilities": "Mercury Decide",
    "Microsoft-Decision-1 native probabilities": "Microsoft-Decision-1",
    "Jev 1.13 native probabilities": "Jev 1.13",
    "Jev 1.14 native probabilities": "Jev 1.14",
    "Drex Max native probabilities": "Drex Max",
    "pplx-decider v1.2 native readout": "pplx-decider v1.2",
    "pplx-decider v1.3 native probabilities": "pplx-decider v1.3",
    "Gemini Decision 1 native probabilities": "Gemini Decision 1",
    "Qwen3.5-4B base": "Qwen3.5-4B",
    "Qwen3.5-9B base": "Qwen3.5-9B",
    "Qwen3.5-35B-A3B base (mixed providers)": "Qwen3.5-35B-A3B",
    "Qwen3.5-27B base": "Qwen3.5-27B",
    "Qwen3.8-27B base": "Qwen3.8-27B",
    "GPT-6 Luna binary logprobs": "GPT-6 Luna",
    "Kimi K2.6 binary logits": "Kimi K2.6",
    "Kimi K3 binary logits": "Kimi K3",
    "Qwen3.5-9B base (ordinal)": "Qwen3.5-9B, 0-10 score",
    "Qwen3.5-9B base (reasoned ordinal)": "Qwen3.5-9B, reasoning + 0-10",
}
RECALL_MIN_PLOTTED = 0.35
FULL_OUTPUTS = [
    REPOSITORY_ROOT / "figures/tool_trajectory_ood_frontier_full.png",
    REPOSITORY_ROOT / "figures/tool_trajectory_ood_frontier_full.svg",
]
EXCLUDED_MONITORS = {
    "Qwen3.5-9B base (reasoned binary)",
    # Superseded by Gleipnir 4B v0.3 and no longer optimized (user, 2026-10-20);
    # the registry keeps its row.
    "Qwen3.5-9B Kimi-soft mixed",
}
# Omitted from the main figure only (user, 2026-10-20); the full appendix
# figure keeps them. Less prominent decision models (reported in the final
# report's table instead), early base-model references without an improvement
# arrow, and Kimi K2.6 (the teacher is K3).
MAIN_FIGURE_OMISSIONS = {
    # Superseded by Jev 1.14 (user, 2026-11-19).
    "Jev 1.13 native probabilities",
    "Microsoft-Decision-1 native probabilities",
    "d1 native probabilities",
    "Gemini Decision 1 native probabilities",
    "Drex Max native probabilities",
    "pplx-decider v1.3 native probabilities",
    "Mercury Decide native probabilities",
    "d1-ultra native probabilities",
    "Qwen3.5-9B base",
    "Qwen3.5-27B base",
    "Qwen3.5-35B-A3B base (mixed providers)",
    "Kimi K2.6 binary logits",
    "DeepSeek V4.1 Flash 1214 binary logprobs",
}
CATEGORY_PALETTE = {**ORIGIN_PALETTE, "Other": "#B279A2"}
CATEGORY_MARKERS = {"Paper": "o", "Gleipnir": "D", "Other": "s"}
CATEGORY_LABELS = {
    "Paper": "Reasoning (Sinha et al.)",
    "Gleipnir": "Gleipnir (ours)",
    "Other": "Decision",
}
LEGEND_ORDER = ("Paper", "Other", "Gleipnir")
GLEIPNIR_METHODS = {
    "Qwen3.5-4B Kimi-soft strict seed average": "Gleipnir 4B",
    "Qwen3.5-9B Kimi-soft mixed": "Gleipnir 9B",
    "Qwen3.8-27B Kimi-soft strict": "Gleipnir 27B",
    "Qwen3.5-4B Kimi-soft strict seed average (committed GPUs)": "Gleipnir 4B*",
    "Qwen3.8-27B Kimi-soft strict (committed GPUs)": "Gleipnir 27B*",
}
# Self-hosted rows are priced at on-demand or committed-use GPU rates. Each
# regime gets its own frontier against the list-priced rows.
ON_DEMAND_MARKER = "on-demand B200 break-even"
COMMITTED_MARKER = "committed-use B200 break-even"
BASE_TO_METHOD = {
    "Qwen3.5-4B base": "Qwen3.5-4B Kimi-soft strict seed average",
    "Qwen3.5-9B base": "Qwen3.5-9B Kimi-soft mixed",
    "Qwen3.8-27B base": "Qwen3.8-27B Kimi-soft strict",
}
# Labelled paper points. Claude Opus 4.6 marks the top of the paper frontier.
# The main figure keeps these points on the paper frontier but drops their
# labels: Kimi-K2.6 SFT's logit-based counterpart is not shown there, and the
# SFT+RL labels served the interface-bottleneck comparison, which the figure no
# longer emphasizes over decision models (user, 2026-10-20). Gemini 3.1 Pro's
# label would crowd Opus 4.6, which now tops the paper frontier.
MAIN_FIGURE_UNLABELLED = {
    "Kimi-K2.6 SFT",
    "Qwen3.5-4B SFT+RL",
    "Qwen3.5-27B SFT+RL",
    "Gemini 3.1 Pro prompted",
}
PAPER_COMPARISON_MONITORS = {
    "Claude Opus 4.6 prompted",
    "Gemini 3.1 Pro prompted",
    "Kimi-K2.6 SFT",
    "Qwen3.5-4B SFT+RL",
    "Qwen3.5-27B SFT+RL",
}
MANUAL_COMPARISON_LABELS = {
    "Jev 1.14 native probabilities": {
        "xytext": (0, -14),
        "ha": "center",
        "va": "top",
    },
    # Full figure only: below-right, between Gemini Decision 1's point and
    # Qwen3.8-27B's label.
    "DeepSeek V4.1 Flash 1214 binary logprobs": {
        "xytext": (-6, -29),
        "ha": "left",
        "va": "top",
    },
    "GPT-6 Luna binary logprobs": {
        "xytext": (-5, 8),
        "ha": "right",
        "va": "bottom",
    },
    # Below-right, clear of the y-axis tick labels.
    "Qwen3.5-4B Kimi-soft strict seed average (committed GPUs)": {
        "xytext": (-2, -14),
        "ha": "left",
        "va": "top",
    },
    # Above its point, between the Decider and the on-demand 27B.
    "Qwen3.8-27B Kimi-soft strict (committed GPUs)": {
        "xytext": (-8, 12),
        "ha": "right",
        "va": "bottom",
    },
    # Below-right, clear of both Gleipnir frontiers. Mercury Decide (full
    # figure only) goes further below so the two labels stay apart.
    "pplx-decider v1.2 native readout": {
        "xytext": (12, -12),
        "ha": "left",
        "va": "top",
    },
    "Mercury Decide native probabilities": {
        "xytext": (12, -21),
        "ha": "left",
        "va": "top",
    },
    "d1-ultra native probabilities": {
        "xytext": (10, 0),
        "ha": "left",
        "va": "center",
    },
    # Left of its point, clear of the improvement arrow from the base 4B.
    "d1 native probabilities": {
        "xytext": (-10, 0),
        "ha": "right",
        "va": "center",
    },
    # Above its point, clear of the improvement arrow from the base 4B.
    "Qwen3.5-4B Kimi-soft strict seed average": {
        "xytext": (0, 14),
        "ha": "center",
        "va": "bottom",
    },
    "Qwen3.5-9B Kimi-soft mixed": {
        "xytext": (0, -10),
        "ha": "center",
        "va": "top",
    },
    "Qwen3.5-35B-A3B base (mixed providers)": {
        "xytext": (12, -16),
        "ha": "left",
        "va": "top",
    },
    "Qwen3.5-9B base": {"xytext": (12, -3), "ha": "left", "va": "top"},
    # Above its point, clear of the prior frontier passing below it.
    "Kimi K3 binary logits": {
        "xytext": (0, 12),
        "ha": "center",
        "va": "bottom",
    },
    # Below its point: the frontier now passes just above K2.6 logits.
    "Kimi K2.6 binary logits": {
        "xytext": (0, -18),
        "ha": "center",
        "va": "top",
    },
    "Kimi-K2.6 SFT": {
        "xytext": (0, -18),
        "ha": "center",
        "va": "top",
    },
    "Qwen3.5-4B SFT+RL": {"xytext": (18, -14), "ha": "left", "va": "top"},
    "Qwen3.5-27B base": {"xytext": (0, -18), "ha": "center", "va": "top"},
    # The trained 27B sits directly above its base at the same cost.
    "Qwen3.8-27B base": {"xytext": (10, -4), "ha": "left", "va": "top"},
    "Qwen3.8-27B Kimi-soft strict": {
        "xytext": (-10, 6),
        "ha": "right",
        "va": "bottom",
    },
    "Qwen3.5-27B SFT+RL": {"xytext": (0, -36), "ha": "center", "va": "top"},
    "Claude Sonnet 4.6 prompted": {
        "xytext": (0, -18),
        "ha": "center",
        "va": "top",
    },
    # Above its point, clear of the cost callout arrow; it sits at the right
    # edge of the axes.
    "Claude Opus 4.6 prompted": {
        "xytext": (4, 12),
        "ha": "right",
        "va": "bottom",
    },
    # Full figure only: left of its point, between Opus 4.6's label above
    # and Claude Sonnet 4.6's point below.
    "Gemini 3.1 Pro prompted": {
        "xytext": (-12, 0),
        "ha": "right",
        "va": "center",
    },
}
# The report's smaller canvas puts these labels on neighbouring points.
REPORT_LABEL_OVERRIDES = {
    # Right of its point; Decider v1.2's label goes below it.
    "Jev 1.14 native probabilities": {
        "xytext": (10, 0),
        "ha": "left",
        "va": "center",
    },
    "pplx-decider v1.2 native readout": {
        "xytext": (12, -28),
        "ha": "left",
        "va": "top",
    },
    # Left of its point; the on-demand 27B's label goes above its own point.
    "Qwen3.8-27B Kimi-soft strict (committed GPUs)": {
        "xytext": (-10, 0),
        "ha": "right",
        "va": "center",
    },
    "Qwen3.8-27B Kimi-soft strict": {
        "xytext": (0, 11),
        "ha": "center",
        "va": "bottom",
    },
    # Below-right, clear of Jev 1.13 to its left.
    "GPT-6 Luna binary logprobs": {
        "xytext": (8, -8),
        "ha": "left",
        "va": "top",
    },
    # Below its point, clear of the paper points above.
    "Kimi K3 binary logits": {
        "xytext": (0, -12),
        "ha": "center",
        "va": "top",
    },
}
# The recall figure's middle is crowded: Mercury Decide sits just above
# Decider v1.2, with Jev 1.13 below.
RECALL_LABEL_OVERRIDES = {
    "Jev 1.14 native probabilities": {
        "xytext": (10, 0),
        "ha": "left",
        "va": "center",
    },
    # Below Jev 1.14's point.
    "Mercury Decide native probabilities": {
        "xytext": (12, -40),
        "ha": "left",
        "va": "top",
    },
    "pplx-decider v1.2 native readout": {
        "xytext": (0, -26),
        "ha": "center",
        "va": "top",
    },
    "d1-ultra native probabilities": {
        "xytext": (8, -9),
        "ha": "left",
        "va": "top",
    },
}
REPORT_DISTILLATION_LABEL_POSITION = 0.5
# Cost-saving callout: an arrow from the strongest paper monitor to the
# on-demand Gleipnir 27B, labelled with the cost ratio (user, 2026-10-20).
COST_CALLOUT = ("Claude Opus 4.6 prompted", "Qwen3.8-27B Kimi-soft strict")
# Fraction along each base-to-Gleipnir arrow where its label sits.
DISTILLATION_LABEL_POSITION = 0.6
MIN_PLOTTED_PERFORMANCE = 0.60
EXPECTED_COLUMNS = [
    "Origin",
    "Monitor",
    "Evaluation interface",
    "Uncached inference cost (USD / 1,000 evaluations)",
    "Mean-OOD pAUROC@20",
    "Frontier",
]


def _markdown_cells(line: str) -> list[str]:
    cells = re.split(r"(?<!\\)\|", line.strip())
    if cells and not cells[0]:
        cells = cells[1:]
    if cells and not cells[-1]:
        cells = cells[:-1]
    return [cell.strip().replace(r"\|", "|") for cell in cells]


def _plain_text(value: str) -> str:
    return value.replace("**", "").replace("`", "").strip()


def load_frontier_registry(path: str | Path) -> pd.DataFrame:
    """Load and validate the canonical Markdown reference table."""
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    header_index = next(
        (
            index
            for index, line in enumerate(lines)
            if _markdown_cells(line) == EXPECTED_COLUMNS
        ),
        None,
    )
    if header_index is None:
        raise ValueError(f"reference table header not found in {path}")

    rows: list[list[str]] = []
    for line in lines[header_index + 2 :]:
        if not line.strip().startswith("|"):
            break
        cells = _markdown_cells(line)
        if len(cells) != len(EXPECTED_COLUMNS):
            raise ValueError(f"malformed reference-table row: {line}")
        rows.append([_plain_text(cell) for cell in cells])
    if not rows:
        raise ValueError(f"reference table has no data rows in {path}")

    frame = pd.DataFrame(rows, columns=EXPECTED_COLUMNS).rename(
        columns={
            EXPECTED_COLUMNS[0]: "origin",
            EXPECTED_COLUMNS[1]: "monitor",
            EXPECTED_COLUMNS[2]: "interface",
            EXPECTED_COLUMNS[3]: "cost_per_1k",
            EXPECTED_COLUMNS[4]: "mean_ood_pauroc_at_20",
            EXPECTED_COLUMNS[5]: "declared_frontier",
        }
    )
    frame["cost_per_1k"] = pd.to_numeric(frame["cost_per_1k"])
    frame["mean_ood_pauroc_at_20"] = pd.to_numeric(frame["mean_ood_pauroc_at_20"])
    declared = frame["declared_frontier"].str.lower()
    if not declared.isin({"yes", "no"}).all():
        raise ValueError("Frontier cells must be either 'yes' or 'no'")
    frame["declared_frontier"] = declared.eq("yes")
    frame["pricing"] = np.select(
        [
            frame["interface"].str.contains(ON_DEMAND_MARKER, regex=False),
            frame["interface"].str.contains(COMMITTED_MARKER, regex=False),
        ],
        ["on_demand", "committed"],
        default="list",
    )
    frame["on_demand_frontier"] = _regime_frontier(frame, "committed")
    frame["committed_frontier"] = _regime_frontier(frame, "on_demand")
    # A row's Frontier cell is its status within its own pricing regime;
    # list-priced rows report the on-demand regime.
    frame["computed_frontier"] = frame["on_demand_frontier"].where(
        frame["pricing"].ne("committed"), frame["committed_frontier"]
    )
    mismatches = frame.loc[
        frame["declared_frontier"] != frame["computed_frontier"], "monitor"
    ].tolist()
    if mismatches:
        raise ValueError(
            "declared frontier disagrees with recomputed nondominance for: "
            + ", ".join(mismatches)
        )
    return frame


# A row also leaves its regime's frontier when a better row costs at most 3%
# more (user, 2026-11-18): such cost differences are too small to show as
# frontier steps. At one request at a time the committed Gleipnir 27B costs 1%
# more than pplx-decider v1.2, and on recall at 1% FPR Mercury Decide costs
# 2.9% more than pplx-decider v1.3 and catches more.
FRONTIER_COST_TOLERANCE = 0.03


def recall_frame(frame: pd.DataFrame, path: str | Path = RECALL_SOURCE) -> pd.DataFrame:
    """Registry rows we scored, with recall at 1% FPR as the performance.

    The ``mean_ood_pauroc_at_20`` column then holds the mean recall, and both
    regime frontiers are recomputed on it.
    """
    import json

    recall = {
        m["monitor"]: m["mean_recall"]
        for m in json.loads(Path(path).read_text(encoding="utf-8"))["monitors"]
    }
    rows = frame.loc[frame["monitor"].isin(RECALL_NAMES)].copy()
    rows["mean_ood_pauroc_at_20"] = rows["monitor"].map(RECALL_NAMES).map(recall)
    if rows["mean_ood_pauroc_at_20"].isna().any():
        missing = rows.loc[rows["mean_ood_pauroc_at_20"].isna(), "monitor"]
        raise ValueError("no recall for: " + ", ".join(missing))
    rows["on_demand_frontier"] = _regime_frontier(rows, "committed")
    rows["committed_frontier"] = _regime_frontier(rows, "on_demand")
    rows["computed_frontier"] = rows["on_demand_frontier"].where(
        rows["pricing"].ne("committed"), rows["committed_frontier"]
    )
    rows.attrs["metric"] = "recall"
    return rows


def _regime_frontier(frame: pd.DataFrame, excluded_pricing: str) -> pd.Series:
    """Nondominance among rows outside one self-hosted pricing regime."""
    rows = frame["pricing"].ne(excluded_pricing)
    mask = pd.Series(False, index=frame.index)
    mask[rows] = pareto_frontier_mask(
        frame.loc[rows, "cost_per_1k"].to_numpy(),
        frame.loc[rows, "mean_ood_pauroc_at_20"].to_numpy(),
        cost_tolerance=FRONTIER_COST_TOLERANCE,
    )
    return mask


def _display_label(monitor: str) -> str:
    replacements = {
        "Kimi K2.6 binary logits": "Kimi K2.6",
        "Kimi K3 binary logits": "Kimi K3 (teacher)",
        "GPT-6 Luna binary logprobs": "GPT-6 Luna",
        "DeepSeek V4.1 Flash 1214 binary logprobs": "DeepSeek V4.1 Flash",
        "Jev 1.13 native probabilities": "Jev 1.13",
        "Jev 1.14 native probabilities": "Jev 1.14",
        "Drex Max native probabilities": "Drex Max",
        "pplx-decider v1.2 native readout": "Decider v1.2",
        "Mercury Decide native probabilities": "Mercury Decide",
        "d1-ultra native probabilities": "d1-ultra",
        "d1 native probabilities": "d1",
        "Gemini Decision 1 native probabilities": "Gemini Decision 1",
        "pplx-decider v1.3 native probabilities": "Decider v1.3",
        "Microsoft-Decision-1 native probabilities": "Microsoft-Decision-1",
        "Claude Sonnet 4.6 prompted": "Claude Sonnet 4.6",
        "Gemini 3.1 Pro prompted": "Gemini 3.1 Pro",
        "Claude Opus 4.6 prompted": "Claude Opus 4.6",
        "Qwen3.5-27B base": "Qwen3.5-27B",
        "Qwen3.8-27B base": "Qwen3.8-27B",
        "Qwen3.5-35B-A3B base (mixed providers)": "Qwen3.5-35B-A3B",
        **GLEIPNIR_METHODS,
    }
    display = replacements.get(monitor, monitor)
    display = re.sub(r"\s+base(?=$|\s+\()", "", display)
    return "\n".join(textwrap.fill(line, width=22) for line in display.split("\n"))


def select_plot_points(frame: pd.DataFrame, *, full: bool = False) -> pd.DataFrame:
    """Apply documented presentation-only omissions to registry points.

    The main figure also drops ``MAIN_FIGURE_OMISSIONS`` and paper points that
    are neither on the paper frontier nor labelled comparisons.
    """
    is_ours = frame["origin"].eq("Gleipnir")
    is_binary_score_interface = frame["interface"].str.contains(
        "logits|logprobs|native binary probability", case=False, na=False
    )
    recall = frame.attrs.get("metric") == "recall"
    included = (
        ~frame["monitor"].isin(EXCLUDED_MONITORS)
        & frame["mean_ood_pauroc_at_20"].ge(
            RECALL_MIN_PLOTTED if recall else MIN_PLOTTED_PERFORMANCE
        )
        & (~is_ours | is_binary_score_interface)
    )
    if not full and recall:
        # No paper rows; the decision models that the main figure omits stay
        # when they are on a recall frontier.
        on_frontier = frame["on_demand_frontier"] | frame["committed_frontier"]
        included &= ~frame["monitor"].isin(MAIN_FIGURE_OMISSIONS) | on_frontier
    elif not full:
        paper = frame["origin"].eq("Paper") & included
        paper_frontier = pd.Series(False, index=frame.index)
        paper_frontier[paper] = pareto_frontier_mask(
            frame.loc[paper, "cost_per_1k"].to_numpy(),
            frame.loc[paper, "mean_ood_pauroc_at_20"].to_numpy(),
        )
        included &= ~frame["monitor"].isin(MAIN_FIGURE_OMISSIONS) & (
            ~paper | paper_frontier | frame["monitor"].isin(PAPER_COMPARISON_MONITORS)
        )
    selected = frame.loc[included].copy()
    selected["category"] = np.select(
        [
            selected["origin"].eq("Paper"),
            selected["monitor"].isin(GLEIPNIR_METHODS),
        ],
        ["Paper", "Gleipnir"],
        default="Other",
    )
    return selected


def _label_obstacles(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Sample points and frontier segments for label collision avoidance."""
    x_parts = [frame["cost_per_1k"].to_numpy()]
    y_parts = [frame["mean_ood_pauroc_at_20"].to_numpy()]
    segments = []
    for column in ("on_demand_frontier", "committed_frontier"):
        frontier = frame.loc[frame[column]].sort_values("cost_per_1k")
        segments += zip(
            frontier.iloc[:-1].iterrows(), frontier.iloc[1:].iterrows(), strict=True
        )
    for (_, start), (_, end) in segments:
        fractions = np.linspace(0.1, 0.9, 9)
        start_cost = float(start["cost_per_1k"])
        end_cost = float(end["cost_per_1k"])
        x_parts.append(
            np.exp(
                np.log(start_cost) + fractions * (np.log(end_cost) - np.log(start_cost))
            )
        )
        start_score = float(start["mean_ood_pauroc_at_20"])
        end_score = float(end["mean_ood_pauroc_at_20"])
        y_parts.append(start_score + fractions * (end_score - start_score))
    return np.concatenate(x_parts), np.concatenate(y_parts)


def _improvement_pairs(frame: pd.DataFrame) -> list[tuple[pd.Series, pd.Series]]:
    """Return available matched base-to-Gleipnir point pairs."""
    pairs = []
    for base_monitor, method_monitor in BASE_TO_METHOD.items():
        base = frame.loc[frame["monitor"].eq(base_monitor)]
        method = frame.loc[frame["monitor"].eq(method_monitor)]
        if len(base) == 1 and len(method) == 1:
            pairs.append((base.iloc[0], method.iloc[0]))
    return pairs


def _paper_frontier(frame: pd.DataFrame) -> pd.DataFrame:
    """Recompute the historical frontier using only visible paper points."""
    paper = frame.loc[frame["origin"].eq("Paper")].copy()
    paper["paper_frontier"] = pareto_frontier_mask(
        paper["cost_per_1k"].to_numpy(),
        paper["mean_ood_pauroc_at_20"].to_numpy(),
    )
    return paper.loc[paper["paper_frontier"]].sort_values("cost_per_1k")


def _draw_cost_callout(axis: plt.Axes, frame: pd.DataFrame) -> float | None:
    """Arrow from the reference monitor to Gleipnir 27B; returns the cost ratio."""
    source = frame.loc[frame["monitor"].eq(COST_CALLOUT[0])]
    target = frame.loc[frame["monitor"].eq(COST_CALLOUT[1])]
    if len(source) != 1 or len(target) != 1:
        return None
    source, target = source.iloc[0], target.iloc[0]
    start = (source["cost_per_1k"], source["mean_ood_pauroc_at_20"])
    end = (target["cost_per_1k"], target["mean_ood_pauroc_at_20"])
    axis.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#374151",
            "linewidth": 1.8,
            "mutation_scale": 16,
            "shrinkA": 9,
            "shrinkB": 11,
            "connectionstyle": "arc3,rad=0.04",
        },
        zorder=2,
    )
    ratio = source["cost_per_1k"] / target["cost_per_1k"]
    axis.text(
        np.sqrt(start[0] * end[0]),
        # Just under the arc, which bows above the chord at its midpoint.
        (start[1] + end[1]) / 2 + 0.005,
        f"{ratio:.0f}× cheaper",
        fontsize=13,
        fontweight="bold",
        color="#111827",
        ha="center",
        va="top",
        zorder=4,
    )
    return ratio


def _one_significant_figure(value: float) -> float:
    """Round to one significant figure for headline text (188 -> 200)."""
    return round(value, -int(np.floor(np.log10(abs(value)))))


def plot_frontier(
    frame: pd.DataFrame, *, full: bool = False, report: bool = False
) -> plt.Figure:
    """Build the publication-ready OOD frontier plot."""
    frame = select_plot_points(frame, full=full)
    set_plot_style()
    figure, axis = plt.subplots(figsize=(10.5, 6.6) if report else (14.2, 8.5))
    axis.set_xscale("log")
    axis.set_xticks([0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0])
    axis.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"${value:g}"))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    axis.set_xlim(
        frame["cost_per_1k"].min() / 1.35,
        # The report's smaller canvas needs more room for the marker of the
        # most expensive point at the right edge.
        max(100.0, frame["cost_per_1k"].max() * (1.15 if report else 1.03)),
    )
    recall = frame.attrs.get("metric") == "recall"
    if recall:
        axis.set_ylim(RECALL_MIN_PLOTTED - 0.02, 0.92)
        axis.set_xlim(frame["cost_per_1k"].min() / 1.35, 40.0)
    else:
        axis.set_ylim(MIN_PLOTTED_PERFORMANCE - 0.02, 0.99)

    frontier = frame.loc[frame["on_demand_frontier"]].sort_values("cost_per_1k")
    committed_frontier = frame.loc[frame["committed_frontier"]].sort_values(
        "cost_per_1k"
    )
    paper_frontier = frame.iloc[:0] if recall else _paper_frontier(frame)
    axis.plot(
        paper_frontier["cost_per_1k"],
        paper_frontier["mean_ood_pauroc_at_20"],
        color=ORIGIN_PALETTE["Paper"],
        linestyle=(0, (1.5, 2.4)),
        linewidth=1.8,
        alpha=0.72,
        zorder=0,
    )
    axis.plot(
        frontier["cost_per_1k"],
        frontier["mean_ood_pauroc_at_20"],
        color="#374151",
        linewidth=2.3,
        alpha=0.82,
        zorder=1,
    )
    axis.plot(
        committed_frontier["cost_per_1k"],
        committed_frontier["mean_ood_pauroc_at_20"],
        color="#374151",
        linestyle=(0, (5, 3)),
        linewidth=2.0,
        alpha=0.7,
        zorder=1,
    )

    for base, method in _improvement_pairs(frame):
        axis.annotate(
            "",
            xy=(method["cost_per_1k"], method["mean_ood_pauroc_at_20"]),
            xytext=(base["cost_per_1k"], base["mean_ood_pauroc_at_20"]),
            arrowprops={
                "arrowstyle": "-|>",
                "color": ORIGIN_PALETTE["Gleipnir"],
                "linestyle": (0, (3, 2)),
                "linewidth": 2.0,
                "mutation_scale": 14,
                "shrinkA": 9,
                "shrinkB": 9,
            },
            zorder=2,
        )
        # Inline label along the arrow, past its midpoint so it clears d1 in
        # the full figure. The tangent of a straight segment on log-x axes, in
        # data units at x, is (x * ln(x1 / x0), y1 - y0); the transform
        # rotates it to display.
        x0, x1 = base["cost_per_1k"], method["cost_per_1k"]
        y0, y1 = base["mean_ood_pauroc_at_20"], method["mean_ood_pauroc_at_20"]
        position = (
            REPORT_DISTILLATION_LABEL_POSITION
            if report
            else DISTILLATION_LABEL_POSITION
        )
        x_mid = x0 * (x1 / x0) ** position
        y_mid = y0 + position * (y1 - y0)
        angle = np.degrees(np.arctan2(y1 - y0, x_mid * np.log(x1 / x0)))
        if angle > 90:
            angle -= 180
        elif angle < -90:
            angle += 180
        axis.text(
            x_mid,
            y_mid,
            "distillation + serving",
            rotation=angle,
            transform_rotates_text=True,
            rotation_mode="anchor",
            fontsize=9.5 if report else 10.5,
            fontweight="bold",
            color=ORIGIN_PALETTE["Gleipnir"],
            ha="center",
            # In the report the label sits beside the arrow, which is
            # shorter than the label on the smaller canvas.
            va="bottom" if report else "center",
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.9,
            },
            zorder=2.5,
        )

    cost_ratio = _draw_cost_callout(axis, frame)
    manual_labels = {
        **MANUAL_COMPARISON_LABELS,
        **(REPORT_LABEL_OVERRIDES if report else {}),
        **(RECALL_LABEL_OVERRIDES if recall else {}),
    }
    # Direction cue in the empty upper-left corner.
    axis.annotate(
        "Better",
        xy=(0.015, 0.975),
        xytext=(0.085, 0.86),
        xycoords="axes fraction",
        textcoords="axes fraction",
        fontsize=13,
        fontweight="bold",
        color="#6B7280",
        ha="center",
        va="center",
        arrowprops={
            "arrowstyle": "-|>",
            "color": "#6B7280",
            "linewidth": 1.8,
            "mutation_scale": 16,
            "shrinkA": 12,
            "shrinkB": 0,
        },
        zorder=2,
    )

    committed = frame["pricing"].eq("committed")
    for category, group in frame.loc[~committed].groupby("category", sort=False):
        sns.scatterplot(
            data=group,
            x="cost_per_1k",
            y="mean_ood_pauroc_at_20",
            color=CATEGORY_PALETTE[category],
            marker=CATEGORY_MARKERS[category],
            s=92,
            alpha=0.78,
            edgecolor="#374151",
            linewidth=0.65,
            legend=False,
            ax=axis,
            zorder=2,
        )
        group_frontier = group.loc[group["computed_frontier"]]
        sns.scatterplot(
            data=group_frontier,
            x="cost_per_1k",
            y="mean_ood_pauroc_at_20",
            color=CATEGORY_PALETTE[category],
            marker=CATEGORY_MARKERS[category],
            s=165,
            edgecolor="#111827",
            linewidth=1.5,
            legend=False,
            ax=axis,
            zorder=3,
        )
    for _, row in frame.loc[committed].iterrows():
        axis.scatter(
            row["cost_per_1k"],
            row["mean_ood_pauroc_at_20"],
            marker="D",
            s=165 if row["computed_frontier"] else 92,
            # Same style as the on-demand Gleipnir points; the asterisk in the
            # label marks the committed-rate pricing.
            facecolor=ORIGIN_PALETTE["Gleipnir"],
            edgecolor="#111827" if row["computed_frontier"] else "#374151",
            linewidth=1.5 if row["computed_frontier"] else 0.65,
            zorder=3,
        )

    labelled = frame.loc[
        frame["computed_frontier"]
        | frame["origin"].eq("Gleipnir")
        | frame["monitor"].isin(PAPER_COMPARISON_MONITORS)
    ].sort_values("cost_per_1k")
    if not full:
        labelled = labelled.loc[~labelled["monitor"].isin(MAIN_FIGURE_UNLABELLED)]
    label_bbox = {
        "boxstyle": "round,pad=0.12",
        "facecolor": "white",
        "edgecolor": "none",
        "alpha": 0.84,
    }
    labels = []
    target_x = []
    target_y = []
    for label_index, (_, row) in enumerate(labelled.iterrows()):
        is_frontier = bool(row["computed_frontier"])
        monitor = str(row["monitor"])
        if monitor == "Qwen3.5-4B base":
            axis.annotate(
                _display_label(monitor),
                (row["cost_per_1k"], row["mean_ood_pauroc_at_20"]),
                xytext=(10, -10),
                textcoords="offset points",
                fontsize=11.5,
                fontweight="bold",
                color="#111827",
                ha="left",
                va="top",
                bbox=label_bbox,
                zorder=4,
            )
            continue
        if monitor in manual_labels:
            placement = manual_labels[monitor]
            axis.annotate(
                _display_label(monitor),
                (row["cost_per_1k"], row["mean_ood_pauroc_at_20"]),
                xytext=placement["xytext"],
                textcoords="offset points",
                fontsize=11.5,
                fontweight="bold",
                color="#111827" if is_frontier else "#4B5563",
                ha=placement["ha"],
                va=placement["va"],
                bbox=label_bbox,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "#9CA3AF",
                    "linewidth": 0.7,
                },
                zorder=4,
            )
            continue
        vertical_offset = 0.018 if label_index % 2 == 0 else -0.018
        labels.append(
            axis.text(
                row["cost_per_1k"] * 1.02,
                row["mean_ood_pauroc_at_20"] + vertical_offset,
                _display_label(monitor),
                fontsize=11.5,
                fontweight="bold",
                color="#111827" if is_frontier else "#4B5563",
                ha="center",
                va="center",
                bbox=label_bbox,
                zorder=4,
            )
        )
        target_x.append(float(row["cost_per_1k"]))
        target_y.append(float(row["mean_ood_pauroc_at_20"]))
    obstacle_x, obstacle_y = _label_obstacles(frame)
    random_state = np.random.get_state()
    np.random.seed(20260830)
    try:
        adjust_text(
            labels,
            x=obstacle_x,
            y=obstacle_y,
            target_x=np.asarray(target_x),
            target_y=np.asarray(target_y),
            ax=axis,
            expand=(1.3, 1.5),
            force_text=(0.75, 1.1),
            force_static=(0.65, 0.95),
            force_pull=(0.01, 0.015),
            max_move=(32, 32),
            min_arrow_len=4,
            iter_lim=1000,
            prevent_crossings=True,
            arrowprops={
                "arrowstyle": "-",
                "color": "#9CA3AF",
                "linewidth": 0.7,
            },
        )
    finally:
        np.random.set_state(random_state)
    if report:
        # Shorter, smaller axis titles in the report's terms; the caption
        # names the log scale.
        axis.set_xlabel("Inference cost (USD per 1,000 evaluations)", fontsize=14)
        axis.set_ylabel(
            "Mean-OOD recall at 1% FPR" if recall else "Mean-OOD pAUROC@20",
            fontsize=14,
        )
    else:
        axis.set_xlabel("Inference cost (USD per 1,000 evaluations; log scale)")
        axis.set_ylabel("Detection performance\n(pAUROC@20, mean over OOD sources)")
    # The title states the finding; the subtitle says what is plotted. The
    # report's caption does both instead.
    if not report:
        _draw_slide_title(axis, cost_ratio)
    axis.grid(which="major", color="#D1D5DB", linewidth=0.8, alpha=0.8)
    axis.grid(which="minor", axis="x", color="#E5E7EB", linewidth=0.5, alpha=0.5)
    _draw_legends(figure, axis, report=report, recall=recall)
    return figure


def _draw_slide_title(axis: plt.Axes, cost_ratio: float | None) -> None:
    axis.set_title(
        "Our distilled decision monitor matches the best reasoning monitor"
        f" at ~{_one_significant_figure(cost_ratio):g}× lower cost"
        if cost_ratio
        else "Monitoring cost and performance on tool trajectories",
        loc="left",
        fontsize=20.5,
        fontweight="bold",
        pad=23,
    )
    axis.text(
        0.0,
        1.015,
        "Monitoring agent tool trajectories for sabotage · mean over six held-out"
        " (OOD) AI control benchmarks, e.g. SHADE-Arena and AgentDojo",
        transform=axis.transAxes,
        fontsize=11.5,
        fontweight="bold",
        color="#4B5563",
    )


def _draw_legends(
    figure: plt.Figure, axis: plt.Axes, *, report: bool, recall: bool = False
) -> None:
    legend_handles = [
        Line2D(
            [],
            [],
            marker=CATEGORY_MARKERS[category],
            linestyle="none",
            markerfacecolor=color,
            markeredgecolor="#374151",
            markeredgewidth=0.65,
            markersize=10.5,
            label=CATEGORY_LABELS[category],
        )
        for category in LEGEND_ORDER
        for color in [CATEGORY_PALETTE[category]]
    ]
    # The frontier entries form their own titled legend under the main one,
    # ordered from the prior frontier to the new ones.
    frontier_handles = [
        Line2D(
            [],
            [],
            color=ORIGIN_PALETTE["Paper"],
            linestyle=(0, (1.5, 2.4)),
            linewidth=2.0,
            label="Prior frontier (Sinha et al.)",
        ),
        Line2D(
            [],
            [],
            color="#374151",
            linewidth=2.5,
            label="On-demand rate" if report else "Available now / on-demand GPUs",
        ),
        Line2D(
            [],
            [],
            color="#374151",
            linestyle=(0, (5, 3)),
            linewidth=2.2,
            label="Committed-use rate*" if report else "At scale / reserved GPUs*",
        ),
    ]
    legend_style = {
        "frameon": True,
        "prop": {"size": 13.5, "weight": "bold"},
        "handlelength": 2.2,
        "labelspacing": 0.65,
        "title_fontproperties": {"size": 13.5, "weight": "bold"},
        "alignment": "left",
    }
    if report and recall:
        # No paper rows: one row with the two monitor types and two frontiers.
        axis.legend(
            handles=legend_handles[1:] + frontier_handles[1:],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=4,
            frameon=False,
            prop={"size": 13, "weight": "bold"},
            handlelength=2.2,
            columnspacing=1.4,
        )
        figure.tight_layout()
        return
    if report:
        # One legend above the axes: monitor types in the first row, frontiers
        # in the second. Legend columns fill top to bottom.
        handles = [
            handle
            for pair in zip(legend_handles, frontier_handles, strict=True)
            for handle in pair
        ]
        axis.legend(
            handles=handles,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.01),
            ncol=3,
            frameon=False,
            prop={"size": 13, "weight": "bold"},
            handlelength=2.2,
            columnspacing=1.6,
            labelspacing=0.5,
        )
        figure.tight_layout()
        return
    figure.tight_layout()
    # Stack the category legend above the frontier legend, both right-aligned
    # and as wide as the wider of the two.
    renderer = figure.canvas.get_renderer()

    def axes_box(legend):
        return legend.get_window_extent(renderer).transformed(axis.transAxes.inverted())

    frontier_legend = axis.legend(
        handles=frontier_handles, loc="lower right", title="Frontier", **legend_style
    )
    category_legend = axis.legend(
        handles=legend_handles, loc="lower right", title="Monitor type", **legend_style
    )
    frontier_box, category_box = axes_box(frontier_legend), axes_box(category_legend)
    width = max(frontier_box.width, category_box.width)
    frontier_legend = axis.legend(
        handles=frontier_handles,
        title="Frontier",
        loc="lower left",
        bbox_to_anchor=(frontier_box.x1 - width, frontier_box.y0, width, 0),
        mode="expand",
        borderaxespad=0,
        **legend_style,
    )
    axis.add_artist(frontier_legend)
    axis.legend(
        handles=legend_handles,
        title="Monitor type",
        loc="lower left",
        bbox_to_anchor=(frontier_box.x1 - width, frontier_box.y1 + 0.012, width, 0),
        mode="expand",
        borderaxespad=0,
        **legend_style,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help="Markdown registry containing the canonical reference table",
    )
    parser.add_argument(
        "--output",
        type=Path,
        action="append",
        help=(
            "Output image path; repeat for multiple formats. Defaults to both "
            "PNG and SVG."
        ),
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Plot every registry point (the appendix figure)",
    )
    parser.add_argument(
        "--recall",
        action="store_true",
        help="Plot recall at 1%% FPR instead of pAUROC@20 (with --report)",
    )
    parser.add_argument(
        "--report",
        action="store_true",
        help="Plot the technical report's version of the main figure",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frame = load_frontier_registry(args.source)
    if args.recall:
        frame = recall_frame(frame)
    plotted = select_plot_points(frame, full=args.full)
    omitted_count = len(frame) - len(plotted)
    if args.report and args.recall:
        default_outputs = RECALL_REPORT_OUTPUTS
    elif args.report:
        default_outputs = REPORT_OUTPUTS
    elif args.full:
        default_outputs = FULL_OUTPUTS
    else:
        default_outputs = [DEFAULT_OUTPUT, DEFAULT_VECTOR_OUTPUT]
    outputs = args.output or default_outputs
    frontier_count = int(plotted["computed_frontier"].sum())
    for output_path in outputs:
        output = save_figure(
            plot_frontier(frame, full=args.full, report=args.report), output_path
        )
        print(
            f"Wrote {output} from {len(plotted)} plotted points "
            f"({frontier_count} frontier; {omitted_count} omitted)."
        )


if __name__ == "__main__":
    main()

"""Project-page figure: time to score one prompt against its length, 32K to 1M tokens.

Uses Gleipnir 1's length sweep and the same sweep of Gleipnir 2's image
2.0, all on a B200, prefix caching off.

    python -m experiments.serving.qwen4_latency.plot_page_long_prompts OUT.svg
"""

from __future__ import annotations

import sys

from experiments.serving.qwen4_latency.plot_length_sweep import (
    ROOT,
    gleipnir1,
    gleipnir2,
)

OURS = ROOT / "results/gleipnir2_b200/release_2.0/lengths.json"
SHORTEST = 32_768


def main(out: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    series = [
        ("Gleipnir 27B", gleipnir1("27b_fast_giga"), "#4d4d4d", "s"),
        ("Gleipnir 4B", gleipnir1("4b_fast_g2048e_giga"), "#8c8c8c", "o"),
        ("Gleipnir 2 35B", gleipnir2(OURS), "#d1495b", "D"),
    ]
    # Text as paths needs no fonts; fixed ids and no date keep reruns identical.
    plt.rcParams.update({"font.size": 12, "svg.hashsalt": "gleipnir"})
    fig, axis = plt.subplots(figsize=(7.2, 4.2))
    for label, data, color, marker in series:
        tokens = [t for t in sorted(data) if t >= SHORTEST]
        axis.plot(
            tokens,
            [data[t] for t in tokens],
            marker=marker,
            ms=5,
            lw=2,
            color=color,
            label=label,
        )
        axis.annotate(
            f"{data[tokens[-1]]:.0f} s",
            (tokens[-1], data[tokens[-1]]),
            xytext=(9, 0),
            textcoords="offset points",
            va="center",
            color=color,
            weight="bold",
        )
        print(label, {t: round(data[t], 3) for t in tokens})
    axis.set_xticks(
        [0, 2**18, 2**19, 3 * 2**18, 2**20], ["0", "256K", "512K", "768K", "1M"]
    )
    axis.set_xlim(0, 2**20 * 1.1)
    axis.set_ylim(0, 135)
    axis.set_xlabel("Prompt length (tokens)")
    axis.set_ylabel("Time to score (seconds)")
    axis.grid(True, alpha=0.3)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(out, metadata={"Date": None} if out.endswith(".svg") else None)


if __name__ == "__main__":
    main(sys.argv[1])

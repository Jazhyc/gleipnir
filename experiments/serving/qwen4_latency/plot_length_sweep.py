"""Single-request latency by prompt length: Gleipnir 1 (released 4B and 27B,
B200, `results/serving_concurrency/giga01`) against Gleipnir 2 35B on the
adopted stack (B300, `results/qwen4_latency/length_sweep/adopted`). Same
synthetic text and lengths, text requests, medians of the timed repeats.

    python -m experiments.serving.qwen4_latency.plot_length_sweep
"""

from __future__ import annotations

import json
import statistics

from gleipnir.repository import repo_root

ROOT = repo_root(__file__)
G1 = ROOT / "results/serving_concurrency/giga01"
OURS = ROOT / "results/qwen4_latency/length_sweep/adopted/lengths.json"
OUT = ROOT / "results/qwen4_latency/length_sweep"
NATIVE_G1 = 262_144


def gleipnir1(name: str) -> dict[int, float]:
    """Native RoPE below 262,144 tokens, YaRN from there (as in the report)."""
    out = {}
    for phase in ("native", "yarn"):
        path = G1 / f"{name}_{phase}/lengths.json"
        for row in json.loads(path.read_text())["measurements"]:
            tokens = row["prompt_tokens"]
            if "latency_seconds" in row and (phase == "yarn" or tokens < NATIVE_G1):
                out[tokens] = statistics.median(row["latency_seconds"])
    return out


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ours = {
        row["prompt_tokens"]: statistics.median(row["latency_seconds"])
        for row in json.loads(OURS.read_text())["measurements"]
    }
    series = [
        ("Gleipnir 1 4B (B200)", gleipnir1("4b_fast_g2048e_giga"), "#8c8c8c", "o"),
        ("Gleipnir 1 27B (B200)", gleipnir1("27b_fast_giga"), "#4d4d4d", "s"),
        ("Gleipnir 2 35B (B300)", ours, "#d1495b", "D"),
    ]
    plt.rcParams.update({"font.size": 10, "svg.fonttype": "none"})
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    for label, data, color, marker in series:
        tokens = sorted(data)
        left.plot(
            tokens, [data[t] for t in tokens], marker=marker, ms=4, color=color,
            label=label,
        )  # fmt: skip
        right.plot(
            tokens, [t / data[t] / 1000 for t in tokens], marker=marker, ms=4,
            color=color, label=label,
        )  # fmt: skip
    for axis in (left, right):
        axis.set_xscale("log", base=2)
        axis.set_xlabel("prompt tokens")
        axis.grid(True, which="major", alpha=0.3)
        axis.set_xticks([2**i for i in range(8, 21, 2)])
        axis.set_xticklabels(["256", "1K", "4K", "16K", "64K", "256K", "1M"])
    left.set_yscale("log")
    left.set_ylabel("latency, s (one request)")
    right.set_ylabel("prompt tokens/s (thousands)")
    left.legend(frameon=False, loc="upper left")
    fig.suptitle(
        "Gleipnir 2 35B scores a 1M-token prompt in 13 s: 2.8× faster than "
        "Gleipnir 1 4B, 9.6× faster than 27B",
        fontsize=11,
    )
    fig.text(
        0.5, 0.005,
        "Same synthetic text, one request at a time, text requests. Gleipnir 1 "
        "uses YaRN from 256K tokens; Gleipnir 2 is native to 1M\n(top point "
        "1,048,575 tokens). Different GPUs: Gleipnir 1 on a B200, Gleipnir 2 "
        "on a B300.",
        ha="center", fontsize=8, color="#555555",
    )  # fmt: skip
    fig.tight_layout(rect=(0, 0.07, 1, 0.95))
    for suffix in ("svg", "png"):
        fig.savefig(OUT / f"length_sweep_vs_gleipnir1.{suffix}", dpi=150)
    print(OUT / "length_sweep_vs_gleipnir1.svg")


if __name__ == "__main__":
    main()

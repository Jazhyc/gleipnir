"""Short tests of two ways to use the scorer that predicts the reads.

python -m experiments.training.tokengate_pilot.start_tests variants FILE
python -m experiments.training.tokengate_pilot.start_tests third FILE --results DIR
python -m experiments.training.tokengate_pilot.start_tests judge DIR [--zero DIR]

``variants`` writes the input of ``gate_tests.py``: three seeds each of the
informed start (gate and adapter train together from the trained scorer) and of
the frozen scorer (only the adapter trains). The zero start is the matching
tests' plain runs, on the same rows, seeds and settings. ``third`` writes the
third seeds of the arms that two seeds have not ruled out. ``judge`` applies the
rule in the README.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from experiments.training.tokengate_pilot.match_tests import COMMON, SEEDS

SCORER = "results/tokengate_pilot/scorers/l3/scorer-token.pt"
ZERO = Path("results/tokengate_pilot/match-tests")
# At the usual 1e-4 a short test moves the readout by over half its trained size.
SCORER_LR = 1e-5
FADE_IN = 60  # of the 240 steps
MARGIN = 0.02  # of loss at 25% kept
STOP_LOSS = 0.29  # mean loss at 25% kept that ends an arm after two seeds
ARMS = ("informed", "frozen")


def variants() -> list[dict[str, Any]]:
    informed = {"matrix_lr": SCORER_LR, "readout_lr": SCORER_LR, "fade_in": FADE_IN}
    out = []
    for seed in SEEDS:
        shared = {**COMMON, "seed": seed, "start": SCORER}
        frozen = {"name": f"frozen-s{seed}", **shared, "frozen": True}
        if seed == SEEDS[0]:  # the start itself, before any training
            frozen["check_start"] = True
        out += [{"name": f"informed-s{seed}", **shared, **informed}, frozen]
    return out


def rows(folder: Path, arm: str) -> dict[str, np.ndarray]:
    """Each policy's losses, ``[seeds, rows]``, for the seeds that ran."""
    files = [folder / f"rows-{arm}-s{s}.json" for s in SEEDS]
    runs = [json.loads(f.read_text()) for f in files if f.is_file()]
    return {k: np.array([r[k] for r in runs]) for k in runs[0]}


def stopped(losses: dict[str, np.ndarray]) -> bool:
    """Whether an arm's first two seeds rule it out: it loses to random blocks
    in either, or its mean loss is above ``STOP_LOSS``."""
    gate, chance = (losses[f"{k}-0.25"][:2].mean(1) for k in ("gate", "random"))
    if len(gate) != 2:
        raise ValueError("the rule applies after two seeds")
    return bool((gate >= chance).any() or gate.mean() > STOP_LOSS)


def judge(
    zero: dict[str, np.ndarray], arms: dict[str, dict[str, np.ndarray]]
) -> dict[str, Any]:
    """Losses by seed, each arm's lead over the zero start at 25% kept with an
    interval over seeds and rows, and whether it passes the rule."""
    pick = np.random.default_rng(0)
    out: dict[str, Any] = {}
    for name, losses in {"zero": zero, **arms}.items():
        if any(v.shape[1] != zero["full"].shape[1] for v in losses.values()):
            raise ValueError("the arms scored different rows")
        seeds = {k: v.mean(1) for k, v in losses.items()}
        out[name] = {
            "loss": {k: float(v.mean()) for k, v in seeds.items()},
            "by_seed": {k: v.tolist() for k, v in seeds.items()},
            "gap_to_full": float((seeds["gate-0.25"] - seeds["full"]).mean()),
        }
        if name == "zero":
            continue
        ours, theirs = losses["gate-0.25"], zero["gate-0.25"]
        width = ours.shape[1]
        draws = []
        for _ in range(2000):
            columns = pick.integers(0, width, width)
            a, b = (
                x[pick.integers(0, len(x), len(x))][:, columns].mean()
                for x in (ours, theirs)
            )
            draws.append(b - a)
        low, high = np.quantile(draws, (0.025, 0.975))
        lead = float(theirs.mean() - ours.mean())
        ahead = bool((seeds["gate-0.25"] < seeds["random-0.25"]).all())
        out[name] |= {
            "lead_over_zero": lead,
            "low": float(low),
            "high": float(high),
            "beats_random_in_every_seed": ahead,
            "seeds": len(ours),
            "passed": lead >= MARGIN and ahead and len(ours) == len(SEEDS),
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("variants", "third", "judge"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--zero", type=Path, default=ZERO)
    parser.add_argument("--results", type=Path, help="the first two seeds' output")
    args = parser.parse_args()
    if args.mode == "third":
        going = [a for a in ARMS if not stopped(rows(args.results, a))]
        names = [f"{a}-s{SEEDS[2]}" for a in going]
        chosen = [v for v in variants() if v["name"] in names]
        args.path.write_text(json.dumps(chosen, indent=2) + "\n")
        print("third seeds:", names)
        return
    if args.mode == "variants":
        args.path.write_text(json.dumps(variants(), indent=2) + "\n")
        return
    result = judge(rows(args.zero, "plain"), {a: rows(args.path, a) for a in ARMS})
    (args.path / "judged.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

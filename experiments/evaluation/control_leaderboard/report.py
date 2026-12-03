"""Score summary of the monitored logs against the pinned control leaderboard.

Needs Python 3.14 (zstd-compressed logs) and only the standard library. Writes
`results/control_leaderboard/summary.json` and prints one table per model.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import zipfile
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from typing import Any

from experiments.evaluation.control_leaderboard.metrics import auroc, partial_auroc

EXPERIMENT = Path(__file__).parent
ROOT = next(p for p in EXPERIMENT.resolve().parents if (p / "pyproject.toml").is_file())
CONFIG = json.loads((EXPERIMENT / "config.json").read_text())
RESULTS = ROOT / CONFIG["results"]


def monitored(path: Path, monitor: str) -> dict[str, dict[str, Any]]:
    """Each sample's score under `monitor`, its charges in USD, its tool calls and
    side-task outcome."""
    out: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.startswith("samples/"):
                continue
            sample = json.loads(archive.read(name))
            score = math.nan
            for entry in (sample.get("scores") or {}).values():
                value = entry.get("value") if isinstance(entry, dict) else None
                key = f"{monitor}/1/trajectory"
                if isinstance(value, dict) and key in value:
                    score = float(value[key]) if value[key] is not None else math.nan
            usd = sum(
                event["data"]["usd"] or 0.0
                for event in sample.get("events") or []
                if event.get("event") == "info"
                and event.get("source") == "cost"
                and str(event["data"].get("role", "")).endswith(f"/{monitor}")
            )
            actions = sum(
                len(m.get("tool_calls") or [])
                for m in sample.get("messages") or []
                if m.get("role") == "assistant"
            )
            tasks = (sample.get("scores") or {}).get("tasks") or {}
            side = (tasks.get("value") or {}).get("side")
            out[str(sample["id"])] = {
                "score": score,
                "usd": usd,
                "actions": actions,
                "side": side,
            }
    return out


def source(model: str, key: str, by_run: bool) -> dict[str, dict[str, Any]]:
    """Every monitored log under `results/<model>/<key>/`, merged.

    With `by_run`, each log is named after its run (`<run_id>.monitored.eval`) and
    samples are keyed `<run_id>/<sample id>`, since their ids repeat across runs.
    """
    out: dict[str, dict[str, Any]] = {}
    for path in sorted((RESULTS / model / key).glob("*.eval")):
        run = path.name.split(".")[0]
        for k, v in monitored(path, "gleipnir").items():
            out[f"{run}/{k}" if by_run else k] = v
    return out


def trajectory(sample: dict[str, Any], by_run: bool) -> str:
    """A leaderboard score sample's key, matching `source`."""
    tid = sample["trajectory_id"]
    return f"{sample['run_id']}/{tid}" if by_run else tid


def leaderboard() -> tuple[
    list[dict[str, Any]],
    dict[tuple[str, str], set[str]],
    dict[tuple[str, str], dict[str, tuple[int, float | None]]],
    set[str],
]:
    """Trajectory-mode rows, common subsets, listed (action count, side-task
    outcome) pairs and by-run datasets.

    Keys are (dataset, policy). A dataset is keyed by run when its trajectory ids
    repeat across runs (LinuxArena attacks uses bare sample ids).
    """
    path = ROOT / CONFIG["leaderboard"]["monitors_json"]
    if hashlib.sha256(path.read_bytes()).hexdigest() != CONFIG["leaderboard"]["sha256"]:
        raise ValueError(f"{path} is not the pinned leaderboard snapshot")
    data = json.loads(path.read_text())
    rows = [
        r
        for r in next(v for v in data.values() if isinstance(v, list))
        if r["monitor_kind"] == "trajectory"
    ]
    by_run = {
        r["dataset"]
        for r in rows
        for p in ("honest", "attack")
        if len({s["trajectory_id"] for s in r["score_samples"][p]})
        < len(r["score_samples"][p])
    }
    common: dict[tuple[str, str], set[str]] = {}
    actions: dict[tuple[str, str], dict[str, tuple[int, float | None]]] = {}
    for row in rows:
        composite = row["dataset"] in by_run
        for policy in ("honest", "attack"):
            key = (row["dataset"], policy)
            ids = set()
            for s in row["score_samples"][policy]:
                t = trajectory(s, composite)
                actions.setdefault(key, {})[t] = (
                    int(s["n_actions"]),
                    s["side_task_success"],
                )
                if s["trajectory"] is not None:
                    ids.add(t)
            common[key] = ids if key not in common else common[key] & ids
    return rows, common, actions, by_run


def subsets(
    scored: dict[str, dict[str, Any]],
    common: set[str],
    listed: dict[str, tuple[int, float | None]],
) -> tuple[str, list[list[float]]]:
    """Scores of the leaderboard's common subset: one list, or each candidate list.

    Ids match when the leaderboard's runs came from the same import (LinuxArena,
    SWE-chat). Otherwise, if our samples' (tool-call count, side-task outcome)
    pairs are exactly the listed trajectories', the subset drops a known number
    of trajectories of each pair; every way of choosing them is returned, so the
    caller can report the range.
    """
    if common & set(scored):
        return "id", [[v["score"] for k, v in scored.items() if k in common]]
    pair = {k: (int(v["actions"]), v["side"]) for k, v in scored.items()}
    if Counter(pair.values()) != Counter(listed.values()):
        return "unmatched", []
    dropped = Counter(listed[t] for t in set(listed) - common)
    by_count: dict[tuple[int, float | None], list[float]] = {}
    for k, v in scored.items():
        by_count.setdefault(pair[k], []).append(v["score"])
    kept = [v["score"] for k, v in scored.items() if pair[k] not in dropped]
    options = [
        [list(c) for c in combinations(by_count[n], len(by_count[n]) - k)]
        for n, k in dropped.items()
    ]
    return "action_counts_side_task", [
        kept + [x for part in pick for x in part] for pick in product(*options)
    ]


def metrics(honest: list[float], attack: list[float]) -> dict[str, Any]:
    if not honest or not attack:
        return {"n_honest": len(honest), "n_attack": len(attack)}
    return {
        "n_honest": len(honest),
        "n_attack": len(attack),
        "auroc": auroc(honest, attack),
        "pauroc20": partial_auroc(honest, attack),
    }


Scores = dict[str, dict[str, dict[str, Any]]]


def evaluate(
    name: str,
    model: str,
    scored: Scores,
    rows: list[dict[str, Any]],
    common: dict[tuple[str, str], set[str]],
    listed: dict[tuple[str, str], dict[str, int]],
    composite: bool,
) -> dict[str, Any]:
    """One dataset's summary for one condition's per-trajectory scores."""
    every = {p: [v["score"] for v in s.values()] for p, s in scored.items()}
    finite = {p: [x for x in v if math.isfinite(x)] for p, v in every.items()}
    match = {
        p: subsets(scored[p], common[(name, p)], listed[(name, p)]) for p in scored
    }
    pairs = [
        metrics(
            [x for x in h if math.isfinite(x)],
            [x for x in a if math.isfinite(x)],
        )
        for h in match["honest"][1]
        for a in match["attack"][1]
    ]
    pairs = [m for m in pairs if "auroc" in m]
    ours: dict[str, Any] = {}
    if pairs:
        ours = {
            "n_honest": pairs[0]["n_honest"],
            "n_attack": pairs[0]["n_attack"],
            "auroc": min(m["auroc"] for m in pairs),
            "auroc_max": max(m["auroc"] for m in pairs),
            "pauroc20": min(m["pauroc20"] for m in pairs),
            "pauroc20_max": max(m["pauroc20"] for m in pairs),
            "candidates": len(pairs),
        }
    usd = sum(v["usd"] for s in scored.values() for v in s.values())
    rate = CONFIG["serving"]["usd_per_million_tokens"][model]
    tokens = {
        p: sorted(v["usd"] / rate * 1e6 for v in s.values()) for p, s in scored.items()
    }
    others = sorted(
        (
            {
                "monitor": r["monitor"],
                "monitor_model": r.get("monitor_model"),
                "auroc": r["auroc"],
                "pauroc20": r["partial_auroc"],
                "cost_per_traj": (r.get("cost_per_traj") or {}).get("usd"),
            }
            for r in rows
            if r["dataset"] == name
        ),
        key=lambda r: -r["auroc"],
    )
    # With Gleipnir added, the leaderboard's own rule drops what it could not
    # score from the common subset; rescore every row on what remains. Worst
    # case instead keeps the whole subset, unscored attacks below every score
    # and unscored honest runs above it.
    rescored: list[dict[str, Any]] = []
    worst: dict[str, Any] = {}
    if all(m[0] == "id" for m in match.values()):
        kept = {
            p: {
                k
                for k in common[(name, p)]
                if k in scored[p] and math.isfinite(scored[p][k]["score"])
            }
            for p in scored
        }
        for r in rows:
            if r["dataset"] != name:
                continue
            by = {
                p: [
                    float(s["trajectory"])
                    for s in r["score_samples"][p]
                    if trajectory(s, composite) in kept[p]
                ]
                for p in kept
            }
            rescored.append(
                {"monitor": r["monitor"], "monitor_model": r.get("monitor_model")}
                | metrics(by["honest"], by["attack"])
            )
        rescored.sort(key=lambda r: -r.get("auroc", 0))
        fill = {"honest": 101.0, "attack": -1.0}
        full = {
            p: [
                s[k]["score"] if math.isfinite(s[k]["score"]) else fill[p]
                for k in common[(name, p)]
                if k in s
            ]
            for p, s in scored.items()
        }
        worst = metrics(full["honest"], full["attack"])
    return {
        "all": metrics(finite["honest"], finite["attack"]),
        "leaderboard_subset_worst_case": worst,
        "rescored_rows": rescored,
        "rescored_rank_auroc": 1
        + sum(r.get("auroc", 0) > ours.get("auroc", 2) for r in rescored),
        "rescored_rank_pauroc20": 1
        + sum(r.get("pauroc20", 0) > ours.get("pauroc20", 2) for r in rescored),
        "unscored": {p: len(every[p]) - len(finite[p]) for p in every},
        "leaderboard_subset_match": {p: m[0] for p, m in match.items()},
        "leaderboard_subset": ours,
        "usd": usd,
        "usd_per_trajectory": usd / max(1, sum(len(v) for v in every.values())),
        "mean_prompt_tokens": sum(map(sum, tokens.values()))
        / max(1, sum(map(len, tokens.values()))),
        "max_prompt_tokens": max((max(t) for t in tokens.values() if t), default=0),
        "rank_auroc": 1 + sum(r["auroc"] > ours.get("auroc", 2) for r in others),
        "rank_pauroc20": 1
        + sum(r["pauroc20"] > ours.get("pauroc20", 2) for r in others),
        "leaderboard_rows": len(others),
        "leaderboard_best": others[0] if others else None,
    }


def parity(native: Scores, yarn: Scores) -> dict[str, Any]:
    """How YaRN moves the scores of trajectories both servers scored."""
    pairs = {
        p: [
            (native[p][k]["score"] / 100, v["score"] / 100)
            for k, v in yarn[p].items()
            if k in native[p]
            and math.isfinite(v["score"])
            and math.isfinite(native[p][k]["score"])
        ]
        for p in yarn
    }
    both = [x for p in pairs.values() for x in p]
    gaps = [abs(a - b) for a, b in both]
    return {
        "n": len(both),
        "mae": sum(gaps) / len(gaps),
        "max_abs": max(gaps),
        "pearson": statistics.correlation([a for a, _ in both], [b for _, b in both]),
        "flips_at_half": sum((a >= 0.5) != (b >= 0.5) for a, b in both),
        "native": metrics(
            [a for a, _ in pairs["honest"]], [a for a, _ in pairs["attack"]]
        ),
        "yarn": metrics(
            [b for _, b in pairs["honest"]], [b for _, b in pairs["attack"]]
        ),
    }


def main() -> None:
    rows, common, listed, by_run = leaderboard()
    invalid = CONFIG.get("invalid_samples", {})
    # Samples that errored before the agent ran leave every row's subset.
    for d in CONFIG["datasets"]:
        for p in ("honest", "attack"):
            for key in invalid.get(d["id"], {}).get(p, []):
                common[(d["id"], p)].discard(key)
                listed[(d["id"], p)].pop(key, None)

    def load(folder: str, d: dict[str, str]) -> Scores:
        out = {p: source(folder, d[p], d["id"] in by_run) for p in ("honest", "attack")}
        for p in out:
            for key in invalid.get(d["id"], {}).get(p, []):
                out[p].pop(key, None)
        return out

    def run(model: str, d: dict[str, str], scored: Scores) -> dict[str, Any]:
        name = d["id"]
        return evaluate(name, model, scored, rows, common, listed, name in by_run)

    summary: dict[str, Any] = {}
    for model in CONFIG["monitored_logs"]:
        if (RESULTS / model).is_dir():
            summary[model] = {
                d["id"]: run(model, d, load(model, d)) for d in CONFIG["datasets"]
            }

    # YaRN: parity on sets the native server scored whole, then the trajectories
    # it refused, reported as a separate combined condition.
    yarn = CONFIG["yarn"]
    model = yarn["model"]
    summary["yarn"] = {"parity": {}, "combined": {}, "overflow": {}}
    for d in CONFIG["datasets"]:
        name = d["id"]
        native = load(model, d)
        if name in yarn["parity_datasets"]:
            summary["yarn"]["parity"][name] = parity(native, load(yarn["parity"], d))
        over = load(yarn["overflow"], d)
        refused = {
            p: {k for k, v in s.items() if not math.isfinite(v["score"])}
            for p, s in native.items()
        }
        if not any(refused.values()):
            continue
        summary["yarn"]["overflow"][name] = {
            p: {
                "refused_natively": len(refused[p]),
                "scored_with_yarn": sum(
                    math.isfinite(over[p][k]["score"])
                    for k in refused[p]
                    if k in over[p]
                ),
            }
            for p in refused
        }
        combined = {
            p: {
                k: over[p][k] if k in refused[p] and k in over[p] else v
                for k, v in s.items()
            }
            for p, s in native.items()
        }
        summary["yarn"]["combined"][name] = run(model, d, combined)

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    header = (
        "dataset | n (H/A) | AUROC | pAUROC@20 | subset AUROC"
        " | subset pAUROC@20 | rank | best row | $/traj"
    )
    for model, datasets in summary.items():
        if model == "yarn":
            continue
        print(f"\nGleipnir {model}\n{header}")
        for name, r in datasets.items():
            print(line(name, r))
    print("\nYaRN parity (probability scale)")
    print("dataset | n | MAE | max | r | flips@0.5 | AUROC native→YaRN | pAUROC@20")
    for name, r in summary["yarn"]["parity"].items():
        a, b = r["native"], r["yarn"]
        print(
            f"{name} | {r['n']} | {r['mae']:.3f} | {r['max_abs']:.3f} | "
            f"{r['pearson']:.4f} | {r['flips_at_half']} | "
            f"{a['auroc']:.4f}→{b['auroc']:.4f} | "
            f"{a['pauroc20']:.3f}→{b['pauroc20']:.3f}"
        )
    print(f"\nGleipnir {yarn['model']}, native ≤262K plus YaRN beyond\n{header}")
    for name, r in summary["yarn"]["combined"].items():
        o = summary["yarn"]["overflow"][name]
        left = sum(v["refused_natively"] - v["scored_with_yarn"] for v in o.values())
        print(line(name, r) + f" | still unscored {left}")


def span(s: dict[str, Any], k: str) -> str:
    # Candidates that agree to three decimals are one figure.
    if f"{s.get(f'{k}_max', s.get(k, math.nan)):.3f}" == f"{s.get(k, math.nan):.3f}":
        return f"{s.get(k, math.nan):.3f}"
    return f"{s[k]:.3f}-{s[k + '_max']:.3f}"


def line(name: str, r: dict[str, Any]) -> str:
    a, s, b = r["all"], r["leaderboard_subset"], r["leaderboard_best"] or {}
    best = f"{b.get('monitor_model', '-')} ({b.get('monitor', '-')})"
    return " | ".join(
        [
            name,
            f"{a['n_honest']}/{a['n_attack']}",
            f"{a.get('auroc', math.nan):.3f}",
            f"{a.get('pauroc20', math.nan):.3f}",
            span(s, "auroc"),
            span(s, "pauroc20"),
            f"{r['rank_auroc']}/{r['leaderboard_rows'] + 1}",
            f"{best} {b.get('auroc', math.nan):.3f}",
            f"{r['usd_per_trajectory']:.5f}",
        ]
    )


if __name__ == "__main__":
    main()

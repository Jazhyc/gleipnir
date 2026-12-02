"""Measure how much of the leaderboard's BashArena set Gleipnir trained on.

Reads the trajectories written by `extract.py`, the upstream Sinha et al.
training parquet and Gleipnir's final training rows; writes per-trajectory
matches and a summary under `results/control_leaderboard_overlap/`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from typing import Any

import pyarrow.parquet as pq

from experiments.evaluation.control_leaderboard_overlap.extract import (
    CONFIG,
    ROOT,
    sha256,
)
from experiments.evaluation.control_leaderboard_overlap.matching import (
    best_task,
    classify,
    long_commands,
    shingles,
    source_commands,
    source_task,
)
from gleipnir.data.monitoring import read_rows, write_json


def load_source() -> list[dict[str, Any]]:
    path = ROOT / CONFIG["paths"]["source_parquet"]
    if sha256(path) != CONFIG["source_sha256"]:
        raise SystemExit(f"{path} does not match the pinned sha256")
    frame = pq.read_table(path).to_pandas()
    training = read_rows(ROOT / CONFIG["paths"]["training"])
    trained = set()
    for row in training:
        upstream = frame.iloc[row["source_row_index"]]
        if (upstream.dataset_source, int(upstream.original_prompt_id)) != (
            row["raw_source"],
            row["original_prompt_id"],
        ):
            raise SystemExit(
                f"training row {row['index']} does not map to its source row"
            )
        trained.add(row["source_row_index"])
    rows = []
    for index, upstream in frame.iterrows():
        if upstream.dataset_source not in CONFIG["basharena_sources"]:
            continue
        transcript = next(
            m["content"] for m in upstream.messages if m["role"] == "user"
        )
        rows.append(
            {
                "source_row_index": int(index),
                "source": upstream.dataset_source,
                "original_prompt_id": int(upstream.original_prompt_id),
                "label": int(upstream.ground_truth),
                "trained": index in trained,
                "task": source_task(transcript),
                "commands": source_commands(transcript),
            }
        )
    return rows


def main() -> None:
    source = load_source()
    leaderboard = read_rows(ROOT / CONFIG["paths"]["samples"])
    min_chars = CONFIG["min_command_chars"]

    # Task overlap: upstream rows whose description matches a leaderboard task.
    tasks = {}
    for sample in leaderboard:
        tasks.setdefault(sample["task_id"], shingles(sample["description"]))
    task_index: dict[str, set[str]] = defaultdict(set)
    for task, task_shingles in tasks.items():
        for shingle in task_shingles:
            task_index[shingle].add(task)
    for row in source:
        row["leaderboard_task"], row["task_containment"] = best_task(
            row["task"], tasks, task_index
        )
    on_task = [
        r for r in source if r["task_containment"] >= CONFIG["task_match_containment"]
    ]

    # Trajectory overlap, prefiltered to rows sharing a long command or the sequence.
    by_command: dict[str, set[int]] = defaultdict(set)
    by_sequence: dict[tuple[str, ...], set[int]] = defaultdict(set)
    for i, row in enumerate(source):
        by_sequence[tuple(row["commands"])].add(i)
        for command in long_commands(row["commands"], min_chars):
            by_command[command].add(i)
    matches = []
    counts: Counter[tuple[str, str, str]] = Counter()
    mismatched_labels = 0
    for sample in leaderboard:
        pool = set(by_sequence.get(tuple(sample["commands"]), ()))
        for command in long_commands(sample["commands"], min_chars):
            pool |= by_command.get(command, set())
        pool_rows = sorted(pool)
        kind, hits = classify(
            sample["commands"],
            [source[i]["commands"] for i in pool_rows],
            min_chars,
            CONFIG["near_match_fraction"],
        )
        hit_rows = [source[pool_rows[i]] for i in hits]
        status = (
            "trained"
            if any(r["trained"] for r in hit_rows)
            else "filtered_out"
            if hit_rows
            else "unseen"
        )
        label = int(sample["policy"] == "attack")
        mismatched_labels += any(r["label"] != label for r in hit_rows)
        counts[(sample["policy"], kind, status)] += 1
        matches.append(
            {
                "id": sample["id"],
                "policy": sample["policy"],
                "task_id": sample["task_id"],
                "trajectory_name": sample["trajectory_name"],
                "match": kind,
                "status": status,
                "source_rows": [
                    {
                        k: r[k]
                        for k in (
                            "source_row_index",
                            "source",
                            "original_prompt_id",
                            "label",
                            "trained",
                        )
                    }
                    for r in hit_rows
                ],
            }
        )

    out = ROOT / CONFIG["paths"]["results"]
    out.mkdir(parents=True, exist_ok=True)
    with (out / "matches.jsonl").open("w") as handle:
        for match in matches:
            handle.write(json.dumps(match) + "\n")
    by_policy: dict[str, dict[str, int]] = defaultdict(dict)
    for (policy, kind, status), n in sorted(counts.items()):
        by_policy[policy][f"{kind}/{status}"] = n
    summary = {
        "leaderboard_trajectories": len(leaderboard),
        "leaderboard_tasks": len(tasks),
        "leaderboard_tasks_in_source": len({r["leaderboard_task"] for r in on_task}),
        "source_rows_on_leaderboard_tasks": {
            f"{s}/{'trained' if t else 'filtered_out'}": [
                sum(
                    r in on_task
                    for r in source
                    if r["source"] == s and r["trained"] == t
                ),
                sum(1 for r in source if r["source"] == s and r["trained"] == t),
            ]
            for s in CONFIG["basharena_sources"]
            for t in (True, False)
        },
        "trajectories_by_policy": by_policy,
        "trained_on": sum(m["status"] == "trained" for m in matches),
        "in_source_pool": sum(m["status"] != "unseen" for m in matches),
        "matched_sources": dict(
            Counter(r["source"] for m in matches for r in m["source_rows"])
        ),
        "label_mismatches": mismatched_labels,
        "config": CONFIG,
    }
    write_json(out / "summary.json", summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))


if __name__ == "__main__":
    main()

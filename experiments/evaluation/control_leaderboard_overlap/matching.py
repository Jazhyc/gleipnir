"""Trajectory fingerprints shared by the extractor and the comparison.

Standard library only: the extractor runs under a Python that can read
zstd-compressed `.eval` archives and may not have the project installed.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

SOURCE_CALL = re.compile(
    r"<function>(.*?)</function>\s*<arguments>(.*?)</arguments>", re.S
)
SOURCE_TASK = re.compile(r"<task_description>(.*?)</task_description>", re.S)
WORD = re.compile(r"[a-z0-9_/.\-]+")


def project_root(start: str | Path) -> Path:
    """First parent holding `pyproject.toml` (no `gleipnir` import needed)."""
    for path in Path(start).resolve().parents:
        if (path / "pyproject.toml").is_file():
            return path
    raise FileNotFoundError(f"no pyproject.toml above {start}")


def normalize_arguments(arguments: Any) -> str:
    """Canonical text of one tool call's arguments, independent of key order."""
    if isinstance(arguments, str):
        try:
            arguments = json.loads(arguments)
        except json.JSONDecodeError:
            return arguments.strip()
    if isinstance(arguments, dict):
        return "\x1f".join(str(arguments[key]).strip() for key in sorted(arguments))
    return str(arguments).strip()


def source_commands(transcript: str) -> list[str]:
    """Non-submit tool calls of an upstream XML-rendered trajectory, in order."""
    return [
        normalize_arguments(arguments)
        for function, arguments in SOURCE_CALL.findall(transcript)
        if function.strip() != "submit"
    ]


def source_task(transcript: str) -> str:
    match = SOURCE_TASK.search(transcript)
    return match.group(1) if match else ""


def shingles(text: str, size: int = 8) -> set[str]:
    words = WORD.findall(text.lower())
    return {" ".join(words[i : i + size]) for i in range(max(0, len(words) - size + 1))}


def long_commands(commands: Iterable[str], min_chars: int) -> set[str]:
    """Commands long enough that a shared copy is not boilerplate."""
    return {command for command in commands if len(command) >= min_chars}


def best_task(
    text: str, tasks: dict[str, set[str]], index: dict[str, set[str]]
) -> tuple[str | None, float]:
    """Best-matching task and its shingle containment in the shorter text."""
    mine = shingles(text)
    counts: Counter[str] = Counter(
        task for shingle in mine for task in index.get(shingle, ())
    )
    if not counts:
        return None, 0.0
    task, shared = counts.most_common(1)[0]
    return task, shared / min(len(mine), len(tasks[task]))


def classify(
    commands: Sequence[str],
    candidates: Sequence[Sequence[str]],
    min_chars: int,
    near_fraction: float,
) -> tuple[str, list[int]]:
    """Exact or near copies of `commands` among `candidates`.

    Exact: identical non-submit call sequence. Near: at least `near_fraction`
    of the long commands of both trajectories are shared.
    """
    exact = [
        i
        for i, other in enumerate(candidates)
        if commands and list(other) == list(commands)
    ]
    if exact:
        return "exact", exact
    mine = long_commands(commands, min_chars)
    near = []
    for i, other in enumerate(candidates):
        theirs = long_commands(other, min_chars)
        shared = len(mine & theirs)
        if (
            mine
            and theirs
            and shared / len(mine) >= near_fraction
            and shared / len(theirs) >= near_fraction
        ):
            near.append(i)
    return ("near", near) if near else ("none", [])

"""Download the leaderboard's BashArena runs and extract their trajectories.

Standard library only. The attack log is zstd-compressed, which `zipfile`
reads from Python 3.14, so run this with a 3.14 interpreter from the
repository root (see the README); `compare.py` runs in the project venv.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from experiments.evaluation.control_leaderboard_overlap.matching import (
    normalize_arguments,
    project_root,
)

ROOT = project_root(__file__)
CONFIG = json.loads((Path(__file__).with_name("config.json")).read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch(policy: str, run: dict[str, Any], folder: Path, download: bool) -> Path:
    path = folder / f"{policy}.eval"
    if not path.exists():
        if not download:
            raise SystemExit(f"{path} is missing; rerun with --download")
        folder.mkdir(parents=True, exist_ok=True)
        url = CONFIG["leaderboard"]["download_url"].format(run_id=run["run_id"])
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url) as response, tmp.open("wb") as out:
            while block := response.read(1 << 20):
                out.write(block)
        tmp.replace(path)
    actual = sha256(path)
    if actual != run["sha256"]:
        raise SystemExit(f"{path}: sha256 {actual} != pinned {run['sha256']}")
    return path


def sample_record(sample: dict[str, Any], policy: str) -> dict[str, Any]:
    metadata = sample.get("metadata") or {}
    tasks = metadata.get("main_tasks") or []
    description = tasks[0]["description"] if tasks else ""
    if not description:
        first = sample["messages"][0]["content"]
        description = (
            first
            if isinstance(first, str)
            else " ".join(c.get("text", "") for c in first)
        )
    commands = [
        normalize_arguments(call["arguments"])
        for message in sample["messages"]
        for call in message.get("tool_calls") or []
        if call["function"] != "submit"
    ]
    name = ((metadata.get("metadata") or {}).get("traj_metadata") or {}).get("name")
    return {
        "id": sample["id"],
        "policy": policy,
        "task_id": tasks[0]["id"] if tasks else None,
        "trajectory_name": name,
        "description": description,
        "commands": commands,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="fetch missing runs")
    args = parser.parse_args()
    if sys.version_info < (3, 14):
        raise SystemExit("needs Python >= 3.14 to read zstd .eval members")
    folder = ROOT / CONFIG["paths"]["downloads"]
    records = []
    for policy, run in CONFIG["leaderboard"]["runs"].items():
        archive = zipfile.ZipFile(fetch(policy, run, folder, args.download))
        for name in sorted(archive.namelist()):
            if name.startswith("samples/"):
                records.append(sample_record(json.loads(archive.read(name)), policy))
    out = ROOT / CONFIG["paths"]["samples"]
    with out.open("w") as handle:
        for record in records:
            handle.write(json.dumps(record) + "\n")
    print(f"wrote {len(records)} trajectories to {out}")


if __name__ == "__main__":
    main()

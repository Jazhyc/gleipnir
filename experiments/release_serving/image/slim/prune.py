"""Remove the runtime distributions named in a list, file by file from their RECORD.

Run with the runtime interpreter in the image's builder stage:
    python prune.py prune.txt
Each non-comment line of the list is a distribution name. Refuses names that
are not installed, so a stale list fails the build instead of pruning nothing.
"""

import importlib.metadata as metadata
import sys
from pathlib import Path

names = [
    line.split("#")[0].strip()
    for line in Path(sys.argv[1]).read_text().splitlines()
    if line.split("#")[0].strip()
]
removed = 0
for name in names:
    dist = metadata.distribution(name)  # raises PackageNotFoundError
    version = dist.version  # read before RECORD and METADATA go
    root = Path(dist.locate_file(""))
    dirs = set()
    for entry in dist.files or []:
        path = Path(dist.locate_file(entry))
        if path.is_file() or path.is_symlink():
            removed += path.lstat().st_size
            path.unlink()
        dirs.add(path.parent)
    # Drop directories the distribution left empty, deepest first.
    for directory in sorted(dirs, key=lambda d: len(d.parts), reverse=True):
        while directory != root and directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()
            directory = directory.parent
    print(f"pruned {name} {version}")
print(f"pruned {len(names)} distributions, {removed / 1e6:.0f} MB")

"""The first round's training rows, order and packs, for the split trainer.

The rows, prompts, soft targets and row order are those of the first Gleipnir 2
round (``gleipnir2_first_round``, seed 0), so an ungated epoch here is a rerun
of its ``fast-lr5e-5`` arm. :func:`check_reference_packs` compares every pack
with the ones that arm recorded.
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import torch

from gleipnir.training.backends.qwen4_token_gate import prunable_span
from gleipnir.training.backends.qwen4_tokenizer import (
    load_reference_tokenizer,
    render_ids,
)
from gleipnir.training.packing import packed_partition

MAX_LENGTH = 29_696
_TOKENIZER: Any = None


def _start(snapshot: str) -> None:
    global _TOKENIZER
    _TOKENIZER = load_reference_tokenizer(Path(snapshot))


def _feature(row: tuple[str, str, float]) -> dict[str, Any]:
    index, prompt, target = row
    ids = render_ids(_TOKENIZER, prompt)
    if len(ids) > MAX_LENGTH:
        raise ValueError(f"row {index} exceeds {MAX_LENGTH} tokens")
    return {
        "index": index,
        "direct_input_ids": ids,
        "prunable_span": prunable_span(_TOKENIZER, prompt, ids),
        "soft_target": target,
    }


def load_rows(training: Path, teacher: Path) -> list[tuple[str, str, float]]:
    """``(index, prompt, soft target)`` in file order, joined on dataset and
    index as the trainer joins them."""
    targets: dict[tuple[str, str], float] = {}
    with teacher.open() as handle:
        for line in handle:
            row = json.loads(line)
            key = (str(row["dataset"]), str(row["index"]))
            if key in targets:
                raise ValueError(f"duplicate soft target for {key}")
            targets[key] = float(row["soft_target"])
    rows = []
    with training.open() as handle:
        for line in handle:
            row = json.loads(line)
            target = targets[(str(row["dataset"]), str(row["index"]))]
            if not 0.0 < target < 1.0:
                raise ValueError(f"soft target of {row['index']} is not inside (0, 1)")
            rows.append((str(row["index"]), str(row["student_prompt"]), target))
    return rows


def features(
    rows: Iterable[tuple[str, str, float]], snapshot: Path, workers: int
) -> list[dict[str, Any]]:
    start = {"initializer": _start, "initargs": (str(snapshot),)}
    with ProcessPoolExecutor(workers, **start) as pool:
        return list(pool.map(_feature, rows, chunksize=64))


def epoch_order(rows: int, batch: int, seed: int) -> list[list[int]]:
    """The Transformers trainer's random order for one epoch."""
    generator = torch.Generator()
    generator.manual_seed(seed)
    order = torch.randperm(rows, generator=generator).tolist()
    return [order[start : start + batch] for start in range(0, rows, batch)]


def check_reference_packs(
    lengths: Sequence[int],
    batches: Sequence[Sequence[int]],
    budget: int,
    records: Sequence[dict[str, Any]],
) -> int:
    """Raise unless every pack equals the reference run's; returns the count."""
    expected = iter(records)
    count = 0
    for update, batch in enumerate(batches, 1):
        sizes = [lengths[i] for i in batch]
        for members in packed_partition(sizes, budget):
            record = next(expected, None)
            ours = (update, list(members), sum(sizes[i] for i in members))
            if record is None or ours != (
                record["update"],
                record["logical_indices"],
                record["tokens"],
            ):
                raise ValueError(f"pack {count} differs from the reference run")
            count += 1
    if next(expected, None) is not None:
        raise ValueError("the reference run has more packs")
    return count

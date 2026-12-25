"""Time variants of the split update on real packs, at learning rate zero.

    torchrun --standalone --nproc_per_node=2 -m \\
      experiments.training.tokengate_pilot.tune --output DIR --variants FILE

The model loads once. Each variant (``{"name", "training", "split"}``, both
overrides of ``config.json``) runs the same updates twice, the first time to
compile. No weight changes, so every variant must reproduce the losses.
``"profile": true`` also traces one update; ``"memory": true`` records what
holds memory at the peak of the first update, whose two longest packs overlap.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from experiments.training.tokengate_pilot import data, run

TIMED = (3, 4, 5)  # updates 4-6: 14 to 16 packs, about 266K tokens each


def busy(events: list[tuple[float, float]]) -> float:
    """Length of the union of ``(start, end)`` intervals."""
    total, reach = 0.0, float("-inf")
    for start, end in sorted(events):
        total += max(0.0, end - max(start, reach))
        reach = max(reach, end)
    return total


def summarize_trace(path: Path, seconds: float) -> dict[str, Any]:
    """GPU busy share and kernel time by name from a Chrome trace."""
    events = [
        e
        for e in json.loads(path.read_text())["traceEvents"]
        if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset") and "dur" in e
    ]
    spans = [(e["ts"], e["ts"] + e["dur"]) for e in events]
    time_by_name: Counter[str] = Counter()
    calls: Counter[str] = Counter()
    for event in events:
        time_by_name[event["name"][:110]] += event["dur"] / 1e6
        calls[event["name"][:110]] += 1
    return {
        "seconds": seconds,
        "busy_seconds": busy(spans) / 1e6,
        "kernel_seconds": sum(time_by_name.values()),
        "top": [
            {"name": n, "seconds": round(s, 4), "calls": calls[n]}
            for n, s in time_by_name.most_common(45)
        ],
    }


def peak_blocks(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Live bytes at the recorded peak by allocating Gleipnir frame."""
    live: dict[int, dict[str, Any]] = {}
    size = peak = 0
    at_peak: dict[int, dict[str, Any]] = {}
    for event in snapshot["device_traces"][torch.cuda.current_device()]:
        if event["action"] == "alloc":
            live[event["addr"]] = event
            size += event["size"]
            if size > peak + 2**28:
                peak, at_peak = size, dict(live)
        elif event["action"] == "free_completed" and event["addr"] in live:
            size -= live.pop(event["addr"])["size"]
    held: Counter[str] = Counter()
    for event in at_peak.values():
        frames = [
            f"{Path(f['filename']).name}:{f['line']}:{f['name']}"
            for f in event["frames"]
            if "gleipnir" in f["filename"] or "modeling_qwen4" in f["filename"]
        ]
        held[" < ".join(frames[:3])] += event["size"]
    return [{"gib": round(b / 2**30, 2), "where": w} for w, b in held.most_common(25)]


def update(pipeline: Any, rows: list[dict[str, Any]]) -> tuple[float, dict[str, Any]]:
    """Forward, backward and clipping of one update; gradients are dropped."""
    dist.barrier()
    started = time.perf_counter()
    metrics = pipeline.accumulate(rows, 0)
    metrics["grad_norm"] = pipeline.clip()
    torch.cuda.synchronize()
    for _, parameter in pipeline.stage.parameters():
        parameter.grad = None
    return time.perf_counter() - started, metrics


@contextmanager
def captured_selections(path: Path | None) -> Iterator[None]:
    """Save the first QSA layer's selected keys, once per pack length."""
    if path is None:
        yield
        return
    from gleipnir.kernels import flex_qsa

    original, found = flex_qsa.hybrid_qsa, {}

    def capture(query, key, value, indices, *args, **kwargs):
        tokens = key.shape[-2]
        if tokens not in found and len(found) < 12:
            found[tokens] = indices.int().cpu().clone()
        return original(query, key, value, indices, *args, **kwargs)

    flex_qsa.hybrid_qsa = capture
    try:
        yield
    finally:
        flex_qsa.hybrid_qsa = original
        torch.save(found, path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    args = parser.parse_args()
    from gleipnir.training.distributed import prepare_rank_caches
    from gleipnir.training.gated_pipeline import StageLink
    from gleipnir.training.packed import packed_training_runtime

    contract = run.config()
    variants = json.loads(args.variants.read_text())
    rank = int(os.environ["LOCAL_RANK"])
    prepare_rank_caches(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    link = StageLink()
    features = run.training_features(contract, args.snapshot)
    settings = contract["optimization"]
    batches = data.epoch_order(
        len(features), settings["logical_batch"], settings["seed"]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    stage = None
    for variant in variants:
        changed = copy.deepcopy(contract)
        changed["training"].update(variant.get("training", {}))
        changed["split"].update(variant.get("split", {}))
        row: dict[str, Any] = {**variant, "rank": rank}
        with packed_training_runtime(run.student(changed)) as runtime:
            if stage is None:
                stage, _ = run.build_stage(
                    changed, args.snapshot, link, gated=False, adapter=None
                )
            pipeline = run.pipeline(changed, stage, link)

            rows = {i: [features[r] for r in batches[i]] for i in (0, *TIMED)}
            capture = args.output / f"selections-{rank}.pt"
            with captured_selections(capture if variant.get("capture") else None):
                row["warm_seconds"] = [update(pipeline, rows[i])[0] for i in TIMED]
            torch.cuda.reset_peak_memory_stats()
            timed = [update(pipeline, rows[i]) for i in TIMED]
            row["seconds"] = [t for t, _ in timed]
            row["tokens_per_second"] = sum(m["tokens"] for _, m in timed) / sum(
                row["seconds"]
            )
            row["losses"] = [m["loss"] for _, m in timed]
            row["grad_norms"] = [m["grad_norm"] for _, m in timed]
            if variant.get("memory"):
                torch.cuda.memory._record_memory_history(max_entries=2_000_000)
                row["longest_seconds"] = update(pipeline, rows[0])[0]
                blocks = peak_blocks(torch.cuda.memory._snapshot())
                torch.cuda.memory._record_memory_history(enabled=None)
                row["held_at_peak"] = blocks
            elif variant.get("longest"):
                row["longest_seconds"] = update(pipeline, rows[0])[0]
            row["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
            row["device_free_gib"] = torch.cuda.mem_get_info()[0] / 2**30
            if variant.get("profile"):
                kinds = torch.profiler.ProfilerActivity
                with torch.profiler.profile(activities=[kinds.CUDA]) as profile:
                    seconds, _ = update(pipeline, rows[TIMED[0]])
                trace = Path(f"/tmp/trace-{rank}.json")
                profile.export_chrome_trace(str(trace))
                row["trace"] = summarize_trace(trace, seconds)
            row["attention"] = runtime.get("full_attention", {}).get("stats")
        run.write_json(args.output / f"{variant['name']}-{rank}.json", row)
        if rank == 0:
            print(
                f"{variant['name']}: {row['tokens_per_second']:.0f} tokens/s "
                f"{[round(s, 1) for s in row['seconds']]} losses "
                f"{[round(x, 5) for x in row['losses']]} "
                f"free {row['device_free_gib']:.1f} GiB",
                flush=True,
            )
        torch.cuda.empty_cache()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()

"""Score a trained gate on the strict OOD suite at several keep rates.

    torchrun --standalone --nproc_per_node=2 -m \
      experiments.training.tokengate_pilot.ood_check run --output DIR \
      --adapter GATED_ADAPTER --snapshot DIR --overrides informed.json
    python -m experiments.training.tokengate_pilot.ood_check judge --output DIR

``ood.json`` is the contract. ``run`` writes one file per source as soon as that
source is done, and a restart skips finished sources. ``judge`` is light, reads
whatever sources are there, and compares with earlier monitors on the same rows.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any

import numpy as np

from experiments.training.tokengate_pilot import read_check, run

CONTRACT = Path(__file__).resolve().parent / "ood.json"


def policies(contract: dict[str, Any]) -> dict[str, Any]:
    from gleipnir.training.token_gate import KeepPolicy

    out: dict[str, Any] = {"full": None}
    for kind, order in (("keep", "score"), ("random", "random")):
        for rate in contract[f"{kind}_rates"]:
            name = "gate" if kind == "keep" else "random"
            out[f"{name}-{rate}"] = KeepPolicy(rate=rate, min_tokens=512, order=order)
    return out


def load(contract: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """The suite's records by source, in the contract's order."""
    from gleipnir.adapters.qwen4_merge import file_sha256

    path = run.ROOT / contract["set"]
    if file_sha256(path) != contract["set_sha256"]:
        raise ValueError("the OOD set differs from the contract")
    out: dict[str, list[dict[str, Any]]] = {s: [] for s in contract["sources"]}
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            out[str(record["metadata"]["source_dataset"])].append(record)
    if sum(map(len, out.values())) != contract["rows"]:
        raise ValueError("unexpected OOD row count")
    return out


def score(args: argparse.Namespace) -> None:
    import torch
    import torch.distributed as dist

    from gleipnir.training.distributed import prepare_rank_caches
    from gleipnir.training.gated_pipeline import StageLink
    from gleipnir.training.packed import packed_training_runtime

    suite = json.loads(CONTRACT.read_text())
    if not (args.adapter / "token_gate.safetensors").is_file():
        raise ValueError("the check needs a trained gate beside the adapter")
    contract = run.config(args.overrides)
    # Both ranks must agree on what is left, so finished files are read first.
    left = {
        source: records[: args.limit]
        for source, records in load(suite).items()
        if not (args.output / f"{source}.json").exists()
    }
    features = {s: read_check.id_features(r, args.snapshot) for s, r in left.items()}
    chosen = policies(suite)
    rank = int(os.environ["LOCAL_RANK"])
    prepare_rank_caches(rank)
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", rank), timeout=timedelta(hours=1)
    )
    link = StageLink()
    with packed_training_runtime(run.student(contract)), run.attention_context(True):
        stage, receipt = run.build_stage(
            contract, args.snapshot, link, gated=True, adapter=args.adapter
        )
        pipeline = run.pipeline(contract, stage, link)
        for source, records in left.items():
            rows = features[source]
            report = read_check.reporter(rank, every=50)
            scored = pipeline.score(rows, tuple(chosen.values()), report)
            if scored is None:
                continue
            columns = dict(zip(chosen, scored, strict=True))
            result = {
                "adapter": str(args.adapter),
                "master_sha256": receipt["master_sha256"],
                **read_check.scores(records, rows, columns),
            }
            # Renamed when whole, so a cut-off write never counts as finished.
            partial = args.output / f"{source}.partial"
            run.write_json(partial, result)
            partial.rename(args.output / f"{source}.json")
            print(f"done {source} {len(rows)} rows", flush=True)
    link.flush()
    dist.destroy_process_group()


def merge(parts: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {
        k: [x for p in parts for x in p[k]]
        for k in ("ids", "sources", "labels", "prompt_tokens")
    }
    out["policies"] = {
        name: {
            k: [x for p in parts for x in p["policies"][name][k]]
            for k in ("margins", "kept_tokens")
        }
        for name in parts[0]["policies"]
    }
    return out


def judge(
    result: dict[str, Any], references: dict[str, dict[str, float]], draws: int = 200
) -> dict[str, Any]:
    """Mean and per-source pAUROC@20 of every policy, with paired bootstrap
    intervals against the same run's full context, random blocks at the same
    rate, and each reference's full-context margins (by row id)."""
    labels, sources = np.array(result["labels"]), np.array(result["sources"])
    names = sorted(set(sources))
    tokens = np.array(result["prompt_tokens"])
    margins = {k: v["margins"] for k, v in result["policies"].items()}
    others = {k: [v[i] for i in result["ids"]] for k, v in references.items()}

    def quality(values: list[float]) -> dict[str, Any]:
        by_source = {
            s: read_check.pauroc(
                labels, np.array(values), [np.flatnonzero(sources == s)]
            )
            for s in names
        }
        return {"mean": float(np.mean(list(by_source.values()))), "sources": by_source}

    table = {}
    for name, values in margins.items():
        kept = np.array(result["policies"][name]["kept_tokens"])
        row = {"kept": float(kept.sum() / tokens.sum()), **quality(values)}
        row["kept_by_source"] = {
            s: float(kept[sources == s].sum() / tokens[sources == s].sum())
            for s in names
        }
        if name != "full":
            row["over_full"] = read_check.lead(result, values, margins["full"], draws)
        chance = name.replace("gate-", "random-")
        if name.startswith("gate-") and chance in margins:
            row["over_random"] = read_check.lead(result, values, margins[chance], draws)
        if not name.startswith("random-"):
            row["over"] = {
                k: read_check.lead(result, values, v, draws) for k, v in others.items()
            }
        table[name] = row
    return {
        "rows": len(labels),
        "sources": names,
        "policies": table,
        "references": {k: quality(v) for k, v in others.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("mode", choices=("run", "judge"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--overrides", type=Path)
    parser.add_argument("--limit", type=int, help="rows per source, for a trial")
    args = parser.parse_args()
    if args.mode == "run":
        if args.adapter is None or args.snapshot is None:
            raise SystemExit("run needs --adapter and --snapshot")
        score(args)
        return
    suite = json.loads(CONTRACT.read_text())
    files = [args.output / f"{s}.json" for s in suite["sources"]]
    parts = [json.loads(f.read_text()) for f in files if f.is_file()]
    references = {}
    for name, path in suite["references"].items():
        lines = (run.ROOT / path).read_text().splitlines()
        rows = [json.loads(line) for line in lines if line]
        references[name] = {r["id"]: r["logit_margin_1_minus_0"] for r in rows}
    result = judge(merge(parts), references)
    run.write_json(args.output / "judged.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

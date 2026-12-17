#!/usr/bin/env python3
"""Where Qwen4-35B-A3B's prefill time goes on the 96 agent trajectories, one
request at a time under the torch profiler, with the arm's weights and caches.

``run`` (on the Pod) times every prompt without the profiler, then traces each.
``summarize`` reads the traces and gives each GPU kernel to the model component
whose Python code launched it, over all rows and by prompt length. Short prompts
replay CUDA graphs, whose kernels carry no Python frames; those are assigned by
their place in the layer's fixed kernel order (``components_by_order``), and the
long prompts measure how well that agrees with the frames. Kernel time
excludes gaps between kernels, which the profiler itself lengthens, so shares
are of busy GPU time."""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

TIMED_PASSES = 3
LENGTH_BINS = (0, 5_000, 10_000, 20_000, 32_768)  # prompt tokens, upper inclusive
# Innermost matching frame wins; within one frame, the first rule does.
COMPONENTS = (
    ("block selection", ("qsa_indexer", "QSAIndexer")),
    ("sparse attention", ("qsa", "QSAAttention")),
    ("gated deltanet", ("GatedDeltaNet", "gdn")),
    ("hyper-connections", ("GatedResidual", "hyperconnection", "ops/hc.py")),
    ("n-gram layer", ("PLELayer", "ple_layer", "ngram_embedding", "host_staged")),
    ("experts", ("MoeBlock", "MoEBlock", "mega_moe", "/moe/", "MoERunner")),
    ("output head", ("ParallelLMHead", "LogitsProcessor", "compute_logits", "sampler")),
)


def component_of(frames: list[str]) -> str:
    """``frames`` are the Python frames around a launch, innermost first."""
    for frame in frames:
        for name, needles in COMPONENTS:
            if any(needle in frame for needle in needles):
                return name
    return "other"


def components_by_order(names: list[str]) -> list[str]:
    """Components of one forward pass's kernels from their order alone: each
    layer runs hyper-connection mixing, attention, mixing, experts."""
    out, block, mixes = [], "other", 0
    for index, name in enumerate(names):
        if "hc_" in name or "_grouped_gemma_rmsnorm" in name:
            if "hc_up_gate_mix" in name:
                layer, half = divmod(mixes, 2)
                attention = "sparse attention" if layer % 4 == 3 else "gated deltanet"
                block = "experts" if half else attention
                mixes += 1
            elif "combine" in name:
                block = "other"
            out.append("hyper-connections")
        elif "_ple" in name:
            out.append("n-gram layer")
        elif "qsa_mqa" in name or "topk_varlen" in name:
            out.append("block selection")
        elif block == "other" and any("_ple" in n for n in names[index : index + 8]):
            out.append("n-gram layer")  # its gather, copies and projection
        else:
            out.append(block)
    return out


def summarize_trace(events: list[dict[str, Any]]) -> dict[str, Any]:
    kernels, launches, frames = [], {}, defaultdict(list)
    for event in events:
        if event.get("ph") != "X":
            continue
        category = event.get("cat")
        if category in ("kernel", "gpu_memcpy", "gpu_memset"):
            kernels.append(event)
        elif category in ("cuda_runtime", "cuda_driver"):
            correlation = event.get("args", {}).get("correlation")
            if correlation is not None:
                launches[correlation] = event
        elif category == "python_function":
            frames[event["tid"]].append(event)
    for stack in frames.values():
        stack.sort(key=lambda e: (e["ts"], -e["dur"]))

    # One sweep per thread: the open frames at each launch are its stack.
    by_thread = defaultdict(list)
    for kernel in kernels:
        launch = launches.get(kernel.get("args", {}).get("correlation"))
        by_thread[launch["tid"] if launch else None].append((launch, kernel))
    component_us: dict[str, float] = defaultdict(float)
    kernel_us: dict[tuple[str, str], list[float]] = defaultdict(list)
    owner: dict[int, str] = {}
    graphed: set[int] = set()
    for tid, pairs in by_thread.items():
        if tid is None:
            owned = [(kernel, "other") for _, kernel in pairs]
        else:
            owned, stack, position = [], [], 0
            thread = frames.get(tid, [])
            for launch, kernel in sorted(pairs, key=lambda p: p[0]["ts"]):
                while position < len(thread) and thread[position]["ts"] <= launch["ts"]:
                    frame = thread[position]
                    while stack and stack[-1]["ts"] + stack[-1]["dur"] <= frame["ts"]:
                        stack.pop()
                    stack.append(frame)
                    position += 1
                while stack and stack[-1]["ts"] + stack[-1]["dur"] <= launch["ts"]:
                    stack.pop()
                owned.append((kernel, component_of([f["name"] for f in stack[::-1]])))
        owner.update((id(kernel), name) for kernel, name in owned)
        graphed.update(
            id(kernel)
            for launch, kernel in pairs
            if launch and "graph" in launch["name"].lower()
        )

    agreement = None
    ordered = sorted(
        (k for k in kernels if k["cat"] == "kernel"), key=lambda k: k["ts"]
    )
    by_order = components_by_order([k["name"] for k in ordered])
    if any(id(k) in graphed for k in ordered):
        for kernel, name in zip(ordered, by_order, strict=True):
            owner[id(kernel)] = name if id(kernel) in graphed else owner[id(kernel)]
    elif ordered:
        agreed = sum(
            k["dur"]
            for k, name in zip(ordered, by_order, strict=True)
            if owner[id(k)] == name
        )
        agreement = agreed / sum(k["dur"] for k in ordered)
    for kernel in kernels:
        name = owner[id(kernel)]
        component_us[name] += kernel["dur"]
        kernel_us[(name, kernel["name"][:160])].append(kernel["dur"])

    total = sum(component_us.values())
    busy, end = 0.0, float("-inf")
    for kernel in sorted(kernels, key=lambda k: k["ts"]):
        stop = kernel["ts"] + kernel["dur"]
        busy += max(0.0, stop - max(end, kernel["ts"]))
        end = max(end, stop)
    span = end - min(k["ts"] for k in kernels) if kernels else 0.0
    return {
        "order_agreement": agreement,
        "kernel_ms": total / 1000,
        "busy_ms": busy / 1000,
        "span_ms": span / 1000,
        "components": {
            name: {"ms": us / 1000, "share": us / total}
            for name, us in sorted(component_us.items(), key=lambda i: -i[1])
        },
        "kernels": [
            {
                "component": name,
                "kernel": kernel,
                "calls": len(values),
                "ms": sum(values) / 1000,
                "share": sum(values) / total,
            }
            for (name, kernel), values in sorted(
                kernel_us.items(), key=lambda i: -sum(i[1])
            )
        ],
    }


def combine(parts: list[dict[str, Any]]) -> dict[str, Any]:
    """Sum several traces' times; shares are of the summed kernel time."""
    total = sum(part["kernel_ms"] for part in parts)
    components: dict[str, float] = defaultdict(float)
    kernels: dict[tuple[str, str], list[float]] = defaultdict(lambda: [0, 0.0])
    for part in parts:
        for name, value in part["components"].items():
            components[name] += value["ms"]
        for row in part["kernels"]:
            entry = kernels[(row["component"], row["kernel"])]
            entry[0] += row["calls"]
            entry[1] += row["ms"]
    return {
        "traces": len(parts),
        "prompt_tokens": sum(part["prompt_tokens"] for part in parts),
        **{k: sum(p[k] for p in parts) for k in ("kernel_ms", "busy_ms", "span_ms")},
        "components": {
            name: {"ms": ms, "share": ms / total}
            for name, ms in sorted(components.items(), key=lambda i: -i[1])
        },
        "kernels": [
            {"component": c, "kernel": k, "calls": n, "ms": ms, "share": ms / total}
            for (c, k), (n, ms) in sorted(kernels.items(), key=lambda i: -i[1][1])
        ],
    }


def summarize(directory: Path) -> None:
    parts = []
    for path in sorted(directory.glob("prefill_*.json*")):
        opener = gzip.open if path.suffix == ".gz" else open
        with opener(path, "rt") as handle:
            events = json.load(handle)["traceEvents"]
        tokens = int(path.name.split("_")[2])
        parts.append({"prompt_tokens": tokens, **summarize_trace(events)})
    timings = json.loads((directory / "timings.json").read_text())
    expected = timings.get("traced", len(timings["rows"]))
    if len(parts) != expected:
        raise ValueError(f"{len(parts)} traces for {expected} prompts")
    agreements = [p["order_agreement"] for p in parts if p["order_agreement"]]
    if agreements:
        print(
            f"order against frames: {min(agreements):.4f} to {max(agreements):.4f} of "
            f"kernel time agrees, over {len(agreements)} traces without graphs"
        )
    report = {"all": combine(parts)}
    for low, high in zip(LENGTH_BINS, LENGTH_BINS[1:], strict=False):
        chosen = [p for p in parts if low < p["prompt_tokens"] <= high]
        if chosen:
            report[f"{low + 1}-{high}"] = combine(chosen)
    for name, part in report.items():
        print(
            f"\n{name} tokens: {part['traces']} traces, kernels "
            f"{part['kernel_ms']:.1f} ms, busy {part['busy_ms']:.1f} ms, "
            f"span {part['span_ms']:.1f} ms"
        )
        for component, value in part["components"].items():
            share = 100 * value["share"]
            print(f"  {component:20s} {value['ms']:9.2f} ms {share:5.1f}%")
    print("\nlargest kernels, all rows")
    for row in report["all"]["kernels"][:40]:
        print(
            f"  {100 * row['share']:5.1f}% {row['ms']:9.2f} ms x{row['calls']:<6d}"
            f" [{row['component']}] {row['kernel'][:90]}"
        )
    (directory / "summary.json").write_text(json.dumps(report, indent=1) + "\n")


def traced_rows(rows: list[dict], subset: int) -> list[tuple[int, dict]]:
    """``(index, row)`` to trace: all rows, or ``subset`` spread evenly over
    the rows sorted by prompt length (shortest and longest included)."""
    indexed = list(enumerate(rows))
    if not subset or subset >= len(rows):
        return indexed
    by_length = sorted(indexed, key=lambda item: (item[1]["prompt_tokens"], item[0]))
    step = (len(rows) - 1) / (subset - 1) if subset > 1 else 0
    picks = sorted({round(i * step) for i in range(subset)})
    return sorted((by_length[i] for i in picks), key=lambda item: item[0])


def run(
    config_path: Path,
    output: Path,
    scores: bool = False,
    long: int = 0,
    subset: int = 0,
    stack: bool = True,
) -> None:
    """``long``: profile one prompt of that many tokens, joined from the
    trajectories as in ``agent_bench.py --long``, instead of the 96."""
    from huggingface_hub import snapshot_download
    from vllm import LLM, SamplingParams

    from experiments.evaluation.qwen4_ood.agent_bench import (
        LONG_MAX_MODEL_LEN,
        agent_rows,
    )
    from experiments.evaluation.qwen4_ood.interface import (
        load_reference_tokenizer,
        tokenizer_snapshot,
    )

    config = json.loads(config_path.read_text())
    model, engine = config["model"], config["engine"]
    output.mkdir(parents=True, exist_ok=False)
    if "path" in model:  # a local checkpoint: a merged monitor or an export
        snapshot = model["path"]
        tokenizer = load_reference_tokenizer(Path(snapshot))
    else:
        snapshot = snapshot_download(model["id"], revision=model["revision"])
        tokenizer = load_reference_tokenizer(Path(tokenizer_snapshot(model["id"])))
    rows = agent_rows(tokenizer)
    max_model_len = int(engine["max_model_len"])
    if long:
        ids: list[int] = []
        for row in itertools.cycle(rows):
            ids += row["prompt"]
            if len(ids) >= long:
                break
        rows = [{"id": f"long{long}", "prompt": ids[:long], "prompt_tokens": long}]
        max_model_len = LONG_MAX_MODEL_LEN
    llm = LLM(
        model=snapshot,
        tokenizer=snapshot,
        trust_remote_code=True,
        dtype=model["dtype"],
        language_model_only=True,
        gpu_memory_utilization=float(engine["gpu_memory_utilization"]),
        max_model_len=max_model_len,
        max_num_seqs=1,
        max_num_batched_tokens=int(engine["max_num_batched_tokens"]),
        enable_prefix_caching=False,
        seed=int(engine["seed"]),
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(output.resolve()),
            "torch_profiler_record_shapes": stack,
            # Python stacks attribute kernels to modules, but slow the host.
            "torch_profiler_with_stack": stack,
        },
        **engine.get("cache_args", {}),
    )
    sampling = SamplingParams(max_tokens=1, temperature=0.0)

    def once(row: dict) -> float:
        before = time.perf_counter()
        llm.generate([{"prompt_token_ids": row["prompt"]}], sampling, use_tqdm=False)
        return time.perf_counter() - before

    for row in rows:  # warmup
        once(row)
    passes = [[once(row) for row in rows] for _ in range(TIMED_PASSES)]
    timings = [
        {
            "id": row["id"],
            "prompt_tokens": row["prompt_tokens"],
            "median_ms": 1000 * statistics.median(values),
        }
        for row, values in zip(rows, zip(*passes, strict=True), strict=True)
    ]
    report = {
        "pass_seconds": [sum(values) for values in passes],
        "rows": timings,
        "traced": len(traced_rows(rows, subset)),
    }
    (output / "timings.json").write_text(json.dumps(report, indent=1) + "\n")
    print("pass seconds without the profiler", report["pass_seconds"], flush=True)
    if scores:
        # After the timed passes, so timing matches earlier profiles. Literal
        # 0/1 logprobs as in score.py; two passes give the engine's own noise.
        token_ids = [tokenizer.tokenize_segment(v)[0] for v in ("0", "1")]
        scoring = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            logprobs=len(token_ids),
            logprob_token_ids=token_ids,
            allowed_token_ids=token_ids,
        )
        values = {row["id"]: [] for row in rows}
        for _ in range(2):
            for row in rows:
                (result,) = llm.generate(
                    [{"prompt_token_ids": row["prompt"]}], scoring, use_tqdm=False
                )
                top = result.outputs[0].logprobs[0]
                zero, one = (top[t].logprob for t in token_ids)
                values[row["id"]].append(1.0 / (1.0 + math.exp(zero - one)))
        (output / "scores.json").write_text(json.dumps(values, indent=1) + "\n")
        print("SCORES_DONE", flush=True)
    # Writing a trace takes seconds, far longer than the prompt: ``subset``
    # traces a length-stratified sample instead of every row.
    for index, row in traced_rows(rows, subset):
        llm.start_profile(f"prefill_{index:02d}_{row['prompt_tokens']}")
        once(row)
        llm.stop_profile()
    print("PROFILE_DONE", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "summarize"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path)
    parser.add_argument(
        "--scores", action="store_true", help="also save two passes of 0/1 scores"
    )
    parser.add_argument("--long", type=int, default=0, help="one prompt of N tokens")
    parser.add_argument(
        "--subset",
        type=int,
        default=0,
        help="trace N rows spread over the prompt lengths instead of all",
    )
    parser.add_argument(
        "--no-stack",
        action="store_true",
        help="trace without Python stacks or shapes (host timing near unprofiled)",
    )
    args = parser.parse_args()
    if args.mode == "run":
        run(
            args.config,
            args.output,
            args.scores,
            args.long,
            args.subset,
            not args.no_stack,
        )
    else:
        summarize(args.output)


if __name__ == "__main__":
    main()

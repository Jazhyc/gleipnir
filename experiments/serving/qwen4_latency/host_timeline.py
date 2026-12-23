"""Per-request host timeline of one-request prefills, without the profiler.

Runs the engine in-process (``VLLM_ENABLE_V1_MULTIPROCESSING=0``) so vLLM's
request path can be wrapped with plain timers: each wrapped function records
its inclusive host time per request, and a few also record a CUDA event when
they return, which the GPU reaches only after the work enqueued before it. A
reference event recorded with the GPU idle at the start of each request maps
GPU completion onto the host clock. Per request this gives:

- ``pre``: host time before the forward pass is launched (adding the request,
  scheduling, input and attention-metadata preparation): the GPU idles;
- ``forward``: launch to the GPU finishing the forward pass, against the
  kernel busy time of a stackless trace (``idle_gaps.py``) where given;
- ``sample``: the GPU finishing sampling after the forward;
- ``post``: host time after the GPU is done until ``generate`` returns.

Untimed in-process passes come first, to compare with the multiprocess wall.

    python -m experiments.serving.qwen4_latency.host_timeline \\
        --config results/qwen4_latency/<trial>/profile.json --output <dir>

``--prefix-caching`` turns prefix caching on and gives every request its own
``cache_salt``, so prompts pay for caching without hitting it. ``--trace N``
also traces N prompts (GPU activity only) and writes kernel times per prompt.
"""

from __future__ import annotations

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse  # noqa: E402
import collections  # noqa: E402
import functools  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import time  # noqa: E402
import uuid  # noqa: E402
from pathlib import Path  # noqa: E402

# (target, record a CUDA event on return)
TARGETS = [
    ("vllm.v1.engine.llm_engine:LLMEngine.add_request", False),
    ("vllm.v1.engine.llm_engine:LLMEngine.step", False),
    ("vllm.v1.engine.input_processor:InputProcessor.process_inputs", False),
    ("vllm.v1.engine.output_processor:OutputProcessor.process_outputs", False),
    ("vllm.v1.engine.core:EngineCore.add_request", False),
    ("vllm.v1.engine.core:EngineCore.preprocess_add_request", False),
    ("vllm.v1.engine.core:EngineCore.step", False),
    ("vllm.v1.engine.core:EngineCore.step_with_batch_queue", False),
    ("vllm.v1.engine.core:EngineCore.post_step", False),
    ("vllm.v1.core.sched.scheduler:Scheduler.add_request", False),
    ("vllm.v1.core.sched.scheduler:Scheduler.schedule", False),
    ("vllm.v1.core.sched.scheduler:Scheduler.update_from_output", False),
    ("vllm.v1.worker.gpu_worker:Worker.execute_model", False),
    ("vllm.v1.worker.gpu_worker:Worker.sample_tokens", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.execute_model", True),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.finish_requests", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.free_states", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.add_requests", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.update_requests", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.gather_batch_req_state", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.prepare_inputs", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.prepare_attn", False),
    (
        "vllm.v1.worker.gpu.model_states.mamba_hybrid:"
        "MambaHybridModelState.prepare_attn",
        False,
    ),
    ("vllm.v1.worker.gpu.model_states.mamba_hybrid:build_attn_metadata", False),
    ("vllm.v1.worker.gpu.model_states.default:build_attn_metadata", False),
    ("vllm.v1.worker.gpu.cudagraph_utils:CudaGraphManager.run_pw_graph", False),
    ("vllm.v1.attention.backends.gdn_attn:GDNAttentionMetadataBuilder.build", False),
    ("vllm.models.qwen4_exp.nvidia.qsa:Qwen4ExpQSANvidiaMetadataBuilder.build", False),
    ("vllm.v1.core.kv_cache_manager:KVCacheManager.get_computed_blocks", False),
    ("vllm.v1.core.kv_cache_manager:KVCacheManager.allocate_slots", False),
    ("vllm.v1.core.kv_cache_manager:KVCacheManager.free", False),
    ("vllm.v1.request:Request.__init__", False),
    ("vllm.v1.request:Request.update_block_hashes", False),
    (
        "vllm.v1.worker.gpu.model_states.mamba_hybrid:"
        "MambaHybridModelState.add_request",
        False,
    ),
    ("vllm.v1.worker.utils:AttentionGroup.build_metadata", False),
    ("vllm.models.qwen4_exp.nvidia.model_state:_prepare_ngram_context", False),
    ("vllm.models.qwen4_exp.nvidia.qsa:Qwen4ExpQSAAttention._run_qsa", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.sample_tokens", True),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.sample", False),
    ("vllm.v1.worker.gpu.model_runner:GPUModelRunner.postprocess_sampled", False),
]


class Recorder:
    def __init__(self) -> None:
        self.active = False
        self.host: collections.defaultdict[str, float] = collections.defaultdict(float)
        self.first: dict[str, tuple[float, float]] = {}
        self.events: dict[str, object] = {}

    def reset(self) -> None:
        self.host.clear()
        self.first.clear()
        self.events.clear()


REC = Recorder()


def wrap(target: str, event: bool) -> bool:
    import torch

    module_name, attr = target.split(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError:
        return False
    owner, _, name = attr.rpartition(".")
    holder = getattr(module, owner, None) if owner else module
    original = getattr(holder, name, None) if holder is not None else None
    if original is None:
        return False
    label = attr

    @functools.wraps(original)
    def timed(*args, **kwargs):
        if not REC.active:
            return original(*args, **kwargs)
        start = time.perf_counter()
        try:
            return original(*args, **kwargs)
        finally:
            end = time.perf_counter()
            REC.host[label] += end - start
            REC.first.setdefault(label, (start, end))
            if event and label not in REC.events:
                done = torch.cuda.Event(enable_timing=True)
                done.record()
                REC.events[label] = done

    setattr(holder, name, timed)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--busy", type=Path, help="idle_gaps.py JSON of kernel busy")
    parser.add_argument("--passes", type=int, default=2)
    parser.add_argument("--prefix-caching", action="store_true")
    parser.add_argument("--trace", type=int, default=0)
    parser.add_argument(
        "--cprofile", action="store_true", help="also profile a pass by function"
    )
    args = parser.parse_args()

    wrapped = [t for t, e in TARGETS if wrap(t, e)]
    missing = [t for t, _ in TARGETS if t not in wrapped]

    import torch
    from vllm import LLM, SamplingParams

    from experiments.evaluation.qwen4_ood.agent_bench import agent_rows
    from experiments.evaluation.qwen4_ood.interface import load_reference_tokenizer
    from experiments.evaluation.qwen4_ood.profile_prefill import traced_rows

    config = json.loads(args.config.read_text())
    model, engine = config["model"], config["engine"]
    rows = agent_rows(load_reference_tokenizer(Path(model["path"])))
    llm = LLM(
        model=model["path"],
        tokenizer=model["path"],
        trust_remote_code=True,
        dtype=model["dtype"],
        language_model_only=True,
        gpu_memory_utilization=float(engine["gpu_memory_utilization"]),
        max_model_len=int(engine["max_model_len"]),
        max_num_seqs=1,
        max_num_batched_tokens=int(engine["max_num_batched_tokens"]),
        enable_prefix_caching=args.prefix_caching,
        seed=int(engine["seed"]),
        **engine.get("cache_args", {}),
    )
    sampling = SamplingParams(max_tokens=1, temperature=0.0)

    def prompt(row: dict) -> list[dict]:
        salt = {"cache_salt": uuid.uuid4().hex} if args.prefix_caching else {}
        return [{"prompt_token_ids": row["prompt"], **salt}]

    def once(row: dict) -> float:
        before = time.perf_counter()
        llm.generate(prompt(row), sampling, use_tqdm=False)
        return time.perf_counter() - before

    for row in rows:
        once(row)
    untimed = [sum(once(row) for row in rows) for _ in range(args.passes)]

    records: list[list[dict]] = [[] for _ in rows]
    for _ in range(args.passes):
        for index, row in enumerate(rows):
            request = prompt(row)
            torch.cuda.synchronize()
            REC.reset()
            REC.active = True
            reference = torch.cuda.Event(enable_timing=True)
            t0 = time.perf_counter()
            reference.record()
            llm.generate(request, sampling, use_tqdm=False)
            t_end = time.perf_counter()
            REC.active = False
            torch.cuda.synchronize()
            gpu = {k: reference.elapsed_time(e) / 1000 for k, e in REC.events.items()}
            records[index].append(
                {
                    "wall": t_end - t0,
                    "host": dict(REC.host),
                    "first": {k: (s - t0, e - t0) for k, (s, e) in REC.first.items()},
                    "gpu": gpu,
                }
            )

    busy = json.loads(args.busy.read_text()) if args.busy else {}
    forward = "GPUModelRunner.execute_model"
    sample = "GPUModelRunner.sample_tokens"
    launch = "CudaGraphManager.run_pw_graph"
    out = []
    for index, (row, recs) in enumerate(zip(rows, records, strict=True)):

        def med(values: list[float]) -> float:
            return statistics.median(values)

        r = {
            "index": index,
            "tokens": row["prompt_tokens"],
            "wall": med([x["wall"] for x in recs]),
            "host": {
                k: med([x["host"].get(k, 0.0) for x in recs]) for k in recs[0]["host"]
            },
        }
        # Forward launch: the piecewise-graph runner when used, else the end of
        # attention preparation (eager prompts above the largest graph size).
        starts = [
            x["first"].get(launch, x["first"].get("GPUModelRunner.prepare_attn"))[0]
            for x in recs
        ]
        r["pre"] = med(starts)
        r["forward"] = med(
            [x["gpu"][forward] - s for x, s in zip(recs, starts, strict=True)]
        )
        r["sample"] = med([x["gpu"][sample] - x["gpu"][forward] for x in recs])
        r["post"] = med([x["wall"] - x["gpu"][sample] for x in recs])
        r["launch_host"] = med([x["host"].get(launch, 0.0) for x in recs])
        if busy:
            r["busy"] = busy.get(str(index))
        out.append(r)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "host_timeline.json").write_text(
        json.dumps(
            {"untimed_pass_seconds": untimed, "missing": missing, "rows": out},
            indent=1,
        )
        + "\n"
    )
    summarize(out, untimed, missing)
    if args.cprofile:
        import cProfile
        import pstats

        profile = cProfile.Profile()
        for row in rows:
            request = prompt(row)
            torch.cuda.synchronize()
            profile.enable()
            llm.generate(request, sampling, use_tqdm=False)
            profile.disable()
        profile.dump_stats(args.output / "host.pstats")
        for order in ("tottime", "cumtime"):
            pstats.Stats(profile).sort_stats(order).print_stats(70)
    if args.trace:
        kernels = {}
        for _, row in traced_rows(rows, args.trace):
            activities = [torch.profiler.ProfilerActivity.CUDA]
            with torch.profiler.profile(activities=activities) as trace:
                once(row)
                torch.cuda.synchronize()
            kernels[row["prompt_tokens"]] = {
                e.key: [e.count, e.device_time_total / 1000]
                for e in trace.key_averages()
                if e.device_time_total
            }
        (args.output / "kernels.json").write_text(json.dumps(kernels) + "\n")


def summarize(rows: list[dict], untimed: list[float], missing: list[str]) -> None:
    print("in-process untimed passes, s:", [round(x, 3) for x in untimed])
    print("not wrapped:", missing)
    bands = [(0, 4096), (4096, 8193), (8193, 16385), (16385, 1 << 20)]
    for lo, hi in bands:
        band = [r for r in rows if lo <= r["tokens"] < hi]
        if not band:
            continue
        n = len(band)

        def ms(key: str, band: list[dict] = band, n: int = n) -> float:
            return 1000 * sum(r[key] for r in band) / n

        line = (
            f"{lo:>6}-{hi - 1:<7} n={n:2d} per request ms: wall {ms('wall'):6.2f} "
            f"pre {ms('pre'):5.2f} forward {ms('forward'):6.2f} "
            f"sample {ms('sample'):5.2f} post {ms('post'):5.2f} "
            f"launch-host {ms('launch_host'):5.2f}"
        )
        if all(r.get("busy") is not None for r in band):
            line += f" busy {1000 * sum(r['busy'] for r in band) / n:6.2f}"
        print(line)
        keys = sorted(
            band[0]["host"], key=lambda k: -sum(r["host"].get(k, 0) for r in band)
        )
        for key in keys:
            value = 1000 * sum(r["host"].get(key, 0) for r in band) / n
            if value >= 0.02:
                print(f"      {value:6.3f}  {key}")


if __name__ == "__main__":
    main()

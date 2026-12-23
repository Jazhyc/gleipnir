"""Where one request's time goes on a real server: client, API server, engine.

Loaded in every server process as a vLLM plugin, it stamps CLOCK_MONOTONIC when
a request passes each point (a few microseconds each, no profiler), and the
report joins the stamps with the client's own times. Only meaningful for passes
with one request in flight.

    GLEIPNIR_STAMPS=<prefix> PYTHONPATH=<plugin dir>:... vllm serve ...
    python -m experiments.serving.qwen4_latency.request_timeline plugin <plugin dir>
    python -m experiments.serving.qwen4_latency.request_timeline report \\
        <regular_serving report.json> <prefix> [pass]
"""

# ruff: noqa: E501
from __future__ import annotations

import bisect
import functools
import glob
import importlib
import inspect
import json
import multiprocessing
import os
import statistics
import sys
import time
from pathlib import Path

# (point, target, before or after the call), in the order a request passes them.
API = [
    ("api: request parsed", "vllm.entrypoints.openai.completion.serving:OpenAIServingCompletion.create_completion", "before"),
    ("api: tokenized", "vllm.v1.engine.async_llm:AsyncLLM.add_request", "before"),
    ("api: sent to engine", "vllm.v1.engine.core_client:AsyncMPClient._send_input_message", "after"),
    ("api: answer received", "vllm.v1.engine.output_processor:OutputProcessor.process_outputs", "before"),
    ("api: answer processed", "vllm.v1.engine.output_processor:OutputProcessor.process_outputs", "after"),
]  # fmt: skip
ENGINE = [
    ("engine: request decoded", "vllm.v1.engine.core:EngineCore.preprocess_add_request", "before"),
    ("engine: request hashed", "vllm.v1.engine.core:EngineCore.preprocess_add_request", "after"),
    ("engine: scheduling", "vllm.v1.core.sched.scheduler:Scheduler.schedule", "before"),
    ("engine: scheduled", "vllm.v1.worker.gpu.model_runner:GPUModelRunner.execute_model", "before"),
    ("engine: inputs prepared", "vllm.v1.worker.gpu.model_runner:GPUModelRunner.prepare_attn", "before"),
    ("engine: first graph", "vllm.v1.worker.gpu.cudagraph_utils:CudaGraphManager.run_pw_graph", "before"),
    ("engine: forward launched", "vllm.v1.worker.gpu.model_runner:GPUModelRunner.execute_model", "after"),
    ("engine: sampling launched", "vllm.v1.worker.gpu.model_runner:GPUModelRunner.sample_tokens", "after"),
    ("engine: answer on the CPU", "vllm.v1.core.sched.scheduler:Scheduler.update_from_output", "before"),
]  # fmt: skip
ORDER = [p for p, *_ in API[:3] + ENGINE + API[3:]]


def install() -> None:
    """The plugin's entry point: stamp this process's points."""
    prefix = os.environ.get("GLEIPNIR_STAMPS")
    if not prefix:
        return
    engine = multiprocessing.parent_process() is not None
    log = os.open(f"{prefix}.{os.getpid()}", os.O_WRONLY | os.O_CREAT | os.O_APPEND)

    def stamp(point: str) -> None:
        os.write(log, f"{time.perf_counter()!r}\t{point}\n".encode())

    def wrap(call, before: str | None, after: str | None):
        if inspect.iscoroutinefunction(call):

            @functools.wraps(call)
            async def timed_async(*args, **kwargs):
                if before:
                    stamp(before)
                result = await call(*args, **kwargs)
                if after:
                    stamp(after)
                return result

            return timed_async

        @functools.wraps(call)
        def timed(*args, **kwargs):
            if before:
                stamp(before)
            result = call(*args, **kwargs)
            if after:
                stamp(after)
            return result

        return timed

    for point, target, when in ENGINE if engine else API:
        module, _, path = target.partition(":")
        owner, name = path.split(".")
        holder = getattr(importlib.import_module(module), owner)
        points = (point, None) if when == "before" else (None, point)
        setattr(holder, name, wrap(getattr(holder, name), *points))


def write_plugin(folder: Path) -> None:
    """A package entry point vLLM finds on PYTHONPATH, without installing."""
    info = folder / "gleipnir_stamps-0.0.0.dist-info"
    info.mkdir(parents=True, exist_ok=True)
    (info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: gleipnir-stamps\nVersion: 0.0.0\n"
    )
    (info / "entry_points.txt").write_text(
        f"[vllm.general_plugins]\ngleipnir_stamps = {__spec__.name}:install\n"
    )


def intervals(rows: list[dict], stamps: list[tuple[float, str]]) -> dict[str, list]:
    """Seconds from one point to the next, per request. The first interval
    starts at the client's send and the last ends at its receipt."""
    times: dict[str, list[float]] = {p: [] for p in ORDER}
    for t, point in sorted(stamps):
        if point in times:
            times[point].append(t)
    out: dict[str, list[float]] = {p: [] for p in [*ORDER, "client: answer parsed"]}
    for row in rows:
        previous, end = row["start"], row["start"] + row["seconds"]
        for point in ORDER:
            # The engine also steps after each answer: take the first time past
            # the point before, not the first in the request.
            at = bisect.bisect_left(times[point], previous)
            if at < len(times[point]) and times[point][at] <= end:
                out[point].append(times[point][at] - previous)
                previous = times[point][at]
        out["client: answer parsed"].append(end - previous)
    return out


def main() -> None:
    if sys.argv[1] == "plugin":
        write_plugin(Path(sys.argv[2]))
        return
    rows = json.loads(Path(sys.argv[2]).read_text())["rows"]
    stamps = []
    for path in glob.glob(f"{sys.argv[3]}.*"):
        for line in Path(path).read_text().splitlines():
            t, point = line.split("\t")
            stamps.append((float(t), point))
    name = sys.argv[4] if len(sys.argv) > 4 else "text_c1_repeat"
    spans = intervals(rows[name], stamps)
    starts = [r["start"] for r in rows[name]]
    ends = [r["start"] + r["seconds"] for r in rows[name]]
    between = [b - a for a, b in zip(ends, starts[1:], strict=False)]
    print(f"{name}: {len(rows[name])} requests, seconds in total and ms at the median")
    for point, values in [*spans.items(), ("client: between requests", between)]:
        if values:
            print(
                f"  {sum(values):7.3f} s {1e3 * statistics.median(values):8.3f} ms"
                f"  until {point}"
            )


if __name__ == "__main__":
    main()

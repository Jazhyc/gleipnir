"""Profiling helpers for the resident Qwen 4 worker.

Snippets import this module (``importlib.reload`` picks up edits) and call:

- :func:`packs_of` and :func:`pack_step` to run one packed microbatch exactly
  as the trainer does (forward, checkpoint recompute, backward);
- :func:`time_update` for one synchronized logical-batch update;
- :func:`profile_pack` for a kernel-level profile of one pack, with
  per-module forward/recompute ranges;
- :func:`capture_layer_inputs` and :func:`component_bench` for isolated
  forward and backward timings of each part of a decoder layer.
"""

from __future__ import annotations

import json
import re
import statistics
import threading
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

# First match wins; refined from the kernel table of the first profile.
KERNEL_CATEGORIES = (
    (
        "fa4_qsa",
        r"FlashAttention|flash_attn|flash_fwd|flash_bwd|kernel_cutlass_kernel_flash",
    ),
    ("grouped_gemm", r"grouped|Grouped|GroupedGemm|group_gemm"),
    ("fla_gdn", r"chunk_|fla|gated_delta|recompute_w_u|solve_tril|wy_fast|l2norm"),
    ("tilelang_qsa", r"tilelang|qsa|sparse_gqa|main_kernel"),
    ("causal_conv1d", r"causal_conv1d|conv1d"),
    ("sort_topk", r"sort|Sort|topk|radix|bitonic|searchsorted"),
    ("gemm", r"gemm|Gemm|GEMM|nvjet|cutlass|cublas|sm100_xmma|xmma|matmul"),
    ("embedding", r"embedding|Embedding|indexSelect|index_select|gather"),
    ("scatter_index", r"scatter|index_put|indexing|index_add|IndexKernel|histc"),
    ("reduce", r"reduce|Reduce|norm|Norm|sum_|mean"),
    ("copy_cast", r"copy|Copy|cast|Cast|contiguous|cat|Cat|pad|Pad"),
    ("elementwise", r"elementwise|Elementwise|vectorized|unrolled|pointwise|triton_"),
)


def to_device(inputs: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in inputs.items()
    }


def packs_of(trainer: Any, batch: dict[str, Any]) -> list[tuple[list[int], dict]]:
    """The packs of one logical batch, as the adaptive step partitions it."""
    from gleipnir.packed_sequences import packed_partition

    features = batch["logical_batch"].features
    lengths = [len(feature["direct_input_ids"]) for feature in features]
    partition = packed_partition(lengths, trainer.microbatch_policy.max_padded_tokens)
    return [
        (indices, trainer.physical_collator([features[i] for i in indices]))
        for indices in partition
    ]


def pack_step(trainer: Any, model: Any, inputs: dict[str, Any]) -> torch.Tensor:
    """One packed microbatch through Trainer.training_step (forward + backward)."""
    from gleipnir.training.adaptive_microbatching import (
        AdaptiveMicrobatchTrainerMixin,
    )

    return super(AdaptiveMicrobatchTrainerMixin, trainer).training_step(
        model, dict(inputs), None
    )


def pack_tokens(inputs: dict[str, Any]) -> int:
    return int(sum(inputs["packed_lengths"]))


def memory_counters() -> dict[str, int]:
    stats = torch.cuda.memory_stats()
    return {
        "num_alloc_retries": int(stats.get("num_alloc_retries", 0)),
        "num_ooms": int(stats.get("num_ooms", 0)),
        "num_device_alloc": int(stats.get("num_device_alloc", 0)),
        "num_device_free": int(stats.get("num_device_free", 0)),
    }


def time_update(trainer: Any, model: Any, update: Callable, batch: dict) -> dict:
    """One synchronized logical-batch update (no optimizer step)."""
    model.zero_grad(set_to_none=True)
    before = memory_counters()
    first = len(trainer.microbatch_records)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    loss = update(trainer, model, batch)
    torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    after = memory_counters()
    records = trainer.microbatch_records[first:]
    model.zero_grad(set_to_none=True)
    return {
        "seconds": seconds,
        "loss": float(loss),
        "tokens": sum(r["tokens"] for r in records),
        "packs": [
            {k: r[k] for k in ("tokens", "examples", "max_length", "seconds")}
            for r in records
        ],
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "counters": {k: after[k] - before[k] for k in after},
    }


def bench(fn: Callable[[], Any], *, warmup: int = 2, iters: int = 5) -> float:
    """Median milliseconds of ``fn`` with CUDA events."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)


# ----------------------------------------------------------------------------
# Module ranges


_RANGES = threading.local()


def _push(name: str) -> None:
    stack = getattr(_RANGES, "stack", None)
    if stack is None:
        stack = _RANGES.stack = []
    stack.append(torch.ops.profiler._record_function_enter_new(name, None))


def _pop() -> None:
    torch.ops.profiler._record_function_exit._RecordFunction(_RANGES.stack.pop())


def decoder_layers(model: Any) -> list[Any]:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    return [
        m for m in model.modules() if isinstance(m, module.Qwen4MoeTextDecoderLayer)
    ]


def layer_parts(layer: Any) -> dict[str, Any]:
    parts = {
        "attn_hc": layer.attn_hyper_connection,
        "mlp_hc": layer.mlp_hyper_connection,
        "moe": layer.mlp,
        "router": layer.mlp.gate,
        "experts": layer.mlp.experts,
        "shared": layer.mlp.shared_expert,
    }
    if layer.ple is not None:
        parts["ple"] = layer.ple
        parts["ngram_embed"] = layer.ple.ple_embedding
    if layer.layer_type == "linear_attention":
        parts["gdn"] = layer.linear_attn
    else:
        parts["qsa"] = layer.self_attn
        parts["indexer"] = layer.self_attn.indexer
    return parts


@contextmanager
def module_ranges(model: Any) -> Iterator[None]:
    """record_function ranges ``L<i>.<part>`` around each part's forward
    (and its checkpoint recompute)."""
    handles = []
    for index, layer in enumerate(decoder_layers(model)):
        for part, module in {"layer": layer, **layer_parts(layer)}.items():
            name = f"L{index:02d}.{part}"
            handles.append(
                module.register_forward_pre_hook(lambda *_, _n=name: _push(_n))
            )
            handles.append(module.register_forward_hook(lambda *_: _pop()))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def categorize(name: str) -> str:
    for category, pattern in KERNEL_CATEGORIES:
        if re.search(pattern, name):
            return category
    return "other"


def _union_us(intervals: list[tuple[float, float]]) -> float:
    total, end = 0.0, float("-inf")
    for start, stop in sorted(intervals):
        if start > end:
            total += stop - start
            end = stop
        elif stop > end:
            total += stop - end
            end = stop
    return total


def profile_pack(
    trainer: Any,
    model: Any,
    inputs: dict[str, Any],
    out_dir: Path,
    tag: str,
    *,
    warmup: int = 1,
    ranges: bool = True,
    trace: bool = False,
    shapes: bool = False,
) -> dict[str, Any]:
    """Profile one pack step: kernels by name and category, GPU busy time,
    and GPU time inside each module range (forward and recompute). With
    ``shapes``, also the operators by input shapes and their GPU time
    (``{tag}.ops.json``)."""
    from torch.autograd import DeviceType
    from torch.profiler import ProfilerActivity, profile

    out_dir.mkdir(parents=True, exist_ok=True)
    for _ in range(warmup):
        pack_step(trainer, model, inputs)
        model.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    scope = module_ranges(model) if ranges else _null()
    with (
        scope,
        profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=shapes,
        ) as prof,
    ):
        started = time.perf_counter()
        pack_step(trainer, model, inputs)
        torch.cuda.synchronize()
        wall = time.perf_counter() - started
    model.zero_grad(set_to_none=True)
    kernels: dict[str, list[float]] = defaultdict(lambda: [0, 0.0])
    intervals = []
    annotations: dict[str, float] = defaultdict(float)
    for event in prof.events():
        if event.device_type != DeviceType.CUDA:
            continue
        start = event.time_range.start
        stop = event.time_range.end
        if event.name.startswith("L") and "." in event.name[:5]:
            annotations[event.name] += stop - start  # gpu_user_annotation
            continue
        if event.name.startswith(("ProfilerStep", "gpu_user_annotation")):
            continue
        kernels[event.name][0] += 1
        kernels[event.name][1] += stop - start
        intervals.append((start, stop))
    by_category: dict[str, float] = defaultdict(float)
    for name, (_, micros) in kernels.items():
        by_category[categorize(name)] += micros
    by_part: dict[str, float] = defaultdict(float)
    for name, micros in annotations.items():
        by_part[name.split(".", 1)[1]] += micros
    summary = {
        "tag": tag,
        "tokens": pack_tokens(inputs),
        "rows": len(inputs["packed_lengths"]),
        "wall_s": wall,
        "gpu_busy_s": _union_us(intervals) / 1e6,
        "kernel_sum_s": sum(m for _, m in kernels.values()) / 1e6,
        "kernel_launches": sum(int(c) for c, _ in kernels.values()),
        "by_category_s": {
            k: v / 1e6 for k, v in sorted(by_category.items(), key=lambda x: -x[1])
        },
        "range_gpu_s": {
            k: v / 1e6 for k, v in sorted(by_part.items(), key=lambda x: -x[1])
        },
    }
    table = sorted(
        ({"name": n, "count": int(c), "s": m / 1e6} for n, (c, m) in kernels.items()),
        key=lambda row: -row["s"],
    )
    (out_dir / f"{tag}.summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out_dir / f"{tag}.kernels.json").write_text(json.dumps(table, indent=0) + "\n")
    if trace:
        prof.export_chrome_trace(str(out_dir / f"{tag}.trace.json"))
    if shapes:
        ops = [
            {
                "op": row.key,
                "shapes": str(row.input_shapes),
                "count": row.count,
                "self_device_s": row.self_device_time_total / 1e6,
            }
            for row in prof.key_averages(group_by_input_shape=True)
            if row.self_device_time_total > 0
        ]
        ops.sort(key=lambda row: -row["self_device_s"])
        (out_dir / f"{tag}.ops.json").write_text(json.dumps(ops[:300], indent=0) + "\n")
    return summary


@contextmanager
def _null() -> Iterator[None]:
    yield


# ----------------------------------------------------------------------------
# Component benchmarks


def capture_layer_inputs(
    model: Any, inputs: dict[str, Any], indices: list[int]
) -> dict[int, tuple[tuple, dict]]:
    """Positional and keyword inputs of the chosen decoder layers on one pack
    (a no-grad packed forward)."""
    from gleipnir.packed_sequences import forward_packed_monitoring_logits

    layers = decoder_layers(model)
    captured: dict[int, tuple[tuple, dict]] = {}
    handles = []
    for index in indices:

        def hook(module, args, kwargs, _i=index):
            captured[_i] = (
                tuple(a.detach().clone() if torch.is_tensor(a) else a for a in args),
                {
                    k: v.detach().clone() if torch.is_tensor(v) else v
                    for k, v in kwargs.items()
                },
            )

        handles.append(layers[index].register_forward_pre_hook(hook, with_kwargs=True))
    device = next(model.parameters()).device
    batch = to_device(inputs, device)
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            forward_packed_monitoring_logits(
                model, batch["direct_input_ids"], tuple(batch["packed_lengths"])
            )
    finally:
        for handle in handles:
            handle.remove()
    return captured


def _fwd_bwd(
    fn: Callable[[], Any], leaves: list[torch.Tensor], *, iters: int = 5
) -> dict[str, float]:
    """Forward ms, backward ms (to ``leaves`` and the trainable parameters)."""
    out = fn()
    first = out[0] if isinstance(out, tuple) else out
    grad = torch.randn_like(first) * 1e-2
    del out, first

    def forward() -> Any:
        with torch.no_grad():
            return fn()

    def forward_backward() -> None:
        out = fn()
        out = out[0] if isinstance(out, tuple) else out
        out.backward(grad)
        for leaf in leaves:
            leaf.grad = None

    fwd = bench(forward, iters=iters)
    fwd_grad = bench(lambda: fn(), iters=iters)
    both = bench(forward_backward, iters=iters)
    return {"fwd_ms": fwd, "fwd_grad_ms": fwd_grad, "bwd_ms": both - fwd_grad}


def component_bench(
    model: Any, captured: dict[int, tuple[tuple, dict]], index: int, *, iters: int = 5
) -> dict[str, Any]:
    """Time each part of decoder layer ``index`` on its captured inputs, plus
    the whole layer as the trainer runs it (checkpointed if enabled), under
    the BF16 autocast that Accelerate wraps the training forward in."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return _component_bench(model, captured, index, iters=iters)


def _component_bench(
    model: Any, captured: dict[int, tuple[tuple, dict]], index: int, *, iters: int
) -> dict[str, Any]:
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    layer = decoder_layers(model)[index]
    args, kwargs = captured[index]
    x = args[0].detach().requires_grad_(True)
    kw = {k: v for k, v in kwargs.items() if k not in ("hidden_states",)}
    extra = {
        k: v
        for k, v in kw.items()
        if k
        not in (
            "position_embeddings",
            "attention_mask",
            "conv_mask",
            "cache",
            "ple_input_ids",
        )
    }
    results: dict[str, Any] = {
        "layer": index,
        "type": layer.layer_type,
        "input_dtype": str(x.dtype),
    }
    model.zero_grad(set_to_none=True)

    def whole() -> Any:
        return layer(x, **kw)

    results["layer_as_trained"] = _fwd_bwd(whole, [x], iters=iters)
    checkpointed = getattr(layer, "gradient_checkpointing", False)
    layer.gradient_checkpointing = False
    try:
        results["layer_plain"] = _fwd_bwd(whole, [x], iters=iters)
    finally:
        layer.gradient_checkpointing = checkpointed
    results["checkpointed"] = bool(checkpointed)

    with torch.no_grad():
        h = x
        if layer.ple is not None:
            h = h + layer.ple(
                h, kw["ple_input_ids"], None, conv_mask=kw["conv_mask"], **extra
            )
        mixed, hyper, inject = layer.attn_hyper_connection(h)
        if layer.layer_type == "linear_attention":
            mixer_out = layer.linear_attn(
                mixed, cache=None, attention_mask=kw["conv_mask"], **extra
            )
        else:
            mixer_out, _ = layer.self_attn(
                mixed,
                kw["position_embeddings"],
                attention_mask=kw["attention_mask"],
                cache=None,
                **extra,
            )
        h2 = hyper + (mixer_out.unsqueeze(-2) * inject.unsqueeze(-1)).flatten(-2)
        mlp_in, _, _ = layer.mlp_hyper_connection(h2)
        flat = mlp_in.reshape(-1, mlp_in.shape[-1])
        _, weights, experts = layer.mlp.gate(flat)

    def leaf(t: torch.Tensor) -> torch.Tensor:
        return t.detach().clone().requires_grad_(True)

    if layer.ple is not None:
        xp = leaf(x)
        results["ple"] = _fwd_bwd(
            lambda: layer.ple(
                xp, kw["ple_input_ids"], None, conv_mask=kw["conv_mask"], **extra
            ),
            [xp],
            iters=iters,
        )
        results["ngram_embed_fwd_ms"] = bench(
            lambda: layer.ple.ple_embedding(kw["ple_input_ids"], None, **extra),
            iters=iters,
        )
    hp = leaf(h)
    results["attn_hc"] = _fwd_bwd(
        lambda: layer.attn_hyper_connection(hp), [hp], iters=iters
    )
    mp = leaf(mixed)
    if layer.layer_type == "linear_attention":
        results["gdn"] = _fwd_bwd(
            lambda: layer.linear_attn(
                mp, cache=None, attention_mask=kw["conv_mask"], **extra
            ),
            [mp],
            iters=iters,
        )
    else:
        results["qsa"] = _fwd_bwd(
            lambda: layer.self_attn(
                mp,
                kw["position_embeddings"],
                attention_mask=kw["attention_mask"],
                cache=None,
                **extra,
            ),
            [mp],
            iters=iters,
        )
        results["indexer_fwd_ms"] = bench(
            lambda: layer.self_attn.indexer(
                hidden_states=mp,
                position_embeddings=kw["position_embeddings"],
                attention_mask=kw["attention_mask"],
                cache=None,
                **extra,
            ),
            iters=iters,
        )
    h2p = leaf(h2)
    results["mlp_hc"] = _fwd_bwd(
        lambda: layer.mlp_hyper_connection(h2p), [h2p], iters=iters
    )
    mi = leaf(mlp_in)
    results["moe"] = _fwd_bwd(lambda: layer.mlp(mi), [mi], iters=iters)
    fl = leaf(flat)
    results["router_fwd_ms"] = bench(lambda: layer.mlp.gate(fl), iters=iters)
    results["experts"] = _fwd_bwd(
        lambda: layer.mlp.experts(fl, experts, weights), [fl], iters=iters
    )
    results["shared"] = _fwd_bwd(lambda: layer.mlp.shared_expert(fl), [fl], iters=iters)
    counts = torch.bincount(experts.reshape(-1), minlength=layer.mlp.gate.num_experts)
    results["tokens"] = int(flat.shape[0])
    results["expert_tokens"] = {
        "min": int(counts.min()),
        "median": float(counts.float().median()),
        "max": int(counts.max()),
    }
    model.zero_grad(set_to_none=True)
    del module
    return results


# ----------------------------------------------------------------------------
# Numerical comparison


def grad_snapshot(model: Any) -> torch.Tensor:
    """All trainable gradients, flattened to one FP32 CPU tensor."""
    grads = [
        p.grad.detach().float().flatten()
        for p in model.parameters()
        if p.requires_grad and p.grad is not None
    ]
    return torch.cat(grads).cpu()


def step_snapshot(trainer: Any, model: Any, inputs: dict) -> dict[str, Any]:
    model.zero_grad(set_to_none=True)
    loss = float(pack_step(trainer, model, inputs))
    grads = grad_snapshot(model)
    model.zero_grad(set_to_none=True)
    return {"loss": loss, "grads": grads}


def compare(a: dict[str, Any], b: dict[str, Any]) -> dict[str, float]:
    diff = (a["grads"] - b["grads"]).norm() / a["grads"].norm().clamp_min(1e-30)
    return {
        "loss_a": a["loss"],
        "loss_b": b["loss"],
        "loss_abs_diff": abs(a["loss"] - b["loss"]),
        "grad_rel_l2": float(diff),
        "grads_equal": bool(torch.equal(a["grads"], b["grads"])),
        "finite": bool(torch.isfinite(b["grads"]).all()),
    }

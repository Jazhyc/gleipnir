"""Candidate Qwen 4 speed changes, as reversible patches for worker trials.

Each ``install_*`` returns an ``uninstall`` callable. Changes that pass their
checks move into :mod:`gleipnir.training.backends.qwen4` as recipe options.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import torch


def _in_backward() -> bool:
    return torch._C._current_graph_task_id() != -1


def install_qsa_route_replay() -> Callable[[], None]:
    """Reuse each QSA layer's top-k indices from its forward in the checkpoint
    recompute instead of rerunning the indexer.

    The indexer is frozen and its output reaches attention only as integer
    indices, so the recompute would produce the same indices (selection is
    deterministic under the recipe). An entry is keyed by the identity of the
    layer's rotary ``cos`` tensor, which the checkpoint keeps alive and passes
    unchanged to the recompute, and by the token count; anything else
    recomputes. One entry per layer is kept and overwritten by the next
    forward.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    cls = module.Qwen4MoeTextQSAIndexer
    original = cls.forward
    # The forward in place when replay is installed (stock or the fast indexer).
    forward_impl = original
    routes: dict[int, tuple[tuple, torch.Tensor]] = {}
    stats = {"computed": 0, "replayed": 0}

    def forward(
        self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs
    ):
        if cache is not None:
            return original(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                cache=cache,
                **kwargs,
            )
        cos = position_embeddings[0]
        key = (cos.data_ptr(), tuple(cos.shape), tuple(hidden_states.shape))
        if _in_backward():
            entry = routes.get(self.layer_idx)
            if entry is not None and entry[0] == key:
                stats["replayed"] += 1
                return entry[1]
        # No autograd graph in either pass: the indices carry no gradient, and
        # the checkpoint requires the recompute to save what the forward saved.
        with torch.no_grad():
            indices = forward_impl(
                self, hidden_states, position_embeddings, attention_mask, **kwargs
            )
        stats["computed"] += 1
        if torch.is_grad_enabled() and not _in_backward():
            routes[self.layer_idx] = (key, indices)
        return indices

    cls.forward = forward
    forward.stats = stats  # type: ignore[attr-defined]

    def uninstall() -> None:
        cls.forward = original
        routes.clear()

    uninstall.stats = stats  # type: ignore[attr-defined]
    return uninstall


def _hc_read(x, norm_weight, down, up, inject, hc: int, eps: float):
    """Qwen4MoeTextGatedResidual.forward as one function of tensors."""
    import torch.nn.functional as F

    streams = x.float().unflatten(-1, (hc, -1))
    normed = streams * torch.rsqrt(streams.pow(2).mean(-1, keepdim=True) + eps)
    normed = (normed.flatten(-2) * (1.0 + norm_weight.float())).to(x.dtype)
    mix = F.silu(F.linear(normed, down) / hc)
    mix = torch.sigmoid(F.linear(mix, up)).unflatten(-1, (hc, -1))
    mixed = (mix * normed.unflatten(-1, (hc, -1))).mean(dim=-2)
    if inject is None:
        return mixed, None
    return mixed, 2 * torch.sigmoid(F.linear(normed, inject) / hc)


def _hc_write(hyper, block_out, weights):
    return hyper + (block_out.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


def install_compiled_hyper_connections(
    dynamic: bool | None = None,
) -> Callable[[], None]:
    """Run each hyper-connection read (norm, low-rank mix, stream mean,
    injection weights) and write (stream update) as torch.compile'd functions
    of tensors, so one compiled graph serves all 81 modules."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    read = torch.compile(_hc_read, dynamic=dynamic)
    write = torch.compile(_hc_write, dynamic=dynamic)
    residual = module.Qwen4MoeTextGatedResidual
    layer = module.Qwen4MoeTextDecoderLayer
    original_residual = residual.forward
    original_layer = layer.forward

    def residual_forward(self, hyper_input):
        mixed, weights = read(
            hyper_input,
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            None
            if self.block_inject_weight is None
            else self.block_inject_weight.weight,
            self.hc_count,
            self.hc_norm.eps,
        )
        if weights is None:
            return mixed
        return mixed, hyper_input, weights

    def layer_forward(
        self,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        conv_mask=None,
        cache=None,
        ple_input_ids=None,
        **kwargs,
    ):
        if self.ple is not None:
            hidden_states = hidden_states + self.ple(
                hidden_states, ple_input_ids, cache, conv_mask=conv_mask, **kwargs
            )
        hidden_states, hyper, weights = self.attn_hyper_connection(hidden_states)
        if self.layer_type == "linear_attention":
            hidden_states = self.linear_attn(
                hidden_states, cache=cache, attention_mask=conv_mask, **kwargs
            )
        else:
            hidden_states, _ = self.self_attn(
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **kwargs,
            )
        hidden_states = write(hyper, hidden_states, weights)
        hidden_states, hyper, weights = self.mlp_hyper_connection(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return write(hyper, hidden_states, weights)

    def checkpointed_forward(self, *args, **kwargs):
        # Transformers checkpoints by wrapping the class's forward when the
        # class is defined; a replacement must checkpoint the same way.
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            if not self._can_checkpoint_with_cache:
                kwargs["cache"] = None
            return self._gradient_checkpointing_func(
                functools.partial(layer_forward, self, **kwargs), *args
            )
        return layer_forward(self, *args, **kwargs)

    residual.forward = residual_forward
    layer.forward = checkpointed_forward

    def uninstall() -> None:
        residual.forward = original_residual
        layer.forward = original_layer

    return uninstall


def install_fast_indexer() -> Callable[[], None]:
    """QSA indexer with fused FP32 scores and exact tie-broken top-k
    (:mod:`gleipnir.kernels.qwen4_indexer`); everything before the scores is
    Transformers' code.
    Runs without autograd: the selection reaches attention only as indices."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    from gleipnir.kernels import qwen4_indexer as fast_indexer

    cls = module.Qwen4MoeTextQSAIndexer
    original = cls.forward
    original_topk = module.select_topk_indices

    @torch.no_grad()
    def forward(
        self, hidden_states, position_embeddings, attention_mask, cache=None, **kwargs
    ):
        if cache is not None:
            return original(
                self,
                hidden_states,
                position_embeddings,
                attention_mask,
                cache=cache,
                **kwargs,
            )
        batch_size, seq_length, _ = hidden_states.shape
        hidden_shape = (batch_size, seq_length, -1, self.index_head_dim)
        group_size = self.compress_ratio
        cos, sin = position_embeddings
        qk = self.index_qk_proj(hidden_states)
        q, k = torch.split(
            qk,
            [
                self.index_n_heads * self.index_head_dim,
                self.index_kv_heads * self.index_head_dim,
            ],
            dim=-1,
        )
        q = self.q_layernorm(q.reshape(*hidden_shape))
        q = module.apply_rotary_pos_emb(q, cos=cos, sin=sin, unsqueeze_dim=2)
        k = k.reshape(*hidden_shape).squeeze(2)
        rope_dim = cos.shape[-1]
        states = torch.cat(
            (k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1
        )
        groups, _ = module.prepare_compression_groups(
            states, attention_mask, group_size=group_size, tail=None, **kwargs
        )
        keys, cos_groups, sin_groups = groups.split(
            [self.index_head_dim, rope_dim, rope_dim], dim=-1
        )
        k = self.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
        k = module.apply_rotary_pos_emb(
            k.unsqueeze(2),
            cos=cos_groups[:, :, 0],
            sin=sin_groups[:, :, 0],
            unsqueeze_dim=2,
        ).squeeze(2)
        scores = fast_indexer.relu_head_sum_scores(q, k)
        return module.select_compression_indices(
            scores, attention_mask, self.token_budget, group_size=group_size, **kwargs
        )

    def select_topk_indices(scores, budget, deterministic=False):
        if scores.dtype is torch.float32:
            return fast_indexer.select_topk_indices(scores, budget)
        return original_topk(scores, budget, deterministic=True)

    cls.forward = forward
    module.select_topk_indices = select_topk_indices

    def uninstall() -> None:
        cls.forward = original
        module.select_topk_indices = original_topk

    return uninstall


def install_bf16_residual_stream() -> Callable[[], None]:
    """Keep the hyper-connection residual stream in the model dtype (BF16).

    Under the BF16 autocast that training runs in, the per-layer-embedding
    gate's ``sum`` autocasts to FP32, so the PLE output, and with it the
    residual stream of every later layer, becomes FP32 (the model computes a
    BF16 stream when run without autocast, as at inference). This casts the
    PLE output back to the stream's dtype; nothing else changes.
    """
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    cls = module.Qwen4MoeTextPLELayer
    original = cls.forward

    def forward(self, hidden_states, *args, **kwargs):
        return original(self, hidden_states, *args, **kwargs).to(hidden_states.dtype)

    cls.forward = forward

    def uninstall() -> None:
        cls.forward = original

    return uninstall


def installed(
    patches: dict[str, Callable[[], Callable[[], None]]], names: list[str]
) -> list:
    return [patches[name]() for name in names]


def install_fast_experts() -> Callable[[], None]:
    """Run activation-side expert LoRA through :mod:`gleipnir.kernels.qwen4_experts`.

    Replaces the function that ``expert_lora_application='activations'``
    calls; the recipe (or a worker trial) must select that application.
    """
    from gleipnir.kernels import qwen4_experts as fast_experts
    from gleipnir.training.backends import qwen4

    original = qwen4.lora_grouped_mm_experts_forward

    def forward(experts, gate_up, down, hidden_states, top_k_index, top_k_weights):
        if gate_up is None or down is None:
            return original(
                experts, gate_up, down, hidden_states, top_k_index, top_k_weights
            )
        return fast_experts.experts_forward(
            experts, gate_up, down, hidden_states, top_k_index, top_k_weights
        )

    qwen4.lora_grouped_mm_experts_forward = forward

    def uninstall() -> None:
        qwen4.lora_grouped_mm_experts_forward = original

    return uninstall


def install_hybrid_qsa(dynamic: bool | None = None) -> Callable[[], None]:
    """Send TileLang QSA calls through :func:`flex_qsa.hybrid_qsa`.

    The backend's ``tilelang_qsa`` interface passes ``[B, S, H, D]`` copies;
    the hybrid takes ``[B, H, S, D]`` views of them and calls the original
    kernel for the query tiles it leaves to TileLang.
    """
    from gleipnir.kernels import flex_qsa, tilelang_qsa

    original = tilelang_qsa.qsa_sparse_gqa
    stats: dict[str, int] = {}
    cache: dict[int, Any] = {}

    def qsa_sparse_gqa(query, key, value, indices, scale=None, **kwargs):
        if kwargs:
            return original(query, key, value, indices, scale=scale, **kwargs)
        return flex_qsa.hybrid_qsa(
            query.transpose(1, 2),
            key.transpose(1, 2),
            value.transpose(1, 2),
            indices,
            scale,
            dynamic=dynamic,
            stats=stats,
            sparse_fn=original,
            cache=cache,
        )

    tilelang_qsa.qsa_sparse_gqa = qsa_sparse_gqa

    def uninstall() -> None:
        tilelang_qsa.qsa_sparse_gqa = original
        cache.clear()

    uninstall.stats = stats  # type: ignore[attr-defined]
    return uninstall


def install_stack_sampler() -> Callable[[], None]:
    """Sample the main thread's Python stack every 20 ms (diagnostics).

    Containers here refuse ptrace, so py-spy cannot attach; a daemon thread
    reads ``sys._current_frames()`` instead. At exit the most frequent stacks
    and a per-second timeline of the innermost frames are written to
    ``$GLEIPNIR_STACK_SAMPLES`` (JSON). Native time shows as the Python line
    that called into it.
    """
    import atexit
    import collections
    import json
    import os
    import sys
    import threading
    import time

    import torch

    target = os.environ.get("GLEIPNIR_STACK_SAMPLES", "stack_samples.json")
    main = threading.main_thread().ident
    stacks: collections.Counter = collections.Counter()
    # Every sample (time, stack id) and every torch.cuda.synchronize call: the
    # adaptive microbatcher synchronizes at each pack's end, so these give the
    # pack windows to read stalls against.
    stack_ids: dict[tuple[str, ...], int] = {}
    samples: list[tuple[float, int]] = []
    syncs: list[float] = []
    original_sync = torch.cuda.synchronize

    sync_stats: list[list[float]] = []
    keys = (
        "num_alloc_retries",
        "num_device_alloc",
        "num_device_free",
        "num_sync_all_streams",
    )
    host_keys = (
        "nr_throttled",
        "throttled_ms",
        "majflt",
        "minflt",
        "nonvoluntary_ctxt_switches",
        "voluntary_ctxt_switches",
    )

    def host_counters() -> list[int]:
        out = {}
        try:
            for line in open("/sys/fs/cgroup/cpu.stat"):
                k, v = line.split()
                if k == "nr_throttled":
                    out[k] = int(v)
                elif k == "throttled_usec":
                    out["throttled_ms"] = int(v) // 1000
        except OSError:
            pass
        fields = open("/proc/self/stat").read().rsplit(")", 1)[1].split()
        out["minflt"], out["majflt"] = int(fields[7]), int(fields[9])
        for line in open("/proc/self/status"):
            if line.startswith(("voluntary_ctxt", "nonvoluntary_ctxt")):
                k, v = line.split(":")
                out[k] = int(v)
        return [out.get(k, -1) for k in host_keys]

    def synchronize(*args, **kwargs):
        out = original_sync(*args, **kwargs)
        syncs.append(time.time() - started)
        stats = torch.cuda.memory_stats()
        sync_stats.append(
            [round(time.process_time(), 3)]
            + [int(stats.get(k, 0)) for k in keys]
            + host_counters()
        )
        return out

    torch.cuda.synchronize = synchronize
    timeline: dict[int, collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    stop = threading.Event()
    started = time.time()

    def describe(frame, depth: int = 14) -> tuple[str, ...]:
        out = []
        while frame is not None and len(out) < depth:
            code = frame.f_code
            out.append(
                f"{os.path.basename(code.co_filename)}:{frame.f_lineno}:{code.co_name}"
            )
            frame = frame.f_back
        return tuple(out)

    names: dict[int, str] = {}

    def run() -> None:
        me = threading.get_ident()
        while not stop.wait(0.02):
            now = time.time() - started
            frames = sys._current_frames()
            if len(names) != len(frames):
                names.update({t.ident: t.name for t in threading.enumerate()})
            for ident, frame in frames.items():
                if ident == me:
                    continue
                # The backward runs on PyTorch's autograd thread (custom
                # Functions' backward and checkpoint recomputes included).
                name = "main" if ident == main else names.get(ident, str(ident))
                stack = (f"[{name}]",) + describe(frame, 24)
                if ident == main:
                    stacks[stack[1:15]] += 1
                    timeline[int(now)][" < ".join(stack[1:5])] += 1
                samples.append(
                    (round(now, 3), stack_ids.setdefault(stack, len(stack_ids)))
                )

    thread = threading.Thread(target=run, name="stack-sampler", daemon=True)
    thread.start()

    def write() -> None:
        stop.set()
        torch.cuda.synchronize = original_sync
        data = {
            "started_epoch": started,
            "interval_s": 0.02,
            "samples": samples,
            "stacks": [
                list(st) for st, _ in sorted(stack_ids.items(), key=lambda kv: kv[1])
            ],
            "syncs": [round(t, 4) for t in syncs],
            "sync_stats_keys": ["process_cpu_s", *keys, *host_keys],
            "sync_stats": sync_stats,
            "top_stacks": [[n, list(st)] for st, n in stacks.most_common(60)],
            "timeline": {
                str(sec): c.most_common(3) for sec, c in sorted(timeline.items())
            },
        }
        with open(target, "w") as handle:
            json.dump(data, handle)

    atexit.register(write)

    def uninstall() -> None:
        write()

    return uninstall


def install_step_trace() -> Callable[[], None]:
    """Trace whole optimizer steps (diagnostics): CPU ops and CUDA activity
    from the start of update ``$GLEIPNIR_STEP_TRACE_FIRST`` (default 4) for
    ``$GLEIPNIR_STEP_TRACE_STEPS`` (default 3) steps, with the logical-batch
    update and the optimizer step labelled. Writes the Chrome trace to
    ``$GLEIPNIR_STEP_TRACE`` and a summary (GPU busy time against the traced
    span, idle time by the phase the host was in) next to it."""
    import json
    import os

    import torch
    import torch.optim.optimizer as optimizer_hooks
    from torch.profiler import ProfilerActivity, profile, record_function

    from gleipnir.training import adaptive_microbatching as module

    target = os.environ.get("GLEIPNIR_STEP_TRACE", "step_trace.json")
    first = int(os.environ.get("GLEIPNIR_STEP_TRACE_FIRST", "4"))
    steps = int(os.environ.get("GLEIPNIR_STEP_TRACE_STEPS", "3"))
    original = module.AdaptiveMicrobatchTrainerMixin.training_step
    state: dict[str, Any] = {"update": 0, "prof": None, "opt": None}

    def stop() -> None:
        prof = state["prof"]
        if prof is None:
            return
        torch.cuda.synchronize()
        prof.__exit__(None, None, None)
        state["prof"] = None
        prof.export_chrome_trace(target)
        with open(target) as handle:
            events = json.load(handle)["traceEvents"]
        device = sorted(
            (e["ts"], e["ts"] + e.get("dur", 0))
            for e in events
            if e.get("cat") in ("kernel", "gpu_memcpy", "gpu_memset")
        )
        merged: list[list[float]] = []
        for a, b in device:
            if merged and a <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        phases = sorted(
            (e["ts"], e["ts"] + e["dur"], e["name"])
            for e in events
            if e.get("cat") == "user_annotation"
            and e["name"] in ("gleipnir_update", "gleipnir_optimizer_step")
        )
        idle: dict[str, float] = {}
        for (_, end), (start, _) in zip(merged, merged[1:], strict=False):
            middle = (end + start) / 2
            name = next((n for a, b, n in phases if a <= middle <= b), "between_phases")
            idle[name] = idle.get(name, 0.0) + (start - end) / 1e3
        span = (merged[-1][1] - merged[0][0]) / 1e3
        summary = {
            "first_update": first,
            "steps": steps,
            "span_ms": round(span, 1),
            "busy_ms": round(span - sum(idle.values()), 1),
            "idle_ms_by_phase": {k: round(v, 1) for k, v in idle.items()},
            "phase_ms": {
                n: round(sum((b - a) / 1e3 for a, b, m in phases if m == n), 1)
                for n in ("gleipnir_update", "gleipnir_optimizer_step")
            },
        }
        with open(target.removesuffix(".json") + "_summary.json", "w") as handle:
            json.dump(summary, handle, indent=1)

    def training_step(self, model, inputs, num_items_in_batch=None):
        state["update"] += 1
        if state["update"] == first:
            torch.cuda.synchronize()
            state["prof"] = profile(
                activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]
            )
            state["prof"].__enter__()
        elif state["update"] == first + steps:
            stop()
        with record_function("gleipnir_update"):
            return original(self, model, inputs, num_items_in_batch)

    def pre(optimizer, args, kwargs):
        if state["prof"] is not None:
            state["opt"] = record_function("gleipnir_optimizer_step")
            state["opt"].__enter__()

    def post(optimizer, args, kwargs):
        if state["opt"] is not None:
            state["opt"].__exit__(None, None, None)
            state["opt"] = None

    module.AdaptiveMicrobatchTrainerMixin.training_step = training_step
    handles = [
        optimizer_hooks.register_optimizer_step_pre_hook(pre),
        optimizer_hooks.register_optimizer_step_post_hook(post),
    ]

    def uninstall() -> None:
        stop()
        module.AdaptiveMicrobatchTrainerMixin.training_step = original
        for handle in handles:
            handle.remove()

    return uninstall


PATCHES: dict[str, Callable[[], Callable[[], None]]] = {
    "stack_sampler": install_stack_sampler,
    "step_trace": install_step_trace,
    "hybrid_qsa": install_hybrid_qsa,
    "fast_experts": install_fast_experts,
    "qsa_route_replay": install_qsa_route_replay,
    "compiled_hc": install_compiled_hyper_connections,
    "fast_indexer": install_fast_indexer,
    "bf16_stream": install_bf16_residual_stream,
}


def install_from_env(value: str | None) -> list[Any]:
    names = [n for n in (value or "").split(",") if n]
    return installed(PATCHES, names)

"""Speed options of the Qwen 4 packing recipe, scoped to training.

Each option is a ``student.training`` key read by
:func:`gleipnir.training.backends.qwen4.packing_runtime`; the defaults keep the
bring-up recipe unchanged. Measurements and checks:
``experiments/systems/qwen4_training_profile``.

- ``hyper_connections: compiled`` runs each hyper-connection read (norm,
  low-rank mix, stream mean, injection weights) and write as compiled functions
  of tensors, with only the token count dynamic.
- ``qsa_indexer: fused`` scores the indexer in one FP32 kernel, ranks with an
  exact tie-broken top-k (:mod:`gleipnir.kernels.qwen4_indexer`), and reuses
  each layer's indices in the checkpoint recompute instead of rerunning it.
- ``dense_lora: fused`` runs PEFT's dense LoRA projections through
  :mod:`gleipnir.kernels.lora_linear`: BF16 activations, BF16 copies of the
  FP32 masters made once per optimizer step, the LoRA add inside the GEMM.
  ``grouped`` also runs the projections of a layer that read the same input
  (Gated DeltaNet's ``qkv``/``z``/``b``/``a``, attention's ``q``/``k``/``v``,
  the shared expert's ``gate``/``up``) as one base and one LoRA-A GEMM.
- ``hyper_connections: fused`` runs each hyper-connection read and write
  with injection through :mod:`gleipnir.kernels.qwen4_hc` (Triton kernels
  around the cuBLAS projections; the up projection's output is mixed in one
  pass, its gradient and the normed gradient formed in one pass, and the
  stream's two gradients added inside the norm backward): 13-15% faster per
  read and write than ``compiled``, closer to FP32. The final mixer and any
  HC module with trainable weights keep the compiled functions.
- ``gated_norm: compiled`` runs Gated DeltaNet's output norm (RMS norm,
  then a sigmoid gate in Qwen 4) as one compiled function of tensors instead
  of eight eager kernels over every head of every token.
- ``gated_delta_kernel: cudnn`` runs the Gated DeltaNet layers bound to FLA
  on cuDNN's gated delta rule kernels (NVIDIA's shim for FLA 0.5.2, which
  falls back to FLA for inputs it declines); needs ``gated_delta_backend:
  fla``.
- ``expert_gemm: quack`` (also: the lean backward's A₁ gradient gathers its
  token columns inside the GEMM, bit-identical and about 4x faster than
  rebuilding the sorted input) runs the routed experts' grouped GEMMs
  (``expert_lora_application`` ``fused_activations`` or ``fused_concat``) on
  QuACK from SonicMoE's pinned build (:mod:`gleipnir.kernels.quack_gemm`)
  instead of torch's CUTLASS kernel: the same bits, less time on skewed
  routing. Each GEMM shape is tuned once per process.
- ``router: quack`` computes the MoE router's top-8 with QuACK's fused
  top-k (top-8 of the logits, then a softmax over the eight, forward and
  backward in one kernel each): the same weights as softmax, top-8 and
  renormalizing (FP64 error 0.17% either way), 7.9x faster than
  ``torch.topk`` over 256 experts. Ties aside, the same experts are chosen;
  their order can differ, which changes only the summation order.
- ``ple: compiled`` runs the per-layer embedding block after its embedding
  lookup and projections (three grouped RMSNorms, the signed-sqrt sigmoid
  gate and the 4-tap dilated packed convolution with SiLU) as one compiled
  function on ``[batch, time, channels]``: eagerly the convolution alone is a
  pad, slice, product and mask per tap plus two transposes. Calls without
  packing (``seq_idx``), with a cache or with a convolution mask keep
  Transformers' forward. Needs ``residual_stream_dtype: model_dtype``.
- ``moe_combine: compiled`` adds the shared expert into the routed experts'
  output through its sigmoid gate in one compiled function (eagerly a
  sigmoid, a product and a sum, and as many kernels in backward).
- ``gc: frozen`` collects and freezes Python's garbage collector once, at
  the first optimizer step, so its full collections no longer scan the
  model's million long-lived objects (0.4-0.7 s per collection, about every
  third update of the benchmark). Newer objects are collected as before.
- ``residual_stream_dtype: model_dtype`` keeps the residual stream in the
  model's dtype. Under autocast the per-layer embedding's gate returns FP32,
  which made the stream FP32 from layer 2 on (``autocast``, the bring-up
  behaviour); serving, without autocast, computes a BF16 stream.
"""

from __future__ import annotations

import functools
from collections.abc import Iterator, Mapping
from contextlib import ExitStack, contextmanager
from typing import Any

HYPER_CONNECTIONS = frozenset({"eager", "compiled", "fused"})
QSA_INDEXERS = frozenset({"reference", "fused"})
RESIDUAL_STREAM_DTYPES = frozenset({"autocast", "model_dtype"})
DENSE_LORA = frozenset({"peft", "fused", "grouped"})
GATED_NORMS = frozenset({"eager", "compiled"})
RMS_NORMS = frozenset({"eager", "compiled"})
ROTARY = frozenset({"eager", "compiled"})
GATED_DELTA_CONVS = frozenset({"fused", "split"})
GATED_DELTA_KERNELS = frozenset({"fla", "cudnn"})
EXPERT_GEMMS = frozenset({"torch", "quack"})
GC_MODES = frozenset({"default", "frozen"})
ROUTERS = frozenset({"torch", "quack"})
PLE_MODES = frozenset({"eager", "compiled"})
MOE_COMBINES = frozenset({"eager", "compiled"})
QUACK_EXPERT_LORA = frozenset({"fused_activations", "fused_concat"})
EXPERT_PRECISIONS = frozenset({"bf16", "nvfp4_forward", "nvfp4"})


def hyper_connections(training: Mapping[str, Any]) -> str:
    return str(training.get("hyper_connections", "eager"))


def qsa_indexer(training: Mapping[str, Any]) -> str:
    return str(training.get("qsa_indexer", "reference"))


def residual_stream_dtype(training: Mapping[str, Any]) -> str:
    return str(training.get("residual_stream_dtype", "autocast"))


def dense_lora(training: Mapping[str, Any]) -> str:
    return str(training.get("dense_lora", "peft"))


def gated_norm(training: Mapping[str, Any]) -> str:
    return str(training.get("gated_norm", "eager"))


def rms_norm(training: Mapping[str, Any]) -> str:
    return str(training.get("rms_norm", "eager"))


def rotary(training: Mapping[str, Any]) -> str:
    return str(training.get("rotary", "eager"))


def gated_delta_conv(training: Mapping[str, Any]) -> str:
    return str(training.get("gated_delta_conv", "fused"))


def gated_delta_kernel(training: Mapping[str, Any]) -> str:
    return str(training.get("gated_delta_kernel", "fla"))


def moe_combine(training: Mapping[str, Any]) -> str:
    return str(training.get("moe_combine", "eager"))


def ple_mode(training: Mapping[str, Any]) -> str:
    return str(training.get("ple", "eager"))


def router(training: Mapping[str, Any]) -> str:
    return str(training.get("router", "torch"))


def gc_mode(training: Mapping[str, Any]) -> str:
    return str(training.get("gc", "default"))


def expert_gemm(training: Mapping[str, Any]) -> str:
    return str(training.get("expert_gemm", "torch"))


def expert_precision(training: Mapping[str, Any]) -> str:
    return str(training.get("expert_precision", "bf16"))


def failures(training: Mapping[str, Any]) -> list[str]:
    found = []
    for name, value, allowed in (
        ("hyper_connections", hyper_connections(training), HYPER_CONNECTIONS),
        ("qsa_indexer", qsa_indexer(training), QSA_INDEXERS),
        (
            "residual_stream_dtype",
            residual_stream_dtype(training),
            RESIDUAL_STREAM_DTYPES,
        ),
        ("dense_lora", dense_lora(training), DENSE_LORA),
        ("gated_norm", gated_norm(training), GATED_NORMS),
        ("rms_norm", rms_norm(training), RMS_NORMS),
        ("rotary", rotary(training), ROTARY),
        ("gated_delta_conv", gated_delta_conv(training), GATED_DELTA_CONVS),
        ("gated_delta_kernel", gated_delta_kernel(training), GATED_DELTA_KERNELS),
        ("expert_gemm", expert_gemm(training), EXPERT_GEMMS),
        ("gc", gc_mode(training), GC_MODES),
        ("router", router(training), ROUTERS),
        ("ple", ple_mode(training), PLE_MODES),
        ("moe_combine", moe_combine(training), MOE_COMBINES),
        ("expert_precision", expert_precision(training), EXPERT_PRECISIONS),
    ):
        if value not in allowed:
            found.append(f"training.{name}={value!r}")
    if ple_mode(training) == "compiled" and residual_stream_dtype(training) != (
        "model_dtype"
    ):
        found.append("training.ple='compiled' needs residual_stream_dtype=model_dtype")
    backend = training.get("gated_delta_backend", "fla")
    if gated_delta_kernel(training) == "cudnn" and backend != "fla":
        found.append(f"training.gated_delta_kernel='cudnn' with backend {backend!r}")
    application = training.get("expert_lora_application", "weight_delta")
    if expert_gemm(training) == "quack" and application not in QUACK_EXPERT_LORA:
        found.append(
            f"training.expert_gemm='quack' with expert_lora_application {application!r}"
        )
    if expert_precision(training) in ("nvfp4_forward", "nvfp4") and (
        application != "fused_concat" or expert_gemm(training) != "quack"
    ):
        found.append(
            f"training.expert_precision={expert_precision(training)!r} needs "
            "expert_lora_application='fused_concat' and expert_gemm='quack'"
        )
    return found


def hc_read(x, norm_weight, down, up, inject, hc: int, eps: float):
    """``Qwen4MoeTextGatedResidual.forward`` as one function of tensors:
    ``(mixed, injection weights or None)``."""
    import torch
    import torch.nn.functional as F

    streams = x.float().unflatten(-1, (hc, -1))
    normed = streams * torch.rsqrt(streams.pow(2).mean(-1, keepdim=True) + eps)
    normed = (normed.flatten(-2) * (1.0 + norm_weight.float())).to(x.dtype)
    if inject is None:
        low = F.linear(normed, down)
    else:
        # One GEMM for the low-rank mix and the injection logits: both read
        # ``normed``, and an N=4 GEMM alone runs far below peak.
        # Rows padded to a multiple of 8 keep the output 16-byte aligned.
        pad = -(down.shape[0] + inject.shape[0]) % 8
        stacked = torch.cat((down, inject, down.new_zeros(pad, down.shape[1])))
        both = F.linear(normed, stacked)
        rank = down.shape[0]
        low, logits = both[..., :rank], both[..., rank : rank + inject.shape[0]]
    mix = F.silu(low / hc)
    mix = torch.sigmoid(F.linear(mix, up)).unflatten(-1, (hc, -1))
    mixed = (mix * normed.unflatten(-1, (hc, -1))).mean(dim=-2)
    if inject is None:
        return mixed, None
    return mixed, 2 * torch.sigmoid(logits / hc)


def hc_write(hyper, block_out, weights):
    """The decoder layer's stream update after a block."""
    return hyper + (block_out.unsqueeze(-2) * weights.unsqueeze(-1)).flatten(-2)


@contextmanager
def compiled_hyper_connections(
    compile: bool = True, fused: bool = False
) -> Iterator[dict[str, Any]]:
    """Replace the hyper-connection and decoder-layer forwards.

    Transformers checkpoints a decoder layer by wrapping its class's
    ``forward`` when the class is defined, so the replacement checkpoints the
    same way. ``compile=False`` runs the same functions eagerly (tests).
    """
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    read = torch.compile(hc_read) if compile else hc_read
    write = torch.compile(hc_write) if compile else hc_write
    if fused:
        from gleipnir.kernels import qwen4_hc

        compiled_write = write
        stats = {"fused": 0, "compiled": 0}

        def write(hyper, block_out, weights):
            if getattr(weights, "_gleipnir_fused_hc", False):
                return qwen4_hc.hc_write(hyper, block_out, weights)
            return compiled_write(hyper, block_out, weights)

    residual = module.Qwen4MoeTextGatedResidual
    layer = module.Qwen4MoeTextDecoderLayer
    original_residual = residual.forward
    original_layer = layer.forward

    def residual_forward(self, hyper_input):
        if hyper_input.shape[-1] != self.hc_count * self.hidden_size:
            raise ValueError(
                f"Expected {self.hc_count * self.hidden_size} hyper-connection "
                f"features, got {hyper_input.shape[-1]}."
            )
        inject = self.block_inject_weight
        weights_frozen = not any(p.requires_grad for p in self.parameters(recurse=True))
        if fused and inject is not None and weights_frozen:
            stats["fused"] += 1
            mixed, stream, weights = qwen4_hc.hc_read(
                hyper_input,
                self.hc_norm.weight,
                self.input_mix_weight_down.weight,
                self.input_mix_weight_up.weight,
                inject.weight,
                self.hc_count,
                self.hc_norm.eps,
            )
            weights._gleipnir_fused_hc = True
            return mixed, stream, weights
        if fused:
            stats["compiled"] += 1
        mixed, weights = read(
            hyper_input,
            self.hc_norm.weight,
            self.input_mix_weight_down.weight,
            self.input_mix_weight_up.weight,
            None if inject is None else inject.weight,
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
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            if not self._can_checkpoint_with_cache:
                kwargs["cache"] = None
            return self._gradient_checkpointing_func(
                functools.partial(layer_forward, self, **kwargs), *args
            )
        return layer_forward(self, *args, **kwargs)

    residual.forward = residual_forward
    layer.forward = checkpointed_forward
    try:
        if fused:
            yield {"hyper_connections": "fused", "calls": stats}
        else:
            yield {"hyper_connections": "compiled" if compile else "functional_eager"}
    finally:
        residual.forward = original_residual
        layer.forward = original_layer


def _in_backward() -> bool:
    import torch

    return torch._C._current_graph_task_id() != -1


@contextmanager
def fused_qsa_indexer(ordered: bool = True) -> Iterator[dict[str, Any]]:
    """Fused FP32 indexer scores, exact top-k, and route replay.

    ``ordered=False`` returns the same selected set in index order instead of
    score order (:func:`~gleipnir.kernels.qwen4_indexer.select_topk_set`), for
    an attention backend that only needs the set (FA4's bit table).

    Everything before the scores is Transformers' code. The indexer runs
    without autograd in both passes (its indices carry no gradient, and the
    checkpoint needs the recompute to save what the forward saved). A
    forward's indices are kept per layer, keyed by the identity of the rotary
    ``cos`` tensor (which the checkpoint passes unchanged to the recompute)
    and the input shape; the recompute returns them, and anything else
    recomputes. Selection is deterministic, so the recompute would have
    produced the same indices.
    """
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    from gleipnir.kernels import qwen4_indexer

    cls = module.Qwen4MoeTextQSAIndexer
    original = cls.forward
    original_topk = module.select_topk_indices
    routes: dict[int, tuple[tuple, Any]] = {}
    stats = {"computed": 0, "replayed": 0, "ordered": ordered}

    def compute(self, hidden_states, position_embeddings, attention_mask, **kwargs):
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
            (k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)),
            dim=-1,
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
        if q.dtype is torch.bfloat16 and k.dtype is torch.bfloat16:
            scores = qwen4_indexer.relu_head_sum_scores(q, k)
        else:
            scores = qwen4_indexer.reference_scores(q, k)
        return qwen4_indexer.select_compression_indices(
            scores,
            attention_mask,
            self.token_budget,
            group_size=group_size,
            ordered=ordered,
        )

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
        with torch.no_grad():
            indices = compute(
                self, hidden_states, position_embeddings, attention_mask, **kwargs
            )
        stats["computed"] += 1
        if torch.is_grad_enabled() and not _in_backward():
            routes[self.layer_idx] = (key, indices)
        return indices

    def select_topk_indices(scores, budget, deterministic=False):
        if scores.dtype is torch.float32:
            return qwen4_indexer.select_topk_indices(scores, budget)
        return original_topk(scores, budget, deterministic=True)

    select_topk_indices.__wrapped__ = original_topk
    cls.forward = forward
    module.select_topk_indices = select_topk_indices
    try:
        yield {"qsa_indexer": "fused", "route_replay": True, "stats": stats}
    finally:
        cls.forward = original
        module.select_topk_indices = original_topk
        routes.clear()


@contextmanager
def model_dtype_residual_stream() -> Iterator[dict[str, Any]]:
    """Cast the per-layer embedding's output to the stream's dtype."""
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    cls = module.Qwen4MoeTextPLELayer
    original = cls.forward

    def forward(self, hidden_states, *args, **kwargs):
        return original(self, hidden_states, *args, **kwargs).to(hidden_states.dtype)

    cls.forward = forward
    try:
        yield {"residual_stream_dtype": "model_dtype"}
    finally:
        cls.forward = original


GATE_ACTIVATIONS = frozenset({"sigmoid", "silu", "swish"})


def rms_norm_gated(x, gate, weight, eps: float, activation: str):
    """``Qwen4MoeTextRMSNormGated.forward`` as a function of tensors."""
    import torch
    import torch.nn.functional as F

    dtype = x.dtype
    hidden = x.float()
    hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
    hidden = weight * hidden.to(dtype)
    gate = gate.float()
    gate = torch.sigmoid(gate) if activation == "sigmoid" else F.silu(gate)
    return (hidden * gate).to(dtype)


def rms_norm_function(x, weight, eps: float):
    """``Qwen4MoeTextRMSNorm.forward`` without groups, as a function."""
    import torch

    hidden = x.float()
    hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
    return (hidden * (1.0 + weight.float())).type_as(x)


def grouped_rms_norm_function(x, weight, eps: float, group_size: int):
    """``Qwen4MoeTextRMSNorm.forward`` with ``group_size``, as a function."""
    import torch

    hidden = x.float().reshape(*x.shape[:-1], -1, group_size)
    hidden = hidden * torch.rsqrt(hidden.pow(2).mean(-1, keepdim=True) + eps)
    return (hidden.flatten(-2) * (1.0 + weight.float())).type_as(x)


@contextmanager
def compiled_rms_norm(compile: bool = True) -> Iterator[dict[str, Any]]:
    """Replace ``Qwen4MoeTextRMSNorm.forward`` (QSA's query and key norms, the
    indexer's and the per-layer embedding's): eagerly it runs about eight
    kernels, saves an FP32 copy of its input, and the backward as many again.
    The hyper-connection norms compute their own (:func:`hc_read`)."""
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    # Separate functions and dynamic shapes keep each under Dynamo's
    # recompile limit (call sites differ in rank and dtype), past which it
    # would run eagerly.
    plain, grouped = rms_norm_function, grouped_rms_norm_function
    if compile:
        plain = torch.compile(plain, dynamic=True)
        grouped = torch.compile(grouped, dynamic=True)
    cls = module.Qwen4MoeTextRMSNorm
    original = cls.forward

    def forward(self, x):
        if self.group_size is None:
            return plain(x, self.weight, self.eps)
        return grouped(x, self.weight, self.eps, self.group_size)

    cls.forward = forward
    try:
        yield {"rms_norm": "compiled" if compile else "functional_eager"}
    finally:
        cls.forward = original


@contextmanager
def compiled_rotary(compile: bool = True) -> Iterator[dict[str, Any]]:
    """Compile Transformers' ``apply_rotary_pos_emb`` (QSA queries and keys,
    the indexer's): eagerly a slice, two products, a rotation by ``cat`` and
    another ``cat`` per tensor, each a kernel."""
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    original = module.apply_rotary_pos_emb
    module.apply_rotary_pos_emb = (
        torch.compile(original, dynamic=True) if compile else original
    )
    try:
        yield {"rotary": "compiled" if compile else "eager"}
    finally:
        module.apply_rotary_pos_emb = original


def _split_conv_function():
    import torch
    from causal_conv1d.cpp_functions import (
        _causal_conv1d_fwd_cpp,
        causal_conv1d_bwd_function,
    )

    class SplitCausalConv(torch.autograd.Function):
        """Dao's causal convolution run per channel slice of a channel-last
        ``[B, C, T]`` input. Each output comes back as a contiguous
        ``[B, T, C_i]`` tensor (the layout the GDN kernels take, which a split
        of one output would have to copy), and backward writes each slice's
        input gradient into one channel-last buffer (no concatenation)."""

        @staticmethod
        def forward(ctx, x, weight, bias, seq_idx, sizes, silu):
            batch, _, length = x.shape
            outs, start = [], 0
            for size in sizes:
                part = slice(start, start + size)
                out = x.new_empty(batch, length, size)
                _causal_conv1d_fwd_cpp(
                    x=x[:, part],
                    weight=weight[part],
                    bias=None if bias is None else bias[part],
                    seq_idx=seq_idx,
                    initial_states=None,
                    out=out.transpose(1, 2),
                    final_states_out=None,
                    silu_activation=silu,
                )
                outs.append(out)
                start += size
            ctx.save_for_backward(x, weight, bias, seq_idx)
            ctx.sizes, ctx.silu = sizes, silu
            return tuple(outs)

        @staticmethod
        def backward(ctx, *grads):
            x, weight, bias, seq_idx = ctx.saved_tensors
            batch, channels, length = x.shape
            dx = x.new_empty(batch, length, channels).transpose(1, 2)
            dweight = torch.zeros_like(weight) if ctx.needs_input_grad[1] else None
            dbias = (
                torch.zeros_like(bias)
                if bias is not None and ctx.needs_input_grad[2]
                else None
            )
            start = 0
            for size, grad in zip(ctx.sizes, grads, strict=True):
                part = slice(start, start + size)
                if grad is None:
                    dx[:, part].zero_()
                else:
                    _, dw, db, _ = causal_conv1d_bwd_function(
                        x[:, part],
                        weight[part],
                        None if bias is None else bias[part],
                        grad.contiguous().transpose(1, 2),
                        seq_idx,
                        None,
                        None,
                        dx[:, part],
                        False,
                        ctx.silu,
                    )
                    if dweight is not None:
                        dweight[part] = dw
                    if dbias is not None:
                        dbias[part] = db
                start += size
            return dx, dweight, dbias, None, None, None

    return SplitCausalConv


@contextmanager
def split_gated_delta_conv() -> Iterator[dict[str, int]]:
    """Training forward of ``Qwen4MoeTextGatedDeltaNet`` (no cache) with the
    convolution split per query, key and value (:func:`_split_conv_function`):
    Transformers convolves the joint projection and splits the output, so the
    GDN kernel copies each part to contiguous memory, its gradients are
    concatenated again in backward, and a one-element ``cat`` copies the
    output. Everything else is Transformers' code; calls with a cache, a
    dilated convolution or off CUDA run Transformers' forward."""
    import torch.nn.functional as F
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    cls = module.Qwen4MoeTextGatedDeltaNet
    original = cls.forward
    functions: list = []  # built on first use: needs causal-conv1d (GPU hosts)
    stats = {"split": 0, "original": 0}

    def forward(self, hidden_states, cache=None, attention_mask=None, **kwargs):
        if (
            cache is not None
            or not hidden_states.is_cuda
            or self.conv1d.dilation[0] != 1
            or self.activation not in ("silu", "swish", None)
        ):
            stats["original"] += 1
            return original(
                self,
                hidden_states,
                cache=cache,
                attention_mask=attention_mask,
                **kwargs,
            )
        stats["split"] += 1
        if not functions:
            functions.append(_split_conv_function())
        hidden_states = module.apply_mask_to_padding_states(
            hidden_states, attention_mask
        )
        batch_size, seq_len, _ = hidden_states.shape
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(1, 2)
        z = self.in_proj_z(hidden_states).reshape(
            batch_size, seq_len, -1, self.head_v_dim
        )
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)
        query, key, value = functions[0].apply(
            mixed_qkv,
            self.conv1d.weight.squeeze(1),
            self.conv1d.bias,
            kwargs.pop("seq_idx", None),
            (self.key_dim, self.key_dim, self.value_dim),
            self.activation is not None,
        )
        query = query.view(batch_size, seq_len, -1, self.head_k_dim)
        key = key.view(batch_size, seq_len, -1, self.head_k_dim)
        value = value.view(batch_size, seq_len, -1, self.head_v_dim)
        beta = b.sigmoid()
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        core_attn_out, _ = module.torch_chunk_gated_delta_rule(
            query,
            key,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=kwargs.pop("cu_seq_lens_q", None),
            **kwargs,
        )
        core_attn_out = core_attn_out.reshape(-1, self.head_v_dim)
        z = z.reshape(-1, self.head_v_dim)
        core_attn_out = self.norm(core_attn_out, z)
        core_attn_out = core_attn_out.reshape(batch_size, seq_len, -1)
        return self.out_proj(core_attn_out)

    cls.forward = forward
    try:
        yield stats
    finally:
        cls.forward = original


@contextmanager
def compiled_gated_norm(compile: bool = True) -> Iterator[dict[str, Any]]:
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    function = torch.compile(rms_norm_gated) if compile else rms_norm_gated
    cls = module.Qwen4MoeTextRMSNormGated
    original = cls.forward

    def forward(self, hidden_states, gate):
        if self.activation not in GATE_ACTIVATIONS:
            return original(self, hidden_states, gate)
        return function(
            hidden_states, gate, self.weight, self.variance_epsilon, self.activation
        )

    cls.forward = forward
    try:
        yield {"gated_norm": "compiled" if compile else "functional_eager"}
    finally:
        cls.forward = original


@contextmanager
def cudnn_gated_delta() -> Iterator[dict[str, Any]]:
    """Send FLA-bound GDN calls through cuDNN's FLA shim; counts its paths."""
    from cudnn import fla as cudnn_fla
    from cudnn.fla import gated_delta_rule as shim
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule

    from gleipnir.training.backends import qwen4

    fast = cudnn_fla.make_chunk_gated_delta_rule(chunk_gated_delta_rule)
    stats: dict[str, Any] = {"calls": 0, "paths": {}}

    def kernel(*args, **kwargs):
        out = fast(*args, **kwargs)
        path = str(shim.last_path())
        stats["calls"] += 1
        stats["paths"][path] = stats["paths"].get(path, 0) + 1
        return out

    previous = qwen4.set_gated_delta_override(kernel)
    try:
        yield stats
    finally:
        qwen4.set_gated_delta_override(previous)


@contextmanager
def fused_dense_lora() -> Iterator[dict[str, int]]:
    """Route eligible PEFT ``lora.Linear`` calls through the fused function;
    anything else (CPU, merged, DoRA, dropout, several adapters) runs PEFT's
    own forward. Returns call counts."""
    from peft.tuners.lora.layer import Linear

    from gleipnir.kernels import lora_linear

    original = Linear.forward
    stats = {"grouped": 0, "fused": 0, "peft": 0}

    def forward(self, x, *args, **kwargs):
        group = getattr(self, "_gleipnir_group", None)
        if group is not None and not args and not kwargs:
            out = group(self, x)
            if out is not None:
                stats["grouped"] += 1
                return out
        name = None if args or kwargs else lora_linear.fused_eligible(self, x)
        if name is None:
            stats["peft"] += 1
            return original(self, x, *args, **kwargs)
        stats["fused"] += 1
        return lora_linear.lora_linear(self, x, name)

    Linear.forward = forward
    try:
        yield stats
    finally:
        Linear.forward = original


def packed_positions(seq_idx):
    """Each token's position within its packed sequence (``seq_idx [B, T]``)."""
    import torch
    import torch.nn.functional as F

    positions = torch.arange(seq_idx.shape[-1], device=seq_idx.device)
    positions = positions.expand_as(seq_idx)
    is_start = F.pad(seq_idx[:, 1:] != seq_idx[:, :-1], (1, 0), value=True)
    starts = torch.where(is_start, positions, torch.zeros_like(positions))
    return positions - torch.cummax(starts, dim=-1).values


def ple_tail(
    hidden,
    key,
    value,
    key_w,
    query_w,
    conv_norm_w,
    conv_w,
    position,
    hc: int,
    eps: float,
    dilation: int,
):
    """``Qwen4MoeTextPLELayer.forward`` after the projections, on packed
    sequences without a cache or mask; the convolution is
    :func:`gleipnir.training.backends.qwen4.packed_dilated_causal_conv1d`
    with SiLU, written on ``[B, T, C]``."""
    import math

    import torch
    import torch.nn.functional as F

    size = value.shape[-1]
    key_n = grouped_rms_norm_function(key, key_w, eps, size).unflatten(-1, (hc, size))
    query_n = grouped_rms_norm_function(hidden, query_w, eps, size)
    query_n = query_n.unflatten(-1, (hc, size))
    gate = (key_n * query_n).sum(dim=-1, keepdim=True) / math.sqrt(size)
    gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
    gated = torch.sigmoid(gate) * value.unsqueeze(-2)
    normed = grouped_rms_norm_function(gated.flatten(-2), conv_norm_w, eps, size)
    gated = gated.flatten(-2)
    x = normed.to(conv_w.dtype)
    length, width = x.shape[1], conv_w.shape[-1]
    out = None
    for tap in range(width):
        offset = (width - 1 - tap) * dilation
        shifted = F.pad(x, (0, 0, offset, 0))[:, :length] if offset else x
        term = shifted * conv_w[:, tap]
        if offset:
            term = term * (position >= offset).unsqueeze(-1).to(term.dtype)
        out = term if out is None else out + term
    return gated + F.silu(out).to(normed.dtype)


def moe_tail(routed, shared, gate_logit):
    """The sparse MoE block's output: routed experts plus the gated shared one."""
    import torch

    return routed + torch.sigmoid(gate_logit) * shared


@contextmanager
def compiled_moe_combine(compile: bool = True) -> Iterator[dict[str, Any]]:
    """Replace ``Qwen4MoeTextSparseMoeBlock.forward`` (``moe_combine``)."""
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    tail = torch.compile(moe_tail, dynamic=True) if compile else moe_tail
    cls = module.Qwen4MoeTextSparseMoeBlock
    original = cls.forward
    stats = {"calls": 0}

    def forward(self, hidden_states):
        batch, length, size = hidden_states.shape
        rows = hidden_states.view(-1, size)
        shared = self.shared_expert(rows)
        _, weights, experts = self.gate(rows)
        routed = self.experts(rows, experts, weights)
        stats["calls"] += 1
        out = tail(routed, shared, self.shared_expert_gate(rows))
        return out.reshape(batch, length, size)

    forward.__wrapped__ = original
    cls.forward = forward
    try:
        yield stats
    finally:
        cls.forward = original


@contextmanager
def compiled_ple(compile: bool = True) -> Iterator[dict[str, Any]]:
    """Replace ``Qwen4MoeTextPLELayer.forward`` on packed calls (``ple``)."""
    import torch
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    tail = torch.compile(ple_tail, dynamic=True) if compile else ple_tail
    cls = module.Qwen4MoeTextPLELayer
    original = cls.forward
    stats = {"fused": 0, "original": 0}

    def forward(self, hidden_states, input_ids, cache, conv_mask=None, **kwargs):
        seq_idx = kwargs.get("seq_idx")
        if cache is not None or conv_mask is not None or seq_idx is None:
            stats["original"] += 1
            return original(
                self, hidden_states, input_ids, cache, conv_mask=conv_mask, **kwargs
            )
        stats["fused"] += 1
        embeddings = self.ple_embedding(input_ids, cache, **kwargs)
        out = tail(
            hidden_states,
            self.key_proj(embeddings),
            self.value_proj(embeddings),
            self.norm_key.weight,
            self.norm_query.weight,
            self.norm_conv.weight,
            self.conv1d.weight.squeeze(1),
            packed_positions(seq_idx),
            self.hc_count,
            self.norm_key.eps,
            self.conv1d.dilation[0],
        )
        return out.to(hidden_states.dtype)

    forward.__wrapped__ = original
    cls.forward = forward
    try:
        yield stats
    finally:
        cls.forward = original


@contextmanager
def quack_router() -> Iterator[dict[str, Any]]:
    """Replace ``Qwen4MoeTextTopKRouter.forward`` with QuACK's fused top-k."""
    import torch.nn.functional as F
    from transformers.models.qwen4_moe import modeling_qwen4_moe as module

    cls = module.Qwen4MoeTextTopKRouter
    original = cls.forward
    stats = {"calls": 0, "fallbacks": 0}

    def forward(self, hidden_states):
        hidden_states = hidden_states.reshape(-1, self.hidden_dim)
        if not (self.norm_topk_prob and hidden_states.is_cuda):
            stats["fallbacks"] += 1
            return original(self, hidden_states)
        from quack.topk import topk

        router_logits = F.linear(hidden_states, self.weight)
        # softmax, top-k, renormalize == top-k of the logits, softmax over k.
        weights, indices = topk(router_logits.float(), self.top_k, softmax=True)
        stats["calls"] += 1
        return router_logits, weights.to(router_logits.dtype), indices

    forward.__wrapped__ = original
    cls.forward = forward
    try:
        yield stats
    finally:
        cls.forward = original


@contextmanager
def frozen_gc() -> Iterator[dict[str, Any]]:
    """Freeze the garbage collector at the first optimizer step (once)."""
    import gc

    from torch.optim.optimizer import register_optimizer_step_pre_hook

    stats: dict[str, Any] = {"frozen_objects": None, "collected": None}

    def freeze(optimizer: Any, args: Any, kwargs: Any) -> None:
        if stats["frozen_objects"] is None:
            stats["collected"] = gc.collect()
            gc.freeze()
            stats["frozen_objects"] = gc.get_freeze_count()

    handle = register_optimizer_step_pre_hook(freeze)
    try:
        yield stats
    finally:
        handle.remove()
        if stats["frozen_objects"] is not None:
            gc.unfreeze()


@contextmanager
def quack_expert_gemm() -> Iterator[dict[str, Any]]:
    """Route :mod:`gleipnir.kernels.qwen4_experts`' grouped GEMMs to QuACK.

    The stats count the calls and record the build's revision and the tuned
    configuration of each GEMM shape (as they are chosen; kept in the file
    named by ``config_file`` for later processes).
    """
    from gleipnir.kernels import quack_gemm, qwen4_experts

    quack_gemm.gemm_interface()  # fail early when the build is missing
    stats: dict[str, Any] = {
        "calls": 0,
        "gathered_calls": 0,
        "revision": quack_gemm.REVISION,
        "config_file": str(quack_gemm.config_file()),
        "configs": {},
    }

    def grouped_mm(a: Any, b: Any, offsets: Any) -> Any:
        stats["calls"] += 1
        out = quack_gemm.grouped_mm(a, b, offsets)
        if len(stats["configs"]) != len(quack_gemm.CONFIGS):
            stats["configs"] = {k: str(v) for k, v in quack_gemm.CONFIGS.items()}
        return out

    def gathered_k_mm(a: Any, b: Any, offsets: Any, index: Any) -> Any:
        stats["gathered_calls"] += 1
        return quack_gemm.gathered_k_mm(a, b, offsets, index)

    def gathered_m_mm(a: Any, b: Any, offsets: Any, index: Any) -> Any:
        stats["gathered_calls"] += 1
        return quack_gemm.gathered_m_mm(a, b, offsets, index)

    previous = (
        qwen4_experts.GROUPED_MM[0],
        qwen4_experts.GATHERED_K_MM[0],
        qwen4_experts.GATHERED_M_MM[0],
    )
    qwen4_experts.GROUPED_MM[0] = grouped_mm
    qwen4_experts.GATHERED_K_MM[0] = gathered_k_mm
    qwen4_experts.GATHERED_M_MM[0] = gathered_m_mm
    try:
        yield stats
    finally:
        (
            qwen4_experts.GROUPED_MM[0],
            qwen4_experts.GATHERED_K_MM[0],
            qwen4_experts.GATHERED_M_MM[0],
        ) = previous


def calibrate_nvfp4_experts(
    model: Any, features: list[dict[str, Any]]
) -> dict[str, Any]:
    """Fix the NVFP4 experts' activation scales from one packed forward of
    ``features`` (as serving calibrates its static input scales); the trainer
    runs it on the longest training example before any canary."""
    import torch

    from gleipnir.kernels import qwen4_experts
    from gleipnir.training.packing import (
        collate_packed_monitoring,
        forward_packed_monitoring_logits,
    )

    device = next(model.parameters()).device
    ids = collate_packed_monitoring(features)["direct_input_ids"].to(device)
    lengths = tuple(len(f["direct_input_ids"]) for f in features)
    was_training = model.training
    model.eval()
    qwen4_experts.FP4_CALIBRATING[0] = True
    try:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            forward_packed_monitoring_logits(model, ids, lengths)
    finally:
        qwen4_experts.FP4_CALIBRATING[0] = False
        model.train(was_training)
    scales = nvfp4_activation_scales(model)
    for entry in scales["layers"]:  # calibration's own peaks are not saturation
        entry["peak_ratio"] = [0.0, 0.0]
    for buffers in _fp4_buffers(model):
        buffers["peak_ratio"].zero_()
    return {
        "tokens": sum(lengths),
        "released_bf16_expert_bytes": nvfp4_released_bytes(model),
        "headroom": qwen4_experts.FP4_HEADROOM,
        "layers": len(scales["layers"]),
        "amax": [entry["amax"] for entry in scales["layers"]],
    }


def _fp4_buffers(model: Any) -> list[dict[str, Any]]:
    found = []
    for module in model.modules():
        state = module.__dict__.get("_gleipnir_fp4_state")
        buffers = module.__dict__.get("_gleipnir_concat")
        if state is not None:
            scales = state.get("_gleipnir_fp4_scales")
        else:
            scales = (
                getattr(buffers[0], "_gleipnir_fp4_scales", None) if buffers else None
            )
        if scales is not None:
            found.append(scales)
    return found


def nvfp4_released_bytes(model: Any) -> int:
    """BF16 expert weight bytes released from the GPU by full NVFP4."""
    return sum(
        module.__dict__["_gleipnir_fp4_state"]["released_bytes"]
        for module in model.modules()
        if "_gleipnir_fp4_state" in module.__dict__
    )


def nvfp4_activation_scales(model: Any) -> dict[str, Any]:
    """Per expert layer: the fixed activation ``max |x|`` (expert inputs, down
    inputs) and the largest observed ``max |x|`` over it since calibration
    (above 1: values were saturated)."""
    layers = [
        {
            "amax": [float(v) for v in scales["amax"].tolist()],
            "peak_ratio": [float(v) for v in scales["peak_ratio"].tolist()],
        }
        for scales in _fp4_buffers(model)
    ]
    peak = max((max(entry["peak_ratio"]) for entry in layers), default=0.0)
    return {"layers": layers, "max_peak_ratio": peak}


@contextmanager
def nvfp4_experts(*, dgrad: bool = False) -> Iterator[dict[str, Any]]:
    """Run the concatenated expert path's frozen forward GEMMs, and with
    ``dgrad`` its frozen input-gradient GEMMs, in NVFP4
    (:class:`gleipnir.kernels.qwen4_experts.ExpertsLoRACatFP4`)."""
    from gleipnir.kernels import nvfp4, qwen4_experts

    flags = (
        qwen4_experts.FP4_FORWARD,
        qwen4_experts.FP4_DGRAD,
        qwen4_experts.FP4_RELEASE,
    )
    previous = [flag[0] for flag in flags]
    # Full NVFP4 never reads the BF16 expert weights: release them.
    for flag, value in zip(flags, (True, dgrad, dgrad), strict=True):
        flag[0] = value
    try:
        yield nvfp4.STATS
    finally:
        for flag, value in zip(flags, previous, strict=True):
            flag[0] = value


@contextmanager
def speed_options(training: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """Enter the selected options; returns their receipts."""
    receipt: dict[str, Any] = {
        "hyper_connections": hyper_connections(training),
        "qsa_indexer": qsa_indexer(training),
        "residual_stream_dtype": residual_stream_dtype(training),
        "dense_lora": dense_lora(training),
        "gated_norm": gated_norm(training),
        "rms_norm": rms_norm(training),
        "rotary": rotary(training),
        "gated_delta_conv": gated_delta_conv(training),
        "gated_delta_kernel": gated_delta_kernel(training),
        "expert_gemm": expert_gemm(training),
        "gc": gc_mode(training),
        "router": router(training),
        "ple": ple_mode(training),
        "moe_combine": moe_combine(training),
        "expert_precision": expert_precision(training),
    }
    with ExitStack() as stack:
        if receipt["hyper_connections"] in ("compiled", "fused"):
            fused = receipt["hyper_connections"] == "fused"
            hc = stack.enter_context(
                compiled_hyper_connections(fused=True)
                if fused
                else compiled_hyper_connections()
            )
            if "calls" in hc:
                receipt["hyper_connection_calls"] = hc["calls"]
        if receipt["qsa_indexer"] == "fused":
            # FA4 builds a bit table from the indices: only the set matters.
            ordered = training.get("qsa_attention_backend") not in ("fa4", "fa4_qblock")
            receipt["qsa_indexer_stats"] = stack.enter_context(
                fused_qsa_indexer(ordered=ordered)
            )["stats"]
        if receipt["residual_stream_dtype"] == "model_dtype":
            stack.enter_context(model_dtype_residual_stream())
        if receipt["gated_norm"] == "compiled":
            stack.enter_context(compiled_gated_norm())
        if receipt["rms_norm"] == "compiled":
            stack.enter_context(compiled_rms_norm())
        if receipt["rotary"] == "compiled":
            stack.enter_context(compiled_rotary())
        if receipt["gated_delta_conv"] == "split":
            receipt["gated_delta_conv_calls"] = stack.enter_context(
                split_gated_delta_conv()
            )
        if receipt["gated_delta_kernel"] == "cudnn":
            receipt["gated_delta_kernel_stats"] = stack.enter_context(
                cudnn_gated_delta()
            )
        if receipt["moe_combine"] == "compiled":
            receipt["moe_combine_calls"] = stack.enter_context(compiled_moe_combine())
        if receipt["ple"] == "compiled":
            receipt["ple_stats"] = stack.enter_context(compiled_ple())
        if receipt["router"] == "quack":
            receipt["router_stats"] = stack.enter_context(quack_router())
        if receipt["gc"] == "frozen":
            receipt["gc_stats"] = stack.enter_context(frozen_gc())
        if receipt["expert_gemm"] == "quack":
            receipt["expert_gemm_stats"] = stack.enter_context(quack_expert_gemm())
        if receipt["expert_precision"] in ("nvfp4_forward", "nvfp4"):
            receipt["nvfp4_stats"] = stack.enter_context(
                nvfp4_experts(dgrad=receipt["expert_precision"] == "nvfp4")
            )
        if receipt["dense_lora"] in ("fused", "grouped"):
            receipt["dense_lora_calls"] = stack.enter_context(fused_dense_lora())
        yield receipt

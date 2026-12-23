"""Hyper-connection sublayers over FP8 normalized streams (long prefills).

One sublayer runs three kernels: combine + RMS norm (writes the normalized
streams ``xn``, 16 KB per token in BF16), down + inject, and up + gate mix.
``xn`` is written once and read twice, and all three kernels are limited by
memory bandwidth, so this keeps ``xn`` in E4M3: a Triton combine (below) and
the two CUDA kernels of ``csrc/hc_fp8.cu``. The residual stays BF16.

The up + mix kernel can also emit its output in NVFP4 (``GLEIPNIR_HC_FP4=1``),
which the next layer's GEMM otherwise makes with a separate quantization pass:
``lookup_nvfp4`` hands it to vLLM's ``scaled_fp4_quant``.

The ``hc_fp8`` and ``nvfp4_from_mix`` patches (``patches.py``) call this."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from experiments.serving.qwen4_latency.native import call

HC, HIDDEN, RANK = 4, 2048, 256
E4M3_MAX = 448.0
# Below this, vLLM's kernels (split-K, small-M) are used unchanged.
MIN_TOKENS = int(os.environ.get("GLEIPNIR_HC_FP8_MIN_TOKENS", "1024"))
# From here, combine + norm + down run as one kernel (``GLEIPNIR_HC_FUSE=1``).
FUSE_MIN_TOKENS = int(os.environ.get("GLEIPNIR_HC_FUSE_MIN_TOKENS", "4096"))
SWIZZLED, LINEAR = 1, 2  # NVFP4 scale layouts of csrc/hc_fp8.cu


def stream_scale(norm_weight: Any) -> float:
    """The power of two that scales ``xn`` into E4M3 without ever saturating:
    an RMS-normalized stream of H values cannot exceed sqrt(H), and the norm
    multiplies it by ``1 + weight``."""
    peak = float((1.0 + norm_weight.float()).abs().max())
    return 2.0 ** math.floor(math.log2(E4M3_MAX / (math.sqrt(HIDDEN) * peak)))


def quantize_down_weight(weight: Any) -> tuple[Any, float]:
    """The down + inject weight in E4M3 with one scale: ``weight ~ w8 * scale``.
    E4M3 keeps its relative precision over four decades, so rows need no
    scales of their own."""
    import torch

    rows = weight[: RANK + HC].float()
    scale = float(rows.abs().max()) / E4M3_MAX
    return (rows / scale).to(torch.float8_e4m3fn).contiguous(), scale


def down_fp8(xn: Any, weight: Any, alpha: float) -> tuple[Any, Any]:
    """(SiLU low rank, injection logits), both BF16."""
    import torch

    tokens = xn.shape[0]
    low = torch.empty(tokens, RANK, dtype=torch.bfloat16, device=xn.device)
    inject = torch.empty(tokens, HC, dtype=torch.bfloat16, device=xn.device)
    call("gleipnir_hc_down_fp8", low, inject, xn, weight, tokens, alpha)
    return low, inject


def fp4_buffers(tokens: int, layout: int, device: Any) -> tuple[Any, Any]:
    """Packed NVFP4 and its scales, shaped as vLLM's scaled_fp4_quant does."""
    import torch

    packed = torch.empty(tokens, HIDDEN // 2, dtype=torch.uint8, device=device)
    blocks = HIDDEN // 16
    shape = (
        ((tokens + 127) // 128 * 128, blocks // 4 * 4)
        if layout == SWIZZLED
        else (tokens, blocks)
    )
    return packed, torch.empty(shape, dtype=torch.float8_e4m3fn, device=device)


def up_mix_fp8(
    low: Any, xn: Any, w_up: Any, xn_scale: float, fp4: tuple[int, float] | None = None
) -> tuple[Any, tuple[Any, Any] | None]:
    """The gated mean of the streams (BF16) and, given ``(layout, global
    scale)``, its NVFP4 copy ``(packed, scales)``."""
    import torch

    tokens = xn.shape[0]
    out = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device=xn.device)
    layout, global_scale = fp4 or (0, 0.0)
    copy = fp4_buffers(tokens, layout, xn.device) if fp4 else None
    call(
        "gleipnir_hc_up_fp8", out, low, xn, w_up, tokens, xn_scale, layout,
        *(copy or (None, None)), global_scale,
    )  # fmt: skip
    return out, copy


@lru_cache(maxsize=1)
def combine_kernel() -> Any:
    """vLLM's ``_hc_combine_norm_kernel`` with ``xn`` scaled into E4M3; one
    program per (row, stream)."""
    import triton
    import triton.language as tl

    @triton.jit
    def hc_combine_norm_fp8(
        block_ptr, res_ptr, inj_ptr, shared_ptr, gate_ptr, w_ptr, out_ptr, y_ptr,
        stride_block, stride_shared, xn_scale,
        HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr,
        EPS: tl.constexpr,
    ):  # fmt: skip
        pid = tl.program_id(0)
        row = (pid // HC).to(tl.int64)
        stream = pid % HC
        inner = tl.arange(0, HC_DIM)
        offs = stream * HC_DIM + inner
        width = HC * HC_DIM
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        res = tl.load(res_ptr + row * width + offs)
        inj = tl.load(inj_ptr + row * HC + stream)
        block = tl.load(block_ptr + row * stride_block + inner).to(tl.float32)
        if shared_ptr is not None:
            shared = tl.load(shared_ptr + row * stride_shared + inner)
            gate = tl.sigmoid(tl.load(gate_ptr + row).to(tl.float32))
            block = block + gate * shared.to(tl.float32)
        block = block * (2.0 * tl.sigmoid(inj.to(tl.float32) / HC))
        # Rounded before the norm, as in vLLM.
        out = (res.to(tl.float32) + block).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * width + offs, out)
        out = out.to(tl.float32)
        rrms = tl.rsqrt(tl.sum(out * out) / HC_DIM + EPS)
        w = tl.load(w_ptr + (inner if W_SHARED else offs)).to(tl.float32)
        y = out * rrms
        y += y * w
        tl.store(y_ptr + row * width + offs, (y * xn_scale).to(tl.float8e4nv))

    return hc_combine_norm_fp8


def combine_norm_fp8(
    residual: Any, block_output: Any, injection: Any, norm_weight: Any, eps: float,
    xn_scale: float,
) -> tuple[Any, Any]:  # fmt: skip
    """(combined residual BF16, normalized streams E4M3 times ``xn_scale``)."""
    import torch
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output

    block, shared, gate, stride_shared = _split_block_output(block_output)
    out = torch.empty_like(residual)
    xn = torch.empty(residual.shape, dtype=torch.float8_e4m3fn, device=residual.device)
    combine_kernel()[(residual.shape[0] * HC,)](
        block, residual, injection, shared, gate, norm_weight, out, xn,
        block.stride(0), stride_shared, xn_scale,
        HC_DIM=HIDDEN, HC=HC, W_SHARED=norm_weight.numel() == HIDDEN, EPS=eps,
        num_warps=4,
    )  # fmt: skip
    return out, xn


@dataclass(frozen=True)
class DeferredResidual:
    """A combine whose residual was never written. The layer's MLP combine
    redoes it from its inputs with the same rounding, which reads 4 KB per token
    where storing the residual would write 16 KB. Not a tensor on purpose:
    anything else that reads the residual fails instead of using a stale one."""

    residual: Any
    block: Any
    injection: Any


@lru_cache(maxsize=1)
def deferred_kernels() -> tuple[Any, Any]:
    """``hc_combine_norm_fp8`` split in two: the norm of a combined residual
    without storing it, and two combines at once, the first one redone."""
    import triton
    import triton.language as tl

    @triton.jit
    def hc_defer_norm_fp8(
        block_ptr, res_ptr, inj_ptr, w_ptr, y_ptr, stride_block, xn_scale,
        HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr,
        EPS: tl.constexpr,
    ):  # fmt: skip
        pid = tl.program_id(0)
        row = (pid // HC).to(tl.int64)
        stream = pid % HC
        inner = tl.arange(0, HC_DIM)
        offs = stream * HC_DIM + inner
        width = HC * HC_DIM
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        res = tl.load(res_ptr + row * width + offs)
        inj = tl.load(inj_ptr + row * HC + stream)
        block = tl.load(block_ptr + row * stride_block + inner).to(tl.float32)
        block = block * (2.0 * tl.sigmoid(inj.to(tl.float32) / HC))
        out = (res.to(tl.float32) + block).to(res_ptr.dtype.element_ty)
        out = out.to(tl.float32)
        rrms = tl.rsqrt(tl.sum(out * out) / HC_DIM + EPS)
        w = tl.load(w_ptr + (inner if W_SHARED else offs)).to(tl.float32)
        y = out * rrms
        y += y * w
        tl.store(y_ptr + row * width + offs, (y * xn_scale).to(tl.float8e4nv))

    @triton.jit
    def hc_combine_twice_norm_fp8(
        first_ptr, first_inj_ptr, block_ptr, res_ptr, inj_ptr, w_ptr, out_ptr,
        y_ptr, stride_first, stride_block, xn_scale,
        HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr,
        EPS: tl.constexpr,
    ):  # fmt: skip
        pid = tl.program_id(0)
        row = (pid // HC).to(tl.int64)
        stream = pid % HC
        inner = tl.arange(0, HC_DIM)
        offs = stream * HC_DIM + inner
        width = HC * HC_DIM
        tl.extra.cuda.gdc_wait()
        tl.extra.cuda.gdc_launch_dependents()
        res = tl.load(res_ptr + row * width + offs)
        inj = tl.load(first_inj_ptr + row * HC + stream)
        block = tl.load(first_ptr + row * stride_first + inner).to(tl.float32)
        block = block * (2.0 * tl.sigmoid(inj.to(tl.float32) / HC))
        res = (res.to(tl.float32) + block).to(res_ptr.dtype.element_ty)
        inj = tl.load(inj_ptr + row * HC + stream)
        block = tl.load(block_ptr + row * stride_block + inner).to(tl.float32)
        block = block * (2.0 * tl.sigmoid(inj.to(tl.float32) / HC))
        out = (res.to(tl.float32) + block).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * width + offs, out)
        out = out.to(tl.float32)
        rrms = tl.rsqrt(tl.sum(out * out) / HC_DIM + EPS)
        w = tl.load(w_ptr + (inner if W_SHARED else offs)).to(tl.float32)
        y = out * rrms
        y += y * w
        tl.store(y_ptr + row * width + offs, (y * xn_scale).to(tl.float8e4nv))

    return hc_defer_norm_fp8, hc_combine_twice_norm_fp8


def defer_norm_fp8(
    residual: Any, block: Any, injection: Any, norm_weight: Any, eps: float,
    xn_scale: float,
) -> tuple[DeferredResidual, Any]:  # fmt: skip
    """``combine_norm_fp8`` without storing the residual."""
    import torch

    xn = torch.empty(residual.shape, dtype=torch.float8_e4m3fn, device=residual.device)
    deferred_kernels()[0][(residual.shape[0] * HC,)](
        block, residual, injection, norm_weight, xn, block.stride(0), xn_scale,
        HC_DIM=HIDDEN, HC=HC, W_SHARED=norm_weight.numel() == HIDDEN, EPS=eps,
        num_warps=4,
    )  # fmt: skip
    return DeferredResidual(residual, block, injection), xn


def combine_deferred_fp8(
    first: DeferredResidual, block: Any, injection: Any, norm_weight: Any, eps: float,
    xn_scale: float,
) -> tuple[Any, Any]:  # fmt: skip
    """``combine_norm_fp8`` on a deferred residual."""
    import torch

    residual = first.residual
    out = torch.empty_like(residual)
    xn = torch.empty(residual.shape, dtype=torch.float8_e4m3fn, device=residual.device)
    deferred_kernels()[1][(residual.shape[0] * HC,)](
        first.block, first.injection, block, residual, injection, norm_weight, out, xn,
        first.block.stride(0), block.stride(0), xn_scale,
        HC_DIM=HIDDEN, HC=HC, W_SHARED=norm_weight.numel() == HIDDEN, EPS=eps,
        num_warps=4,
    )  # fmt: skip
    return out, xn


def combine_step(
    module: Any, residual: Any, block_output: Any, injection: Any, xn_scale: float
) -> tuple[Any, Any]:
    """The combine and norm of one sublayer: deferred when the layer asks for it
    (``defer_residual`` patch) and the block output is a plain tensor."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output

    args = (injection, module.hc_norm.weight, module.config.rms_norm_eps, xn_scale)
    block, shared, _, _ = _split_block_output(block_output)
    if isinstance(residual, DeferredResidual):
        if shared is None:
            return combine_deferred_fp8(residual, block, *args)
        first = residual
        residual = module.combine(first.residual, first.block, first.injection)
    elif getattr(module, "_gleipnir_defer", False) and shared is None:
        return defer_norm_fp8(residual, block, *args)
    return combine_norm_fp8(residual, block_output, *args)


def fused_combine_down(
    module: Any, residual: Any, block_output: Any, injection: Any, state: Any
) -> tuple[Any, Any, Any, Any] | None:
    """``combine_step`` and ``down_fp8`` in one kernel, which multiplies the
    streams on chip as it makes them: (residual, xn, low rank, injection), or
    None for a block output with a separate shared expert."""
    import torch
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output

    block, shared, _, _ = _split_block_output(block_output)
    if shared is not None:
        return None
    weight, alpha, xn_scale = state
    norm = module.hc_norm.weight
    first = residual if isinstance(residual, DeferredResidual) else None
    source = first.residual if first else residual
    defer = first is None and getattr(module, "_gleipnir_defer", False)
    tokens, device = source.shape[0], source.device
    out = None if defer else torch.empty_like(source)
    xn = torch.empty(source.shape, dtype=torch.float8_e4m3fn, device=device)
    low = torch.empty(tokens, RANK, dtype=torch.bfloat16, device=device)
    inject = torch.empty(tokens, HC, dtype=torch.bfloat16, device=device)
    call(
        "gleipnir_hc_fuse_fp8", source,
        first.block if first else None, first.injection if first else None,
        first.block.stride(0) if first else 0,
        block, injection, block.stride(0),
        norm, 0 if norm.numel() == HIDDEN else HIDDEN, module.config.rms_norm_eps,
        xn_scale, weight, alpha, out, xn, low, inject, tokens,
    )  # fmt: skip
    if defer:
        out = DeferredResidual(residual, block, injection)
    return out, xn, low, inject


def applies(module: Any, residual: Any, block_output: Any, injection: Any) -> bool:
    """Whether this sublayer is a long prefill of the shape the kernels take."""
    block = getattr(block_output, "routed", block_output)
    if isinstance(residual, DeferredResidual):
        residual = residual.residual
    return (
        injection is not None
        and module.use_combine
        and module._use_hc_down_silu_sm100
        and residual.shape[0] >= MIN_TOKENS
        and residual.shape[1] == HC * HIDDEN
        and module.hc_lowrank == RANK
        and residual.is_contiguous()
        and injection.is_contiguous()
        and block.stride(1) == 1
    )


def prepare(module: Any) -> Any:
    """Per-module constants, made once outside CUDA graph capture (they read
    weights back to the host); None if first asked for during a capture."""
    import torch

    state = getattr(module, "_gleipnir_fp8", None)
    if state is None and not torch.cuda.is_current_stream_capturing():
        weight, scale = quantize_down_weight(
            module.input_mix_weight_down_block_inject.weight
        )
        xn_scale = stream_scale(module.hc_norm.weight)
        state = module._gleipnir_fp8 = (weight, scale / xn_scale, xn_scale)
    return state


def combine_and_mix_fp8(
    module: Any, residual: Any, block_output: Any, injection: Any
) -> tuple[Any, Any, Any] | None:
    """``GatedResidual.combine_and_mix`` over FP8 streams, or None where vLLM's
    own path should run."""
    state = None
    if applies(module, residual, block_output, injection):
        state = prepare(module)
    if state is None:
        if isinstance(residual, DeferredResidual):
            raise RuntimeError("a deferred residual reached a sublayer without FP8")
        return None
    weight, alpha, xn_scale = state
    fused = None
    if fuse_enabled() and injection.shape[0] >= FUSE_MIN_TOKENS:
        fused = fused_combine_down(module, residual, block_output, injection, state)
    if fused:
        residual, xn, low, injection = fused
    else:
        residual, xn = combine_step(module, residual, block_output, injection, xn_scale)
        low, injection = down_fp8(xn, weight, alpha)
    target = FP4_TARGETS.get(id(module)) if fp4_enabled() else None
    out, copy = up_mix_fp8(
        low, xn, module.input_mix_weight_up.weight, xn_scale,
        target[:2] if target else None,
    )  # fmt: skip
    if fp4_enabled():
        remember(module, out, copy, target)
    return residual, out, injection


# ---- NVFP4 copies: from the mix that makes a block's input to its consumer ----

# id(module) -> (layout, global scale, address of the consumer's scale tensor),
# learned in the first eager pass from the call that quantizes its output.
FP4_TARGETS: dict[int, tuple[int, float, int]] = {}
# The last mix: (module id, output, copy or None, target). Holding the output
# keeps its address from being reused, so an equal address is the same data.
_LAST: tuple[int, Any, Any, Any] | None = None


def fuse_enabled() -> bool:
    return os.environ.get("GLEIPNIR_HC_FUSE", "0") == "1"


def fp4_enabled() -> bool:
    return os.environ.get("GLEIPNIR_HC_FP4", "0") == "1"


def remember(module: Any, out: Any, copy: Any, target: Any) -> None:
    global _LAST
    _LAST = (id(module), out, copy, target)


def lookup_nvfp4(
    x: Any, global_scale: Any, swizzled: bool, padded_n: int | None
) -> tuple[Any, Any] | None:
    """Called first in ``scaled_fp4_quant``: the NVFP4 copy the last mix made
    of ``x`` for this scale tensor and layout, once; else None, after learning
    the consumer if ``x`` is the last mix's output."""
    global _LAST
    import torch

    if (
        _LAST is None
        or x.dtype != torch.bfloat16
        or x.shape != _LAST[1].shape
        or x.data_ptr() != _LAST[1].data_ptr()
        or padded_n not in (None, HIDDEN)
    ):
        return None
    module, _, copy, target = _LAST
    _LAST = None
    layout = SWIZZLED if swizzled else LINEAR
    address = global_scale.data_ptr()
    if copy is not None and (layout, address) == (target[0], target[2]):
        return copy
    if not torch.cuda.is_current_stream_capturing():
        # One value, or one per expert with all equal: the stock op reads the first.
        value = float(global_scale.reshape(-1)[0])
        FP4_TARGETS[module] = (layout, value, address)
    return None

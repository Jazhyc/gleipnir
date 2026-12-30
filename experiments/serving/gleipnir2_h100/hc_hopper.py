"""Hyper-connection sublayers of long prefills on Hopper.

A sublayer combines the last block's output into the residual (four streams of
2,048 values per token), normalizes the streams (``xn``), projects them down and
up and mixes them into the next block's input. The B300's CUDA kernels
(``qwen4_latency.hc_fp8``) need SM100 tensor cores; this uses Triton and torch's
FP8 GEMM. Two independent parts:

- **Deferred residual** (bit-exact): the attention sublayer's combined residual
  is only read by the MLP sublayer's combine, which can redo the sum from its
  inputs, rounded the same. That reads 8 KB per token instead of writing 16.
- **FP8 streams** (``GLEIPNIR_HC=fp8``): ``xn`` and the down weight in E4M3.
  ``GLEIPNIR_HC=fp8up`` also runs the up projection in FP8, with one scale per
  token.

``GLEIPNIR_HC=exact`` (the default) keeps BF16. Called by the ``hc_hopper``
patch; short prompts keep vLLM's kernels.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any

import torch
import triton
import triton.language as tl

from experiments.serving.qwen4_latency.hc_fp8 import E4M3_MAX, stream_scale

HC, HIDDEN, RANK, DOWN = 4, 2048, 256, 272  # down rows: 256 + 4, padded to 272
MIN_TOKENS = 512  # vLLM's own Triton up kernel starts here
MIN_FP8_TOKENS = 4096  # below this the FP8 path is slower than BF16
MODES = ("exact", "fp8", "fp8up")


def mode() -> str:
    value = os.environ.get("GLEIPNIR_HC", "exact")
    if value not in MODES:
        raise ValueError(f"GLEIPNIR_HC={value!r}, not one of {MODES}")
    return value


@triton.jit
def _block(block, shared, gate, inj, row, inner, sb, ss, si, stream, HC: tl.constexpr):
    """One stream's share of a block output, in FP32 as vLLM computes it."""
    x = tl.load(block + row * sb + inner).to(tl.float32)
    if shared is not None:
        extra = tl.load(shared + row * ss + inner).to(tl.float32)
        x = x + tl.sigmoid(tl.load(gate + row).to(tl.float32)) * extra
    logit = tl.load(inj + row * si + stream).to(tl.float32)
    return x * (2.0 * tl.sigmoid(logit / HC))


@triton.jit
def _combine_norm_kernel(
    res_ptr, first_ptr, first_shared, first_gate, first_inj, sb0, ss0, si0,
    block_ptr, shared_ptr, gate_ptr, inj_ptr, sb, ss, si,
    w_ptr, out_ptr, y_ptr, xn_scale,
    HC_DIM: tl.constexpr, HC: tl.constexpr, W_SHARED: tl.constexpr,
    EPS: tl.constexpr, FP8: tl.constexpr,
):  # fmt: skip
    pid = tl.program_id(0)
    row = (pid // HC).to(tl.int64)
    stream = pid % HC
    inner = tl.arange(0, HC_DIM)
    offs = row * HC * HC_DIM + stream * HC_DIM + inner
    tl.extra.cuda.gdc_wait()
    tl.extra.cuda.gdc_launch_dependents()
    res = tl.load(res_ptr + offs)
    if first_ptr is not None:  # the combine that was left undone
        first = _block(
            first_ptr, first_shared, first_gate, first_inj, row, inner,
            sb0, ss0, si0, stream, HC,
        )  # fmt: skip
        res = (res.to(tl.float32) + first).to(res_ptr.dtype.element_ty)
    block = _block(
        block_ptr, shared_ptr, gate_ptr, inj_ptr, row, inner, sb, ss, si, stream, HC
    )
    # Rounded before the norm, as in vLLM.
    out = (res.to(tl.float32) + block).to(res_ptr.dtype.element_ty)
    if out_ptr is not None:
        tl.store(out_ptr + offs, out)
    out = out.to(tl.float32)
    rrms = tl.rsqrt(tl.sum(out * out) / HC_DIM + EPS)
    w = tl.load(w_ptr + (inner if W_SHARED else stream * HC_DIM + inner))
    y = out * rrms
    y += y * w.to(tl.float32)
    if FP8:
        y = y * xn_scale
    tl.store(y_ptr + offs, y.to(y_ptr.dtype.element_ty))


@triton.jit
def _silu_fp8_kernel(
    x_ptr, y_ptr, scale_ptr, stride,
    RANK: tl.constexpr, HC: tl.constexpr, TOP: tl.constexpr,
):  # fmt: skip
    """``silu(x / HC)`` in E4M3, one scale per token."""
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, RANK)
    x = tl.load(x_ptr + row * stride + cols).to(tl.float32) / HC
    y = x * tl.sigmoid(x)
    peak = tl.maximum(tl.max(tl.abs(y), 0), 1e-12)
    tl.store(y_ptr + row * RANK + cols, (y * (TOP / peak)).to(tl.float8e4nv))
    tl.store(scale_ptr + row, peak / TOP)


@triton.jit
def _up_mix_kernel(
    low_ptr, low_scale_ptr, w_ptr, w_scale, xn_ptr, xn_inverse, out_ptr, tokens,
    stride_low,
    HIDDEN: tl.constexpr, RANK: tl.constexpr, HC: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, FP8UP: tl.constexpr,
):  # fmt: skip
    """vLLM's ``_hc_up_gate_mix_triton_kernel`` reading E4M3 streams and, with
    ``FP8UP``, an E4M3 low rank and weight."""
    GROUP: tl.constexpr = 8
    F: tl.constexpr = BN // HC
    tile = tl.program_id(0)
    num_m = tl.cdiv(tokens, BM)
    num_h: tl.constexpr = HIDDEN // F
    first_m = tile // (GROUP * num_h) * GROUP
    group_m = tl.minimum(num_m - first_m, GROUP)
    in_group = tile % (GROUP * num_h)
    tile_m = first_m + in_group % group_m
    tile_h = in_group // group_m
    rows = (tile_m * BM + tl.arange(0, BM)).to(tl.int64)
    valid = rows < tokens
    cols = tl.arange(0, BN)
    gate_cols = cols // F * HIDDEN + tile_h * F + cols % F
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for block in range(RANK // BK):
        offset = block * BK + k
        a = tl.load(
            low_ptr + rows[:, None] * stride_low + offset[None, :],
            valid[:, None],
            other=0.0,
        )
        w = tl.load(w_ptr + gate_cols[:, None] * RANK + offset[None, :])
        acc = tl.dot(a, tl.trans(w), acc)
    if FP8UP:
        acc = acc * (tl.load(low_scale_ptr + rows, valid, other=0.0) * w_scale)[:, None]
    gate = tl.sigmoid(acc.to(tl.bfloat16).to(tl.float32))
    x = tl.load(
        xn_ptr + rows[:, None] * (HC * HIDDEN) + gate_cols[None, :],
        valid[:, None],
        other=0.0,
    ).to(tl.float32)
    product = tl.reshape(gate * x, (BM, HC, F))
    mixed = tl.sum(product, 1) * (xn_inverse / HC)
    out_cols = tile_h * F + tl.arange(0, F)
    tl.store(
        out_ptr + rows[:, None] * HIDDEN + out_cols[None, :],
        mixed.to(tl.bfloat16),
        valid[:, None],
    )


@dataclass(frozen=True)
class Pending:
    """A block output and its injection logits: what a combine adds."""

    block: Any
    shared: Any
    gate: Any
    stride_shared: int
    injection: Any

    def arguments(self) -> tuple[Any, ...]:
        return self.block, self.shared, self.gate, self.injection

    def strides(self) -> tuple[int, int, int]:
        return self.block.stride(0), self.stride_shared, self.injection.stride(0)


@dataclass(frozen=True)
class DeferredResidual:
    """A residual whose last combine was not written. Not a tensor on purpose:
    anything but the next ``combine_and_mix`` fails on it."""

    residual: Any
    pending: Pending


def combine_norm(
    residual: Any, pending: Pending, norm_weight: Any, eps: float,
    xn_scale: float | None, defer: bool = False,
) -> tuple[Any, Any]:  # fmt: skip
    """(combined residual, normalized streams): BF16 streams bit-equal to
    ``hc_combine_norm``'s, or E4M3 ones times ``xn_scale``."""
    first = residual.pending if isinstance(residual, DeferredResidual) else None
    source = residual.residual if first else residual
    out = None if defer else torch.empty_like(source)
    fp8 = xn_scale is not None
    dtype = torch.float8_e4m3fn if fp8 else torch.bfloat16
    xn = torch.empty(source.shape, dtype=dtype, device=source.device)
    _combine_norm_kernel[(source.shape[0] * HC,)](
        source,
        *(first.arguments() if first else (None,) * 4),
        *(first.strides() if first else (0, 0, 0)),
        *pending.arguments(),
        *pending.strides(),
        norm_weight, out, xn, xn_scale or 1.0,
        HC_DIM=HIDDEN, HC=HC, W_SHARED=norm_weight.numel() == HIDDEN, EPS=eps,
        FP8=fp8, num_warps=4,
    )  # fmt: skip
    return (DeferredResidual(source, pending) if defer else out), xn


@dataclass(frozen=True)
class Weights:
    """A sublayer's constants for the FP8 path."""

    down: Any  # [272, 8192] E4M3
    down_scale: Any  # weight scale over the streams' scale, as torch wants it
    one: Any
    xn_scale: float
    up: Any  # E4M3 or the BF16 weight
    up_scale: float


def quantize(weight: Any) -> tuple[Any, float]:
    scale = float(weight.float().abs().max()) / E4M3_MAX
    return (weight.float() / scale).to(torch.float8_e4m3fn).contiguous(), scale


def prepare(module: Any, up8: bool) -> Weights:
    """Made in the first eager pass: it reads weights back to the host, which a
    CUDA graph capture cannot."""
    state = getattr(module, "_gleipnir_hopper", None)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FP8 hyper-connection weights first made in a graph")
        down, scale = quantize(module.input_mix_weight_down_block_inject.weight[:DOWN])
        xn_scale = stream_scale(module.hc_norm.weight)
        up, up_scale = module.input_mix_weight_up.weight, 1.0
        if up8:
            up, up_scale = quantize(up)
        scalar = torch.tensor([scale / xn_scale], device=down.device)
        state = module._gleipnir_hopper = Weights(
            down, scalar, torch.ones_like(scalar), xn_scale, up, up_scale
        )
    return state


def down_fp8(xn: Any, weights: Weights) -> tuple[Any, Any]:
    """(low rank before SiLU, injection logits), views of one BF16 tensor."""
    out = torch._scaled_mm(
        xn, weights.down.t(), weights.one, weights.down_scale, out_dtype=torch.bfloat16
    )
    return out[:, :RANK], out[:, RANK : RANK + HC]


def up_mix(low: Any, low_scale: Any, xn: Any, weights: Weights) -> Any:
    tokens = xn.shape[0]
    out = torch.empty(tokens, HIDDEN, dtype=torch.bfloat16, device=xn.device)
    block_m, block_n = 64, 128
    _up_mix_kernel[(triton.cdiv(tokens, block_m) * (HC * HIDDEN // block_n),)](
        low, low_scale, weights.up, weights.up_scale, xn, 1.0 / weights.xn_scale, out,
        tokens, low.stride(0),
        HIDDEN=HIDDEN, RANK=RANK, HC=HC, BM=block_m, BN=block_n,
        BK=64 if low_scale is not None else 32, FP8UP=low_scale is not None,
        num_warps=4, num_stages=4,
    )  # fmt: skip
    return out


def silu_fp8(low: Any) -> tuple[Any, Any]:
    tokens = low.shape[0]
    out = torch.empty(tokens, RANK, dtype=torch.float8_e4m3fn, device=low.device)
    scale = torch.empty(tokens, dtype=torch.float32, device=low.device)
    _silu_fp8_kernel[(tokens,)](
        low, out, scale, low.stride(0), RANK=RANK, HC=HC, TOP=E4M3_MAX, num_warps=4
    )
    return out, scale


def combine_and_mix(
    module: Any, residual: Any, block_output: Any, injection: Any
) -> tuple[Any, Any, Any] | None:
    """``GatedResidual.combine_and_mix``, or None where vLLM's path should run."""
    from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output, hc_silu

    deferred = isinstance(residual, DeferredResidual)
    source = residual.residual if deferred else residual
    if (
        injection is None
        or not module.use_combine
        or source.shape[0] < MIN_TOKENS
        or source.shape[1] != HC * HIDDEN
        or module.hc_lowrank != RANK
        or not source.is_contiguous()
    ):
        if deferred:
            raise RuntimeError("a deferred residual reached an unsupported sublayer")
        return None
    pending = Pending(*_split_block_output(block_output), injection)
    chosen = mode() if source.shape[0] >= MIN_FP8_TOKENS else "exact"
    weights = None if chosen == "exact" else prepare(module, chosen == "fp8up")
    residual, xn = combine_norm(
        residual, pending, module.hc_norm.weight, module.config.rms_norm_eps,
        weights and weights.xn_scale,
        defer=not deferred and getattr(module, "_gleipnir_defer", False),
    )  # fmt: skip
    if weights is None:
        low, injection = module._down_and_inject(xn)
        return residual, module._up_gate_mix(low, xn), injection
    low, injection = down_fp8(xn, weights)
    low, scale = silu_fp8(low) if chosen == "fp8up" else (hc_silu(low, HC), None)
    return residual, up_mix(low, scale, xn, weights), injection

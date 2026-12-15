"""Fused Qwen 4 hyper-connection read and write (training, frozen HC weights).

One HC read (``Qwen4MoeTextGatedResidual`` with injection) computes, per token
and for ``hc`` streams of width ``H``::

    normed = rmsnorm_per_stream(x) * (1 + w)            [N, hc*H]
    low, logits = normed @ downᵀ, normed @ injectᵀ      [N, R], [N, hc]
    mix = silu(low / hc)
    mixed = mean_h(sigmoid(mix @ up_hᵀ) * normed_h)     [N, H]
    weights = 2 sigmoid(logits / hc)

and the write after the block ``new = x + block * weights_h``. The compiled
path writes ``mix @ upᵀ`` ([N, hc*H], 268 MB at 16K tokens) and its gradient,
and its own kernels around it, and autograd adds the stream's two
gradients in a separate pass. Here:

* the up projection and its gradient stay cuBLAS GEMMs; one elementwise
  kernel forms the stream mix, and in backward one pass writes both the up
  gradient and the normed gradient through the mix (a version that kept the
  up projection inside Triton tiles ran 1.6-6x slower than cuBLAS plus
  elementwise kernels);
* :class:`HCRead` returns the stream as an output, so the write's
  pass-through gradient reaches the read's backward, whose norm-backward
  kernel adds it while writing the stream gradient;
* the write's backward forms the block and weight gradients in one pass.

The HC weights are frozen in LoRA training (no gradients). Off CUDA every
kernel has a plain torch version (used by the tests as the reference).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU environments
    triton = None


# --------------------------------------------------------------------------
# Plain torch versions (CPU and tests).
# --------------------------------------------------------------------------


def norm_ref(x, weight, hc: int, eps: float):
    streams = x.float().unflatten(-1, (hc, -1))
    rstd = torch.rsqrt(streams.pow(2).mean(-1, keepdim=True) + eps)
    normed = (streams * rstd).flatten(-2) * (1.0 + weight.float())
    return normed.to(x.dtype), rstd.squeeze(-1)


def norm_bwd_ref(x, weight, rstd, d_normed, d_extra, d_stream, hc: int):
    xs = x.float().unflatten(-1, (hc, -1))
    xhat = xs * rstd.unsqueeze(-1)
    g = (d_normed.float() + d_extra.float()) * (1.0 + weight.float())
    g = g.unflatten(-1, (hc, -1))
    dx = rstd.unsqueeze(-1) * (g - xhat * (g * xhat).mean(-1, keepdim=True))
    dx = dx.flatten(-2)
    if d_stream is not None:
        dx = dx + d_stream.float()
    return dx.to(x.dtype)


def write_fwd_ref(x, block, weights):
    inject = block.float().unsqueeze(-2) * weights.float().unsqueeze(-1)
    return (x.float() + inject.flatten(-2)).to(x.dtype)


def write_bwd_ref(d_new, block, weights):
    hc = weights.shape[-1]
    dn = d_new.float().unflatten(-1, (hc, -1))
    d_block = (dn * weights.float().unsqueeze(-1)).sum(-2)
    d_weights = (dn * block.float().unsqueeze(-2)).sum(-1)
    return d_block.to(block.dtype), d_weights.to(weights.dtype)


# --------------------------------------------------------------------------
# Triton kernels.
# --------------------------------------------------------------------------

if triton is not None:

    @triton.jit
    def _norm_fwd_kernel(
        x_ptr, w_ptr, out_ptr, rstd_ptr, eps, HC: tl.constexpr, H: tl.constexpr
    ):
        pid = tl.program_id(0).to(tl.int64)  # row * HC + stream
        row, h = pid // HC, pid % HC
        offs = h * H + tl.arange(0, H)
        x = tl.load(x_ptr + row * HC * H + offs).to(tl.float32)
        r = tl.rsqrt(tl.sum(x * x, 0) / H + eps)
        w = tl.load(w_ptr + offs).to(tl.float32)
        tl.store(
            out_ptr + row * HC * H + offs,
            (x * r * (1.0 + w)).to(out_ptr.dtype.element_ty),
        )
        tl.store(rstd_ptr + pid, r)

    @triton.jit
    def _mix_fwd_kernel(
        up_ptr,
        normed_ptr,
        out_ptr,
        HC: tl.constexpr,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # One row, BLOCK features: mean over streams of sigmoid(up) * normed.
        row = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        acc = tl.zeros([BLOCK], tl.float32)
        for h in tl.static_range(HC):
            off = row * HC * H + h * H + j
            u = tl.load(up_ptr + off).to(tl.float32)
            acc += tl.sigmoid(u) * tl.load(normed_ptr + off).to(tl.float32)
        tl.store(out_ptr + row * H + j, (acc / HC).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _mix_bwd_kernel(
        dmixed_ptr,
        up_ptr,
        x_ptr,
        rstd_ptr,
        w_ptr,
        dn_ptr,
        dup_ptr,
        HC: tl.constexpr,
        H: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        # The normed gradient through the mix (dm / hc * s) and the up
        # projection's gradient (dm / hc * normed * s * (1 - s)) in one pass;
        # normed is rebuilt from x as the forward rounded it (not stored).
        row = tl.program_id(0).to(tl.int64)
        j = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        dm = tl.load(dmixed_ptr + row * H + j).to(tl.float32) / HC
        for h in tl.static_range(HC):
            off = row * HC * H + h * H + j
            sg = tl.sigmoid(tl.load(up_ptr + off).to(tl.float32))
            r = tl.load(rstd_ptr + row * HC + h)
            w = tl.load(w_ptr + h * H + j).to(tl.float32)
            x = tl.load(x_ptr + off).to(tl.float32)
            nm = (x * r * (1.0 + w)).to(x_ptr.dtype.element_ty).to(tl.float32)
            tl.store(dn_ptr + off, (dm * sg).to(dn_ptr.dtype.element_ty))
            tl.store(
                dup_ptr + off, (dm * nm * sg * (1.0 - sg)).to(dup_ptr.dtype.element_ty)
            )

    @triton.jit
    def _norm_bwd_kernel(
        x_ptr,
        w_ptr,
        rstd_ptr,
        dn_ptr,
        de_ptr,
        ds_ptr,
        dx_ptr,
        HC: tl.constexpr,
        H: tl.constexpr,
        HAS_STREAM: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        row, h = pid // HC, pid % HC
        offs = row * HC * H + h * H + tl.arange(0, H)
        r = tl.load(rstd_ptr + pid)
        x = tl.load(x_ptr + offs).to(tl.float32)
        w = tl.load(w_ptr + h * H + tl.arange(0, H)).to(tl.float32)
        g = (tl.load(dn_ptr + offs) + tl.load(de_ptr + offs).to(tl.float32)) * (1.0 + w)
        xhat = x * r
        dx = r * (g - xhat * (tl.sum(g * xhat, 0) / H))
        if HAS_STREAM:
            dx += tl.load(ds_ptr + offs).to(tl.float32)
        tl.store(dx_ptr + offs, dx.to(dx_ptr.dtype.element_ty))

    @triton.jit
    def _write_fwd_kernel(
        x_ptr, b_ptr, w_ptr, out_ptr, HC: tl.constexpr, H: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, H)
        b = tl.load(b_ptr + row * H + j).to(tl.float32)
        for h in tl.static_range(HC):
            wt = tl.load(w_ptr + row * HC + h).to(tl.float32)
            off = row * HC * H + h * H + j
            x = tl.load(x_ptr + off).to(tl.float32)
            tl.store(out_ptr + off, (x + b * wt).to(out_ptr.dtype.element_ty))

    @triton.jit
    def _write_bwd_kernel(
        dn_ptr, b_ptr, w_ptr, db_ptr, dw_ptr, HC: tl.constexpr, H: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        j = tl.arange(0, H)
        b = tl.load(b_ptr + row * H + j).to(tl.float32)
        db = tl.zeros([H], tl.float32)
        for h in tl.static_range(HC):
            wt = tl.load(w_ptr + row * HC + h).to(tl.float32)
            dn = tl.load(dn_ptr + row * HC * H + h * H + j).to(tl.float32)
            db += dn * wt
            tl.store(
                dw_ptr + row * HC + h, tl.sum(dn * b, 0).to(dw_ptr.dtype.element_ty)
            )
        tl.store(db_ptr + row * H + j, db.to(db_ptr.dtype.element_ty))


MIX_BLOCK = 1024
# The normed gradient through the mix is kept in this dtype until the norm
# backward adds the low-rank part: BF16 halves two passes over [N, hc*H] and
# keeps the stream gradient closer to FP32 than the compiled path (0.193%
# against 0.203% at 16K tokens; FP32 storage 0.190%).
DN_DTYPE = torch.bfloat16


def _norm(x, weight, hc, eps):
    if not x.is_cuda or triton is None:
        return norm_ref(x, weight, hc, eps)
    n, width = x.shape
    out = torch.empty_like(x)
    rstd = torch.empty(n, hc, device=x.device, dtype=torch.float32)
    _norm_fwd_kernel[(n * hc,)](
        x, weight, out, rstd, eps, HC=hc, H=width // hc, num_warps=8
    )
    return out, rstd


def _mix_fwd(up_out, normed, hc):
    """``mean_h(sigmoid(up_out) * normed)``; ``up_out = mix @ upᵀ``."""
    if not normed.is_cuda or triton is None:
        s = torch.sigmoid(up_out.float()).unflatten(-1, (hc, -1))
        return (s * normed.float().unflatten(-1, (hc, -1))).mean(-2).to(normed.dtype)
    n, width = normed.shape
    size = width // hc
    out = torch.empty(n, size, device=normed.device, dtype=normed.dtype)
    _mix_fwd_kernel[(n, size // MIX_BLOCK)](
        up_out, normed, out, HC=hc, H=size, BLOCK=MIX_BLOCK, num_warps=4
    )
    return out


def _mix_bwd(d_mixed, up_out, x, rstd, norm_w, hc, dn_dtype):
    """``(d_normed, d_up_out)`` through the mix; normed rebuilt from ``x``."""
    if not x.is_cuda or triton is None:
        streams = x.float().unflatten(-1, (hc, -1)) * rstd.unsqueeze(-1)
        normed = (streams.flatten(-2) * (1.0 + norm_w.float())).to(x.dtype)
        s = torch.sigmoid(up_out.float()).unflatten(-1, (hc, -1))
        dm = d_mixed.float().unsqueeze(-2) / hc
        d_normed = (dm * s).flatten(-2).to(dn_dtype)
        d_up = (dm * normed.float().unflatten(-1, (hc, -1)) * s * (1 - s)).flatten(-2)
        return d_normed, d_up.to(x.dtype)
    n, width = x.shape
    size = width // hc
    d_normed = torch.empty(x.shape, device=x.device, dtype=dn_dtype)
    d_up = torch.empty_like(x)
    _mix_bwd_kernel[(n, size // MIX_BLOCK)](
        d_mixed.contiguous(),
        up_out,
        x,
        rstd,
        norm_w,
        d_normed,
        d_up,
        HC=hc,
        H=size,
        BLOCK=MIX_BLOCK,
        num_warps=4,
    )
    return d_normed, d_up


def _norm_bwd(x, weight, rstd, d_normed, d_extra, d_stream, hc):
    if not x.is_cuda or triton is None:
        return norm_bwd_ref(x, weight, rstd, d_normed, d_extra, d_stream, hc)
    n, width = x.shape
    dx = torch.empty_like(x)
    has = d_stream is not None
    _norm_bwd_kernel[(n * hc,)](
        x,
        weight,
        rstd,
        d_normed,
        d_extra.contiguous(),
        d_stream.contiguous() if has else x,
        dx,
        HC=hc,
        H=width // hc,
        HAS_STREAM=has,
        num_warps=8,
    )
    return dx


def _write_fwd(x, block, weights):
    if not x.is_cuda or triton is None:
        return write_fwd_ref(x, block, weights)
    n, width = x.shape
    hc = weights.shape[-1]
    out = torch.empty_like(x)
    _write_fwd_kernel[(n,)](
        x,
        block.contiguous(),
        weights.contiguous(),
        out,
        HC=hc,
        H=width // hc,
        num_warps=8,
    )
    return out


def _write_bwd(d_new, block, weights):
    if not d_new.is_cuda or triton is None:
        return write_bwd_ref(d_new, block, weights)
    n, width = d_new.shape
    hc = weights.shape[-1]
    d_block = torch.empty_like(block)
    d_weights = torch.empty_like(weights)
    _write_bwd_kernel[(n,)](
        d_new.contiguous(),
        block,
        weights,
        d_block,
        d_weights,
        HC=hc,
        H=width // hc,
        num_warps=8,
    )
    return d_block, d_weights


# --------------------------------------------------------------------------
# Autograd functions.
# --------------------------------------------------------------------------


def _read_glue(both, rank: int, n_inject: int, hc: int):
    """``mix = silu(low / hc)`` and ``weights = 2 sigmoid(logits / hc)``."""
    low, logits = both[:, :rank], both[:, rank : rank + n_inject]
    mix = F.silu(low.float() / hc).to(both.dtype)
    return mix, (2.0 * torch.sigmoid(logits.float() / hc)).to(both.dtype)


def _read_grad_glue(
    d_mix, both, d_weights, rank: int, n_inject: int, hc: int, width: int
):
    """``[d_low, d_logits, 0]`` for the stacked GEMM's input gradient."""
    z = both[:, :rank].float() / hc
    sz = torch.sigmoid(z)
    d_low = d_mix.float() * sz * (1.0 + z * (1.0 - sz)) / hc
    sl = torch.sigmoid(both[:, rank : rank + n_inject].float() / hc)
    d_logits = d_weights.float() * 2.0 * sl * (1.0 - sl) / hc
    zeros = d_low.new_zeros(d_low.shape[0], width - rank - n_inject)
    return torch.cat((d_low, d_logits, zeros), dim=1).to(both.dtype)


_GLUE: dict[str, Any] = {}


def _glue(name: str, fn, cuda: bool):
    if not cuda:
        return fn
    if name not in _GLUE:
        _GLUE[name] = torch.compile(fn, dynamic=True)
    return _GLUE[name]


class HCRead(torch.autograd.Function):
    """``(mixed, stream, weights)`` from ``x [N, hc*H]``; ``stream`` is ``x``
    itself (a view), so its gradient (the write's) is added in this backward."""

    @staticmethod
    def forward(ctx, x, norm_w, down, up, inject, hc: int, eps: float):  # type: ignore[override]
        normed, rstd = _norm(x, norm_w, hc, eps)
        rank, n_inject = down.shape[0], inject.shape[0]
        pad = -(rank + n_inject) % 8
        stacked = torch.cat((down, inject, down.new_zeros(pad, down.shape[1])))
        both = normed @ stacked.t()
        mix, weights = _glue("read", _read_glue, x.is_cuda)(both, rank, n_inject, hc)
        up_out = mix @ up.t()
        mixed = _mix_fwd(up_out, normed, hc)
        ctx.save_for_backward(x, norm_w, rstd, both, up_out, up, stacked)
        dn_dtype = DN_DTYPE if x.dtype == torch.bfloat16 else x.dtype
        ctx.hc, ctx.rank, ctx.n_inject, ctx.dn_dtype = hc, rank, n_inject, dn_dtype
        return mixed, x.view_as(x), weights

    @staticmethod
    def backward(ctx, d_mixed, d_stream, d_weights):  # type: ignore[override]
        x, norm_w, rstd, both, up_out, up, stacked = ctx.saved_tensors
        hc, rank, n_inject = ctx.hc, ctx.rank, ctx.n_inject
        n = x.shape[0]
        if d_mixed is None:
            d_mixed = x.new_zeros(n, x.shape[1] // hc)
        if d_weights is None:
            d_weights = x.new_zeros(n, n_inject)
        d_normed, d_up = _mix_bwd(d_mixed, up_out, x, rstd, norm_w, hc, ctx.dn_dtype)
        d_mix = d_up @ up
        glue = _glue("read_grad", _read_grad_glue, x.is_cuda)
        d_cat = glue(d_mix, both, d_weights, rank, n_inject, hc, stacked.shape[0])
        d_extra = d_cat @ stacked
        dx = _norm_bwd(x, norm_w, rstd, d_normed, d_extra, d_stream, hc)
        return dx, None, None, None, None, None, None


class HCWrite(torch.autograd.Function):
    """``x + block * weights`` per stream; ``x``'s gradient passes through."""

    @staticmethod
    def forward(ctx, x, block, weights):  # type: ignore[override]
        ctx.save_for_backward(block, weights)
        return _write_fwd(x, block, weights)

    @staticmethod
    def backward(ctx, d_new):  # type: ignore[override]
        block, weights = ctx.saved_tensors
        d_block, d_weights = _write_bwd(d_new, block, weights)
        return d_new, d_block, d_weights


def hc_read(x, norm_w, down, up, inject, hc: int, eps: float) -> tuple[Any, ...]:
    """Fused HC read for ``x [..., hc*H]``: ``(mixed, stream, weights)``."""
    shape = x.shape
    mixed, stream, weights = HCRead.apply(
        x.reshape(-1, shape[-1]), norm_w, down, up, inject, hc, eps
    )
    return (
        mixed.view(*shape[:-1], mixed.shape[-1]),
        stream.view(shape),
        weights.view(*shape[:-1], hc),
    )


def hc_write(stream, block, weights):
    """Fused HC write: ``stream + block * weights`` per stream."""
    shape = stream.shape
    out = HCWrite.apply(
        stream.reshape(-1, shape[-1]),
        block.reshape(-1, block.shape[-1]),
        weights.reshape(-1, weights.shape[-1]),
    )
    return out.view(shape)

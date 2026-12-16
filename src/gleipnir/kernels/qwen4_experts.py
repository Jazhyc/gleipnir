"""Qwen 4 routed experts with LoRA on activations and a hand-written backward.

Transformers' grouped-mm path with PEFT's expert LoRA spends most of its time
outside the grouped GEMMs: it builds ``W_e + s B_e A_e`` for all 256 experts,
returns a full weight gradient for the frozen experts, and unsorts and weights
the expert rows through broadcast multiplies and index copies. Here one
autograd function runs

    h = x_s W1ᵀ + s1 (x_s A1) B1,  a = silu(h_gate) * h_up,
    y = a W2ᵀ + s2 (a A2) B2,      out[n] = Σ_j w[n, j] y[row(n, j)]

with ``x_s`` the token rows sorted by expert, computes gradients only for the
input, the routing weights and the LoRA factors, and does the unsort, the
weighted sum and their gradients in Triton kernels that accumulate in FP32.
Off CUDA the same steps run as plain torch ops (used by the CPU tests).
"""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU environments
    triton = None


if triton is not None:

    @triton.jit
    def _combine_kernel(
        rows_ptr,
        inverse_ptr,
        weights_ptr,
        out_ptr,
        hidden: tl.constexpr,
        top_k: tl.constexpr,
        BLOCK_H: tl.constexpr,
        HAS_WEIGHTS: tl.constexpr,
    ):
        token = tl.program_id(0)
        block = tl.program_id(1)
        cols = block * BLOCK_H + tl.arange(0, BLOCK_H)
        mask = cols < hidden
        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        for j in tl.static_range(top_k):
            row = tl.load(inverse_ptr + token * top_k + j).to(tl.int64)
            values = tl.load(rows_ptr + row * hidden + cols, mask=mask, other=0.0)
            values = values.to(tl.float32)
            if HAS_WEIGHTS:
                values = values * tl.load(weights_ptr + token * top_k + j).to(
                    tl.float32
                )
            acc += values
        tl.store(
            out_ptr + token.to(tl.int64) * hidden + cols,
            acc.to(out_ptr.dtype.element_ty),
            mask=mask,
        )

    @triton.jit
    def _route_grad_kernel(
        rows_ptr,
        grad_out_ptr,
        perm_ptr,
        weights_ptr,
        grad_rows_ptr,
        grad_weights_ptr,
        hidden: tl.constexpr,
        top_k: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        flat = tl.load(perm_ptr + row)
        token = flat // top_k
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * hidden + cols, mask=mask, other=0.0)
        grad = grad.to(tl.float32)
        values = tl.load(rows_ptr + row * hidden + cols, mask=mask, other=0.0)
        weight = tl.load(weights_ptr + flat).to(tl.float32)
        tl.store(
            grad_rows_ptr + row * hidden + cols,
            (grad * weight).to(grad_rows_ptr.dtype.element_ty),
            mask=mask,
        )
        tl.store(grad_weights_ptr + flat, tl.sum(grad * values.to(tl.float32), axis=0))

    @triton.jit
    def _silu_gate_kernel(h_ptr, out_ptr, inter: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < inter
        gate = tl.load(h_ptr + row * 2 * inter + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        up = tl.load(h_ptr + row * 2 * inter + inter + cols, mask=mask, other=0.0)
        out = gate * tl.sigmoid(gate) * up.to(tl.float32)
        tl.store(
            out_ptr + row * inter + cols, out.to(out_ptr.dtype.element_ty), mask=mask
        )

    @triton.jit
    def _silu_gate_backward_kernel(
        h_ptr, grad_ptr, grad_h_ptr, inter: tl.constexpr, BLOCK: tl.constexpr
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < inter
        gate = tl.load(h_ptr + row * 2 * inter + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        up = tl.load(h_ptr + row * 2 * inter + inter + cols, mask=mask, other=0.0)
        up = up.to(tl.float32)
        grad = tl.load(grad_ptr + row * inter + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        sig = tl.sigmoid(gate)
        silu = gate * sig
        grad_gate = grad * up * sig * (1.0 + gate * (1.0 - sig))
        dtype = grad_h_ptr.dtype.element_ty
        tl.store(grad_h_ptr + row * 2 * inter + cols, grad_gate.to(dtype), mask=mask)
        tl.store(
            grad_h_ptr + row * 2 * inter + inter + cols,
            (grad * silu).to(dtype),
            mask=mask,
        )


def _wide(tensor: torch.Tensor) -> torch.Tensor:
    """At least FP32, as the kernels accumulate."""
    return tensor.to(torch.promote_types(tensor.dtype, torch.float32))


def combine_rows(
    rows: torch.Tensor, inverse: torch.Tensor, weights: torch.Tensor | None, top_k: int
) -> torch.Tensor:
    """``out[n] = Σ_j weights[n, j] * rows[inverse[n * top_k + j]]`` (FP32 sum)."""
    if triton is None or not rows.is_cuda:
        tokens = rows.shape[0] // top_k
        gathered = _wide(rows)[inverse.view(tokens, top_k)]
        if weights is not None:
            gathered = gathered * _wide(weights).view(tokens, top_k, 1)
        return gathered.sum(dim=1).to(rows.dtype)
    total, hidden = rows.shape
    tokens = total // top_k
    out = torch.empty(tokens, hidden, device=rows.device, dtype=rows.dtype)
    block = min(1024, triton.next_power_of_2(hidden))
    grid = (tokens, triton.cdiv(hidden, block))
    _combine_kernel[grid](
        rows,
        inverse,
        rows if weights is None else weights,
        out,
        hidden,
        top_k,
        BLOCK_H=block,
        HAS_WEIGHTS=weights is not None,
        num_warps=4,
    )
    return out


def route_grad(
    rows: torch.Tensor,
    grad_out: torch.Tensor,
    perm: torch.Tensor,
    weights: torch.Tensor,
    top_k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gradients of :func:`combine_rows` for the sorted rows and the flat weights."""
    if triton is None or not rows.is_cuda:
        grad = _wide(grad_out)[perm // top_k]
        grad_rows = (grad * _wide(weights)[perm, None]).to(rows.dtype)
        grad_weights = grad.new_empty(rows.shape[0])
        grad_weights[perm] = (grad * _wide(rows)).sum(dim=-1)
        return grad_rows, grad_weights
    total, hidden = rows.shape
    grad_rows = torch.empty_like(rows)
    grad_weights = torch.empty(total, device=rows.device, dtype=torch.float32)
    _route_grad_kernel[(total,)](
        rows,
        grad_out,
        perm,
        weights,
        grad_rows,
        grad_weights,
        hidden,
        top_k,
        BLOCK_H=triton.next_power_of_2(hidden),
        num_warps=8,
    )
    return grad_rows, grad_weights


def silu_gate(h: torch.Tensor) -> torch.Tensor:
    if triton is None or not h.is_cuda:
        gate, up = _wide(h).chunk(2, dim=-1)
        return (torch.nn.functional.silu(gate) * up).to(h.dtype)
    total, width = h.shape
    inter = width // 2
    out = torch.empty(total, inter, device=h.device, dtype=h.dtype)
    _silu_gate_kernel[(total,)](
        h, out, inter, BLOCK=triton.next_power_of_2(inter), num_warps=4
    )
    return out


def silu_gate_backward(h: torch.Tensor, grad: torch.Tensor) -> torch.Tensor:
    if triton is None or not h.is_cuda:
        gate, up = _wide(h).chunk(2, dim=-1)
        grad = _wide(grad)
        sig = torch.sigmoid(gate)
        grad_gate = grad * up * sig * (1.0 + gate * (1.0 - sig))
        return torch.cat((grad_gate, grad * gate * sig), dim=-1).to(h.dtype)
    total, width = h.shape
    inter = width // 2
    grad_h = torch.empty_like(h)
    _silu_gate_backward_kernel[(total,)](
        h, grad, grad_h, inter, BLOCK=triton.next_power_of_2(inter), num_warps=4
    )
    return grad_h


# A replacement for ``torch._grouped_mm`` with its arguments, set while a
# speed option is entered (``qwen4_speed.quack_expert_gemm``).
GROUPED_MM: list[Any] = [None]
# Set by the ``expert_precision: nvfp4_forward`` option: the concatenated path
# runs its frozen GEMMs in NVFP4 (see :class:`ExpertsLoRACatFP4`).
FP4_FORWARD: list[bool] = [False]
# With it, ``expert_precision: nvfp4`` also runs the frozen input-gradient
# GEMMs in NVFP4 (gradients stochastically rounded).
FP4_DGRAD: list[bool] = [False]
# NVFP4 activations use fixed per-layer tensor scales, as NVFP4 serving does: a
# scale taken from each pack would let one packed sequence change another's
# rounding. While this is set, expert calls calibrate them (the running
# maximum of each input's ``max |x|``, with headroom); afterwards they are
# fixed, and an uncalibrated layer refuses to run.
FP4_CALIBRATING: list[bool] = [False]
# With ``expert_precision: nvfp4`` nothing reads the BF16 expert weights once
# they are quantized: set, the first NVFP4 call releases them from the GPU.
FP4_RELEASE: list[bool] = [False]
FP4_HEADROOM = 4.0
# ``(a [T, K], b [E, K, N], offsets, index [R]) -> [R, N]``: a grouped GEMM
# that gathers its rows ``a[index]`` as it loads them (QuACK), or None.
GATHERED_M_MM: list[Any] = [None]
# Set with GROUPED_MM to QuACK: the lean backward's A₁ gradient gathers its
# token columns inside the GEMM instead of rebuilding the sorted input.
GATHERED_K_MM: list[Any] = [None]


def _gmm(a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """``torch._grouped_mm`` (or :data:`GROUPED_MM`); off CUDA a per-group
    loop (any shapes)."""
    if a.is_cuda:
        if GROUPED_MM[0] is not None:
            return GROUPED_MM[0](a, b, offsets)
        return torch._grouped_mm(a, b, offs=offsets)
    starts = [0, *offsets.tolist()[:-1]]
    ends = offsets.tolist()
    if b.dim() == 3:  # [R, K] x [E, K, N] -> [R, N]
        out = a.new_zeros(a.shape[0], b.shape[-1])
        for expert, (start, end) in enumerate(zip(starts, ends, strict=True)):
            out[start:end] = a[start:end] @ b[expert]
        return out
    # [M, R] x [R, N] -> [E, M, N], groups along R
    out = a.new_zeros(len(ends), a.shape[0], b.shape[-1])
    for expert, (start, end) in enumerate(zip(starts, ends, strict=True)):
        out[expert] = a[:, start:end] @ b[start:end]
    return out


class ExpertsLoRA(torch.autograd.Function):
    """Routed experts with frozen base weights and activation-side LoRA.

    Factors follow :func:`gleipnir.training.backends.qwen4._expert_lora_factors`:
    ``A [E, in, r]`` and ``B [E, r, out]``, so a row's update is
    ``s (x A_e) B_e``.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        gate_up: torch.Tensor,
        down: torch.Tensor,
        a1: torch.Tensor,
        b1: torch.Tensor,
        a2: torch.Tensor,
        b2: torch.Tensor,
        s1: float,
        s2: float,
    ) -> torch.Tensor:
        top_k = top_k_index.shape[-1]
        experts = gate_up.shape[0]
        expert_ids, perm = torch.sort(top_k_index.reshape(-1))
        tokens = perm // top_k
        # histc takes integers only on CUDA and floats only on CPU.
        counts_input = expert_ids.int() if expert_ids.is_cuda else expert_ids.float()
        counts = torch.histc(counts_input, bins=experts, min=0, max=experts - 1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.numel(), device=perm.device)
        x_sorted = x.index_select(0, tokens)
        h = _gmm(x_sorted, gate_up.transpose(-2, -1), offsets)
        low1 = _gmm(x_sorted, a1, offsets)
        h.add_(_gmm(low1, b1, offsets), alpha=s1)
        act = silu_gate(h)
        y = _gmm(act, down.transpose(-2, -1), offsets)
        low2 = _gmm(act, a2, offsets)
        y.add_(_gmm(low2, b2, offsets), alpha=s2)
        weights = top_k_weights.reshape(-1).contiguous()
        out = combine_rows(y, inverse, weights, top_k)
        ctx.save_for_backward(
            x, perm, inverse, offsets, weights, h, low1, low2, y,
            gate_up, down, a1, b1, a2, b2,
        )  # fmt: skip
        ctx.scales = (s1, s2)
        ctx.top_k = top_k
        ctx.weights_dtype = top_k_weights.dtype
        ctx.weights_shape = top_k_weights.shape
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        (
            x, perm, inverse, offsets, weights, h, low1, low2, y,
            gate_up, down, a1, b1, a2, b2,
        ) = ctx.saved_tensors  # fmt: skip
        s1, s2 = ctx.scales
        top_k = ctx.top_k
        grad_out = grad_out.contiguous()
        grad_y, grad_weights = route_grad(y, grad_out, perm, weights, top_k)
        act = silu_gate(h)
        grad_b2 = _gmm(low2.t(), grad_y, offsets).mul_(s2)
        grad_low2 = _gmm(grad_y, b2.transpose(-2, -1), offsets).mul_(s2)
        grad_a2 = _gmm(act.t(), grad_low2, offsets)
        grad_act = _gmm(grad_y, down, offsets)
        grad_act.add_(_gmm(grad_low2, a2.transpose(-2, -1), offsets))
        grad_h = silu_gate_backward(h, grad_act)
        grad_b1 = _gmm(low1.t(), grad_h, offsets).mul_(s1)
        grad_low1 = _gmm(grad_h, b1.transpose(-2, -1), offsets).mul_(s1)
        x_sorted = x.index_select(0, perm // top_k)
        grad_a1 = _gmm(x_sorted.t(), grad_low1, offsets)
        grad_x_sorted = _gmm(grad_h, gate_up, offsets)
        grad_x_sorted.add_(_gmm(grad_low1, a1.transpose(-2, -1), offsets))
        grad_x = combine_rows(grad_x_sorted, inverse, None, top_k)
        grad_weights = grad_weights.to(ctx.weights_dtype).view(ctx.weights_shape)
        return (
            grad_x,
            None,
            grad_weights,
            None,
            None,
            grad_a1,
            grad_b1,
            grad_a2,
            grad_b2,
            None,
            None,
        )


def experts_forward(
    experts: Any,
    gate_up: tuple[torch.Tensor, torch.Tensor, float],
    down: tuple[torch.Tensor, torch.Tensor, float],
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
) -> torch.Tensor:
    """Drop-in for the backend's ``lora_grouped_mm_experts_forward`` with both
    projections adapted."""
    if experts.__dict__.get("_gleipnir_released"):
        raise RuntimeError("the BF16 expert weights were released for NVFP4 training")
    dtype = experts.gate_up_proj.dtype
    a1, b1, s1 = gate_up
    a2, b2, s2 = down
    return ExpertsLoRA.apply(
        hidden_states.to(dtype).contiguous(),
        top_k_index,
        top_k_weights,
        experts.gate_up_proj,
        experts.down_proj,
        a1,
        b1,
        a2,
        b2,
        s1,
        s2,
    )


# --- K-concatenated variant -------------------------------------------------
#
# The LoRA terms ride inside the frozen experts' GEMMs. Per layer, the frozen
# weights live in two buffers whose extra rows/columns hold the factors:
#
#     W1cat [E, o1 + r, i1 + r] = [[W1, (s1 B1)ᵀ], [A1ᵀ, 0]]
#     W2cat [E, o2 + r, i2 + r] = [[W2, (s2 B2)ᵀ], [A2ᵀ, 0]]
#
# Forward: h = [x_s | x_s A1] W1cat[:o1]ᵀ, y = [a | a A2] W2cat[:o2]ᵀ.
# Backward: d_a = [d_y | d_y (s2 B2)ᵀ] W2cat[:, :i2],
#           d_x_s = [d_h | d_h (s1 B1)ᵀ] W1cat[:, :i1].
# So no rank-r GEMM writes a full-width output and nothing is added to one.

if triton is not None:

    @triton.jit
    def _gather_rows_kernel(
        src_ptr,
        index_ptr,
        dst_ptr,
        hidden: tl.constexpr,
        dst_stride,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        block = tl.program_id(1)
        cols = block * BLOCK + tl.arange(0, BLOCK)
        mask = cols < hidden
        source = tl.load(index_ptr + row).to(tl.int64)
        values = tl.load(src_ptr + source * hidden + cols, mask=mask)
        tl.store(dst_ptr + row * dst_stride + cols, values, mask=mask)

    @triton.jit
    def _slot_amax(amax_ptr, row, magnitudes):
        """Folds a row's ``max |x|`` into one of 64 FP32 slots (as integer
        bits: non-negative floats order as their bits), spreading the atomics;
        :func:`slots_amax` reduces them."""
        top = tl.max(magnitudes, axis=0)
        tl.atomic_max(amax_ptr + row % 64, top.to(tl.int32, bitcast=True))

    @triton.jit
    def _silu_gate_strided_kernel(
        h_ptr,
        out_ptr,
        inter: tl.constexpr,
        out_stride,
        amax_ptr,
        BLOCK: tl.constexpr,
        HAS_AMAX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < inter
        gate = tl.load(h_ptr + row * 2 * inter + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        up = tl.load(h_ptr + row * 2 * inter + inter + cols, mask=mask, other=0.0)
        out = (gate * tl.sigmoid(gate) * up.to(tl.float32)).to(out_ptr.dtype.element_ty)
        tl.store(out_ptr + row * out_stride + cols, out, mask=mask)
        if HAS_AMAX:
            _slot_amax(amax_ptr, row, tl.abs(out.to(tl.float32)))

    @triton.jit
    def _silu_gate_backward_strided_kernel(
        h_ptr,
        grad_ptr,
        grad_stride,
        grad_h_ptr,
        grad_h_stride,
        inter: tl.constexpr,
        amax_ptr,
        BLOCK: tl.constexpr,
        HAS_AMAX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < inter
        gate = tl.load(h_ptr + row * 2 * inter + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        up = tl.load(h_ptr + row * 2 * inter + inter + cols, mask=mask, other=0.0)
        up = up.to(tl.float32)
        grad = tl.load(grad_ptr + row * grad_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        sig = tl.sigmoid(gate)
        silu = gate * sig
        grad_gate = grad * up * sig * (1.0 + gate * (1.0 - sig))
        dtype = grad_h_ptr.dtype.element_ty
        base = grad_h_ptr + row * grad_h_stride
        grad_gate = grad_gate.to(dtype)
        grad_up = (grad * silu).to(dtype)
        tl.store(base + cols, grad_gate, mask=mask)
        tl.store(base + inter + cols, grad_up, mask=mask)
        if HAS_AMAX:
            magnitudes = tl.maximum(
                tl.abs(grad_gate.to(tl.float32)), tl.abs(grad_up.to(tl.float32))
            )
            _slot_amax(amax_ptr, row, magnitudes)

    @triton.jit
    def _silu_routed_backward_kernel(
        h_ptr,
        grad_ptr,
        grad_stride,
        perm_ptr,
        weights_ptr,
        grad_h_ptr,
        grad_h_stride,
        act_ptr,
        grad_weights_ptr,
        amax_ptr,
        inter: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """From the unweighted activation gradient ``grad`` of a routed row:
        its routing-weight gradient ``<act, grad>``, the activation ``act``,
        and ``grad_h`` of the weighted gradient (``max |grad_h|`` gathered)."""
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < inter
        gate = tl.load(h_ptr + row * 2 * inter + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        up = tl.load(h_ptr + row * 2 * inter + inter + cols, mask=mask, other=0.0)
        up = up.to(tl.float32)
        grad = tl.load(grad_ptr + row * grad_stride + cols, mask=mask, other=0.0).to(
            tl.float32
        )
        flat = tl.load(perm_ptr + row)
        weight = tl.load(weights_ptr + flat).to(tl.float32)
        sig = tl.sigmoid(gate)
        silu = gate * sig
        act = (silu * up).to(act_ptr.dtype.element_ty)
        tl.store(act_ptr + row * inter + cols, act, mask=mask)
        tl.store(grad_weights_ptr + flat, tl.sum(act.to(tl.float32) * grad, axis=0))
        grad = grad * weight
        dtype = grad_h_ptr.dtype.element_ty
        grad_gate = (grad * up * sig * (1.0 + gate * (1.0 - sig))).to(dtype)
        grad_up = (grad * silu).to(dtype)
        base = grad_h_ptr + row * grad_h_stride
        tl.store(base + cols, grad_gate, mask=mask)
        tl.store(base + inter + cols, grad_up, mask=mask)
        magnitudes = tl.maximum(
            tl.abs(grad_gate.to(tl.float32)), tl.abs(grad_up.to(tl.float32))
        )
        _slot_amax(amax_ptr, row, magnitudes)

    @triton.jit
    def _route_grad_strided_kernel(
        rows_ptr,
        grad_out_ptr,
        perm_ptr,
        weights_ptr,
        grad_rows_ptr,
        grad_rows_stride,
        grad_weights_ptr,
        hidden: tl.constexpr,
        top_k: tl.constexpr,
        amax_ptr,
        BLOCK_H: tl.constexpr,
        HAS_AMAX: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        flat = tl.load(perm_ptr + row)
        token = flat // top_k
        cols = tl.arange(0, BLOCK_H)
        mask = cols < hidden
        grad = tl.load(grad_out_ptr + token * hidden + cols, mask=mask, other=0.0)
        grad = grad.to(tl.float32)
        values = tl.load(rows_ptr + row * hidden + cols, mask=mask, other=0.0)
        weight = tl.load(weights_ptr + flat).to(tl.float32)
        routed = (grad * weight).to(grad_rows_ptr.dtype.element_ty)
        tl.store(grad_rows_ptr + row * grad_rows_stride + cols, routed, mask=mask)
        if HAS_AMAX:
            _slot_amax(amax_ptr, row, tl.abs(routed.to(tl.float32)))
        tl.store(grad_weights_ptr + flat, tl.sum(grad * values.to(tl.float32), axis=0))


def gather_rows_into(src: torch.Tensor, index: torch.Tensor, dst: torch.Tensor) -> None:
    """``dst[i] = src[index[i]]`` for a row-strided ``dst`` view."""
    if triton is None or not src.is_cuda:
        dst.copy_(src.index_select(0, index))
        return
    rows, hidden = dst.shape
    block = min(1024, triton.next_power_of_2(hidden))
    _gather_rows_kernel[(rows, triton.cdiv(hidden, block))](
        src, index, dst, hidden, dst.stride(0), BLOCK=block, num_warps=4
    )


AMAX_SLOTS = 64


def amax_slots(device: torch.device) -> torch.Tensor:
    """Zeroed slots for the fused ``max |x|`` of the kernels below."""
    return torch.zeros(AMAX_SLOTS, dtype=torch.int32, device=device)


def slots_amax(slots: torch.Tensor) -> torch.Tensor:
    """The FP32 ``[1]`` ``max |x|`` gathered in ``slots``."""
    return slots.max().reshape(1).view(torch.float32)


def _fold_amax(slots: torch.Tensor, values: torch.Tensor) -> None:
    top = values.detach().abs().max().float().reshape(1).view(torch.int32)
    slots[:1] = torch.maximum(slots[:1], top)


def silu_gate_into(
    h: torch.Tensor, out: torch.Tensor, amax: torch.Tensor | None = None
) -> None:
    """``amax`` (:func:`amax_slots`) also gathers ``max |out|``."""
    if triton is None or not h.is_cuda:
        out.copy_(silu_gate(h))
        if amax is not None:
            _fold_amax(amax, out)
        return
    total, width = h.shape
    inter = width // 2
    _silu_gate_strided_kernel[(total,)](
        h,
        out,
        inter,
        out.stride(0),
        amax if amax is not None else out,
        BLOCK=triton.next_power_of_2(inter),
        HAS_AMAX=amax is not None,
        num_warps=4,
    )


def silu_gate_backward_into(
    h: torch.Tensor,
    grad: torch.Tensor,
    grad_h: torch.Tensor,
    amax: torch.Tensor | None = None,
) -> None:
    """``amax`` (:func:`amax_slots`) also gathers ``max |grad_h|``."""
    if triton is None or not h.is_cuda:
        grad_h.copy_(silu_gate_backward(h, grad))
        if amax is not None:
            _fold_amax(amax, grad_h)
        return
    total, width = h.shape
    inter = width // 2
    _silu_gate_backward_strided_kernel[(total,)](
        h,
        grad,
        grad.stride(0),
        grad_h,
        grad_h.stride(0),
        inter,
        amax if amax is not None else grad_h,
        BLOCK=triton.next_power_of_2(inter),
        HAS_AMAX=amax is not None,
        num_warps=4,
    )


def silu_routed_backward_into(
    h: torch.Tensor,
    grad: torch.Tensor,
    perm: torch.Tensor,
    weights: torch.Tensor,
    grad_h: torch.Tensor,
    act: torch.Tensor,
    grad_weights: torch.Tensor,
    amax: torch.Tensor,
) -> None:
    """See ``_silu_routed_backward_kernel`` (CUDA only): ``grad`` is a routed
    row's unweighted activation gradient, ``weights`` the flat routing
    weights, ``grad_weights`` (FP32, flat) receives their gradients."""
    total, width = h.shape
    inter = width // 2
    _silu_routed_backward_kernel[(total,)](
        h,
        grad,
        grad.stride(0),
        perm,
        weights,
        grad_h,
        grad_h.stride(0),
        act,
        grad_weights,
        amax,
        inter,
        BLOCK=triton.next_power_of_2(inter),
        num_warps=4,
    )


def route_grad_into(
    rows: torch.Tensor,
    grad_out: torch.Tensor,
    perm: torch.Tensor,
    weights: torch.Tensor,
    top_k: int,
    grad_rows: torch.Tensor,
    amax: torch.Tensor | None = None,
) -> torch.Tensor:
    """:func:`route_grad` writing the row gradients into a row-strided view;
    returns the flat weight gradients. ``amax`` (:func:`amax_slots`) also
    gathers ``max |grad_rows|``."""
    if triton is None or not rows.is_cuda:
        values, grad_weights = route_grad(rows, grad_out, perm, weights, top_k)
        grad_rows.copy_(values)
        if amax is not None:
            _fold_amax(amax, grad_rows)
        return grad_weights
    total, hidden = rows.shape
    grad_weights = torch.empty(total, device=rows.device, dtype=torch.float32)
    _route_grad_strided_kernel[(total,)](
        rows,
        grad_out,
        perm,
        weights,
        grad_rows,
        grad_rows.stride(0),
        grad_weights,
        hidden,
        top_k,
        amax if amax is not None else grad_rows,
        BLOCK_H=triton.next_power_of_2(hidden),
        HAS_AMAX=amax is not None,
        num_warps=8,
    )
    return grad_weights


def concat_buffers(experts: Any, rank: int) -> tuple[torch.Tensor, torch.Tensor]:
    """The layer's ``(W1cat, W2cat)``; on first use the frozen expert weights
    move into them and the parameters become views (no extra copy kept)."""
    if experts.__dict__.get("_gleipnir_released"):
        raise RuntimeError("the BF16 expert weights were released for NVFP4 training")
    cached = experts.__dict__.get("_gleipnir_concat")
    if (
        cached is not None
        and cached[0].shape[1] - experts.gate_up_proj.shape[1] == rank
    ):
        return cached
    buffers = []
    for name in ("gate_up_proj", "down_proj"):
        weight = getattr(experts, name)
        e, out, inp = weight.shape
        buffer = weight.new_zeros(e, out + rank, inp + rank)
        buffer[:, :out, :inp].copy_(weight.detach())
        weight.data = buffer[:, :out, :inp]
        buffers.append(buffer)
    experts.__dict__["_gleipnir_concat"] = tuple(buffers)
    return experts.__dict__["_gleipnir_concat"]


def h_is_cuda(saved: Any) -> bool:
    return bool(saved) and saved[0].is_cuda


class ExpertsLoRACat(torch.autograd.Function):
    """:class:`ExpertsLoRA` with the LoRA terms inside the frozen GEMMs.

    ``lean`` saves only the input, both rank-``r`` projections and the gate/up
    output, and rebuilds the sorted input, the activations and the expert
    outputs in backward (a gather and one grouped GEMM): about a quarter of
    the activation memory, for layers whose activations are kept rather than
    recomputed.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        w1cat: torch.Tensor,
        w2cat: torch.Tensor,
        a1: torch.Tensor,
        b1: torch.Tensor,
        a2: torch.Tensor,
        b2: torch.Tensor,
        s1: float,
        s2: float,
        lean: bool = False,
        refresh: bool = True,
    ) -> torch.Tensor:
        rank = a1.shape[-1]
        o1, i1 = w1cat.shape[1] - rank, w1cat.shape[2] - rank
        o2, i2 = w2cat.shape[1] - rank, w2cat.shape[2] - rank
        if refresh:
            with torch.no_grad():
                w1cat[:, :o1, i1:].copy_(b1.transpose(-2, -1) * s1)
                w1cat[:, o1:, :i1].copy_(a1.transpose(-2, -1))
                w2cat[:, :o2, i2:].copy_(b2.transpose(-2, -1) * s2)
                w2cat[:, o2:, :i2].copy_(a2.transpose(-2, -1))
        # The buffers' copies of A in the model dtype, whatever the factors' dtype.
        a1 = w1cat[:, o1:, :i1].transpose(-2, -1)
        a2 = w2cat[:, o2:, :i2].transpose(-2, -1)
        top_k = top_k_index.shape[-1]
        experts = w1cat.shape[0]
        expert_ids, perm = torch.sort(top_k_index.reshape(-1))
        counts_input = expert_ids.int() if expert_ids.is_cuda else expert_ids.float()
        counts = torch.histc(counts_input, bins=experts, min=0, max=experts - 1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.numel(), device=perm.device)
        rows = perm.numel()
        xcat = x.new_empty(rows, i1 + rank)
        gather_rows_into(x, perm // top_k, xcat[:, :i1])
        xcat[:, i1:] = _gmm(xcat[:, :i1], a1, offsets)
        h = _gmm(xcat, w1cat[:, :o1].transpose(-2, -1), offsets)
        acat = h.new_empty(rows, i2 + rank)
        silu_gate_into(h, acat[:, :i2])
        acat[:, i2:] = _gmm(acat[:, :i2], a2, offsets)
        y = _gmm(acat, w2cat[:, :o2].transpose(-2, -1), offsets)
        weights = top_k_weights.reshape(-1).contiguous()
        out = combine_rows(y, inverse, weights, top_k)
        if lean:
            saved = (x, xcat[:, i1:].clone(), h, acat[:, i2:].clone())
        else:
            saved = (xcat, h, acat, y)
        ctx.save_for_backward(perm, inverse, offsets, weights, w1cat, w2cat, *saved)
        ctx.factor_dtype = b1.dtype
        ctx.lean = lean
        ctx.scales = (s1, s2)
        ctx.top_k = top_k
        ctx.weights_dtype = top_k_weights.dtype
        ctx.weights_shape = top_k_weights.shape
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        return _cat_backward(ctx, grad_out, _recompute_bf16)


def _recompute_bf16(ctx, acat, w2cat, offsets, o2, i2, perm):
    return _gmm(acat, w2cat[:, :o2].transpose(-2, -1), offsets)


def _cat_backward(ctx: Any, grad_out: torch.Tensor, recompute_y: Any):
    """:class:`ExpertsLoRACat`'s backward: BF16 throughout, the frozen
    weights and LoRA factors from the concatenated buffers. ``recompute_y``
    rebuilds the expert outputs for the routing-weight gradient (lean)."""
    perm, inverse, offsets, weights, w1cat, w2cat, *saved = ctx.saved_tensors
    s1, s2 = ctx.scales
    top_k = ctx.top_k
    rank = saved[1].shape[1] if ctx.lean else w1cat.shape[1] - saved[1].shape[1]
    o1, i1 = w1cat.shape[1] - rank, w1cat.shape[2] - rank
    o2, i2 = w2cat.shape[1] - rank, w2cat.shape[2] - rank
    gathered = ctx.lean and GATHERED_K_MM[0] is not None and h_is_cuda(saved)
    if ctx.lean:
        x, low1, h, low2 = saved
        rows = h.shape[0]
        if not gathered:
            xcat = x.new_empty(rows, i1 + rank)
            gather_rows_into(x, perm // top_k, xcat[:, :i1])
            xcat[:, i1:] = low1
        acat = h.new_empty(rows, i2 + rank)
        silu_gate_into(h, acat[:, :i2])
        acat[:, i2:] = low2
        y = recompute_y(ctx, acat, w2cat, offsets, o2, i2, perm)
    else:
        xcat, h, acat, y = saved
        rows = y.shape[0]
    grad_out = grad_out.contiguous()
    grad_ycat = y.new_empty(rows, o2 + rank)
    grad_weights = route_grad_into(y, grad_out, perm, weights, top_k, grad_ycat[:, :o2])
    grad_y = grad_ycat[:, :o2]
    grad_low2 = _gmm(grad_y, w2cat[:, :o2, i2:], offsets)  # s2 dy B2ᵀ
    grad_ycat[:, o2:] = grad_low2
    grad_act = _gmm(grad_ycat, w2cat[:, :, :i2], offsets)
    grad_b2 = _gmm(acat[:, i2:].t(), grad_y, offsets).mul_(s2)
    grad_a2 = _gmm(acat[:, :i2].t(), grad_low2, offsets)
    grad_hcat = h.new_empty(rows, o1 + rank)
    silu_gate_backward_into(h, grad_act, grad_hcat[:, :o1])
    grad_h = grad_hcat[:, :o1]
    grad_low1 = _gmm(grad_h, w1cat[:, :o1, i1:], offsets)  # s1 dh B1ᵀ
    grad_hcat[:, o1:] = grad_low1
    grad_x_sorted = _gmm(grad_hcat, w1cat[:, :, :i1], offsets)
    if gathered:
        grad_b1 = _gmm(low1.t(), grad_h, offsets).mul_(s1)
        grad_a1 = GATHERED_K_MM[0](x.t(), grad_low1, offsets, perm // top_k)
    else:
        grad_b1 = _gmm(xcat[:, i1:].t(), grad_h, offsets).mul_(s1)
        grad_a1 = _gmm(xcat[:, :i1].t(), grad_low1, offsets)
    grad_x = combine_rows(grad_x_sorted, inverse, None, top_k)
    grad_weights = grad_weights.to(ctx.weights_dtype).view(ctx.weights_shape)
    factor = ctx.factor_dtype
    return (
        grad_x,
        None,
        grad_weights,
        None,
        None,
        grad_a1.to(factor),
        grad_b1.to(factor),
        grad_a2.to(factor),
        grad_b2.to(factor),
        None,
        None,
        None,
        None,
    )


def _fp4_backward(ctx: Any, grad_out: torch.Tensor):
    """:class:`ExpertsLoRAFP4`'s backward with NVFP4 input gradients.

    The routed gradient rows are quantized straight from the token gradients
    (stochastic rounding, Four Over Six) and never materialised in BF16. The
    expert outputs are not recomputed: a row's routing-weight gradient
    ``<g, y>`` equals ``<act, g W2 + (g s2 B2ᵀ) A2ᵀ>``, the unweighted
    activation gradient the input-gradient GEMM makes anyway; the routing
    weight multiplies in afterwards.
    """
    from gleipnir.kernels import nvfp4

    perm, inverse, offsets, weights, x, low1, h, low2 = ctx.saved_tensors
    b1s, a1t, b2s, a2t = ctx.slots
    s1, s2 = ctx.scales
    top_k = ctx.top_k
    rank = low1.shape[1]
    o1, i1 = b1s.shape[1], a1t.shape[2]
    o2, i2 = b2s.shape[1], a2t.shape[2]
    rows = h.shape[0]
    grad_out = grad_out.contiguous()
    src = (perm // top_k).to(torch.int32)
    gathered = GATHERED_M_MM[0] is not None and GATHERED_K_MM[0] is not None
    if not gathered:
        g_rows = grad_out.new_empty(rows, o2)
        gather_rows_into(grad_out, perm // top_k, g_rows)
    quantized = nvfp4.quantize(
        grad_out,
        src_rows=src,
        sf_rows=ctx.sf_rows,
        tiles=ctx.tiles,
        x_amax=nvfp4.amax(grad_out),
        stochastic=True,
        seed=nvfp4.next_seed(),
        four_over_six=True,
    )
    lora_b2 = b2s  # s2 B2ᵀ
    if gathered:
        grad_low2 = GATHERED_M_MM[0](grad_out, lora_b2, offsets, src)
    else:
        grad_low2 = _gmm(g_rows, lora_b2, offsets)
    grad_act = _gmm(grad_low2, a2t, offsets)
    grad_act = nvfp4.grouped_mm(
        quantized, ctx.fp4_weights[3], ctx.cu, grad_act, add=grad_act
    )
    act = h.new_empty(rows, i2)
    grad_hcat = h.new_empty(rows, o1 + rank)
    grad_weights = torch.empty(rows, device=h.device, dtype=torch.float32)
    h_slots = amax_slots(h.device)
    silu_routed_backward_into(
        h, grad_act, perm, weights, grad_hcat[:, :o1], act, grad_weights, h_slots
    )
    routed_weights = weights[perm].to(grad_low2.dtype)[:, None]
    grad_low2 = grad_low2 * routed_weights
    grad_a2 = _gmm(act.t(), grad_low2, offsets)
    weighted_low2 = low2 * routed_weights
    if gathered:  # s2 low2ᵀ (w g), the token gradients gathered as loaded
        grad_b2 = GATHERED_K_MM[0](grad_out.t(), weighted_low2, offsets, src)
        grad_b2 = grad_b2.transpose(1, 2).mul(s2)
    else:
        grad_b2 = _gmm(weighted_low2.t(), g_rows, offsets).mul_(s2)
    grad_h = grad_hcat[:, :o1]
    grad_low1 = _gmm(grad_h, b1s, offsets)  # s1 dh B1ᵀ
    grad_x_sorted = _fp4_dgrad(
        ctx,
        grad_h,
        slots_amax(h_slots),
        grad_low1,
        a1t,
        ctx.fp4_weights[2],
        offsets,
    )
    grad_b1 = _gmm(low1.t(), grad_h, offsets).mul_(s1)
    if gathered:
        grad_a1 = GATHERED_K_MM[0](x.t(), grad_low1, offsets, perm // top_k)
    else:
        xs = x.new_empty(rows, i1)
        gather_rows_into(x, perm // top_k, xs)
        grad_a1 = _gmm(xs.t(), grad_low1, offsets)
    grad_x = combine_rows(grad_x_sorted, inverse, None, top_k)
    grad_weights = grad_weights.to(ctx.weights_dtype).view(ctx.weights_shape)
    factor = ctx.factor_dtype
    return (
        grad_x,
        grad_weights,
        grad_a1.to(factor),
        grad_b1.to(factor),
        grad_a2.to(factor),
        grad_b2.to(factor),
    )


def _fp4_weights(w1cat: torch.Tensor, w2cat: torch.Tensor, o1, i1, o2, i2) -> tuple:
    """The frozen expert weights in NVFP4 along their inputs, with Four Over
    Six scales, made once per buffer pair."""
    from gleipnir.kernels import nvfp4

    # Kept on the buffer itself: an address could be reused once it is freed.
    cached = getattr(w1cat, "_gleipnir_fp4", None)
    if cached is None:
        cached = (
            nvfp4.quantize_weight(w1cat[:, :o1, :i1], four_over_six=True),
            nvfp4.quantize_weight(w2cat[:, :o2, :i2], four_over_six=True),
        )
        w1cat._gleipnir_fp4 = cached
    return cached


def fp4_state(experts: Any, rank: int) -> dict:
    """A layer's state for :class:`ExpertsLoRAFP4`, made on first use: the
    NVFP4 copies of the frozen weights along their inputs and outputs (Four
    Over Six scales), the BF16 LoRA slots (``s1 B1ᵀ [E, o1, r]``,
    ``A1ᵀ [E, r, i1]``, ``s2 B2ᵀ``, ``A2ᵀ``) and the activation scales.

    With :data:`FP4_RELEASE` the BF16 weights then leave the GPU: each
    parameter keeps its shape over a single element, so no device move
    brings them back, and the BF16 paths refuse the layer.
    """
    from gleipnir.kernels import nvfp4

    state = experts.__dict__.get("_gleipnir_fp4_state")
    if state is not None and state["rank"] == rank:
        return state
    if experts.__dict__.get("_gleipnir_released"):
        raise RuntimeError("the BF16 expert weights were released for NVFP4 training")
    w1 = experts.gate_up_proj.detach()
    w2 = experts.down_proj.detach()
    with torch.no_grad():
        fp4 = (
            nvfp4.quantize_weight(w1, four_over_six=True),
            nvfp4.quantize_weight(w2, four_over_six=True),
            nvfp4.quantize_weight(w1.transpose(1, 2), four_over_six=True),
            nvfp4.quantize_weight(w2.transpose(1, 2), four_over_six=True),
        )
    e, o1, i1 = w1.shape
    o2, i2 = w2.shape[1:]
    slots = (
        w1.new_zeros(e, o1, rank),
        w1.new_zeros(e, rank, i1),
        w1.new_zeros(e, o2, rank),
        w1.new_zeros(e, rank, i2),
    )
    state = {"rank": rank, "fp4": fp4, "slots": slots, "key": None, "released_bytes": 0}
    _activation_scales(state, w1.device)
    if FP4_RELEASE[0]:
        released = 0
        for name in ("gate_up_proj", "down_proj"):
            parameter = getattr(experts, name)
            released += parameter.numel() * parameter.element_size()
            placeholder = torch.zeros(
                (1, 1, 1), dtype=parameter.dtype, device=parameter.device
            )
            parameter.data = placeholder.expand(parameter.shape)
        experts.__dict__.pop("_gleipnir_concat", None)
        experts.__dict__.pop("_gleipnir_concat_key", None)
        experts.__dict__["_gleipnir_released"] = True
        state["released_bytes"] = released
    experts.__dict__["_gleipnir_fp4_state"] = state
    return state


def _activation_scale(
    scales: dict, role: int, inputs: torch.Tensor, observed: torch.Tensor | None = None
) -> torch.Tensor:
    """The fixed ``max |x|`` of activation ``role`` (0: expert inputs, 1: the
    down projection's inputs) as a ``[1]`` tensor; records the largest
    observed ratio of ``max |x|`` to it (above 1: saturated values)."""
    from gleipnir.kernels import nvfp4

    if observed is None:
        observed = nvfp4.amax(inputs)
    fixed = scales["amax"][role : role + 1]
    if FP4_CALIBRATING[0]:
        bound = torch.exp2(
            torch.ceil(torch.log2(observed.clamp_min(1e-30) * FP4_HEADROOM))
        )
        torch.maximum(fixed, bound, out=fixed)
    elif not scales["calibrated"]:
        raise RuntimeError(
            "NVFP4 experts ran before their activation scales were calibrated"
        )
    ratio = scales["peak_ratio"][role : role + 1]
    torch.maximum(ratio, observed / fixed, out=ratio)
    return fixed


def _activation_scales(store: dict, device: torch.device) -> dict:
    """The calibrated activation scales kept in ``store`` (a buffer's or a
    layer's NVFP4 state's attributes)."""
    scales = store.get("_gleipnir_fp4_scales")
    if scales is None:
        scales = {
            "amax": torch.zeros(2, device=device),
            "peak_ratio": torch.zeros(2, device=device),
            "calibrated": False,
        }
        store["_gleipnir_fp4_scales"] = scales
    if FP4_CALIBRATING[0]:
        scales["calibrated"] = True
    return scales


def _fp4_projection(
    inputs: torch.Tensor,
    low: torch.Tensor,
    lora_b: torch.Tensor,
    weight: Any,
    cu: torch.Tensor,
    sf_rows: torch.Tensor,
    tiles: int,
    offsets: torch.Tensor,
    x_amax: torch.Tensor,
    src_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """``Q(inputs) Q(W)ᵀ + low (s Bᵀ)ᵀ``: the frozen product in NVFP4 (tensor
    scale from ``x_amax``) with the BF16 LoRA term added in the GEMM's
    epilogue. ``src_rows`` gathers the input rows (expert order)."""
    from gleipnir.kernels import nvfp4

    out = _gmm(low, lora_b, offsets)
    if src_rows is None:
        quantized = nvfp4.quantize(inputs, sf_rows=sf_rows, tiles=tiles, x_amax=x_amax)
    else:
        quantized = nvfp4.gather(
            nvfp4.quantize(inputs, x_amax=x_amax), src_rows, sf_rows, tiles
        )
    return nvfp4.grouped_mm(quantized, weight, cu, out, add=out)


def _fp4_dgrad(
    ctx: Any,
    grad: torch.Tensor,
    grad_amax: torch.Tensor,
    low: torch.Tensor,
    a_t: torch.Tensor,
    weight_t: Any,
    offsets,
) -> torch.Tensor:
    """``Q(grad) Q(Wᵀ)ᵀ + low Aᵀ``: a frozen input gradient in NVFP4 (the
    gradient stochastically rounded, Four Over Six scales) with the BF16 LoRA
    term in the epilogue."""
    from gleipnir.kernels import nvfp4

    out = _gmm(low, a_t, offsets)
    quantized = nvfp4.quantize(
        grad,
        sf_rows=ctx.sf_rows,
        tiles=ctx.tiles,
        x_amax=grad_amax,
        stochastic=True,
        seed=nvfp4.next_seed(),
        four_over_six=True,
    )
    return nvfp4.grouped_mm(quantized, weight_t, ctx.cu, out, add=out)


def _recompute_fp4(ctx, acat, w2cat, offsets, o2, i2, perm):
    w2 = ctx.fp4_weights[1]
    return _fp4_projection(
        acat[:, :i2],
        acat[:, i2:],
        w2cat[:, :o2, i2:].transpose(-2, -1),
        w2,
        ctx.cu,
        ctx.sf_rows,
        ctx.tiles,
        offsets,
        ctx.act_amax,
    )


class ExpertsLoRACatFP4(torch.autograd.Function):
    """:class:`ExpertsLoRACat` with its frozen forward GEMMs in NVFP4.

    The token rows and the activations are quantized to NVFP4 (1x16 blocks,
    round-to-nearest, fixed calibrated tensor scales, as an NVFP4 serving
    stack does) and multiplied with
    NVFP4 copies of the frozen expert weights; the LoRA terms stay BF16 and
    are added in the GEMMs' epilogue. The backward is the BF16 one, through
    the BF16 weights (a straight-through estimate of the quantization), except
    that the lean recompute of the expert outputs, which the routing-weight
    gradient reads, repeats the NVFP4 forward. Always lean.
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        w1cat: torch.Tensor,
        w2cat: torch.Tensor,
        a1: torch.Tensor,
        b1: torch.Tensor,
        a2: torch.Tensor,
        b2: torch.Tensor,
        s1: float,
        s2: float,
        lean: bool = True,
        refresh: bool = True,
    ) -> torch.Tensor:
        from gleipnir.kernels import nvfp4

        rank = a1.shape[-1]
        o1, i1 = w1cat.shape[1] - rank, w1cat.shape[2] - rank
        o2, i2 = w2cat.shape[1] - rank, w2cat.shape[2] - rank
        if refresh:
            with torch.no_grad():
                w1cat[:, :o1, i1:].copy_(b1.transpose(-2, -1) * s1)
                w1cat[:, o1:, :i1].copy_(a1.transpose(-2, -1))
                w2cat[:, :o2, i2:].copy_(b2.transpose(-2, -1) * s2)
                w2cat[:, o2:, :i2].copy_(a2.transpose(-2, -1))
        a1 = w1cat[:, o1:, :i1].transpose(-2, -1)
        a2 = w2cat[:, o2:, :i2].transpose(-2, -1)
        fp4 = _fp4_weights(w1cat, w2cat, o1, i1, o2, i2)
        fp4_w1, fp4_w2 = fp4
        top_k = top_k_index.shape[-1]
        experts = w1cat.shape[0]
        expert_ids, perm = torch.sort(top_k_index.reshape(-1))
        counts = torch.histc(expert_ids.int(), bins=experts, min=0, max=experts - 1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        cu = torch.nn.functional.pad(offsets, (1, 0))
        sf_rows, tiles = nvfp4.padded_rows(expert_ids, cu)
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.numel(), device=perm.device)
        rows = perm.numel()
        src = (perm // top_k).to(torch.int32)
        if GATHERED_M_MM[0] is not None:
            low1 = GATHERED_M_MM[0](x, a1, offsets, src)
        else:
            xs = x.new_empty(rows, i1)
            gather_rows_into(x, perm // top_k, xs)
            low1 = _gmm(xs, a1, offsets)
            del xs
        scales = _activation_scales(w1cat.__dict__, w1cat.device)
        h = _fp4_projection(
            x,
            low1,
            w1cat[:, :o1, i1:].transpose(-2, -1),
            fp4_w1,
            cu,
            sf_rows,
            tiles,
            offsets,
            _activation_scale(scales, 0, x),
            src_rows=src,
        )
        acat = h.new_empty(rows, i2 + rank)
        act_slots = amax_slots(h.device)
        silu_gate_into(h, acat[:, :i2], act_slots)
        acat[:, i2:] = _gmm(acat[:, :i2], a2, offsets)
        act_amax = _activation_scale(scales, 1, acat[:, :i2], slots_amax(act_slots))
        y = _fp4_projection(
            acat[:, :i2],
            acat[:, i2:],
            w2cat[:, :o2, i2:].transpose(-2, -1),
            fp4_w2,
            cu,
            sf_rows,
            tiles,
            offsets,
            act_amax,
        )
        weights = top_k_weights.reshape(-1).contiguous()
        out = combine_rows(y, inverse, weights, top_k)
        ctx.save_for_backward(
            perm,
            inverse,
            offsets,
            weights,
            w1cat,
            w2cat,
            x,
            low1,
            h,
            acat[:, i2:].clone(),
        )
        ctx.fp4_weights = fp4
        ctx.act_amax = act_amax
        ctx.cu, ctx.sf_rows, ctx.tiles = cu, sf_rows, tiles
        ctx.factor_dtype = b1.dtype
        ctx.lean = True
        ctx.scales = (s1, s2)
        ctx.top_k = top_k
        ctx.weights_dtype = top_k_weights.dtype
        ctx.weights_shape = top_k_weights.shape
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        return _cat_backward(ctx, grad_out, _recompute_fp4)


class ExpertsLoRAFP4(torch.autograd.Function):
    """Routed experts with NVFP4 forward and input-gradient GEMMs over a
    layer's :func:`fp4_state` (see :func:`_fp4_backward`): the BF16 weights
    are not read, and with :data:`FP4_RELEASE` not kept. Always lean."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        a1: torch.Tensor,
        b1: torch.Tensor,
        a2: torch.Tensor,
        b2: torch.Tensor,
        s1: float,
        s2: float,
        state: dict,
        refresh: bool,
    ) -> torch.Tensor:
        from gleipnir.kernels import nvfp4

        b1s, a1t, b2s, a2t = state["slots"]
        if refresh:
            with torch.no_grad():
                b1s.copy_(b1.transpose(-2, -1) * s1)
                a1t.copy_(a1.transpose(-2, -1))
                b2s.copy_(b2.transpose(-2, -1) * s2)
                a2t.copy_(a2.transpose(-2, -1))
        fp4_w1, fp4_w2 = state["fp4"][:2]
        i2 = a2t.shape[2]
        top_k = top_k_index.shape[-1]
        experts = a1t.shape[0]
        expert_ids, perm = torch.sort(top_k_index.reshape(-1))
        counts = torch.histc(expert_ids.int(), bins=experts, min=0, max=experts - 1)
        offsets = torch.cumsum(counts, dim=0, dtype=torch.int32)
        cu = torch.nn.functional.pad(offsets, (1, 0))
        sf_rows, tiles = nvfp4.padded_rows(expert_ids, cu)
        inverse = torch.empty_like(perm)
        inverse[perm] = torch.arange(perm.numel(), device=perm.device)
        rows = perm.numel()
        src = (perm // top_k).to(torch.int32)
        if GATHERED_M_MM[0] is not None:
            low1 = GATHERED_M_MM[0](x, a1t.transpose(-2, -1), offsets, src)
        else:
            xs = x.new_empty(rows, x.shape[1])
            gather_rows_into(x, perm // top_k, xs)
            low1 = _gmm(xs, a1t.transpose(-2, -1), offsets)
            del xs
        scales = _activation_scales(state, x.device)
        h = _fp4_projection(
            x,
            low1,
            b1s.transpose(-2, -1),
            fp4_w1,
            cu,
            sf_rows,
            tiles,
            offsets,
            _activation_scale(scales, 0, x),
            src_rows=src,
        )
        acat = h.new_empty(rows, i2 + a2t.shape[1])
        act_slots = amax_slots(h.device)
        silu_gate_into(h, acat[:, :i2], act_slots)
        acat[:, i2:] = _gmm(acat[:, :i2], a2t.transpose(-2, -1), offsets)
        act_amax = _activation_scale(scales, 1, acat[:, :i2], slots_amax(act_slots))
        y = _fp4_projection(
            acat[:, :i2],
            acat[:, i2:],
            b2s.transpose(-2, -1),
            fp4_w2,
            cu,
            sf_rows,
            tiles,
            offsets,
            act_amax,
        )
        weights = top_k_weights.reshape(-1).contiguous()
        out = combine_rows(y, inverse, weights, top_k)
        ctx.save_for_backward(
            perm, inverse, offsets, weights, x, low1, h, acat[:, i2:].clone()
        )
        ctx.slots = state["slots"]
        ctx.fp4_weights = state["fp4"]
        ctx.cu, ctx.sf_rows, ctx.tiles = cu, sf_rows, tiles
        ctx.factor_dtype = b1.dtype
        ctx.scales = (s1, s2)
        ctx.top_k = top_k
        ctx.weights_dtype = top_k_weights.dtype
        ctx.weights_shape = top_k_weights.shape
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
        grad_x, grad_weights, grad_a1, grad_b1, grad_a2, grad_b2 = _fp4_backward(
            ctx, grad_out
        )
        return (
            grad_x,
            None,
            grad_weights,
            grad_a1,
            grad_b1,
            grad_a2,
            grad_b2,
            None,
            None,
            None,
            None,
        )


def experts_forward_concat(
    experts: Any,
    gate_up: tuple[torch.Tensor, torch.Tensor, float],
    down: tuple[torch.Tensor, torch.Tensor, float],
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    *,
    lean: bool = False,
) -> torch.Tensor:
    """:func:`experts_forward` through :class:`ExpertsLoRACat`.

    The factors may be the adapter's FP32 masters: the buffers hold their
    model-dtype copies, remade only when a factor changes (an optimizer step).
    """
    dtype = experts.gate_up_proj.dtype
    a1, b1, s1 = gate_up
    a2, b2, s2 = down
    if a1.shape[-1] != a2.shape[-1]:
        raise ValueError("concatenated expert LoRA needs one rank for both projections")
    if FP4_FORWARD[0] and FP4_DGRAD[0]:
        state = fp4_state(experts, a1.shape[-1])
        key = tuple((t.data_ptr(), t._version, t.dtype) for t in (a1, b1, a2, b2))
        key += (s1, s2)
        refresh = state["key"] != key
        state["key"] = key
        return ExpertsLoRAFP4.apply(
            hidden_states.to(dtype).contiguous(),
            top_k_index,
            top_k_weights,
            a1,
            b1,
            a2,
            b2,
            s1,
            s2,
            state,
            refresh,
        )
    w1cat, w2cat = concat_buffers(experts, a1.shape[-1])
    key = tuple((t.data_ptr(), t._version, t.dtype) for t in (a1, b1, a2, b2)) + (
        s1,
        s2,
        w1cat.data_ptr(),
        w2cat.data_ptr(),
    )
    refresh = experts.__dict__.get("_gleipnir_concat_key") != key
    experts.__dict__["_gleipnir_concat_key"] = key
    function = ExpertsLoRACatFP4 if FP4_FORWARD[0] else ExpertsLoRACat
    return function.apply(
        hidden_states.to(dtype).contiguous(),
        top_k_index,
        top_k_weights,
        w1cat,
        w2cat,
        a1,
        b1,
        a2,
        b2,
        s1,
        s2,
        lean,
        refresh,
    )

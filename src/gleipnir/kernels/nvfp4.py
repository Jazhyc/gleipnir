"""NVFP4 quantization and grouped GEMMs for the Qwen 4 expert path.

NVFP4 stores E2M1 values in blocks of 16 along the contraction dimension, each
with an E4M3 scale, and one FP32 scale per tensor (``amax / (448 * 6)``).
:func:`quantize` follows QuACK's reference quantizer
(``quack.blockscaled.quantize.to_nvfp4``) bit for bit with round-to-nearest,
or rounds stochastically (for gradients). It writes the scale factors straight
into the 128x4 blocked layout QuACK's block-scaled GEMMs read, optionally at
padded row positions (a grouped GEMM's per-expert scale segments start on
128-row tiles) and from gathered source rows.

:func:`grouped_mm` runs QuACK's block-scaled grouped GEMM (``varlen_m``):
``out[rows of expert e] (+)= A[rows] @ W[e]^T`` with ``A`` and ``W`` in
NVFP4. QuACK tunes on every new shape, so each role (the shape with its row
count bucketed) is tuned once, on scratch output, and later calls run that
configuration.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from typing import Any

import torch

try:
    import triton
    import triton.language as tl
except ImportError:  # CPU environments
    triton = None

E4M3_MAX = 448.0
E2M1_MAX = 6.0
E4M3_TINY = float(torch.finfo(torch.float8_e4m3fn).tiny)
BLOCK = 16
TILE = 128
BLOCK_ROWS, GROUPS, NUM_WARPS = 16, 4, 4


if triton is not None:

    @triton.jit
    def _rn_x4(e0, e1, e2, e3):
        """Round-to-nearest-even of four floats to E2M1 (``e0`` in the lowest
        nibble), saturating: two of sm_100a's ``cvt ... e2m1x2``."""
        return tl.inline_asm_elementwise(
            asm=(
                "{ .reg .b8 a, b; .reg .b16 c, d;"
                " cvt.rn.satfinite.e2m1x2.f32 a, $2, $1;"
                " cvt.rn.satfinite.e2m1x2.f32 b, $4, $3;"
                " cvt.u16.u8 c, a; cvt.u16.u8 d, b; shl.b16 d, d, 8;"
                " or.b16 c, c, d; cvt.u32.u16 $0, c; }"
            ),
            constraints="=r,r,r,r,r",
            args=[e0, e1, e2, e3],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _rs_x4(e0, e1, e2, e3, bits):
        """Stochastic rounding of four floats to E2M1 with 32 random bits
        (sm_100a's ``cvt.rs``), saturating; ``e0`` in the lowest nibble."""
        return tl.inline_asm_elementwise(
            asm=(
                "{ .reg .b16 c;"
                " cvt.rs.satfinite.e2m1x4.f32 c, {$4, $3, $2, $1}, $5;"
                " cvt.u32.u16 $0, c; }"
            ),
            constraints="=r,r,r,r,r,r",
            args=[e0, e1, e2, e3, bits],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )

    @triton.jit
    def _sq_error_x2(a, b):
        """Squared round-to-nearest E2M1 error of two values already scaled
        into [-6, 6]: a hardware round trip through E2M1 to FP16."""
        both = tl.inline_asm_elementwise(
            asm=(
                "{ .reg .b8 t;"
                " cvt.rn.satfinite.e2m1x2.f32 t, $2, $1;"
                " cvt.rn.f16x2.e2m1x2 $0, t; }"
            ),
            constraints="=r,r,r",
            args=[a, b],
            dtype=tl.int32,
            is_pure=True,
            pack=1,
        )
        qa = (both & 0xFFFF).to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        qb = (
            ((both >> 16) & 0xFFFF)
            .to(tl.uint16)
            .to(tl.float16, bitcast=True)
            .to(tl.float32)
        )
        return (a - qa) * (a - qa) + (b - qb) * (b - qb)

    @triton.jit
    def _block_error(e0, e1, e2, e3, recip):
        """Squared error (in units of ``1/recip``) of a block rounded to E2M1."""
        v0 = tl.minimum(tl.maximum(e0 * recip, -6.0), 6.0)
        v1 = tl.minimum(tl.maximum(e1 * recip, -6.0), 6.0)
        v2 = tl.minimum(tl.maximum(e2 * recip, -6.0), 6.0)
        v3 = tl.minimum(tl.maximum(e3 * recip, -6.0), 6.0)
        return tl.sum(_sq_error_x2(v0, v1) + _sq_error_x2(v2, v3), axis=3)

    @triton.jit
    def _hash(index, seed):
        """32 random bits per index (murmur3's finalizer)."""
        h = (index * -1640531535 + seed).to(tl.uint32)
        h = h ^ (h >> 16)
        h = h * 0x85EBCA6B
        h = h ^ (h >> 13)
        h = h * 0xC2B2AE35
        return h ^ (h >> 16)

    @triton.jit
    def _amax_kernel(
        x_ptr,
        out_ptr,
        rows,
        row_words,
        stride_words,
        BR: tl.constexpr,
        BW: tl.constexpr,
    ):
        """``max |x|`` of BF16 rows read as 64-bit words (``row_words`` a row,
        rows ``stride_words`` apart): with the sign bits cleared, BF16
        magnitudes order as their integer bits."""
        r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
        c = tl.program_id(1) * BW + tl.arange(0, BW)
        live = (r[:, None] < rows) & (c[None, :] < row_words)
        w = tl.load(x_ptr + r[:, None] * stride_words + c[None, :], mask=live, other=0)
        w = w & 0x7FFF7FFF7FFF7FFF
        m = tl.maximum(
            tl.maximum(w & 0xFFFF, (w >> 16) & 0xFFFF),
            tl.maximum((w >> 32) & 0xFFFF, (w >> 48) & 0xFFFF),
        )
        tl.atomic_max(out_ptr, tl.max(tl.max(m, axis=1), axis=0).to(tl.int32))

    @triton.jit
    def _gather_kernel(
        q_ptr,
        sf_ptr,
        src_ptr,
        out_q_ptr,
        out_sf_ptr,
        sf_row_ptr,
        rows,
        K: tl.constexpr,
        BR: tl.constexpr,
    ):
        """Copies quantized rows ``src`` (scales in token tiles) to rows
        ``r`` (scales in the padded tiles ``sf_row``)."""
        r = tl.program_id(0) * BR + tl.arange(0, BR)
        live = r < rows
        src = tl.load(src_ptr + r, mask=live, other=0).to(tl.int64)
        p = tl.load(sf_row_ptr + r, mask=live, other=0).to(tl.int64)
        w = tl.arange(0, K // 16)  # 64-bit words of a row's K/2 bytes
        words = tl.load(
            q_ptr + src[:, None] * (K // 16) + w[None, :], mask=live[:, None]
        )
        tl.store(
            out_q_ptr + r.to(tl.int64)[:, None] * (K // 16) + w[None, :],
            words,
            mask=live[:, None],
        )
        g = tl.arange(0, K // 64)
        source = (
            ((src[:, None] // 128) * (K // 64) + g[None, :]) * 128
            + (src[:, None] % 32) * 4
            + (src[:, None] % 128) // 32
        )
        target = (
            ((p[:, None] // 128) * (K // 64) + g[None, :]) * 128
            + (p[:, None] % 32) * 4
            + (p[:, None] % 128) // 32
        )
        scales = tl.load(sf_ptr + source, mask=live[:, None])
        tl.store(out_sf_ptr + target, scales, mask=live[:, None])

    @triton.jit
    def _quantize_kernel(
        x_ptr,
        x_stride,
        src_ptr,
        q_ptr,
        sf_ptr,
        sf_row_ptr,
        amax_ptr,
        rows,
        seed,
        K: tl.constexpr,
        BR: tl.constexpr,
        G: tl.constexpr,
        HAS_SRC: tl.constexpr,
        HAS_SF_ROW: tl.constexpr,
        STOCHASTIC: tl.constexpr,
        FOUR_OVER_SIX: tl.constexpr,
        TENSOR_RECIP: tl.constexpr,
    ):
        """Rows ``[BR]`` x ``G`` groups of 64 elements (4 blocks of 16). Four
        bf16 load as one 64-bit word: its lowest 16 bits are the first."""
        pid_r = tl.program_id(0)
        pid_k = tl.program_id(1)
        r = pid_r * BR + tl.arange(0, BR)
        live = r < rows
        if HAS_SRC:
            src = tl.load(src_ptr + r, mask=live, other=0).to(tl.int64)
        else:
            src = r.to(tl.int64)
        g = pid_k * G + tl.arange(0, G)
        b = tl.arange(0, 4)
        i = tl.arange(0, 4)
        # word index within the row: (group * 4 + block) * 4 + quad
        word = (g[None, :, None, None] * 4 + b[None, None, :, None]) * 4 + i[
            None, None, None, :
        ]
        live4 = live[:, None, None, None]
        words = tl.load(
            x_ptr + (src * (x_stride // 4))[:, None, None, None] + word,
            mask=live4,
            other=0,
        )
        low = words.to(tl.int32)
        high = (words >> 32).to(tl.int32)
        e0 = (low << 16).to(tl.float32, bitcast=True)
        e1 = (low & -65536).to(tl.float32, bitcast=True)
        e2 = (high << 16).to(tl.float32, bitcast=True)
        e3 = (high & -65536).to(tl.float32, bitcast=True)
        # As torch computes QuACK's reference: dividing by a Python scalar is
        # multiplying by its rounded reciprocal; tensor divisions are exact.
        pts = tl.load(amax_ptr) * TENSOR_RECIP
        block_max = tl.max(
            tl.maximum(
                tl.maximum(tl.abs(e0), tl.abs(e1)), tl.maximum(tl.abs(e2), tl.abs(e3))
            ),
            axis=3,
        )
        scaled = tl.math.div_rn(block_max * 0.16666666666666666, pts)
        scaled = tl.minimum(tl.maximum(scaled, 0.015625), 448.0)
        s8 = scaled.to(tl.float8e4nv)
        recip = tl.math.div_rn(tl.math.div_rn(1.0, pts), s8.to(tl.float32))[
            :, :, :, None
        ]
        if FOUR_OVER_SIX:
            # Four Over Six: also try the block maximum at 4, where E2M1's
            # grid is finer near the top, and keep the smaller error.
            scaled4 = tl.math.div_rn(block_max * 0.25, pts)
            scaled4 = tl.minimum(tl.maximum(scaled4, 0.015625), 448.0)
            s8_4 = scaled4.to(tl.float8e4nv)
            recip4 = tl.math.div_rn(tl.math.div_rn(1.0, pts), s8_4.to(tl.float32))[
                :, :, :, None
            ]
            # Errors in units of x: divide by recip squared.
            r6 = tl.math.div_rn(tl.math.div_rn(1.0, pts), s8.to(tl.float32))
            r4 = tl.math.div_rn(tl.math.div_rn(1.0, pts), s8_4.to(tl.float32))
            err6 = _block_error(e0, e1, e2, e3, recip) / (r6 * r6)
            err4 = _block_error(e0, e1, e2, e3, recip4) / (r4 * r4)
            four = err4 < err6
            s8 = tl.where(four, s8_4, s8)
            recip = tl.where(four[:, :, :, None], recip4, recip)
        e0 = tl.minimum(tl.maximum(e0 * recip, -6.0), 6.0)
        e1 = tl.minimum(tl.maximum(e1 * recip, -6.0), 6.0)
        e2 = tl.minimum(tl.maximum(e2 * recip, -6.0), 6.0)
        e3 = tl.minimum(tl.maximum(e3 * recip, -6.0), 6.0)
        if STOCHASTIC:
            index = (r.to(tl.int64)[:, None, None, None] * (K // 4) + word).to(tl.int32)
            quad = _rs_x4(e0, e1, e2, e3, _hash(index, seed).to(tl.int32, bitcast=True))
        else:
            quad = _rn_x4(e0, e1, e2, e3)
        tl.store(
            q_ptr + (r.to(tl.int64) * (K // 4))[:, None, None, None] + word,
            quad.to(tl.int16),
            mask=live4,
        )
        if HAS_SF_ROW:
            p = tl.load(sf_row_ptr + r, mask=live, other=0).to(tl.int64)
        else:
            p = r.to(tl.int64)
        # The 4 scales of a group are 4 consecutive bytes: one 32-bit store.
        bits = s8.to(tl.uint8, bitcast=True).to(tl.uint32) << (b[None, None, :] * 8)
        packed_scales = tl.sum(bits, axis=2)
        address = (
            ((p[:, None] // 128) * (K // 64) + g[None, :]) * 128
            + (p[:, None] % 32) * 4
            + (p[:, None] % 128) // 32
        )
        tl.store(sf_ptr + address, packed_scales, mask=live[:, None])


# Four Over Six scales the tensor to E4M3 256 so that a block maximum mapped to
# 4 (scale up to 384) still fits; plain NVFP4 uses all of 448.
TENSOR_MAX = E4M3_MAX * E2M1_MAX
TENSOR_MAX_46 = 256.0 * E2M1_MAX


@dataclass
class Quantized:
    """NVFP4 rows: ``q [R, K/2]`` packed (low nibble first), ``scale`` blocked
    ``[1, tiles, K/64, 32, 4, 4]`` E4M3, ``amax`` FP32 ``[1]``; the tensor
    scale is ``amax / tensor_max``."""

    q: torch.Tensor
    scale: torch.Tensor
    amax: torch.Tensor
    tensor_max: float = TENSOR_MAX

    @property
    def per_tensor_scale(self) -> torch.Tensor:
        return per_tensor_scale(self.amax, self.tensor_max)


def per_tensor_scale(
    amax: torch.Tensor, tensor_max: float = TENSOR_MAX
) -> torch.Tensor:
    """``amax / tensor_max`` as QuACK computes it (and as the kernel does:
    torch divides by a Python scalar as a multiply by its reciprocal)."""
    return amax.float() / tensor_max


def amax(x: torch.Tensor) -> torch.Tensor:
    """``max |x|`` as an FP32 ``[1]`` tensor, in one pass and no host sync."""
    rows = x.reshape(-1, x.shape[-1]) if x.is_contiguous() else x
    if not (
        x.is_cuda
        and x.dtype is torch.bfloat16
        and rows.dim() == 2
        and rows.stride(1) == 1
        and rows.shape[1] % 4 == 0
        and rows.stride(0) % 4 == 0
    ):
        return torch.linalg.vector_norm(x, float("inf")).float().reshape(1)
    bits = torch.zeros(1, dtype=torch.int32, device=x.device)
    if rows.numel():
        row_words = rows.shape[1] // 4
        bw = min(triton.next_power_of_2(row_words), 512)
        br = max(4096 // bw, 1)
        grid = (triton.cdiv(rows.shape[0], br), triton.cdiv(row_words, bw))
        _amax_kernel[grid](
            rows.view(torch.int64),
            bits,
            rows.shape[0],
            row_words,
            rows.stride(0) // 4,
            BR=br,
            BW=bw,
            num_warps=8,
        )
    # BF16 bits in the high half of an FP32 are the same value.
    return (bits << 16).view(torch.float32)


def quantize(
    x: torch.Tensor,
    *,
    src_rows: torch.Tensor | None = None,
    sf_rows: torch.Tensor | None = None,
    tiles: int | None = None,
    x_amax: torch.Tensor | None = None,
    stochastic: bool = False,
    seed: int = 0,
    four_over_six: bool = False,
) -> Quantized:
    """Quantize rows of ``x [*, K]`` along ``K`` (a multiple of 64).

    ``src_rows`` gathers: output row ``i`` quantizes ``x[src_rows[i]]``.
    ``sf_rows`` places row ``i``'s scales at blocked row ``sf_rows[i]`` of a
    buffer of ``tiles`` 128-row tiles (default: row ``i``, ``ceil(R/128)``).
    ``four_over_six`` picks each block's scale between maxima 6 and 4 by
    squared error (with stochastic rounding: by its round-to-nearest error).
    """
    if x.dim() != 2 or x.stride(1) != 1:
        raise ValueError("quantize takes a row-major [rows, K] tensor")
    k = x.shape[1]
    if k % 64:
        raise ValueError(f"K={k} must be a multiple of 64")
    rows = x.shape[0] if src_rows is None else src_rows.shape[0]
    tiles = -(-rows // TILE) if tiles is None else tiles
    if x_amax is None:
        x_amax = amax(x)
    tensor_max = TENSOR_MAX_46 if four_over_six else TENSOR_MAX
    q = torch.empty(rows, k // 2, dtype=torch.uint8, device=x.device)
    scale = torch.empty(
        1, tiles, k // 64, 32, 4, 4, dtype=torch.float8_e4m3fn, device=x.device
    )
    if x.dtype is not torch.bfloat16 or x.stride(0) % 4:
        raise ValueError("quantize takes BF16 rows with a stride divisible by 4")
    if rows:
        br, groups = BLOCK_ROWS, min(k // 64, GROUPS)
        grid = (triton.cdiv(rows, br), k // 64 // groups)
        _quantize_kernel[grid](
            x.view(torch.int64),
            x.stride(0),
            src_rows if src_rows is not None else x,
            q.view(torch.int16),
            scale.view(torch.int32),
            sf_rows if sf_rows is not None else x,
            x_amax,
            rows,
            seed,
            K=k,
            BR=br,
            G=groups,
            HAS_SRC=src_rows is not None,
            HAS_SF_ROW=sf_rows is not None,
            STOCHASTIC=stochastic,
            FOUR_OVER_SIX=four_over_six,
            TENSOR_RECIP=1.0 / tensor_max,
            num_warps=NUM_WARPS,
        )
    return Quantized(q, scale, x_amax, tensor_max)


def gather(
    done: Quantized, src_rows: torch.Tensor, sf_rows: torch.Tensor, tiles: int
) -> Quantized:
    """Rows ``src_rows`` of a quantized tensor (scales in its own row tiles)
    with their scales in rows ``sf_rows`` of ``tiles`` 128-row tiles: the
    same as quantizing the gathered BF16 rows, for an eighth of the reads."""
    rows, half = src_rows.shape[0], done.q.shape[1]
    k = half * 2
    q = done.q.new_empty(rows, half)
    scale = done.scale.new_zeros(1, tiles, k // 64, 32, 4, 4)
    if rows:
        br = 16
        _gather_kernel[(triton.cdiv(rows, br),)](
            done.q.view(torch.int64),
            done.scale.view(torch.int32),
            src_rows,
            q.view(torch.int64),
            scale.view(torch.int32),
            sf_rows,
            rows,
            K=k,
            BR=br,
            num_warps=4,
        )
    return Quantized(q, scale, done.amax, done.tensor_max)


def padded_rows(expert_ids: torch.Tensor, cu: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Blocked scale rows of expert-sorted rows, each expert's segment starting
    on a 128-row tile (QuACK's ``varlen_m`` layout: expert ``e`` at tile
    ``cu[e] // 128 + e``); returns ``(rows, tiles)``."""
    experts = cu.shape[0] - 1
    total = expert_ids.shape[0]
    shift = (cu[:-1] // TILE + torch.arange(experts, device=cu.device)) * TILE - cu[:-1]
    rows = torch.arange(total, device=cu.device, dtype=torch.int32) + shift[
        expert_ids
    ].to(torch.int32)
    return rows, -(-total // TILE) + experts - 1


@dataclass
class Weight:
    """Frozen expert weights ``[E, N, K]`` in NVFP4 along ``K``."""

    q: torch.Tensor  # [E, N, K/2]
    scale: torch.Tensor  # [E, N/128, K/64, 32, 4, 4]
    amax: torch.Tensor  # [1]
    tensor_max: float = TENSOR_MAX

    @property
    def per_tensor_scale(self) -> torch.Tensor:
        return per_tensor_scale(self.amax, self.tensor_max)


def quantize_weight(w: torch.Tensor, *, four_over_six: bool = False) -> Weight:
    """``w [E, N, K]`` (any strides) along ``K``; ``N`` a multiple of 128."""
    experts, n, k = w.shape
    if n % TILE:
        raise ValueError(f"N={n} must be a multiple of {TILE}")
    flat = w.contiguous().view(experts * n, k)
    done = quantize(flat, four_over_six=four_over_six)
    scale = done.scale.view(experts, n // TILE, k // 64, 32, 4, 4)
    return Weight(done.q.view(experts, n, k // 2), scale, done.amax, done.tensor_max)


# -- QuACK grouped GEMM ------------------------------------------------------

CONFIGS: dict[str, Any] = {}
STATS = {"calls": 0, "tuned": 0}
_SEED = itertools.count(1)


def next_seed() -> int:
    return next(_SEED) % (2**31 - 1)


def _interface() -> Any:
    import quack.gemm_interface as interface

    return interface


def _bucket(rows: int) -> int:
    """Rows rounded up to a power of two (at least 1024), as for BF16."""
    return max(1024, 1 << max(rows - 1, 1).bit_length())


def config_file() -> Any:
    """Tuned configurations by role, kept across processes (per GPU type) in
    the QuACK build's cache directory, as :mod:`quack_gemm` keeps BF16's."""
    from gleipnir.kernels import quack_gemm

    name = torch.cuda.get_device_name().replace(" ", "_")
    return quack_gemm.cache_dir() / f"nvfp4-configs-v1-{name}.json"


_LOADED = [False]


def _load_configs() -> None:
    import json

    from quack.gemm_config import GemmConfig

    _LOADED[0] = True
    path = config_file()
    if path.is_file():
        for key, fields in json.loads(path.read_text()).items():
            CONFIGS.setdefault(key, GemmConfig(**fields))


def _save_configs() -> None:
    import dataclasses
    import json
    import os

    path = config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {key: dataclasses.asdict(config) for key, config in CONFIGS.items()}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


def grouped_mm(
    a: Quantized,
    w: Weight,
    cu: torch.Tensor,
    out: torch.Tensor,
    *,
    add: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[cu[e]:cu[e+1]] = dequant(a) @ dequant(w[e])^T (+ add)`` in BF16.

    ``add`` rides the epilogue (QuACK has no accumulate-into-output for
    grouped GEMMs); it may be ``out`` itself.
    """
    from quack.blockscaled.operand import BlockScaledOperand

    gi = _interface()
    rows = a.q.shape[0]
    if rows == 0:
        return out
    operand_a = BlockScaledOperand.from_parts(
        a.q.view(torch.float4_e2m1fn_x2), a.scale, "nvfp4"
    )
    operand_b = BlockScaledOperand.from_parts(
        w.q.view(torch.float4_e2m1fn_x2), w.scale, "nvfp4"
    ).mT
    opa, opb = gi._unpack_operand(operand_a), gi._unpack_operand(operand_b)
    sfa, sfb, fmt_a, fmt_b = gi._prep_blockscaled(opa, opb)
    sfa, sfb = gi._sf_batch_canonicalize(sfa, sfb, True)
    alpha = a.per_tensor_scale * w.per_tensor_scale
    kwargs = dict(
        alpha=alpha,
        cu_seqlens_m=cu,
        C=add,
        SFA=sfa,
        SFB=sfb,
        bs_format_a=fmt_a,
        bs_format_b=fmt_b,
    )
    key = repr(
        (
            tuple(opa.data.shape[1:]),
            tuple(opb.data.shape),
            _bucket(rows),
            add is not None,
        )
    )
    if not _LOADED[0]:
        _load_configs()
    config = CONFIGS.get(key)
    if config is None:
        # Tuning runs the kernel many times: tune on scratch, then run once.
        scratch = torch.empty_like(out)
        tune = dict(kwargs, C=None if add is None else add.clone())
        config = gi.gemm_tuned(opa.data, opb.data, scratch, **tune)[0]
        CONFIGS[key] = config
        STATS["tuned"] += 1
        _save_configs()
    STATS["calls"] += 1
    gi.gemm_tuned.fn(opa.data, opb.data, out, config=config, **kwargs)
    return out

"""The MoE's expert outputs in E4M3 instead of BF16, between FlashInfer's second
grouped GEMM and the weighted sum over each token's nine experts.

Those rows are the largest traffic of the layer: 4 KB per token and expert,
written once and read once, far past the L2 cache for long prompts. FlashInfer's
GEMM kernel already compiles with an E4M3 output (a saturating conversion); only
its type check refuses. This module lets it through, scales the output by a
power of two per layer through the GEMM's own ``alpha``, and hands the rows to
``csrc/moe_finalize.cu``, which undoes the scale in the routing weights.

Deterministic, but not the BF16 scores: each expert output is rounded to three
mantissa bits before the sum.

- ``GLEIPNIR_EXPERT_FP8=<json>``: per-layer ranges from
  ``calibrate_projections.py --experts``. From ``GLEIPNIR_EXPERT_FP8_MIN_TOKENS``
  (1024) tokens; shorter prompts keep BF16.
- ``GLEIPNIR_EXPERT_FINALIZE=1``: BF16 rows, summed by the same faster kernel.
  Byte-identical to FlashInfer's.

``shared_fold.append_shared`` calls ``select`` before every folded MoE."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any

E4M3 = "float8_e4m3fn"
# The calibrated range is a power of two at least four times the largest value
# seen. Mapping it to 256 leaves E4M3's top (448) as further headroom.
TOP = 256.0
TOKENS_PER_BLOCK = 4

observed: dict[str, Any] | None = None  # calibration: layer -> max |x|
_layer: Any = None  # the MoE kernel object about to run
_fp8_rows: tuple[int, float] | None = None  # address and range of E4M3 rows


def output_range(amax: float) -> float:
    """The factor a layer's stored outputs are divided by."""
    value = amax / TOP
    if not 0 < value <= 64:
        raise ValueError(f"expert output range {amax} is outside the kernel's")
    return value


def _finalize_only() -> bool:
    return os.environ.get("GLEIPNIR_EXPERT_FINALIZE") == "1"


def _min_tokens() -> int:
    return int(os.environ.get("GLEIPNIR_EXPERT_FP8_MIN_TOKENS", "1024"))


def _block() -> int:
    return int(os.environ.get("GLEIPNIR_EXPERT_BLOCK", str(TOKENS_PER_BLOCK)))


@lru_cache(maxsize=1)
def _ranges() -> dict[str, float]:
    path = os.environ.get("GLEIPNIR_EXPERT_FP8")
    return json.loads(Path(path).read_text())["amax"] if path else {}


def prepare(kernel: Any, layer_name: str, alpha: Any) -> None:
    """Once per layer, outside graph capture: the scaled GEMM ``alpha``."""
    kernel._gleipnir_layer = layer_name
    kernel._gleipnir_range = None
    if _ranges():
        # A missing layer is an error: the calibration is of another model.
        kernel._gleipnir_range = output_range(_ranges()[layer_name])
        kernel._gleipnir_alpha = alpha / kernel._gleipnir_range
    if _ranges() or _finalize_only():
        install()


def select(kernel: Any) -> None:
    global _layer
    _layer = kernel


def rows_as_fp8(rows: Any) -> Any:
    """An E4M3 ``[n, hidden]`` over the first half of a BF16 one's memory."""
    import torch

    n, hidden = rows.shape
    raw = rows.view(torch.uint8).reshape(-1)[: n * hidden]
    return raw.view(n, hidden).view(torch.float8_e4m3fn)


def _wrap_gemm(stock: Any) -> Any:
    def gemm(*, alpha: Any, out: Any, out_dtype: str, **kwargs: Any) -> Any:
        global _fp8_rows
        _fp8_rows = None
        scale = getattr(_layer, "_gleipnir_range", None)
        tokens = kwargs["token_final_scales"].shape[0]
        if (
            observed is not None
            or scale is None
            or kwargs.get("use_fused_finalize", True)
            or out_dtype != "bfloat16"
            or tokens < _min_tokens()
        ):
            return stock(alpha=alpha, out=out, out_dtype=out_dtype, **kwargs)
        rows = rows_as_fp8(out)
        _fp8_rows = (out.data_ptr(), scale)
        return stock(alpha=_layer._gleipnir_alpha, out=rows, out_dtype=E4M3, **kwargs)

    return gemm


def _wrap_finalize(stock: Any) -> Any:
    def finalize(
        permuted_input: Any,
        output: Any,
        expanded_idx_to_permuted_idx: Any,
        topk_scales: Any,
        num_tokens: int,
        top_k: int,
        enable_pdl: bool = False,
        input_is_expanded: bool = False,
    ) -> None:
        global _fp8_rows
        import torch

        from experiments.serving.qwen4_latency.native import call

        rows, _fp8_rows = _fp8_rows, None
        if rows is not None and rows[0] != permuted_input.data_ptr():
            raise RuntimeError("E4M3 expert rows were not summed by the next finalize")
        if observed is not None and _layer is not None:
            name = _layer._gleipnir_layer
            peak = permuted_input.abs().amax().float()
            observed[name] = torch.maximum(observed.get(name, peak), peak)
        # The kernel's shapes; anything else stays with FlashInfer.
        ours = (
            output.shape[1] == 2048
            and top_k in (8, 9)
            and topk_scales.dtype == torch.float32
        )
        if rows is None and not (_finalize_only() and ours):
            stock(
                permuted_input,
                output,
                expanded_idx_to_permuted_idx,
                topk_scales,
                num_tokens,
                top_k,
                enable_pdl,
                input_is_expanded,
            )
            return
        if not ours:
            raise RuntimeError("E4M3 expert rows need hidden 2048, top 8 or 9")
        args = (
            *(permuted_input, output, expanded_idx_to_permuted_idx, topk_scales),
            *(num_tokens, top_k),
        )
        flags = (_block(), int(enable_pdl), int(input_is_expanded))
        if rows is None:
            call("gleipnir_moe_finalize", *args, *flags)
        else:
            call("gleipnir_moe_finalize_fp8", *args, rows[1], *flags)

    return finalize


def install() -> None:
    """Replace the two functions FlashInfer's MoE pipeline looks up by name."""
    import cutlass

    # By module path: some of these packages export functions of the same name.
    name = "blockscaled_contiguous_grouped_gemm_finalize_fusion"
    folder = "flashinfer.fused_moe.cute_dsl"
    fused_moe = import_module(f"{folder}.fused_moe")
    moe_finalize = import_module(f"{folder}.blackwell.moe_finalize")
    gemm2 = import_module(f"{folder}.blackwell.{name}")
    if getattr(fused_moe, "_gleipnir_expert_fp8", False):
        return
    fused_moe._gleipnir_expert_fp8 = True
    kernel = gemm2.Sm100BlockScaledContiguousGroupedGemmFinalizeFusionKernel
    check = kernel.is_valid_dtypes_and_scale_factor_vec_size

    def valid(a: Any, b: Any, sf: Any, vec: int, out: Any) -> bool:
        if out is cutlass.Float8E4M3FN:
            out = cutlass.BFloat16
        return check(a, b, sf, vec, out)

    kernel.is_valid_dtypes_and_scale_factor_vec_size = staticmethod(valid)
    setattr(fused_moe, name, _wrap_gemm(getattr(fused_moe, name)))
    moe_finalize.moe_unpermute = _wrap_finalize(moe_finalize.moe_unpermute)

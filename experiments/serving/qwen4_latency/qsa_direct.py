"""FlashInfer's direct NVFP4 sparse-attention kernel, forked for Gleipnir's QSA
prefills (``csrc/build_qsa_prims.sh`` builds the ``qsa_prims`` package).

Against the kernel vLLM calls now, it
- runs QK on E4M3 and PV on exact BF16 (E4M3 queries), or both on BF16;
- multiplies the output by the sigmoid of the gate as it stores it, reading
  the gate from the QKV projection, so prepare need not copy it;
- reads vLLM's cache layout (K beside V, pages at any stride);
- is compiled once and has no plan per layer.

The ``qsa_direct`` patch calls ``prefill_direct``; ``GLEIPNIR_QSA_DIRECT=0``
turns it off without reverting the patch, and ``GLEIPNIR_QSA_KERNEL`` names one
of ``VARIANTS`` for E4M3 queries.
"""

from __future__ import annotations

import os
from functools import cache, lru_cache, wraps
from pathlib import Path
from typing import Any

from experiments.serving.qwen4_latency.native import sm103_kernels

PACKAGE = Path(__file__).parent / "csrc" / "qsa_prims"
GROUP, HEADS, KV_HEADS, DIM, TOPK, RATIO = 16, 16, 2, 256, 512, 4
ROW, PAIR = 144, 288  # bytes: an NVFP4 K or V row with its scales; K beside V
PLANES = 2  # membership planes of a 16-token group
# Halves of the last 64 routes, 128 rows each, which the kernel blends.
TAIL_ROWS = 2 * 64 * 128
# Round 4 of the kernel for E4M3 queries, one change at a time. "packed" gives
# the bytes of "round3"; the others round differently.
VARIANTS: dict[str, dict[str, Any]] = {
    "round3": {},
    # Decode K with one multiply per four values instead of conversions.
    "packed": {"packed_decode": True},
    # Rescale the output only when a row's maximum grows 2^8-fold.
    "defer": {"softmax_rescale_threshold_log2": 8.0},
    # V and P in E4M3, as in vLLM's kernel.
    "fp8v": {"packed_decode": True, "fp8_pv": True},
    # The shared memory that frees holds three more tiles of loads in flight.
    "deep": {"packed_decode": True, "fp8_pv": True, "raw_stages": 6},
    # A 2^3 threshold leaves E4M3 P 12 binades of full precision.
    "round4": {
        "packed_decode": True,
        "fp8_pv": True,
        "raw_stages": 6,
        "softmax_rescale_threshold_log2": 3.0,
    },
    # "round4" without the extra loads in flight, at two thresholds.
    "lean": {
        "packed_decode": True,
        "fp8_pv": True,
        "softmax_rescale_threshold_log2": 3.0,
    },
    "lean5": {
        "packed_decode": True,
        "fp8_pv": True,
        "softmax_rescale_threshold_log2": 5.0,
    },
}


def locator_shift(page_tokens: int) -> int:
    """Bits that number the 4-token fragments of a cache page."""
    return max(1, (page_tokens // RATIO - 1).bit_length())


def table_shapes(
    routes: int, max_seq_len: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    """[routes, fragments] and [routes, membership words] of the metadata."""
    fragments = min(GROUP * (TOPK + 1), -(-max_seq_len // RATIO))
    return (routes, fragments), (routes, PLANES * -(-fragments // 4))


def refusal(
    q: Any, k: Any, v: Any, block_ids: Any, gate: Any, out: Any, group: int,
    ratio: int, is_prefill: bool,
) -> str | None:  # fmt: skip
    """Why vLLM's path should run instead, or None."""
    import torch

    if not is_prefill or group != GROUP:
        return f"group {group}, prefill {is_prefill}"
    if why := sm103_kernels(q.device):
        return why
    shape = (q.shape[0], HEADS, DIM)
    if any(tuple(t.shape) != shape for t in (q, gate, out)):
        return f"shapes {tuple(q.shape)} {tuple(gate.shape)} {tuple(out.shape)}"
    if q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return f"queries {q.dtype}"
    if gate.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        return f"dtypes {gate.dtype} {out.dtype}"
    if not (q.is_contiguous() and out.is_contiguous() and block_ids.is_contiguous()):
        return "strided rows"
    if gate.stride(2) != 1 or gate.data_ptr() % 16 or gate.stride(0) % 8:
        return "gate layout"
    if q.data_ptr() % 16 or out.data_ptr() % 32:
        return "row alignment"
    if tuple(block_ids.shape) != (q.shape[0], TOPK) or ratio != RATIO:
        return f"selection {tuple(block_ids.shape)}, ratio {ratio}"
    pages, page = k.shape[:2]
    if tuple(k.shape[2:]) != (KV_HEADS, ROW) or page % RATIO:
        return f"cache {tuple(k.shape)}"
    if k.stride()[1:] != (KV_HEADS * PAIR, PAIR, 1) or k.stride() != v.stride():
        return f"cache strides {k.stride()}"
    if v.data_ptr() != k.data_ptr() + ROW or k.data_ptr() % 16 or k.stride(0) % 16:
        return "cache alignment"
    if pages << locator_shift(page) >= 1 << 31:
        return "over 2^31 cache fragments"
    return None


@lru_cache(maxsize=1)
def metadata_module() -> Any:
    from flashinfer.jit.core import gen_jit_spec

    stem = "prims_ts_q_token_kv_block_sparse_metadata"
    return gen_jit_spec(
        "gleipnir_qtoken_metadata",
        [PACKAGE / f"{stem}.cu", PACKAGE / f"{stem}_jit_binding.cu"],
        extra_include_paths=[PACKAGE],
    ).build_and_load()


@cache
def metadata_fits(max_seq_len: int, shared_memory: int) -> bool:
    """Whether the metadata kernel's map of the prefix fits in shared memory."""
    needed = metadata_module().wide_metadata_smem_bytes(GROUP, max_seq_len, RATIO)
    return 0 <= needed <= shared_memory


def variant() -> str:
    name = os.environ.get("GLEIPNIR_QSA_KERNEL", "round3")
    if name not in VARIANTS:
        raise ValueError(f"GLEIPNIR_QSA_KERNEL={name}: not in {sorted(VARIANTS)}")
    return name


def kernel_config(
    fp8: bool, page: int, gate_head_bytes: int, sms: int, name: str = "round3"
) -> Any:
    from experiments.serving.qwen4_latency.csrc.qsa_prims.config import (
        Nvfp4PrimsConfig,
    )

    return Nvfp4PrimsConfig(
        tile_q=128, heads_q_per_kv=HEADS // KV_HEADS, num_kv_heads=KV_HEADS,
        group_size=GROUP, interleaved_kv=True, is_direct_q1=False, pos_is_i64=False,
        query_major_memberships=False, membership_planes=PLANES, use_persistent=True,
        use_route_order=True, use_split_kv=False, use_pdl=True, flat_locator_heads=1,
        sm_count=sms, storage_page_size=page, is_nhd_kv=True, fp8_qk=fp8,
        kv_row_bytes=PAIR, locator_shift=locator_shift(page), fuse_gate=True,
        gate_head_bytes=gate_head_bytes, **(VARIANTS[name] if fp8 else {}),
    )  # fmt: skip


@cache
def compiled(
    fp8: bool, page: int, gate_head_bytes: int, sms: int, name: str = "round3"
) -> Any:
    from experiments.serving.qwen4_latency.qsa_direct_launch import compile_kernel

    return compile_kernel(kernel_config(fp8, page, gate_head_bytes, sms, name))


_SCRATCH: dict[Any, tuple[Any, Any, Any, Any]] = {}


def scratch(device: Any) -> tuple[Any, Any, Any, Any]:
    """Tail halves, their log-sums, their counters and the route-order counter.
    Counters start at zero, and the kernels return them to zero."""
    import torch

    if device not in _SCRATCH:
        # A zero fill recorded into a graph would not run before the kernels.
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("prepare_direct must run before graph capture")
        _SCRATCH[device] = (
            torch.empty(TAIL_ROWS, DIM, dtype=torch.bfloat16, device=device),
            torch.empty(TAIL_ROWS, dtype=torch.float32, device=device),
            torch.zeros(64, dtype=torch.int32, device=device),
            torch.zeros(1, dtype=torch.int32, device=device),
        )
    return _SCRATCH[device]


def prepare_direct(metadata: Any) -> Any:
    """Before a batch's forward pass, so outside graph capture: make the scratch
    and upload the route offsets. Returns the metadata."""
    if enabled() and metadata.group == GROUP:
        scratch(metadata.device)
        metadata.qo_indptr  # noqa: B018 - cached on first use
    return metadata


def enabled() -> bool:
    return os.environ.get("GLEIPNIR_QSA_DIRECT", "1") != "0"


class Late:
    """Stands for the result of ``build()``, which runs on first use."""

    def __init__(self, build: Any) -> None:
        self._build, self._built = build, None

    def __getattr__(self, name: str) -> Any:  # only for names not set above
        if name.startswith("__"):
            raise AttributeError(name)
        if self._built is None:
            import torch

            # Its uploads recorded into a graph would repeat stale offsets.
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("late attention metadata inside a graph capture")
            self._built, self._build = self._build(), None
        return getattr(self._built, name)


def late_metadata(build: Any) -> Any:
    """vLLM's builder of a batch's attention metadata, run for prefills when the
    first attention layer reads it: the layers before it are launched by then.
    Prefill graphs leave attention out, so it never runs inside a capture."""

    @wraps(build)
    def later(*args: Any, **kwargs: Any) -> Any:
        is_prefill = kwargs["is_prefill"] if "is_prefill" in kwargs else args[9]
        if not is_prefill:  # decode graphs capture attention
            return build(*args, **kwargs)
        return Late(lambda: build(*args, **kwargs))

    return later


_TOLD: set[str] = set()
_CAPTURED: list[Any] = []  # offsets that CUDA graphs read again at replay


def _tell(note: str) -> None:
    if note not in _TOLD:
        _TOLD.add(note)
        print(f"gleipnir: direct sparse attention {note}", flush=True)


def prefill_direct(
    q: Any, k: Any, v: Any, block_ids: Any, table: Any, token_to_req: Any,
    positions: Any, metadata: Any, group: int, ratio: int, is_prefill: bool,
    out: Any, gate: Any,
) -> bool:  # fmt: skip
    """Write ``sigmoid(gate) * attention`` into ``out``; False where vLLM's path
    should run. Arguments are those of ``qsa_nvfp4_primts_attention``."""
    import torch

    if not enabled():
        return False
    why = refusal(q, k, v, block_ids, gate, out, group, ratio, is_prefill)
    if why is not None:
        if is_prefill:
            _tell(f"declined: {why}")
        return False
    device, max_len = q.device, metadata.max_seq_len
    device_info = torch.cuda.get_device_properties(device)
    if not metadata_fits(max_len, device_info.shared_memory_per_block_optin):
        _tell(f"declined: metadata of {max_len} tokens")
        return False
    name = variant()
    _tell(f"active on {q.dtype} queries, kernel {name}")
    partial, stats, counters, order_counter = scratch(device)
    routes, offsets = metadata.routes, metadata.qo_indptr
    if torch.cuda.is_current_stream_capturing():
        _CAPTURED.append(offsets)
    sms = device_info.multi_processor_count
    page = k.shape[1]
    fragments_shape, members_shape = table_shapes(routes, max_len)
    fragments = torch.empty(fragments_shape, dtype=torch.int32, device=device)
    members = torch.empty(members_shape, dtype=torch.int32, device=device)
    # The kernel reads the route order right behind the lengths.
    lengths = torch.empty(2 * routes, dtype=torch.int32, device=device)
    # FlashInfer's rule: longest routes first while the K/V fits in half of L2,
    # otherwise only the last two waves are reordered.
    kv_bytes = table.shape[0] * max_len * KV_HEADS * PAIR
    tail = 0 if 2 * kv_bytes <= device_info.L2_cache_size else 2 * sms
    metadata_module().run_packed(
        block_ids, table, token_to_req, positions, offsets, fragments, members,
        lengths[:routes], GROUP, page, RATIO, max_len, True,
        1 << locator_shift(page), True, 0, lengths[routes:], order_counter, tail,
    )  # fmt: skip

    def first(t: Any) -> Any:
        return t.as_strided((1,), (1,))

    # The launcher reads the longest possible route, not the longest prompt.
    longest = min(fragments_shape[1] * RATIO, max_len)
    compiled(q.dtype == torch.float8_e4m3fn, page, 2 * gate.stride(1), sms, name)(
        *map(first, (q, k, v, gate, out, lengths, offsets, fragments, members)),
        first(partial), first(stats), first(counters), q.shape[0], routes,
        fragments_shape[1], members_shape[1], k.shape[0], k.stride(0),
        2 * gate.stride(0), longest,
    )  # fmt: skip
    return True

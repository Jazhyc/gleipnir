"""Loader of ``csrc/libgleipnir_qwen4.so`` (built by ``csrc/build.sh``)."""

from __future__ import annotations

import ctypes
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

LIBRARY = Path(__file__).parent / "csrc" / "libgleipnir_qwen4.so"
ABI = 4


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    # hc_fp8.cu calls the driver API directly (cuTensorMapEncodeTiled).
    ctypes.CDLL("libcuda.so.1", mode=ctypes.RTLD_GLOBAL)
    lib = ctypes.CDLL(os.environ.get("GLEIPNIR_QWEN4_LIBRARY", str(LIBRARY)))
    if lib.gleipnir_hc_fp8_abi() != ABI:
        raise RuntimeError(f"{LIBRARY.name} is not the version native.py expects")
    ptr, i64, f32 = ctypes.c_void_p, ctypes.c_int64, ctypes.c_float
    lib.gleipnir_hc_down_fp8.argtypes = [ptr, ptr, ptr, ptr, i64, f32, ptr]
    lib.gleipnir_hc_up_fp8.argtypes = [
        ptr, ptr, ptr, ptr, i64, f32, ctypes.c_int, ptr, ptr, f32, ptr,
    ]  # fmt: skip
    lib.gleipnir_hc_fuse_fp8.argtypes = [
        ptr, ptr, ptr, i64, ptr, ptr, i64, ptr, i64, f32, f32, ptr, f32,
        ptr, ptr, ptr, ptr, i64, ptr,
    ]  # fmt: skip
    lib.gleipnir_moe_finalize.argtypes = [ptr] * 4 + [i64] * 5 + [ptr]
    lib.gleipnir_moe_finalize_fp8.argtypes = [
        ptr, ptr, ptr, ptr, i64, i64, f32, i64, i64, i64, ptr,
    ]  # fmt: skip
    lib.gleipnir_qsa_select.argtypes = [ptr] * 7 + [i64, ptr] + [i64] * 6 + [ptr]
    return lib


def sm103_kernels(device: Any) -> str | None:
    """Why the kernels tested only on SM103 (B300) should not run, or None.
    ``GLEIPNIR_TRY_SM100=1`` also lets them run on SM100 (B200), to test them."""
    import torch

    found = torch.cuda.get_device_capability(device)
    tried = os.environ.get("GLEIPNIR_TRY_SM100") == "1"
    return None if found == (10, 3) or tried and found == (10, 0) else "not SM103"


def call(name: str, *args: Any) -> None:
    """Launch a kernel on PyTorch's current stream; tensors pass as pointers."""
    import torch

    raw = [a.data_ptr() if isinstance(a, torch.Tensor) else a for a in args]
    code = getattr(library(), name)(*raw, torch.cuda.current_stream().cuda_stream)
    if code:
        raise RuntimeError(f"{name} failed with code {code} (codes: csrc/*.cu)")

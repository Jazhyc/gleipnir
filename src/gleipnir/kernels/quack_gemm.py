"""Grouped GEMMs on QuACK, loaded from SonicMoE's pinned Hub build.

SonicMoE (Dao AI Lab) vendors QuACK, CuTe-DSL GEMMs for Hopper and Blackwell.
Its Hub build (``kernels-community/sonic-moe``, a model-type repository) is
plain Python: :func:`fetch` downloads it at :data:`REVISION` into the kernel
cache as the package :data:`PACKAGE`, renames the two CuTe types that CUTLASS
DSL 4.9 moved (``cute.core.ThrMma``/``ThrCopy`` to ``cute.ThrMma``/``ThrCopy``)
and checks the tree against :data:`TREE_SHA256`.

:func:`grouped_mm` takes ``torch._grouped_mm``'s arguments for the two forms
the Qwen 4 expert path uses (rows grouped against ``[E, K, N]`` weights, and
weight gradients grouped along K) and, on a B200, returns the same bits as
torch's CUTLASS kernel in 26% less time over the expert GEMMs of a 16K pack
(``experiments/systems/qwen4_training_profile``, round 4). Training is eager,
so the torch.library custom ops of the build are called as plain functions:
their dispatch cost about 0.7 ms of host time per call.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib
import json
import os
import shutil
import sys
import threading
from pathlib import Path
from typing import Any

import torch

REPO = "kernels-community/sonic-moe"
REVISION = "11d457648c29e49c9cb7a2993b5e71f3286fa0ca"
BUILD = "build/torch-cuda"
PACKAGE = "sonic_moe_hub"
# The source tree after the CUTLASS DSL 4.9 renames (relative paths and bytes).
TREE_SHA256 = "e176575535897f776f3c9e13088a9a2a039fbd3b39a450a60ff3223b7d6923c1"
RENAMES = (("cute.core.ThrMma", "cute.ThrMma"), ("cute.core.ThrCopy", "cute.ThrCopy"))
ENV_DIR = "GLEIPNIR_SONIC_MOE_DIR"

_LOCK = threading.Lock()
_GEMM: list[Any] = [None]
_CU: list[Any] = [None, None, None]  # offsets, its version, the padded offsets
CONFIGS: dict[str, Any] = {}  # role -> tuned GemmConfig


def cache_dir() -> Path:
    """Where the pinned build lives (holds ``PACKAGE/``)."""
    if os.environ.get(ENV_DIR):
        return Path(os.environ[ENV_DIR])
    from gleipnir.repository import repo_root

    return repo_root(__file__) / ".cache" / "kernels" / f"sonic-moe-{REVISION[:7]}"


def tree_sha256(package: Path) -> str:
    """SHA-256 over the sorted relative paths and bytes of the package's files."""
    digest = hashlib.sha256()
    for path in sorted(p for p in package.rglob("*") if p.is_file()):
        if "__pycache__" in path.parts:
            continue
        digest.update(path.relative_to(package).as_posix().encode() + b"\0")
        digest.update(path.read_bytes() + b"\0")
    return digest.hexdigest()


def rename_for_cutlass_dsl_49(package: Path) -> int:
    """Apply :data:`RENAMES` to the package's Python files; returns files changed."""
    changed = 0
    for path in package.rglob("*.py"):
        text = path.read_text()
        new = text
        for old, replacement in RENAMES:
            new = new.replace(old, replacement)
        if new != text:
            path.write_text(new)
            changed += 1
    return changed


def fetch(target: Path | None = None) -> Path:
    """Download the pinned build into ``target`` (default :func:`cache_dir`)."""
    from huggingface_hub import HfApi, hf_hub_download

    root = cache_dir() if target is None else target
    package = root / PACKAGE
    staging = root / f".{PACKAGE}.partial"
    shutil.rmtree(staging, ignore_errors=True)
    files = [
        name
        for name in HfApi().list_repo_files(REPO, revision=REVISION)
        if name.startswith(BUILD + "/")
    ]
    for name in files:
        local = hf_hub_download(REPO, name, revision=REVISION)
        dest = staging / Path(name).relative_to(BUILD)
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local, dest)
    rename_for_cutlass_dsl_49(staging)
    found = tree_sha256(staging)
    if found != TREE_SHA256:
        raise RuntimeError(f"SonicMoE build at {REVISION} hashes to {found}")
    shutil.rmtree(package, ignore_errors=True)
    staging.rename(package)
    return package


def gemm_interface() -> Any:
    """QuACK's ``gemm_interface`` module, loaded once and checked."""
    if _GEMM[0] is not None:
        return _GEMM[0]
    with _LOCK:
        if _GEMM[0] is not None:
            return _GEMM[0]
        root = cache_dir()
        package = root / PACKAGE
        if not package.is_dir():
            raise RuntimeError(
                f"no SonicMoE build at {package}: run "
                "`python -m gleipnir.kernels.quack_gemm fetch`"
            )
        found = tree_sha256(package)
        if found != TREE_SHA256:
            raise RuntimeError(f"{package} hashes to {found}, not {TREE_SHA256}")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        importlib.import_module(PACKAGE)
        from torch._library.custom_ops import CustomOpDef

        for name, module in list(sys.modules.items()):
            if name == PACKAGE or name.startswith(PACKAGE + "."):
                for attr, value in list(vars(module).items()):
                    if isinstance(value, CustomOpDef):
                        setattr(module, attr, value._init_fn)
        _GEMM[0] = importlib.import_module(PACKAGE + ".quack.gemm_interface")
        _load_configs()
        return _GEMM[0]


def config_file() -> Path:
    """Tuned configurations by role, kept next to the build (per GPU type;
    version 2 keys carry the size bucket)."""
    name = (
        torch.cuda.get_device_name().replace(" ", "_")
        if torch.cuda.is_available()
        else "cpu"
    )
    return cache_dir() / f"configs-v2-{name}.json"


def _load_configs() -> None:
    path = config_file()
    if not path.is_file():
        return
    config_type = importlib.import_module(PACKAGE + ".quack.gemm_config").GemmConfig
    for key, fields in json.loads(path.read_text()).items():
        CONFIGS.setdefault(key, config_type(**fields))


def _save_configs() -> None:
    path = config_file()
    data = {key: dataclasses.asdict(config) for key, config in CONFIGS.items()}
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, indent=1, sort_keys=True))
    tmp.replace(path)


def _padded(offsets: torch.Tensor) -> torch.Tensor:
    """``offsets`` (group ends, int32) with a leading zero, reused while unchanged."""
    if _CU[0] is offsets and _CU[1] == offsets._version:
        return _CU[2]
    cu = torch.nn.functional.pad(offsets, (1, 0))
    _CU[:] = [offsets, offsets._version, cu]
    return cu


def _pattern(t: torch.Tensor) -> tuple[int, ...]:
    return tuple(s if s in (0, 1) else 2 for s in t.stride())


def bucket(n: int) -> int:
    """``n`` rounded up to a power of two (at least 1024)."""
    return max(1024, 1 << max(0, n - 1).bit_length())


def role(a: torch.Tensor, b: torch.Tensor) -> str:
    """The GEMM's identity, with its grouped (token-dependent) dimension
    rounded up by :func:`bucket`: the best tile depends on that size, and
    rounding keeps the tunings to a few per GEMM."""
    if b.dim() == 3:  # rows grouped
        parts = ("m", bucket(a.shape[0]), a.shape[1], tuple(b.shape))
    else:
        parts = ("k", bucket(a.shape[1]), a.shape[0], b.shape[1])
    return repr((*parts, _pattern(a), _pattern(b), a.dtype))


def grouped_mm(a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
    """``torch._grouped_mm(a, b, offs=offsets)`` on QuACK.

    ``[R, K] x [E, K, N] -> [R, N]`` with rows grouped by ``offsets``, or
    ``[M, R] x [R, N] -> [E, M, N]`` with the shared dimension grouped.

    QuACK's autotuner keys on every shape, so each new token count would tune
    again (seconds). Each :func:`role` (the shape with its token-dependent size
    bucketed) is tuned once, on its first call, and later calls in the same
    bucket run that configuration; the choices are kept in
    :func:`config_file` for later processes.
    """
    tuned = gemm_interface().gemm_tuned
    cu = _padded(offsets)
    if b.dim() == 3:
        out = a.new_empty(a.shape[0], b.shape[-1])
        grouped = {"cu_seqlens_m": cu}
    else:
        out = a.new_empty(offsets.numel(), a.shape[0], b.shape[-1])
        grouped = {"cu_seqlens_k": cu}
    key = role(a, b)
    config = CONFIGS.get(key)
    if config is None:
        tuned(a, b, out, **grouped)
        CONFIGS[key] = tuned.best_config.kwargs["config"]
        _save_configs()
    else:
        tuned.fn(a, b, out, **grouped, config=config)
    return out


def gathered_k_mm(
    a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """``grouped_mm(a[:, index], b, offsets)`` without the gathered copy:
    ``a [M, T]`` (for example ``xᵀ``), ``index [R]`` the column of each of
    ``b``'s ``R`` rows, ``-> [E, M, N]``. QuACK gathers the shared dimension's
    columns as it loads them (the expert weight gradient that needs the
    tokens in expert order)."""
    tuned = gemm_interface().gemm_tuned
    cu = _padded(offsets)
    out = a.new_empty(offsets.numel(), a.shape[0], b.shape[-1])
    index = index.to(torch.int32)
    key = repr(
        (
            "kg",
            bucket(index.numel()),
            a.shape[0],
            b.shape[1],
            _pattern(a),
            _pattern(b),
            a.dtype,
        )
    )
    config = CONFIGS.get(key)
    if config is None:
        tuned(a, b, out, cu_seqlens_k=cu, A_idx=index)
        CONFIGS[key] = tuned.best_config.kwargs["config"]
        _save_configs()
    else:
        tuned.fn(a, b, out, cu_seqlens_k=cu, A_idx=index, config=config)
    return out


if __name__ == "__main__":
    if sys.argv[1:] != ["fetch"]:
        raise SystemExit("usage: python -m gleipnir.kernels.quack_gemm fetch")
    print(fetch())


def gathered_m_mm(
    a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, index: torch.Tensor
) -> torch.Tensor:
    """``grouped_mm(a[index], b, offsets)`` without the gathered copy:
    ``a [T, K]``, ``index [R]`` the row of ``a`` of each grouped row,
    ``b [E, K, N]`` ``-> [R, N]``."""
    tuned = gemm_interface().gemm_tuned
    cu = _padded(offsets)
    out = a.new_empty(index.numel(), b.shape[-1])
    index = index.to(torch.int32)
    key = repr(
        ("mg", bucket(index.numel()), tuple(b.shape), _pattern(a), _pattern(b), a.dtype)
    )
    config = CONFIGS.get(key)
    if config is None:
        tuned(a, b, out, cu_seqlens_m=cu, A_idx=index)
        CONFIGS[key] = tuned.best_config.kwargs["config"]
        _save_configs()
    else:
        tuned.fn(a, b, out, cu_seqlens_m=cu, A_idx=index, config=config)
    return out

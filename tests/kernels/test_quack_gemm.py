import dataclasses
import json
import sys
import types

import pytest
import torch

from gleipnir.kernels import quack_gemm, qwen4_experts


def _package(root):
    package = root / quack_gemm.PACKAGE
    (package / "quack").mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "quack" / "layout_utils.py").write_text(
        "def f(t: cute.core.ThrMma, c: cute.core.ThrCopy): ...\n"
    )
    (package / "quack" / "gemm.py").write_text("x = 1\n")
    return package


def test_renames_move_only_the_cute_types_and_change_the_tree_hash(tmp_path):
    package = _package(tmp_path)
    before = quack_gemm.tree_sha256(package)
    assert quack_gemm.rename_for_cutlass_dsl_49(package) == 1
    text = (package / "quack" / "layout_utils.py").read_text()
    assert "cute.core." not in text and "cute.ThrMma" in text and "cute.ThrCopy" in text
    after = quack_gemm.tree_sha256(package)
    assert after != before
    (package / "__pycache__").mkdir()
    (package / "__pycache__" / "x.pyc").write_bytes(b"junk")
    assert quack_gemm.tree_sha256(package) == after  # caches do not count


def test_loading_refuses_a_missing_or_changed_build(tmp_path, monkeypatch):
    monkeypatch.setenv(quack_gemm.ENV_DIR, str(tmp_path))
    monkeypatch.setattr(quack_gemm, "_GEMM", [None])
    with pytest.raises(RuntimeError, match="no SonicMoE build"):
        quack_gemm.gemm_interface()
    _package(tmp_path)
    with pytest.raises(RuntimeError, match="hashes to"):
        quack_gemm.gemm_interface()


def test_role_buckets_only_the_grouped_dimension():
    b = torch.zeros(4, 16, 8)
    assert quack_gemm.role(torch.zeros(1100, 16), b) == quack_gemm.role(
        torch.zeros(2048, 16), b
    )
    assert quack_gemm.role(torch.zeros(2048, 16), b) != quack_gemm.role(
        torch.zeros(2049, 16), b
    )
    assert [quack_gemm.bucket(n) for n in (1, 1024, 1025, 131000, 229960)] == [
        1024,
        1024,
        2048,
        131072,
        262144,
    ]
    assert quack_gemm.role(torch.zeros(100, 16), b) != quack_gemm.role(
        torch.zeros(100, 16), torch.zeros(4, 16, 12)
    )
    assert quack_gemm.role(torch.zeros(100, 16), b) != quack_gemm.role(
        torch.zeros(16, 100).t(), b
    )
    # Weight gradients: [M, R] x [R, N], R grouped.
    assert quack_gemm.role(torch.zeros(8, 50), torch.zeros(50, 32)) == quack_gemm.role(
        torch.zeros(8, 700), torch.zeros(700, 32)
    )


def test_padded_offsets_are_reused_until_the_offsets_change():
    offsets = torch.tensor([2, 5, 9], dtype=torch.int32)
    first = quack_gemm._padded(offsets)
    assert first.tolist() == [0, 2, 5, 9]
    assert quack_gemm._padded(offsets) is first
    offsets[0] = 1
    assert quack_gemm._padded(offsets).tolist() == [0, 1, 5, 9]


def test_tuned_configs_round_trip_through_the_config_file(tmp_path, monkeypatch):
    @dataclasses.dataclass
    class GemmConfig:
        tile_m: int = 128
        tile_n: int = 192

    module = types.ModuleType(quack_gemm.PACKAGE + ".quack.gemm_config")
    module.GemmConfig = GemmConfig
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv(quack_gemm.ENV_DIR, str(tmp_path))
    monkeypatch.setattr(quack_gemm, "CONFIGS", {"role-a": GemmConfig(256, 256)})
    quack_gemm._save_configs()
    saved = json.loads(quack_gemm.config_file().read_text())
    assert saved == {"role-a": {"tile_m": 256, "tile_n": 256}}
    monkeypatch.setattr(quack_gemm, "CONFIGS", {})
    quack_gemm._load_configs()
    assert quack_gemm.CONFIGS == {"role-a": GemmConfig(256, 256)}


def test_grouped_mm_override_is_used_only_on_cuda(monkeypatch):
    def refuse(*args):
        raise AssertionError("the override must not run off CUDA")

    monkeypatch.setattr(qwen4_experts, "GROUPED_MM", [refuse])
    a = torch.randn(5, 3)
    b = torch.randn(2, 3, 4)
    offsets = torch.tensor([2, 5], dtype=torch.int32)
    out = qwen4_experts._gmm(a, b, offsets)
    torch.testing.assert_close(out[:2], a[:2] @ b[0])
    torch.testing.assert_close(out[2:], a[2:] @ b[1])

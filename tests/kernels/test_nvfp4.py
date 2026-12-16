"""NVFP4 quantizer and block-scaled grouped GEMM (CUDA, SM100 only)."""

import pytest
import torch

if not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10:
    pytest.skip("NVFP4 GEMMs need an SM100 GPU", allow_module_level=True)

quack_quantize = pytest.importorskip("quack.blockscaled.quantize")

from gleipnir.kernels import nvfp4  # noqa: E402


def _reference(x: torch.Tensor):
    pts = quack_quantize.nvfp4_per_tensor_scale(nvfp4.amax(x))
    q, scale, _ = quack_quantize.to_nvfp4(x.contiguous(), 16, pts.reshape(()))
    return q, scale


def _unblock(scale: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    flat = scale.view(1, -1, k // 64, 32, 4, 4)
    return quack_quantize.unpack_scale_blocked_to_2d(
        flat, flat.shape[1] * 128, k // 16
    )[0, :rows]


def _dequant(done: nvfp4.Quantized, rows: torch.Tensor, k: int) -> torch.Tensor:
    values = quack_quantize.dequant_operand(
        done.q.view(torch.float4_e2m1fn_x2).unsqueeze(0), None
    )
    tiles = done.scale.shape[1]
    sf = _unblock(done.scale, tiles * 128, k).float()[rows.long()]
    return values[0] * sf.repeat_interleave(16, -1) * done.per_tensor_scale


@pytest.mark.parametrize("k", [512, 1024, 2048])
def test_matches_quack_reference_bit_for_bit(k):
    torch.manual_seed(k)
    x = (torch.randn(300, k, device="cuda") * torch.rand(300, 1, device="cuda") * 5).to(
        torch.bfloat16
    )
    x[3, :40] = 0
    done = nvfp4.quantize(x)
    q, scale = _reference(x)
    assert torch.equal(done.q, q.view(torch.uint8))
    got = _unblock(done.scale, x.shape[0], k)
    assert torch.equal(got.view(torch.uint8), scale.view(torch.uint8))


def test_gathered_rows_land_in_padded_tiles():
    torch.manual_seed(0)
    k, experts = 512, 5
    x = torch.randn(64, k, device="cuda", dtype=torch.bfloat16)
    expert_ids = torch.sort(torch.randint(0, experts, (300,), device="cuda"))[0]
    counts = torch.bincount(expert_ids, minlength=experts)
    cu = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).int()
    src = torch.randint(0, 64, (300,), device="cuda", dtype=torch.int32)
    rows, tiles = nvfp4.padded_rows(expert_ids, cu)
    done = nvfp4.quantize(x, src_rows=src, sf_rows=rows, tiles=tiles)
    q, scale = _reference(x)
    assert torch.equal(done.q, q.view(torch.uint8)[src.long()])
    got = _unblock(done.scale, tiles * 128, k)[rows.long()]
    assert torch.equal(got.view(torch.uint8), scale.view(torch.uint8)[src.long()])
    starts = rows[cu[:-1].long().clamp(max=299)]
    assert (starts[counts > 0] % 128 == 0).all()


def test_amax_matches_torch():
    x = torch.randn(1000, 512, device="cuda", dtype=torch.bfloat16) * 3
    x[7, 9] = -40.0
    assert torch.equal(nvfp4.amax(x), x.abs().max().float().reshape(1))
    assert torch.equal(
        nvfp4.amax(torch.zeros(64, 64, device="cuda", dtype=torch.bfloat16)),
        torch.zeros(1, device="cuda"),
    )


def test_stochastic_rounding_keeps_representable_values():
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    x = (grid[torch.randint(0, 8, (64, 512), device="cuda")] * 4).to(torch.bfloat16)
    x[:, ::16] = 24.0  # every block's maximum is 6 after scaling
    x[::3] *= -1
    nearest = nvfp4.quantize(x)
    stochastic = nvfp4.quantize(x, stochastic=True, seed=9)
    assert torch.equal(nearest.q, stochastic.q)


def test_stochastic_rounding_is_unbiased():
    torch.manual_seed(1)
    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    rows = torch.arange(64, device="cuda")
    mean = (
        sum(
            _dequant(nvfp4.quantize(x, stochastic=True, seed=s), rows, 512)
            for s in range(200)
        )
        / 200
    )
    nearest = _dequant(nvfp4.quantize(x), rows, 512)
    bias = (mean - x.float()).abs().mean() / x.float().abs().mean()
    rn_error = (nearest - x.float()).abs().mean() / x.float().abs().mean()
    assert bias < rn_error / 4


@pytest.mark.parametrize(("k", "n"), [(2048, 1024), (512, 2048)])
def test_grouped_mm_matches_dequantized_reference(k, n):
    torch.manual_seed(2)
    experts, total = 8, 700
    x = torch.randn(total, k, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(experts, n, k, device="cuda", dtype=torch.bfloat16) * k**-0.5
    expert_ids = torch.sort(torch.randint(0, experts, (total,), device="cuda"))[0]
    counts = torch.bincount(expert_ids, minlength=experts)
    cu = torch.nn.functional.pad(counts.cumsum(0), (1, 0)).int()
    rows, tiles = nvfp4.padded_rows(expert_ids, cu)
    a = nvfp4.quantize(x, sf_rows=rows, tiles=tiles)
    weight = nvfp4.quantize_weight(w)
    deq_a = _dequant(a, rows, k)
    deq_w = _dequant(
        nvfp4.Quantized(
            weight.q.view(-1, k // 2),
            weight.scale.view(1, -1, *weight.scale.shape[2:]),
            weight.amax,
        ),
        torch.arange(experts * n, device="cuda"),
        k,
    ).view(experts, n, k)
    reference = torch.cat(
        [deq_a[cu[e] : cu[e + 1]] @ deq_w[e].T for e in range(experts)]
    )
    out = nvfp4.grouped_mm(
        a, weight, cu, torch.empty(total, n, device="cuda", dtype=torch.bfloat16)
    )
    assert ((out.float() - reference).norm() / reference.norm()) < 1e-2
    base = torch.randn(total, n, device="cuda", dtype=torch.bfloat16)
    added = nvfp4.grouped_mm(a, weight, cu, torch.empty_like(base), add=base)
    in_place = base.clone()
    added_again = nvfp4.grouped_mm(a, weight, cu, in_place, add=in_place)
    expected = reference + base.float()
    assert ((added.float() - expected).norm() / expected.norm()) < 1e-2
    assert torch.equal(added, added_again)

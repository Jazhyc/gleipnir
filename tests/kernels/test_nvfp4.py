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


def test_amax_of_strided_rows():
    wide = torch.randn(300, 520, device="cuda", dtype=torch.bfloat16)
    wide[5, 515] = 99.0  # outside the view
    view = wide[:, :512]
    assert torch.equal(nvfp4.amax(view), view.abs().max().float().reshape(1))


def test_gather_matches_quantizing_gathered_rows():
    torch.manual_seed(3)
    x = torch.randn(200, 1024, device="cuda", dtype=torch.bfloat16)
    expert_ids = torch.sort(torch.randint(0, 5, (900,), device="cuda"))[0]
    cu = torch.nn.functional.pad(
        torch.bincount(expert_ids, minlength=5).cumsum(0), (1, 0)
    ).int()
    rows, tiles = nvfp4.padded_rows(expert_ids, cu)
    src = torch.randint(0, 200, (900,), device="cuda", dtype=torch.int32)
    want = nvfp4.quantize(x, src_rows=src, sf_rows=rows, tiles=tiles)
    got = nvfp4.gather(nvfp4.quantize(x), src, rows, tiles)
    assert torch.equal(got.q, want.q)
    live = rows.long()  # padding rows' scales are never read
    assert torch.equal(
        _unblock(got.scale, tiles * 128, 1024)[live].view(torch.uint8),
        _unblock(want.scale, tiles * 128, 1024)[live].view(torch.uint8),
    )


def test_stochastic_rounding_keeps_representable_values():
    grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], device="cuda")
    x = (grid[torch.randint(0, 8, (64, 512), device="cuda")] * 4).to(torch.bfloat16)
    x[:, ::16] = 24.0  # every block's maximum is 6 after scaling
    x[::3] *= -1
    nearest = nvfp4.quantize(x)
    stochastic = nvfp4.quantize(x, stochastic=True, seed=9)
    assert torch.equal(nearest.q, stochastic.q)


def _block_mse(x: torch.Tensor, done: nvfp4.Quantized) -> torch.Tensor:
    rows = torch.arange(x.shape[0], device=x.device)
    error = (_dequant(done, rows, x.shape[1]) - x.float()) ** 2
    return error.view(x.shape[0], -1, 16).sum(-1)


def test_four_over_six_lowers_quantization_error():
    torch.manual_seed(4)
    x = (torch.randn(256, 1024, device="cuda") * torch.rand(256, 1, device="cuda")).to(
        torch.bfloat16
    )
    x[7, 3] = 30.0
    four = nvfp4.quantize(x, four_over_six=True)
    assert four.tensor_max == 1536.0
    assert _block_mse(x, four).sum() < 0.95 * _block_mse(x, nvfp4.quantize(x)).sum()


def test_stochastic_four_over_six_is_unbiased():
    torch.manual_seed(1)
    x = torch.randn(64, 512, device="cuda", dtype=torch.bfloat16)
    rows = torch.arange(64, device="cuda")
    runs = [
        _dequant(
            nvfp4.quantize(x, stochastic=True, seed=s, four_over_six=True), rows, 512
        )
        for s in range(200)
    ]
    mean = sum(runs) / 200
    nearest = _dequant(nvfp4.quantize(x, four_over_six=True), rows, 512)
    bias = (mean - x.float()).abs().mean() / x.float().abs().mean()
    rn_error = (nearest - x.float()).abs().mean() / x.float().abs().mean()
    assert bias < rn_error / 4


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


def _expert_inputs(tokens=2048, experts=32, hidden=2048, inner=512, rank=8):
    from gleipnir.kernels import qwen4_experts

    torch.manual_seed(5)
    device = "cuda"
    x = torch.randn(tokens, hidden, device=device, dtype=torch.bfloat16)
    logits = torch.randn(tokens, experts, device=device)
    weights, index = torch.topk(logits.softmax(-1), 8)
    gate_up = (
        torch.randn(experts, 2 * inner, hidden, device=device, dtype=torch.bfloat16)
        * 0.02
    )
    down = (
        torch.randn(experts, hidden, inner, device=device, dtype=torch.bfloat16) * 0.02
    )

    class Experts:
        pass

    module = Experts()
    module.gate_up_proj = torch.nn.Parameter(gate_up, requires_grad=False)
    module.down_proj = torch.nn.Parameter(down, requires_grad=False)
    factors = [
        torch.randn(experts, hidden, rank, device=device) * 0.02,
        torch.randn(experts, rank, 2 * inner, device=device) * 0.02,
        torch.randn(experts, inner, rank, device=device) * 0.02,
        torch.randn(experts, rank, hidden, device=device) * 0.02,
    ]
    return qwen4_experts, module, x, index, weights.to(torch.bfloat16), factors


def _scales(module, full: bool = False) -> dict | None:
    """The activation scales of the forward-only (concatenated buffers) or
    the full NVFP4 path (the layer's state)."""
    if full:
        state = module.__dict__.get("_gleipnir_fp4_state")
        return state.get("_gleipnir_fp4_scales") if state else None
    buffers = module.__dict__.get("_gleipnir_concat")
    return getattr(buffers[0], "_gleipnir_fp4_scales", None) if buffers else None


def _calibrated(module, full: bool = False) -> bool:
    scales = _scales(module, full)
    return bool(scales and scales["calibrated"])


def _run(qwen4_experts, module, x, index, weights, factors, fp4, dgrad=False):
    x = x.clone().requires_grad_()
    weights = weights.clone().requires_grad_()
    leaves = [f.clone().requires_grad_() for f in factors]
    qwen4_experts.FP4_FORWARD[0] = fp4
    qwen4_experts.FP4_DGRAD[0] = dgrad
    try:
        if fp4 and not _calibrated(module, dgrad):
            qwen4_experts.FP4_CALIBRATING[0] = True
            with torch.no_grad():
                qwen4_experts.experts_forward_concat(
                    module,
                    (leaves[0], leaves[1], 2.0),
                    (leaves[2], leaves[3], 2.0),
                    x,
                    index,
                    weights,
                    lean=True,
                )
            qwen4_experts.FP4_CALIBRATING[0] = False
        out = qwen4_experts.experts_forward_concat(
            module,
            (leaves[0], leaves[1], 2.0),
            (leaves[2], leaves[3], 2.0),
            x,
            index,
            weights,
            lean=True,
        )
    finally:
        qwen4_experts.FP4_FORWARD[0] = qwen4_experts.FP4_DGRAD[0] = False
    torch.manual_seed(0)
    out.backward(torch.randn_like(out))
    return out.detach().float(), [t.grad.float() for t in (x, weights, *leaves)]


def _rel(a, b):
    return float((a - b).norm() / b.norm())


def _fake_quant(
    t: torch.Tensor, four_over_six: bool = False, x_amax: torch.Tensor | None = None
) -> torch.Tensor:
    """``t [..., K]`` through NVFP4 and back, one per-tensor scale."""
    flat = t.reshape(-1, t.shape[-1]).to(torch.bfloat16).contiguous()
    rows = torch.arange(flat.shape[0], device=t.device)
    done = nvfp4.quantize(flat, four_over_six=four_over_six, x_amax=x_amax)
    return _dequant(done, rows, flat.shape[1]).view(t.shape)


def _fp4_reference(module, x, index, weights, factors):
    """The NVFP4 forward in FP32 from fake-quantized operands."""
    bf = [f.to(torch.bfloat16).float() for f in factors]
    w1 = _fake_quant(module.gate_up_proj, four_over_six=True)
    w2 = _fake_quant(module.down_proj, four_over_six=True)
    rows = index.reshape(-1)
    tokens = torch.arange(x.shape[0], device=x.device).repeat_interleave(index.shape[1])
    xs = x[tokens].float()
    fixed = _scales(module)["amax"]
    h = torch.einsum("rk,rnk->rn", _fake_quant(x, x_amax=fixed[0:1])[tokens], w1[rows])
    low1 = torch.einsum("rk,rkj->rj", xs, bf[0][rows]).to(torch.bfloat16).float()
    h = (h + 2.0 * torch.einsum("rj,rjn->rn", low1, bf[1][rows])).to(torch.bfloat16)
    gate, up = h.float().chunk(2, -1)
    act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16)
    y = torch.einsum("rk,rnk->rn", _fake_quant(act, x_amax=fixed[1:2]), w2[rows])
    low2 = (
        torch.einsum("rk,rkj->rj", act.float(), bf[2][rows]).to(torch.bfloat16).float()
    )
    y = y + 2.0 * torch.einsum("rj,rjn->rn", low2, bf[3][rows])
    y = y.to(torch.bfloat16).float() * weights.reshape(-1, 1).float()
    return y.view(x.shape[0], index.shape[1], -1).sum(1)


def test_fp4_forward_experts_match_fake_quant_reference():
    qwen4_experts, module, x, index, weights, factors = _expert_inputs()
    out4, _ = _run(qwen4_experts, module, x, index, weights, factors, fp4=True)
    reference = _fp4_reference(module, x, index, weights, factors)
    assert _rel(out4, reference) < 0.02


def test_fp4_forward_experts_track_bf16():
    inputs = _expert_inputs()
    out16, grads16 = _run(*inputs, fp4=False)
    out4, grads4 = _run(*inputs, fp4=True)
    assert _rel(out4, out16) < 0.3  # W4A4 error of random weights and inputs
    # Same BF16 backward, through the FP4 forward's activations.
    for got, want in zip(grads4, grads16, strict=True):
        assert _rel(got, want) < 0.35
    again, _ = _run(*inputs, fp4=True)
    assert torch.equal(again, out4)


def test_fp4_experts_keep_tokens_independent():
    qwen4_experts, module, x, index, weights, factors = _expert_inputs()
    out, _ = _run(qwen4_experts, module, x, index, weights, factors, fp4=True)
    altered = x.clone()
    altered[:100] *= 20.0  # far larger activations in other tokens
    out2, _ = _run(qwen4_experts, module, altered, index, weights, factors, fp4=True)
    assert torch.equal(out[100:], out2[100:])
    assert float(_scales(module)["peak_ratio"].max()) > 1.0  # saturation recorded


def test_uncalibrated_fp4_experts_refuse_to_run():
    qwen4_experts, module, x, index, weights, factors = _expert_inputs()
    qwen4_experts.FP4_FORWARD[0] = True
    try:
        with pytest.raises(RuntimeError, match="calibrated"):
            qwen4_experts.experts_forward_concat(
                module,
                (factors[0], factors[1], 2.0),
                (factors[2], factors[3], 2.0),
                x,
                index,
                weights,
                lean=True,
            )
    finally:
        qwen4_experts.FP4_FORWARD[0] = False


def test_fp4_input_gradients_track_the_forward_only_path():
    inputs = _expert_inputs()
    out_f, grads_f = _run(*inputs, fp4=True)
    out_d, grads_d = _run(*inputs, fp4=True, dgrad=True)
    assert torch.equal(out_d, out_f)  # same forward
    names = ("x", "weights", "A1", "B1", "A2", "B2")
    for name, got, want in zip(names, grads_d, grads_f, strict=True):
        assert torch.isfinite(got).all(), name
        assert _rel(got, want) < 0.35, name
    # The stochastic gradient quantization averages out.
    runs = [_run(*inputs, fp4=True, dgrad=True)[1][0] for _ in range(16)]
    single = _rel(runs[0], grads_f[0])
    assert _rel(sum(runs) / len(runs), grads_f[0]) < 0.6 * single


def test_fused_amax_matches_torch():
    from gleipnir.kernels import qwen4_experts as qe

    torch.manual_seed(8)
    h = torch.randn(300, 1024, device="cuda", dtype=torch.bfloat16) * 3
    out = torch.empty(300, 520, device="cuda", dtype=torch.bfloat16)
    slots = qe.amax_slots(h.device)
    qe.silu_gate_into(h, out[:, :512], slots)
    assert torch.equal(
        qe.slots_amax(slots), out[:, :512].abs().max().float().reshape(1)
    )
    grad = torch.randn(300, 512, device="cuda", dtype=torch.bfloat16)
    grad_h = torch.empty(300, 1032, device="cuda", dtype=torch.bfloat16)
    slots = qe.amax_slots(h.device)
    qe.silu_gate_backward_into(h, grad, grad_h[:, :1024], slots)
    want = grad_h[:, :1024].abs().max().float().reshape(1)
    assert torch.equal(qe.slots_amax(slots), want)


def test_full_fp4_releases_the_bf16_expert_weights():
    from gleipnir.kernels import qwen4_experts as qe

    inputs = _expert_inputs()
    module = inputs[1]
    kept, _ = _run(*inputs, fp4=True, dgrad=True)
    other = _expert_inputs()
    qe.FP4_RELEASE[0] = True
    try:
        released, grads = _run(*other, fp4=True, dgrad=True)
    finally:
        qe.FP4_RELEASE[0] = False
    assert torch.equal(released, kept)  # same forward without the BF16 weights
    assert all(torch.isfinite(g).all() for g in grads)
    weights = other[1]
    assert weights.gate_up_proj.untyped_storage().nbytes() == 2
    assert weights.down_proj.shape == module.down_proj.shape
    state = weights.__dict__["_gleipnir_fp4_state"]
    assert state["released_bytes"] == 2 * (
        module.gate_up_proj.numel() + module.down_proj.numel()
    )
    with pytest.raises(RuntimeError, match="released"):
        _run(*other, fp4=False)

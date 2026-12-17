import torch

from gleipnir.kernels import qwen4_hc
from gleipnir.training.backends import qwen4_speed

HC, H, R, N = 4, 32, 8, 10


def _weights(dtype=torch.float64):
    torch.manual_seed(0)
    return (
        torch.randn(HC * H, dtype=dtype) * 0.1,
        torch.randn(R, HC * H, dtype=dtype) * 0.2,
        torch.randn(HC * H, R, dtype=dtype) * 0.3,
        torch.randn(HC, HC * H, dtype=dtype) * 0.2,
    )


def _pair(read, write, x0, block0, grad, weights):
    x = x0.clone().requires_grad_()
    block = block0.clone().requires_grad_()
    mixed, stream, w = read(x, *weights)
    new = write(stream, block + mixed, w)
    new.backward(grad)
    return new.detach(), x.grad, block.grad


def test_fused_read_and_write_match_the_compiled_functions():
    weights = _weights()
    x0 = torch.randn(N, HC * H, dtype=torch.float64)
    block0 = torch.randn(N, H, dtype=torch.float64)
    grad = torch.randn(N, HC * H, dtype=torch.float64)

    def reference(x, *w):
        mixed, inject = qwen4_speed.hc_read(x, *w, HC, 1e-6)
        return mixed, x, inject

    want = _pair(reference, qwen4_speed.hc_write, x0, block0, grad, weights)
    got = _pair(
        lambda x, *w: qwen4_hc.hc_read(x, *w, HC, 1e-6),
        qwen4_hc.hc_write,
        x0,
        block0,
        grad,
        weights,
    )
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-6)


def test_the_stream_gradient_arrives_through_the_read():
    # The write's pass-through gradient reaches x only via the read's stream.
    weights = _weights()
    x = torch.randn(N, HC * H, dtype=torch.float64, requires_grad=True)
    mixed, stream, w = qwen4_hc.hc_read(x, *weights, HC, 1e-6)
    stream.sum().backward()
    torch.testing.assert_close(x.grad, torch.ones_like(x))

"""Dense LoRA linear for BF16 bases with FP32 adapter masters.

PEFT's ``lora.Linear`` casts its input to the adapter's dtype before the LoRA
branch, so with FP32 masters under autocast every adapted projection turns
its BF16 activation into FP32 and autocast casts it back for the GEMM, in the
forward and again in the checkpoint recompute; the weights are recast on every
call and the LoRA output is added in a separate kernel. Here one autograd
function computes

    out = x Wᵀ + b + s (x A₁₆ᵀ) B₁₆ᵀ

with the activation kept in BF16, ``A₁₆``/``B₁₆`` BF16 copies of the masters
made once per parameter version (once per optimizer step), and the LoRA add
folded into the second GEMM (``addmm``, FP32 accumulation). The backward
returns gradients for the input and the FP32 masters only.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

# Measured on a B200 (results/qwen4_training_profile/round2): cuBLAS runs
# weight gradients with a small output (one side ≤ 576 against rank 128) and a
# long token reduction at under 1% of peak; eight chunks with an FP32 sum are
# 4–9× faster. Everything else is fastest as one FP32-output GEMM.
SPLIT_MIN_TOKENS = 4096
SPLIT_MAX_OUTPUT = 128 * 1024
SPLIT_CHUNKS = 8


def weight_grad(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``aᵀ b`` for ``a [n, p]``, ``b [n, q]``, summed in FP32 on CUDA."""
    if not a.is_cuda:
        return a.t() @ b
    n, p = a.shape
    q = b.shape[1]
    if n < SPLIT_MIN_TOKENS or p * q > SPLIT_MAX_OUTPUT:
        return torch.mm(a.t(), b, out_dtype=torch.float32)
    chunks = SPLIT_CHUNKS
    m = n - n % chunks
    out = torch.bmm(
        a[:m].view(chunks, m // chunks, p).transpose(1, 2),
        b[:m].view(chunks, m // chunks, q),
        out_dtype=torch.float32,
    ).sum(0)
    if m < n:
        out.addmm_(a[m:].t().float(), b[m:].float())
    return out


class LoRALinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        lora_a: torch.Tensor,
        lora_b: torch.Tensor,
        a16: torch.Tensor,
        b16: torch.Tensor,
        scale: float,
    ) -> torch.Tensor:
        shape = x.shape
        rows = x.reshape(-1, shape[-1])
        low = rows @ a16.t()
        base = F.linear(rows, weight, bias)
        out = torch.addmm(base, low, b16.t(), alpha=scale)
        ctx.save_for_backward(rows, low, weight, a16, b16)
        ctx.scale = scale
        ctx.shape = shape
        ctx.master_dtypes = (lora_a.dtype, lora_b.dtype)
        return out.view(*shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor):
        rows, low, weight, a16, b16 = ctx.saved_tensors
        grad = grad.reshape(-1, grad.shape[-1]).to(rows.dtype)
        grad_low = (grad @ b16).mul_(ctx.scale)
        grad_x = torch.addmm(grad @ weight, grad_low, a16)
        grad_b = weight_grad(grad, low).to(ctx.master_dtypes[1]).mul_(ctx.scale)
        grad_a = weight_grad(grad_low, rows).to(ctx.master_dtypes[0])
        return (
            grad_x.view(ctx.shape),
            None,
            None,
            grad_a,
            grad_b,
            None,
            None,
            None,
        )


def bf16_copy(module: torch.nn.Module, name: str, parameter: torch.Tensor):
    """A BF16 copy of ``parameter``, remade when its version changes."""
    cache = module.__dict__.setdefault("_gleipnir_bf16_copies", {})
    key = (parameter.data_ptr(), parameter._version)
    entry = cache.get(name)
    if entry is None or entry[0] != key:
        with torch.no_grad():
            entry = (key, parameter.detach().to(torch.bfloat16))
        cache[name] = entry
    return entry[1]


def fused_eligible(module: Any, x: torch.Tensor) -> str | None:
    """The single vanilla adapter ``module`` can run fused, else ``None``."""
    if (
        module.disable_adapters
        or module.merged
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or type(module.base_layer) is not torch.nn.Linear
        or module.base_layer.weight.dtype is not torch.bfloat16
    ):
        return None
    active = [name for name in module.active_adapters if name in module.lora_A]
    if len(active) != 1:
        return None
    name = active[0]
    dropout = module.lora_dropout[name]
    if name in module.lora_variant or not (
        isinstance(dropout, torch.nn.Identity)
        or (isinstance(dropout, torch.nn.Dropout) and dropout.p == 0)
    ):
        return None
    if module.lora_A[name].bias is not None or module.lora_B[name].bias is not None:
        return None
    return name


def lora_linear(module: Any, x: torch.Tensor, name: str) -> torch.Tensor:
    lora_a = module.lora_A[name].weight
    lora_b = module.lora_B[name].weight
    return LoRALinear.apply(
        x,
        module.base_layer.weight,
        module.base_layer.bias,
        lora_a,
        lora_b,
        bf16_copy(module, "lora_A", lora_a),
        bf16_copy(module, "lora_B", lora_b),
        float(module.scaling[name]),
    )


class GroupLoRALinear(torch.autograd.Function):
    """Projections that read the same input, as one base GEMM and one LoRA-A
    GEMM. ``weight`` holds the members' base weights concatenated by rows and
    ``a16`` their LoRA A copies; each member's LoRA B adds into its column
    slice of the output. ``tensors`` are the FP32 masters (A₁, B₁, A₂, …)
    followed by the BF16 copies of each B."""

    @staticmethod
    def forward(ctx: Any, x, weight, a16, meta, *tensors):
        outs, ranks, scales = meta
        count = len(outs)
        b16 = tensors[2 * count :]
        shape = x.shape
        rows = x.reshape(-1, shape[-1])
        out = rows @ weight.t()
        low = rows @ a16.t()
        o = r = 0
        for size, rank, scale, b in zip(outs, ranks, scales, b16, strict=True):
            out[:, o : o + size].addmm_(low[:, r : r + rank], b.t(), alpha=scale)
            o, r = o + size, r + rank
        ctx.save_for_backward(rows, low, weight, a16, *b16)
        ctx.meta = meta
        ctx.shape = shape
        ctx.master_dtypes = [t.dtype for t in tensors[: 2 * count]]
        results, o = [], 0
        for size in outs:
            results.append(out[:, o : o + size].view(*shape[:-1], size))
            o += size
        return tuple(results)

    @staticmethod
    def backward(ctx: Any, *grads):
        rows, low, weight, a16, *b16 = ctx.saved_tensors
        outs, ranks, scales = ctx.meta
        n = rows.shape[0]
        flat = [
            rows.new_zeros(n, size) if g is None else g.reshape(n, size).to(rows.dtype)
            for g, size in zip(grads, outs, strict=True)
        ]
        grad_low = rows.new_empty(n, sum(ranks))
        masters = []
        r = 0
        for index, (g, rank, scale, b) in enumerate(
            zip(flat, ranks, scales, b16, strict=True)
        ):
            torch.mm(g, b, out=grad_low[:, r : r + rank])
            grad_low[:, r : r + rank].mul_(scale)
            grad_b = weight_grad(g, low[:, r : r + rank]).to(
                ctx.master_dtypes[2 * index + 1]
            )
            masters.append(grad_b.mul_(scale))
            r += rank
        grad_x = torch.addmm(torch.cat(flat, dim=1) @ weight, grad_low, a16)
        grad_a = weight_grad(grad_low, rows)
        r = 0
        for index, rank in enumerate(ranks):
            masters.insert(
                2 * index, grad_a[r : r + rank].to(ctx.master_dtypes[2 * index])
            )
            r += rank
        return (
            grad_x.view(ctx.shape),
            None,
            None,
            None,
            *masters,
            *([None] * len(b16)),
        )


class ProjectionGroup:
    """Members of one layer that read the same input (for example Gated
    DeltaNet's ``in_proj_qkv``, ``z``, ``b`` and ``a``). Their frozen base
    weights become row slices of one concatenated tensor (no extra memory);
    the first member called computes all outputs and the others take theirs
    if called with the same input tensor."""

    def __init__(self, members: list[Any]):
        self.members = members
        weights = [m.base_layer.weight for m in members]
        with torch.no_grad():
            self.weight = torch.cat([w.detach() for w in weights])
        o = 0
        for member, weight in zip(members, weights, strict=True):
            member.base_layer.weight.data = self.weight[o : o + weight.shape[0]]
            member._gleipnir_group = self
            o += weight.shape[0]
        self.outs = tuple(w.shape[0] for w in weights)
        self.x: torch.Tensor | None = None
        self.pending: dict[int, torch.Tensor] = {}
        self.a16_key: tuple | None = None
        self.a16: torch.Tensor | None = None

    def _a16(self, adapters: list[str]) -> torch.Tensor:
        masters = [
            m.lora_A[a].weight for m, a in zip(self.members, adapters, strict=True)
        ]
        key = tuple((p.data_ptr(), p._version) for p in masters)
        if key != self.a16_key:
            with torch.no_grad():
                self.a16 = torch.cat([p.detach().to(torch.bfloat16) for p in masters])
            self.a16_key = key
        return self.a16

    def __call__(self, module: Any, x: torch.Tensor) -> torch.Tensor | None:
        index = self.members.index(module)
        if self.x is x and index in self.pending:
            out = self.pending.pop(index)
            if not self.pending:
                self.x = None
            return out
        adapters = [fused_eligible(m, x) for m in self.members]
        if any(a is None for a in adapters) or len(set(adapters)) != 1:
            return None
        masters, b16 = [], []
        for member, adapter in zip(self.members, adapters, strict=True):
            lora_a, lora_b = (
                member.lora_A[adapter].weight,
                member.lora_B[adapter].weight,
            )
            masters.extend((lora_a, lora_b))
            b16.append(bf16_copy(member, "lora_B", lora_b))
        meta = (
            self.outs,
            tuple(
                m.lora_A[a].weight.shape[0]
                for m, a in zip(self.members, adapters, strict=True)
            ),
            tuple(
                float(m.scaling[a]) for m, a in zip(self.members, adapters, strict=True)
            ),
        )
        outputs = GroupLoRALinear.apply(
            x, self.weight, self._a16(adapters), meta, *masters, *b16
        )
        self.x = x
        self.pending = {i: out for i, out in enumerate(outputs) if i != index}
        return outputs[index]


def install_projection_groups(model: Any) -> dict[str, int]:
    """Group the LoRA-adapted projections of each Qwen 4 layer that share an
    input; members must be adapted, bias-free and of equal input width."""
    from peft.tuners.lora.layer import Linear

    plans = (
        ("gated_deltanet", ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a")),
        ("attention", ("q_proj", "k_proj", "v_proj")),
        ("mlp", ("gate_proj", "up_proj")),
    )
    counts = dict.fromkeys((kind for kind, _ in plans), 0)
    for module in model.modules():
        for kind, names in plans:
            members = [getattr(module, name, None) for name in names]
            if not all(isinstance(m, Linear) for m in members):
                continue
            if any(getattr(m, "_gleipnir_group", None) is not None for m in members):
                continue
            widths = {m.base_layer.in_features for m in members}
            if len(widths) != 1 or any(m.base_layer.bias is not None for m in members):
                continue
            ProjectionGroup(members)
            counts[kind] += 1
    return counts

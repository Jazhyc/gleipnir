"""Check the FA4 QSA pieces on the GPU: the NVFP4 cache read-back against a
torch decode of the bytes vLLM's store writes, and masked FA4 against fp32
attention over the same selections (vLLM's expansion of random block picks
plus the causal tail)."""

from __future__ import annotations

import torch

from experiments.serving.qwen4_latency.qsa_fa4 import attend, dequant_request

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]


def torch_decode(cache: torch.Tensor, table: torch.Tensor, n: int) -> torch.Tensor:
    page = cache.shape[1]
    tokens = torch.arange(n, device=cache.device)
    rows = cache[table[tokens // page].long(), tokens % page]  # [n, heads, 144]
    packed = rows[..., :128].long()
    codes = torch.stack([packed & 15, packed >> 4], -1).flatten(-2)  # [n, h, 256]
    lut = torch.tensor(E2M1, device=cache.device)
    values = lut[codes & 7] * torch.where(codes >= 8, -1.0, 1.0)
    scales = rows[..., 128:].view(torch.float8_e4m3fn).float()
    return (values.view(n, -1, 16, 16) * scales[..., None]).view(n, -1, 256)


def main() -> None:
    from vllm.models.qwen4_exp.nvidia.ops.qsa_indexer import qsa_selection_width
    from vllm.models.qwen4_exp.nvidia.ops.qsa_nvfp4 import qsa_store_nvfp4_cache
    from vllm.models.qwen4_exp.nvidia.qsa_hisparse import expand_qsa_block_indices

    dev = torch.device("cuda")
    torch.manual_seed(0)
    n, heads, page = 3000, 2, 64
    blocks = n // page + 1
    cache = torch.zeros(blocks + 3, page, heads, 144, dtype=torch.uint8, device=dev)
    table = torch.randperm(blocks + 3, device=dev)[:blocks].int()
    slots = (
        table[torch.arange(n, device=dev) // page].long() * page
        + torch.arange(n, device=dev) % page
    )
    rows = torch.randn(n, heads, 256, device=dev, dtype=torch.bfloat16) * 3
    qsa_store_nvfp4_cache(cache, slots, rows)
    ours = dequant_request(cache, table, n)
    ref = torch_decode(cache, table, n)
    print(
        "dequant: bitwise equal to the torch decode:",
        bool((ours.float() == ref).all()),
        "| max |x - row| / max|row|:",
        round(((ours.float() - rows.float()).abs().max() / rows.abs().max()).item(), 3),
    )

    topk, ratio, q_heads = 512, 4, 16
    query = torch.randn(n, q_heads, 256, device=dev, dtype=torch.bfloat16)
    value = dequant_request(cache, table, n)
    key = torch.randn(n, heads, 256, device=dev, dtype=torch.bfloat16)
    positions = torch.arange(n, device=dev)
    visible = (positions + 1) // ratio
    picks = torch.rand(n, n // ratio + 1, device=dev).argsort(-1)[:, :topk]
    picks = torch.where(picks < visible[:, None], picks, -1).sort(-1, descending=True)
    block_ids = picks.values.int().contiguous()
    indices = torch.empty(
        n, qsa_selection_width(topk, ratio), dtype=torch.int32, device=dev
    )
    expand_qsa_block_indices(block_ids, positions, ratio, indices)
    scale = 256**-0.5
    out = attend(query, key, value, indices, scale).float()
    mask = torch.zeros(n, n + 1, dtype=torch.bool, device=dev)
    mask.scatter_(1, torch.where(indices >= 0, indices, n).long(), True)
    mask = mask[:, :n]
    kq = key.float().repeat_interleave(q_heads // heads, 1)
    vq = value.float().repeat_interleave(q_heads // heads, 1)
    scores = torch.einsum("thd,shd->hts", query.float(), kq) * scale
    scores = scores.masked_fill(~mask[None], float("-inf"))
    ref = torch.einsum("hts,shd->thd", scores.softmax(-1), vq)
    err = (out - ref).abs().max().item()
    print(
        f"attention: selected keys per query {mask.sum(1).float().mean():.0f} "
        f"(max {mask.sum(1).max()}), max |FA4 - fp32| {err:.4f} "
        f"(|ref| max {ref.abs().max():.2f})"
    )


if __name__ == "__main__":
    main()

"""CuTe entry point of the direct sparse-attention kernel (see qsa_direct.py).

A module of its own because CuTe evaluates annotations in module globals, and
only GPU hosts have CuTe. Tensors pass as one-element views, sizes apart.
"""

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver
from cutlass import BFloat16, Float32, Int32, Int64, Uint8

from experiments.serving.qwen4_latency.csrc.qsa_prims import launch
from experiments.serving.qwen4_latency.csrc.qsa_prims.config import Nvfp4PrimsConfig


@cute.jit
def adapter(
    q: cute.Tensor,
    k: cute.Tensor,
    v: cute.Tensor,
    gate: cute.Tensor,
    out: cute.Tensor,
    seq_lens: cute.Tensor,
    q_offsets: cute.Tensor,
    fragments: cute.Tensor,
    members: cute.Tensor,
    partial: cute.Tensor,
    stats: cute.Tensor,
    counters: cute.Tensor,
    tokens: Int32,
    routes: Int32,
    fragments_stride: Int32,
    members_stride: Int32,
    pages: Int64,
    page_bytes: Int64,
    gate_token_bytes: Int64,
    max_kv_len: Int32,
    stream: driver.CUstream,
    cfg: cutlass.Constexpr,
) -> None:
    heads = cfg.heads_q_per_kv * cfg.num_kv_heads
    q_rows = cute.make_tensor(
        q.iterator, cute.make_layout((tokens, heads, 256), stride=(heads * 256, 256, 1))
    )
    lengths = cute.make_tensor(
        seq_lens.iterator, cute.make_layout((routes,), stride=(1,))
    )
    table = cute.make_tensor(
        fragments.iterator,
        cute.make_layout((routes, fragments_stride), stride=(fragments_stride, 1)),
    )
    masks = cute.make_tensor(
        members.iterator,
        cute.make_layout((routes, members_stride), stride=(members_stride, 1)),
    )
    launch.launch_nvfp4_prims(
        q_rows, k, v, k, v, out, lengths, q_offsets, table, masks,
        partial, stats, counters, pages,
        Float32(1.0 / 16.0), Float32(1.0), (), stream, cfg,
        Int32(1), Int32(cfg.tile_q), max_kv_len,
        Int64(gate.iterator.toint()), gate_token_bytes, page_bytes,
    )  # fmt: skip


def compile_kernel(config: Nvfp4PrimsConfig):
    def fake(dtype, align):
        return cute.runtime.make_fake_compact_tensor(dtype, (1,), assumed_align=align)

    q_type = cutlass.Float8E4M3FN if config.fp8_qk else BFloat16
    types = [(q_type, 16), (Uint8, 16), (Uint8, 16), (BFloat16, 16), (BFloat16, 16)]
    types += [(Int32, 4)] * 4 + [(BFloat16, 16), (Float32, 16), (Int32, 4)]
    return cute.compile(
        adapter,
        *(fake(*t) for t in types),
        *[Int32(1)] * 4,
        *[Int64(1)] * 3,
        Int32(1),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        config,
        options="--enable-tvm-ffi --opt-level 3",
    )

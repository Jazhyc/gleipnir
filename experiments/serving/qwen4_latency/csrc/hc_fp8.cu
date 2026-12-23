// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
//
// Qwen4-35B-A3B hyper-connection kernels over E4M3 normalized streams, for
// long prefills on the SM100 family. Modified for Gleipnir from vLLM's
// csrc/qwen4_exp/hc_down_silu.cu and hc_up_gate_mix.cu (926d5b192cb0): the
// same warp roles, barriers and tile shapes, with
//   - xn (4 streams of 2048 per token) read as E4M3 with one scale,
//   - the down weight as E4M3 with one scale (tcgen05 has no E4M3 x BF16),
//   - the up projection still BF16 x BF16,
//   - optionally the mixed output also quantized to NVFP4, with vLLM's
//     scaled_fp4_quant arithmetic, for the layer that consumes it,
//   - only the persistent prefill paths, behind a plain C interface (the
//     library needs neither torch nor vLLM to build).
//
//   down: acc = alpha * (xn8 @ w8^T)
//         lowrank = bf16(silu(acc[:, :256] / 4)); inj = bf16(acc[:, 256:260])
//   up:   out[m, c] = sum_s sigmoid(lowrank[m] . w_up[s * 2048 + c])
//                     * xn[m, s * 2048 + c] / 4
//
// An E4M3 row of K values has the bytes of a BF16 row of K / 2 values, and
// TMA swizzles bytes, so the down kernel's maps, stages and descriptors are
// the BF16 ones over half the columns; an MMA covers the same 32 bytes.

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <type_traits>

namespace {

constexpr int HC = 4, H = 2048, R = 256, DN = R + HC;
constexpr long kEvictNormal = 0x1000000000000000L;
constexpr long kEvictFirst = 0x12F0000000000000L;

// ---- PTX wrappers ----

__device__ __forceinline__ int smem_addr(const void* p) {
  return static_cast<int>(__cvta_generic_to_shared(p));
}

template <int kCtas>
__device__ __forceinline__ int leader_cta_addr(const void* p) {
  return kCtas == 2 ? (smem_addr(p) & ~(1 << 24)) : smem_addr(p);
}

// PTX elects the same lane for the same membermask every time.
__device__ __forceinline__ int elect_sync() {
  int pred;
  asm("{\n"
      ".reg .pred p;\n"
      "elect.sync _|p, 0xffffffff;\n"
      "selp.u32 %0, 1, 0, p;\n"
      "}\n"
      : "=r"(pred));
  return pred;
}

__device__ __forceinline__ void bar_sync(int id, int threads) {
  asm volatile("bar.sync %0, %1;" : : "r"(id), "r"(threads) : "memory");
}

__device__ __forceinline__ void cluster_sync() {
  asm volatile("barrier.cluster.arrive.release.aligned;" : : : "memory");
  asm volatile("barrier.cluster.wait.acquire.aligned;" : : : "memory");
}

__device__ __forceinline__ void tcgen05_before_thread_sync() {
  asm volatile("tcgen05.fence::before_thread_sync;" : : : "memory");
}

__device__ __forceinline__ void tcgen05_after_thread_sync() {
  asm volatile("tcgen05.fence::after_thread_sync;" : : : "memory");
}

__device__ __forceinline__ void fence_proxy_async_smem() {
  asm volatile("fence.proxy.async.shared::cta;" : : : "memory");
}

__device__ __forceinline__ void mbarrier_init(uint64_t* bar, int count) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
               :
               : "r"(smem_addr(bar)), "r"(count)
               : "memory");
}

// Relaxed: for arrivals that publish nothing the arriving thread wrote and
// whose earlier TMEM loads are ordered by the tcgen05 fences.
template <int kCtas>
__device__ __forceinline__ void mbarrier_arrive_relaxed(uint64_t* bar) {
  asm volatile("mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [%0];"
               :
               : "r"(leader_cta_addr<kCtas>(bar))
               : "memory");
}

// Release (the default): this thread's shared memory reads come first.
__device__ __forceinline__ void mbarrier_arrive_release(uint64_t* bar) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];"
               :
               : "r"(smem_addr(bar))
               : "memory");
}

// `issue` (here and below) is a PTX predicate: the whole warp runs the loop
// and only the elected lane issues, with no branch per iteration.
template <int kCtas>
__device__ __forceinline__ void mbarrier_expect_tx(uint64_t* bar, int tx_bytes,
                                                   int issue) {
  asm volatile(
      "{\n"
      ".reg .pred q;\n"
      "setp.ne.b32 q, %2, 0;\n"
      "@q mbarrier.arrive.expect_tx.relaxed.cluster.shared::cluster.b64 _, "
      "[%0], %1;\n"
      "}\n"
      :
      : "r"(leader_cta_addr<kCtas>(bar)), "r"(tx_bytes), "r"(issue)
      : "memory");
}

__device__ __forceinline__ void mbarrier_wait(uint64_t* bar, int phase) {
  asm volatile(
      "{\n"
      ".reg .pred P1;\n"
      "LAB_WAIT:\n"
      "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P1, [%0], %1, "
      "0x989680;\n"
      "@!P1 bra LAB_WAIT;\n"
      "}\n"
      :
      : "r"(smem_addr(bar)), "r"(phase)
      : "memory");
}

template <int kCtas>
__device__ __forceinline__ void tmem_alloc(int* dst, int cols) {
  asm volatile(
      "tcgen05.alloc.cta_group::%2.sync.aligned.shared::cta.b32 [%0], %1;"
      :
      : "r"(smem_addr(dst)), "r"(cols), "n"(kCtas)
      : "memory");
  asm volatile("tcgen05.relinquish_alloc_permit.cta_group::%0.sync.aligned;"
               :
               : "n"(kCtas)
               : "memory");
}

template <int kCtas>
__device__ __forceinline__ void tmem_free(int tmem_addr, int cols) {
  asm volatile("tcgen05.dealloc.cta_group::%2.sync.aligned.b32 %0, %1;"
               :
               : "r"(tmem_addr), "r"(cols), "n"(kCtas)
               : "memory");
}

template <int kCtas>
__device__ __forceinline__ void tma_load_2d(void* dst, const CUtensorMap* tm,
                                            int c0, int c1, uint64_t* bar,
                                            long hint, int issue) {
  asm volatile(
      "{\n"
      ".reg .pred q;\n"
      "setp.ne.b32 q, %7, 0;\n"
      "@q cp.async.bulk.tensor.2d.cta_group::%6.shared::cluster.global"
      ".mbarrier::complete_tx::bytes.L2::cache_hint"
      " [%0], [%1, {%2, %3}], [%4], %5;\n"
      "}\n"
      :
      : "r"(smem_addr(dst)), "l"(tm), "r"(c0), "r"(c1),
        "r"(leader_cta_addr<kCtas>(bar)), "l"(hint), "n"(kCtas), "r"(issue)
      : "memory");
}

__device__ __forceinline__ void tma_store_2d(const CUtensorMap* tm,
                                             const void* src, int c0, int c1) {
  asm volatile(
      "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%0, {%2, %3}], "
      "[%1];"
      :
      : "l"(tm), "r"(smem_addr(src)), "r"(c0), "r"(c1)
      : "memory");
}

// K-major 128B-swizzle SMEM descriptor (stride 8 * 128 B, version 1).
__device__ __forceinline__ long make_sw128_desc(int addr) {
  constexpr long kHi = ((8 * 128) >> 4) | (1 << 14) | (2 << 29);
  return (kHi << 32) | uint32_t(addr >> 4);
}

// FP32 accumulator; operand format fields are 1 = BF16 (kind f16) and
// 0 = E4M3 (kind f8f6f4), as in CUTLASS's InstrDescriptor.
constexpr int make_idesc(int mma_m, int mma_n, bool fp8) {
  return (1 << 4) | (fp8 ? 0 : (1 << 7) | (1 << 10)) | ((mma_n >> 3) << 17) |
         ((mma_m >> 4) << 24);
}

// One MMA over 32 bytes of K per operand row: 32 E4M3 or 16 BF16 values.
template <int kCtas, bool kFp8>
__device__ __forceinline__ void tcgen05_mma(int tmem, long ad, long bd,
                                            int idesc, int accum, int issue) {
  if constexpr (!kFp8) {
    asm volatile(
        "{\n"
        ".reg .pred p, q;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "setp.ne.b32 q, %6, 0;\n"
        "@q tcgen05.mma.cta_group::%5.kind::f16 [%0], %1, %2, %3, p;\n"
        "}\n"
        :
        : "r"(tmem), "l"(ad), "l"(bd), "r"(idesc), "r"(accum), "n"(kCtas),
          "r"(issue));
  } else if constexpr (kCtas == 2) {
    // f8f6f4 takes a column-disable mask (0: none), 4 words per CTA.
    asm volatile(
        "{\n"
        ".reg .pred p, q;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "setp.ne.b32 q, %5, 0;\n"
        "@q tcgen05.mma.cta_group::2.kind::f8f6f4 [%0], %1, %2, %3, "
        "{%6, %6, %6, %6, %6, %6, %6, %6}, p;\n"
        "}\n"
        :
        : "r"(tmem), "l"(ad), "l"(bd), "r"(idesc), "r"(accum), "r"(issue),
          "r"(0));
  } else {
    asm volatile(
        "{\n"
        ".reg .pred p, q;\n"
        "setp.ne.b32 p, %4, 0;\n"
        "setp.ne.b32 q, %5, 0;\n"
        "@q tcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, "
        "{%6, %6, %6, %6}, p;\n"
        "}\n"
        :
        : "r"(tmem), "l"(ad), "l"(bd), "r"(idesc), "r"(accum), "r"(issue),
          "r"(0));
  }
}

// With a CTA pair the commit arrives on `bar` in both CTAs.
template <int kCtas>
__device__ __forceinline__ void tcgen05_commit(uint64_t* bar, int issue) {
  if constexpr (kCtas == 2) {
    asm volatile(
        "{\n"
        ".reg .pred q;\n"
        "setp.ne.b32 q, %2, 0;\n"
        "@q tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster"
        ".multicast::cluster.b64 [%0], %1;\n"
        "}\n"
        :
        : "r"(smem_addr(bar)), "h"(uint16_t(0x3)), "r"(issue)
        : "memory");
  } else {
    asm volatile(
        "{\n"
        ".reg .pred q;\n"
        "setp.ne.b32 q, %1, 0;\n"
        "@q tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster"
        ".b64 [%0];\n"
        "}\n"
        :
        : "r"(smem_addr(bar)), "r"(issue)
        : "memory");
  }
}

template <int N>
__device__ __forceinline__ void tmem_load(int addr, float (&v)[N]) {
  static_assert(N == 16 || N == 8);
  if constexpr (N == 16) {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x16.b32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]),
          "=f"(v[5]), "=f"(v[6]), "=f"(v[7]), "=f"(v[8]), "=f"(v[9]),
          "=f"(v[10]), "=f"(v[11]), "=f"(v[12]), "=f"(v[13]), "=f"(v[14]),
          "=f"(v[15])
        : "r"(addr));
  } else {
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, "
        "[%8];"
        : "=f"(v[0]), "=f"(v[1]), "=f"(v[2]), "=f"(v[3]), "=f"(v[4]),
          "=f"(v[5]), "=f"(v[6]), "=f"(v[7])
        : "r"(addr));
  }
}

__device__ __forceinline__ void tmem_load_wait() {
  asm volatile("tcgen05.wait::ld.sync.aligned;" : : : "memory");
}

__device__ __forceinline__ uint4 ld_shared_v4(int addr) {
  uint4 v;
  asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "r"(addr));
  return v;
}

__device__ __forceinline__ void st_shared_v4(int addr, uint4 v) {
  asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "r"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ void stg_l1na_b32x4(void* ptr, uint4 v) {
  asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
               :
               : "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
               : "memory");
}

__device__ __forceinline__ float tanh_approx(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x));
  return t;
}

__device__ __forceinline__ float rcp_approx_ftz(float x) {
  float r;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ void advance(int& stage, int& phase, int stages) {
  if (++stage == stages) {
    stage = 0;
    phase ^= 1;
  }
}

// ---- Down + inject + SiLU ----

template <int BM_, int BN_, int STAGES_, int kAccStages_>
struct DownCfg {
  static constexpr int BM = BM_, BN = BN_, BK = 64;  // BK in 2-byte units
  static constexpr int STAGES = STAGES_, kAccStages = kAccStages_;
  static constexpr int kCtas = 2;
  static constexpr int KU = HC * H / 2;  // 2-byte units per row
  // Warps 0-3: epilogue (warp 0 also allocates TMEM); 4: MMA; 5: TMA weight;
  // 6: TMA xn.
  static constexpr int kThreads = 7 * 32;
  static constexpr int kBRows = BN / kCtas;  // weight rows loaded per CTA
  static constexpr int TOTAL_K = KU / BK;
  static constexpr int NUM_N_TILES = (DN + BN - 1) / BN;
  // BM = 64: the accumulator is split across two TMEM column halves.
  static constexpr int TMEM_STRIDE = (BM == 64) ? (BN / 2) : BN;
  static constexpr int COLS_PER_WARP = TMEM_STRIDE;
  static constexpr int TMEM_TOTAL = kAccStages * TMEM_STRIDE;
  static constexpr int TMEM_COLS =
      TMEM_TOTAL <= 64
          ? 64
          : (TMEM_TOTAL <= 128 ? 128 : (TMEM_TOTAL <= 256 ? 256 : 512));
  static_assert(BM == 64 || BM == 128);
  // CUTLASS's constraint for f8f6f4 on a CTA pair; vLLM's BF16 tiles of 144
  // columns break it, so this kernel uses 96 and 160.
  static_assert(BN % 32 == 0 && BN <= 256 && TMEM_TOTAL <= 512);
  static_assert(COLS_PER_WARP % 16 == 0);

  struct SharedStorage {
    alignas(1024) uint16_t a[STAGES][BM * BK];
    alignas(1024) uint16_t b[STAGES][kBRows * BK];
    alignas(8) uint64_t tma_full[STAGES];
    alignas(8) uint64_t tma_empty[STAGES];
    alignas(8) uint64_t tmem_full[kAccStages];
    alignas(8) uint64_t tmem_empty[kAccStages];
    int tmem_base;
  };
};

// Columns n < R go through SiLU into lowrank; R <= n < DN go to inj_out.
template <int N>
__device__ __forceinline__ void store_silu_chunk(__nv_bfloat16* lowrank,
                                                 __nv_bfloat16* inj_out, int m,
                                                 int col0,
                                                 const float (&vals)[N]) {
  const int64_t lr_row = int64_t(m) * R;
  // silu(x) = h + h * tanh(h), with x = acc / HC, h = x / 2.
  auto silu_hc = [](float acc) {
    const float h = acc * (0.5f / HC);
    return fmaf(h, tanh_approx(h), h);
  };
  if (col0 + N <= R) {
#pragma unroll
    for (int c = 0; c < N; c += 8) {
      uint4 o;
      auto* p = reinterpret_cast<__nv_bfloat162*>(&o);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        p[j] = __floats2bfloat162_rn(silu_hc(vals[c + 2 * j]),
                                     silu_hc(vals[c + 2 * j + 1]));
      }
      stg_l1na_b32x4(lowrank + lr_row + col0 + c, o);
    }
    return;
  }
#pragma unroll
  for (int j = 0; j < N; ++j) {
    const int n = col0 + j;
    if (n < R) {
      lowrank[lr_row + n] = __float2bfloat16(silu_hc(vals[j]));
    } else if (n < DN) {
      inj_out[int64_t(m) * HC + (n - R)] = __float2bfloat16(vals[j]);
    }
  }
}

template <typename Cfg>
__global__ void __launch_bounds__(Cfg::kThreads, 1)
    hc_down_fp8_kernel(const __grid_constant__ CUtensorMap tm_xn,
                       const __grid_constant__ CUtensorMap tm_w,
                       __nv_bfloat16* __restrict__ lowrank,
                       __nv_bfloat16* __restrict__ inj_out, int M,
                       bool xn_fits_l2, float alpha) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  constexpr int BM = Cfg::BM, BN = Cfg::BN, BK = Cfg::BK;
  constexpr int STAGES = Cfg::STAGES, kAccStages = Cfg::kAccStages;
  constexpr int kCtas = Cfg::kCtas, kBRows = Cfg::kBRows;
  constexpr int TMEM_STRIDE = Cfg::TMEM_STRIDE;

  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& sm = *reinterpret_cast<typename Cfg::SharedStorage*>(smem_raw);

  const int warp = __shfl_sync(0xffffffffu, int(threadIdx.x) >> 5, 0);
  const int lane = int(threadIdx.x) & 31;
  const int rank = int(blockIdx.x) % kCtas;
  const int first_tile = int(blockIdx.x) / kCtas;
  const int tile_step = int(gridDim.x) / kCtas;
  const int num_m = (M + BM * kCtas - 1) / (BM * kCtas);
  const int num_tiles = num_m * Cfg::NUM_N_TILES;  // N-fastest

  if (warp == 4 && elect_sync()) {
    for (int i = 0; i < STAGES; ++i) {
      // Each CTA of the pair arms its own bytes on the leader CTA's barrier.
      mbarrier_init(&sm.tma_full[i], 2 * kCtas);  // 2 TMA warps per CTA
      mbarrier_init(&sm.tma_empty[i], 1);
    }
    for (int i = 0; i < kAccStages; ++i) {
      mbarrier_init(&sm.tmem_full[i], 1);
      mbarrier_init(&sm.tmem_empty[i], kCtas * 128);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  cluster_sync();  // the pair signals each other's barriers from here on

  constexpr int BAR_TMEM_ALLOC = 1;  // warps 0-4
  if (warp >= 5) {
    // Only xn is written by the previous kernel, so only its warp waits.
    const bool is_x = warp == 6;
    if (is_x) cudaGridDependencySynchronize();
    const CUtensorMap* tm = is_x ? &tm_xn : &tm_w;
    uint16_t* dst = is_x ? sm.a[0] : sm.b[0];
    const int stage_elems = is_x ? BM * BK : kBRows * BK;
    const int leader = elect_sync();
    int stage = 0, phase = 0;
    for (int t = first_tile; t < num_tiles; t += tile_step) {
      const int nt = t % Cfg::NUM_N_TILES;
      const int m0 = (t / Cfg::NUM_N_TILES) * (BM * kCtas) + rank * BM;
      const int row0 = is_x ? m0 : nt * BN + rank * kBRows;
      const bool keep_x = xn_fits_l2 && nt != 0;
      const long hint = (is_x && !keep_x) ? kEvictFirst : kEvictNormal;
      for (int kb = 0; kb < Cfg::TOTAL_K; ++kb) {
        mbarrier_wait(&sm.tma_empty[stage], phase ^ 1);
        __syncwarp();
        mbarrier_expect_tx<kCtas>(&sm.tma_full[stage], stage_elems * 2, leader);
        tma_load_2d<kCtas>(dst + stage * stage_elems, tm, kb * BK, row0,
                           &sm.tma_full[stage], hint, leader);
        advance(stage, phase, STAGES);
      }
    }
    // Drain: no MMA commit may be in flight to this CTA when it exits.
    for (int i = 0; i < STAGES; ++i) {
      mbarrier_wait(&sm.tma_empty[stage], phase ^ 1);
      advance(stage, phase, STAGES);
    }
  } else if (warp == 4) {
    // The leader CTA issues the MMAs for the pair.
    bar_sync(BAR_TMEM_ALLOC, 5 * 32);
    tcgen05_after_thread_sync();
    const int tmem_base = sm.tmem_base;
    if (rank == 0) {
      constexpr int idesc = make_idesc(BM * kCtas, BN, true);
      const int leader = elect_sync();
      int stage = 0, phase = 0, iter = 0;
      for (int t = first_tile; t < num_tiles; t += tile_step, ++iter) {
        const int acc = iter % kAccStages;
        const int tmem_acc = tmem_base + acc * TMEM_STRIDE;
        mbarrier_wait(&sm.tmem_empty[acc], ((iter / kAccStages) & 1) ^ 1);
        __syncwarp();
        tcgen05_after_thread_sync();
        for (int kb = 0; kb < Cfg::TOTAL_K; ++kb) {
          mbarrier_wait(&sm.tma_full[stage], phase);
          __syncwarp();
          tcgen05_after_thread_sync();
          const int a = smem_addr(sm.a[stage]), b = smem_addr(sm.b[stage]);
  #pragma unroll
          for (int k = 0; k < 4; ++k) {
            tcgen05_mma<kCtas, true>(tmem_acc, make_sw128_desc(a + 32 * k),
                                     make_sw128_desc(b + 32 * k), idesc,
                                     (kb | k) > 0, leader);
          }
          tcgen05_commit<kCtas>(&sm.tma_empty[stage], leader);
          advance(stage, phase, STAGES);
        }
        tcgen05_commit<kCtas>(&sm.tmem_full[acc], leader);
      }
      // Drain the epilogue's last release of each accumulator.
      for (int i = 0; i < kAccStages; ++i, ++iter) {
        mbarrier_wait(&sm.tmem_empty[iter % kAccStages],
                      ((iter / kAccStages) & 1) ^ 1);
      }
    }
  } else {
    if (warp == 0) {
      // The previous kernel may still hold TMEM.
      cudaGridDependencySynchronize();
      tmem_alloc<kCtas>(&sm.tmem_base, Cfg::TMEM_COLS);
    }
    tcgen05_before_thread_sync();
    bar_sync(BAR_TMEM_ALLOC, 5 * 32);
    tcgen05_after_thread_sync();
    const int tmem_base = sm.tmem_base;
    // Warp w can only access TMEM lanes 32w..32w+31.
    const int row = (BM == 64) ? ((warp & 1) * 32 + lane) : (warp * 32 + lane);
    const int col_off = (BM == 64) ? ((warp >> 1) * (BN / 2)) : 0;
    constexpr int COLS = Cfg::COLS_PER_WARP;
    int iter = 0;
    for (int t = first_tile; t < num_tiles; t += tile_step, ++iter) {
      const int acc = iter % kAccStages;
      const int n0 = (t % Cfg::NUM_N_TILES) * BN;
      const int m =
          (t / Cfg::NUM_N_TILES) * (BM * kCtas) + rank * BM + row;
      mbarrier_wait(&sm.tmem_full[acc], (iter / kAccStages) & 1);
      __syncwarp();  // tcgen05.ld is warp-collective
      tcgen05_after_thread_sync();
      const int tmem_row = tmem_base + ((warp * 32) << 16) + acc * TMEM_STRIDE;
      auto handle_chunk = [&]<int N>(int c_off) {
        float v[N];
        tmem_load<N>(tmem_row + c_off, v);
        tmem_load_wait();
  #pragma unroll
        for (int j = 0; j < N; ++j) v[j] *= alpha;
        if (m < M) {
          store_silu_chunk<N>(lowrank, inj_out, m, n0 + col_off + c_off, v);
        }
        __syncwarp();
      };
  #pragma unroll
      for (int c = 0; c < COLS / 16; ++c) {
        handle_chunk.template operator()<16>(c * 16);
      }
      tcgen05_before_thread_sync();
      mbarrier_arrive_relaxed<kCtas>(&sm.tmem_empty[acc]);
    }
  }
  // Covers the peer's MMAs into our TMEM.
  tcgen05_before_thread_sync();
  cluster_sync();
  tcgen05_after_thread_sync();
  if (warp == 0) tmem_free<kCtas>(sm.tmem_base, Cfg::TMEM_COLS);
#endif
}

// ---- Up + gate mix (+ NVFP4) ----

constexpr int UBM = 128, UBK = 64;
constexpr int kChunk = 16;  // output columns per epilogue thread
constexpr int kEpiWarp0 = 4;

// NVFP4 copy of the output: none, scales in the 128x4 swizzled layout of
// dense tcgen05 GEMMs, or row-major scales (FlashInfer's CuTe DSL MoE).
enum : int { kNoFp4 = 0, kFp4Swizzled = 1, kFp4Linear = 2 };

// kValues: the NVFP4 values are staged in shared memory too and stored with TMA,
// not by each thread (the scales always are staged).
template <int BC_, int kStages_, int kAccStages_, int kXStages_, int kCtas_,
          bool kValues_>
struct UpCfg {
  static constexpr bool kValues = kValues_;
  static constexpr int BC = BC_, kStages = kStages_, kAccStages = kAccStages_,
                       kXStages = kXStages_, kCtas = kCtas_;
  static constexpr int NUM_K_BLOCKS = R / UBK;
  static constexpr int BLOCK_N = HC * BC, NUM_N_BLOCKS = H / BC;
  static constexpr int kBRows = BLOCK_N / kCtas;
  static constexpr int kEpiWarpGroups = BC / kChunk;
  static constexpr int kThreads = 128 + 128 * kEpiWarpGroups;
  static constexpr int kTmemCols = kAccStages * BLOCK_N;
  static_assert(kTmemCols <= 512 && (kTmemCols & (kTmemCols - 1)) == 0);
  // An xn row is BC E4M3 bytes in shared memory: 16-byte chunk c of row r
  // lands at chunk c ^ ((r >> kXRowShift) & kXSwizzleMask).
  static_assert(BC == 32 || BC == 64);
  static constexpr CUtensorMapSwizzle kXSwizzle =
      BC == 64 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_32B;
  static constexpr int kXSwizzleMask = BC / 16 - 1;
  static constexpr int kXRowShift = BC == 64 ? 1 : 2;

  struct SharedStorage {
    alignas(1024) uint16_t a[kStages][UBM * UBK];
    alignas(1024) uint16_t b[kStages][kBRows * UBK];
    alignas(1024) uint8_t x[kXStages][HC * UBM * BC];
    // Output staging, double-buffered: one UBM x kChunk block per epilogue
    // warpgroup.
    alignas(1024) uint16_t o[2][kEpiWarpGroups][UBM * kChunk];
    // The tile's NVFP4 copy, double-buffered like `o`.
    alignas(128) uint2 values[2][kValues ? UBM : 1][kEpiWarpGroups];
    alignas(16) uint8_t scales[2][UBM][kEpiWarpGroups];
    alignas(8) uint64_t full[kStages], empty[kStages];
    alignas(8) uint64_t x_full[kXStages], x_empty[kXStages];
    alignas(8) uint64_t tmem_full[kAccStages], tmem_empty[kAccStages];
    int tmem_base;
  };
};

__device__ __forceinline__ float sigmoid(float x) {
  return fmaf(0.5f, tanh_approx(0.5f * x), 0.5f);
}

// E4M3 value times 2^-120, exactly (its exponent and mantissa fields moved
// into FP32's; E4M3 subnormals become FP32 subnormals). The caller's final
// scale restores the factor. NaN codes do not occur: conversion saturates.
__device__ __forceinline__ float e4m3_shifted(uint32_t word, int byte) {
  const uint32_t b = word >> (8 * byte);
  return __uint_as_float(((b & 0x80u) << 24) | ((b & 0x7fu) << 20));
}

// One 16-value NVFP4 block with vLLM's cvt_warp_fp16_to_fp4 arithmetic.
__device__ __forceinline__ uint8_t quantize_nvfp4(const __nv_bfloat162 (&y)[8],
                                                  float global_scale,
                                                  uint2& packed) {
  float2 v[8];
  float peak = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i] = __bfloat1622float2(y[i]);
    peak = fmaxf(peak, fmaxf(fabsf(v[i].x), fabsf(v[i].y)));
  }
  const __nv_fp8_e4m3 code(global_scale * (peak * rcp_approx_ftz(6.0f)));
  const float sf = float(code);
  const float inv =
      sf != 0.f ? rcp_approx_ftz(sf * rcp_approx_ftz(global_scale)) : 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    v[i].x *= inv;
    v[i].y *= inv;
  }
  asm volatile(
      "{\n"
      ".reg .b8 b0, b1, b2, b3, b4, b5, b6, b7;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b0, %3, %2;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b1, %5, %4;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b2, %7, %6;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b3, %9, %8;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b4, %11, %10;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b5, %13, %12;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b6, %15, %14;\n"
      "cvt.rn.satfinite.e2m1x2.f32 b7, %17, %16;\n"
      "mov.b32 %0, {b0, b1, b2, b3};\n"
      "mov.b32 %1, {b4, b5, b6, b7};\n"
      "}\n"
      : "=r"(packed.x), "=r"(packed.y)
      : "f"(v[0].x), "f"(v[0].y), "f"(v[1].x), "f"(v[1].y), "f"(v[2].x),
        "f"(v[2].y), "f"(v[3].x), "f"(v[3].y), "f"(v[4].x), "f"(v[4].y),
        "f"(v[5].x), "f"(v[5].y), "f"(v[6].x), "f"(v[6].y), "f"(v[7].x),
        "f"(v[7].y));
  return reinterpret_cast<const uint8_t&>(code);
}

// Byte offset of (row, 16-value block) in [M tiles, K tiles, 32, 4, 4].
__device__ __forceinline__ int64_t swizzled_scale_offset(int row, int block) {
  constexpr int kTiles = H / 64;
  return ((int64_t(row >> 7) * kTiles + (block >> 2)) << 9) |
         ((row & 31) << 4) | (((row >> 5) & 3) << 2) | (block & 3);
}

template <typename Cfg, int kFp4>
__global__ void __launch_bounds__(Cfg::kThreads, 1)
    hc_up_fp8_kernel(const __grid_constant__ CUtensorMap tm_lowrank,
                     const __grid_constant__ CUtensorMap tm_w_up,
                     const __grid_constant__ CUtensorMap tm_xn,
                     const __grid_constant__ CUtensorMap tm_out,
                     const __grid_constant__ CUtensorMap tm_values, int M,
                     float mix_scale, uint2* __restrict__ fp4,
                     uint8_t* __restrict__ fp4_sf, float fp4_global_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  constexpr int BC = Cfg::BC, BLOCK_N = Cfg::BLOCK_N, kCtas = Cfg::kCtas;
  constexpr int kStages = Cfg::kStages, kAccStages = Cfg::kAccStages;
  constexpr int kXStages = Cfg::kXStages;
  constexpr int kEpiThreads = 128 * Cfg::kEpiWarpGroups;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& sm = *reinterpret_cast<typename Cfg::SharedStorage*>(smem_raw);

  const int warp = __shfl_sync(0xffffffffu, int(threadIdx.x) >> 5, 0);
  const int lane = int(threadIdx.x) & 31;
  const int rank = int(blockIdx.x) % kCtas;
  const int first_tile = int(blockIdx.x) / kCtas;
  const int tile_step = int(gridDim.x) / kCtas;
  const int num_tiles =
      (M + UBM * kCtas - 1) / (UBM * kCtas) * Cfg::NUM_N_BLOCKS;  // N-fastest
  const int leader = elect_sync();

  if (warp == 1 && leader) {
    for (int i = 0; i < kStages; ++i) {
      mbarrier_init(&sm.full[i], 2 * kCtas);  // two producer warps per CTA
      mbarrier_init(&sm.empty[i], 1);
    }
    for (int i = 0; i < kXStages; ++i) {
      mbarrier_init(&sm.x_full[i], 1);
      mbarrier_init(&sm.x_empty[i], kEpiThreads);
    }
    for (int i = 0; i < kAccStages; ++i) {
      mbarrier_init(&sm.tmem_full[i], 1);
      mbarrier_init(&sm.tmem_empty[i], kCtas * kEpiThreads);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  if constexpr (kCtas == 2) {
    cluster_sync();
  } else {
    __syncthreads();
  }
  // Warp 4 allocates TMEM after the PDL wait and hands the address to the MMA
  // warp and the other epilogue warps.
  constexpr int kBarTmemAlloc = 15;  // ids 1.. are the epilogue's
  auto tmem_handoff = [&](int users) {
    tcgen05_before_thread_sync();
    bar_sync(kBarTmemAlloc, users);
    tcgen05_after_thread_sync();
    return sm.tmem_base;
  };

  if (warp <= 1) {
    // Producers: warp 0 w_up (static, no PDL wait), warp 1 lowrank.
    if (warp == 1) cudaGridDependencySynchronize();
    int stage = 0, phase = 0;
    for (int t = first_tile; t < num_tiles; t += tile_step) {
      const int c0 = (t % Cfg::NUM_N_BLOCKS) * BC;
      const int m0 = (t / Cfg::NUM_N_BLOCKS) * UBM * kCtas + rank * UBM;
      for (int kb = 0; kb < Cfg::NUM_K_BLOCKS; ++kb) {
        mbarrier_wait(&sm.empty[stage], phase ^ 1);
        __syncwarp();
        if (warp == 0) {
          mbarrier_expect_tx<kCtas>(&sm.full[stage], int(sizeof(sm.b[0])),
                                    leader);
  #pragma unroll
          for (int i = 0; i < HC / kCtas; ++i) {
            const int s = rank * (HC / kCtas) + i;
            tma_load_2d<kCtas>(sm.b[stage] + i * BC * UBK, &tm_w_up, kb * UBK,
                               s * H + c0, &sm.full[stage], kEvictNormal,
                               leader);
          }
        } else {
          mbarrier_expect_tx<kCtas>(&sm.full[stage], int(sizeof(sm.a[0])),
                                    leader);
          tma_load_2d<kCtas>(sm.a[stage], &tm_lowrank, kb * UBK, m0,
                             &sm.full[stage], kEvictNormal, leader);
        }
        advance(stage, phase, kStages);
      }
    }
    // Drain the MMA commits to this CTA's barriers.
    for (int i = 0; i < kStages; ++i) {
      mbarrier_wait(&sm.empty[stage], phase ^ 1);
      advance(stage, phase, kStages);
    }
  } else if (warp == 2) {
    if (rank == 0) {
      const int tmem_base = tmem_handoff(32 + kEpiThreads);
      constexpr int idesc = make_idesc(UBM * kCtas, BLOCK_N, false);
      int stage = 0, phase = 0, iter = 0;
      for (int t = first_tile; t < num_tiles; t += tile_step, ++iter) {
        const int acc = iter % kAccStages;
        mbarrier_wait(&sm.tmem_empty[acc], ((iter / kAccStages) & 1) ^ 1);
        __syncwarp();
        tcgen05_after_thread_sync();
        for (int kb = 0; kb < Cfg::NUM_K_BLOCKS; ++kb) {
          mbarrier_wait(&sm.full[stage], phase);
          __syncwarp();
          tcgen05_after_thread_sync();
          const int a = smem_addr(sm.a[stage]), b = smem_addr(sm.b[stage]);
  #pragma unroll
          for (int k = 0; k < 4; ++k) {
            tcgen05_mma<kCtas, false>(
                tmem_base + acc * BLOCK_N, make_sw128_desc(a + 32 * k),
                make_sw128_desc(b + 32 * k), idesc, (kb | k) > 0, leader);
          }
          tcgen05_commit<kCtas>(&sm.empty[stage], leader);
          advance(stage, phase, kStages);
        }
        tcgen05_commit<kCtas>(&sm.tmem_full[acc], leader);
      }
      for (int i = 0; i < kAccStages; ++i, ++iter) {
        mbarrier_wait(&sm.tmem_empty[iter % kAccStages],
                      ((iter / kAccStages) & 1) ^ 1);
      }
    }
  } else if (warp == 3) {
    cudaGridDependencySynchronize();
    int iter = 0;
    for (int t = first_tile; t < num_tiles; t += tile_step, ++iter) {
      const int xs = iter % kXStages;
      mbarrier_wait(&sm.x_empty[xs], ((iter / kXStages) & 1) ^ 1);
      __syncwarp();
      const int m0 = (t / Cfg::NUM_N_BLOCKS) * UBM * kCtas + rank * UBM;
      const int c0 = (t % Cfg::NUM_N_BLOCKS) * BC;
      mbarrier_expect_tx<1>(&sm.x_full[xs], int(sizeof(sm.x[0])), leader);
  #pragma unroll
      for (int s = 0; s < HC; ++s) {
        tma_load_2d<1>(sm.x[xs] + s * UBM * BC, &tm_xn, s * H + c0, m0,
                       &sm.x_full[xs], kEvictFirst, leader);
      }
    }
  } else {
    if (warp == kEpiWarp0) {
      cudaGridDependencySynchronize();
      tmem_alloc<kCtas>(&sm.tmem_base, Cfg::kTmemCols);
    }
    const int tmem_base = tmem_handoff((rank == 0 ? 32 : 0) + kEpiThreads);
    // Each warpgroup mixes one kChunk-column chunk of every tile, one row per
    // thread. A warp may only access its own 32-lane quarter of TMEM.
    const int quarter = warp % 4;
    const int wg = (warp - kEpiWarp0) / 4, j = wg * kChunk;
    const int row = quarter * 32 + lane;
    const bool store_thread = quarter == 0 && leader;
    int iter = 0;
    for (int t = first_tile; t < num_tiles; t += tile_step, ++iter) {
      const int acc = iter % kAccStages, xs = iter % kXStages;
      const int m0 = (t / Cfg::NUM_N_BLOCKS) * UBM * kCtas + rank * UBM;
      const int c0 = (t % Cfg::NUM_N_BLOCKS) * BC;

      // xn: kChunk E4M3 columns of this row for every stream, unswizzled.
      mbarrier_wait(&sm.x_full[xs], (iter / kXStages) & 1);
      uint4 x[HC];
      const int chunk =
          wg ^ ((row >> Cfg::kXRowShift) & Cfg::kXSwizzleMask);
  #pragma unroll
      for (int s = 0; s < HC; ++s) {
        x[s] = ld_shared_v4(smem_addr(sm.x[xs]) + (s * UBM + row) * BC +
                            chunk * 16);
      }
      // The next TMA load into this stage must not overtake the reads above.
      fence_proxy_async_smem();
      mbarrier_arrive_release(&sm.x_empty[xs]);

      mbarrier_wait(&sm.tmem_full[acc], (iter / kAccStages) & 1);
      __syncwarp();
      tcgen05_after_thread_sync();
      float g[HC][kChunk];
  #pragma unroll
      for (int s = 0; s < HC; ++s) {
        tmem_load<kChunk>(tmem_base + ((quarter * 32) << 16) + acc * BLOCK_N +
                              s * BC + j,
                          g[s]);
      }
      tmem_load_wait();

      float o[kChunk] = {};
  #pragma unroll
      for (int s = 0; s < HC; ++s) {
        const uint32_t words[4] = {x[s].x, x[s].y, x[s].z, x[s].w};
  #pragma unroll
        for (int i = 0; i < kChunk; ++i) {
          o[i] = fmaf(sigmoid(g[s][i]), e4m3_shifted(words[i / 4], i % 4), o[i]);
        }
      }
      __nv_bfloat162 y[kChunk / 2];
  #pragma unroll
      for (int i = 0; i < kChunk / 2; ++i) {
        y[i] = __floats2bfloat162_rn(o[2 * i] * mix_scale,
                                     o[2 * i + 1] * mix_scale);
      }

      // Stage the warpgroup's UBM x kChunk block and store it with one TMA
      // store, which clips rows past M. Rows are 32 bytes, swizzled like
      // CU_TENSOR_MAP_SWIZZLE_32B.
      auto* staged = sm.o[iter & 1][wg];
      const int o_smem = smem_addr(staged + row * kChunk);
  #pragma unroll
      for (int k = 0; k < 2; ++k) {
        uint4 half;
        half.x = reinterpret_cast<const uint32_t&>(y[4 * k]);
        half.y = reinterpret_cast<const uint32_t&>(y[4 * k + 1]);
        half.z = reinterpret_cast<const uint32_t&>(y[4 * k + 2]);
        half.w = reinterpret_cast<const uint32_t&>(y[4 * k + 3]);
        st_shared_v4(o_smem + (k ^ ((lane >> 2) & 1)) * 16, half);
      }

      if constexpr (kFp4 != kNoFp4) {
        // Rows past M are zeros: the GEMM may read their scales.
        uint2 packed = {0, 0};
        uint8_t sf = 0;
        if (m0 + row < M) {
          sf = quantize_nvfp4(y, fp4_global_scale, packed);
          if constexpr (!Cfg::kValues) {
            fp4[int64_t(m0 + row) * (H / kChunk) + (c0 + j) / kChunk] = packed;
          }
        }
        if constexpr (Cfg::kValues) sm.values[iter & 1][row][wg] = packed;
        sm.scales[iter & 1][row][wg] = sf;
      }

      fence_proxy_async_smem();
      // Earlier stores must finish reading before their buffer is reused.
      if (store_thread) {
        asm volatile("cp.async.bulk.wait_group.read 0;" : : : "memory");
      }
      // The NVFP4 copy is stored by row of the whole tile, so it needs every
      // warpgroup's part.
      if constexpr (kFp4 != kNoFp4) {
        bar_sync(1, kEpiThreads);
      } else {
        bar_sync(1 + wg, 128);
      }
      if (store_thread) {
        tma_store_2d(&tm_out, staged, c0 + j, m0);
        if constexpr (kFp4 != kNoFp4 && Cfg::kValues) {
          if (wg == 0) {
            tma_store_2d(&tm_values, sm.values[iter & 1], c0 / 2, m0);
          }
        }
        asm volatile("cp.async.bulk.commit_group;" : : : "memory");
      }
      if constexpr (kFp4 != kNoFp4) {
        // One store for the row's scales: single bytes are partial writes.
        const int m = m0 + row, block = c0 / kChunk;
        constexpr bool kSwizzled = kFp4 == kFp4Swizzled;
        if (wg == 0 && m < (kSwizzled ? (M + 127) / 128 * 128 : M)) {
          using Row = std::conditional_t<BC == 64, uint32_t, uint16_t>;
          static_assert(sizeof(Row) == Cfg::kEpiWarpGroups);
          *reinterpret_cast<Row*>(
              fp4_sf + (kSwizzled ? swizzled_scale_offset(m, block)
                                  : int64_t(m) * (H / kChunk) + block)) =
              *reinterpret_cast<const Row*>(sm.scales[iter & 1][row]);
        }
      }
      tcgen05_before_thread_sync();
      mbarrier_arrive_relaxed<kCtas>(&sm.tmem_empty[acc]);
    }
    if (store_thread) {
      asm volatile("cp.async.bulk.wait_group 0;" : : : "memory");
    }
  }
  // Neither CTA of a pair frees TMEM while the pair may still use it.
  tcgen05_before_thread_sync();
  if constexpr (kCtas == 2) {
    cluster_sync();
  } else {
    __syncthreads();
  }
  tcgen05_after_thread_sync();
  if (warp == kEpiWarp0) tmem_free<kCtas>(sm.tmem_base, Cfg::kTmemCols);
#endif
}

// ---- Combine + norm + down, fused ----
//
// hc_fp8.py's combine writes the normalized streams and the down kernel reads
// them back (8 KB per token, once per weight tile). Here one CTA combines and
// norms 64 tokens of one stream, stores what later kernels read, and leaves the
// E4M3 rows in shared memory (128 KB) as the A operand of the down MMAs, stream
// after stream into one accumulator. The arithmetic is that of the two kernels:
// the Triton one's PTX, down to the order of the norm's sum, and the same MMAs
// in the same K order.
//
// All rows are shared out evenly between CTAs (memory bandwidth is the limit),
// so tiles hold up to 64 rows; the pair only splits the weight.

// What a sublayer does with the residual: add one block and store it; add one
// and store only the streams; or add the deferred one and this one, and store.
enum : int { kPlain = 0, kDefer = 1, kTwice = 2 };

struct FuseCfg {
  static constexpr int BM = 64, BK = 64, STAGES = 5, kGroups = 4;
  static constexpr int BN0 = 160, BN1 = 128;  // cover DN = 260 columns
  static constexpr int KB = H / 2 / BK;       // K blocks per stream
  static constexpr int kB0 = BN0 / 2 * BK, kB1 = BN1 / 2 * BK;
  // Warps 0-3: epilogue; 4: MMA; 5: TMA weight; then groups of 4 that combine
  // one row at a time, 16 columns per thread.
  static constexpr int kGroupWarp0 = 6;
  static constexpr int kThreads = (kGroupWarp0 + 4 * kGroups) * 32;
  static constexpr int kTmemCols = 256;
  static_assert(BN0 + BN1 >= DN && (BN0 + BN1) / 2 <= kTmemCols);

  struct SharedStorage {
    alignas(1024) uint8_t a[KB][BM * 2 * BK];
    alignas(1024) uint16_t b[STAGES][kB0 + kB1];
    alignas(16) float sums[kGroups][2][4];
    alignas(8) uint64_t a_full, a_empty, tmem_full, tmem_empty;
    alignas(8) uint64_t b_full[STAGES], b_empty[STAGES];
    int tmem_base;
  };
};
static_assert(FuseCfg::kB0 * 2 % 1024 == 0, "swizzled tiles start on 1 KB");

__device__ __forceinline__ void fence_proxy_async_cluster() {
  asm volatile("fence.proxy.async.shared::cluster;" : : : "memory");
}

// Release across the pair: the leader's MMA reads both CTAs' rows.
__device__ __forceinline__ void mbarrier_arrive_leader(uint64_t* bar) {
  asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];"
               :
               : "r"(leader_cta_addr<2>(bar))
               : "memory");
}

// 2 * sigmoid(x / HC) as Triton compiles it.
__device__ __forceinline__ float inject_gate(__nv_bfloat16 x) {
  float e, s;
  asm("ex2.approx.f32 %0, %1;"
      : "=f"(e)
      : "f"(__fmul_rn(__fmul_rn(__bfloat162float(x), 1.f / HC),
                      -0x1.715476p+0f)));
  asm("div.full.f32 %0, %1, %2;" : "=f"(s) : "f"(1.f), "f"(__fadd_rn(e, 1.f)));
  return __fadd_rn(s, s);
}

__device__ __forceinline__ float rsqrt_approx_ftz(float x) {
  float r;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
  return r;
}

__device__ __forceinline__ uint32_t to_e4m3x4(float a, float b, float c,
                                              float d) {
  uint32_t r;
  asm("{\n"
      ".reg .b16 lo, hi;\n"
      "cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
      "cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
      "mov.b32 %0, {lo, hi};\n"
      "}\n"
      : "=r"(r)
      : "f"(a), "f"(b), "f"(c), "f"(d));
  return r;
}

// 16 consecutive BF16 columns, one thread's share of a row.
struct Bf16x16 {
  uint4 v[2];
  __device__ __forceinline__ void load(const __nv_bfloat16* p) {
    v[0] = reinterpret_cast<const uint4*>(p)[0];
    v[1] = reinterpret_cast<const uint4*>(p)[1];
  }
  __device__ __forceinline__ float2 pair(int i) const {
    const uint4& q = v[i / 4];
    const uint32_t w[4] = {q.x, q.y, q.z, q.w};
    return __bfloat1622float2(
        reinterpret_cast<const __nv_bfloat162&>(w[i % 4]));
  }
};

struct FuseArgs {
  const __nv_bfloat16 *residual, *first, *first_inj, *block, *inj, *norm_w;
  __nv_bfloat16 *out, *lowrank, *inj_out;
  uint8_t* xn;
  int64_t stride_first, stride_block;
  int M, rows_per_cta, tiles, tile_rows, norm_w_stride;
  float eps, xn_scale, alpha;
};

template <int kMode>
__global__ void __launch_bounds__(FuseCfg::kThreads, 1)
    hc_fuse_fp8_kernel(const __grid_constant__ CUtensorMap tm_w0,
                       const __grid_constant__ CUtensorMap tm_w1,
                       const __grid_constant__ FuseArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000 && __CUDA_ARCH__ < 1100
  using C = FuseCfg;
  constexpr int kCombine = 128 * C::kGroups;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  auto& sm = *reinterpret_cast<C::SharedStorage*>(smem_raw);

  const int warp = __shfl_sync(0xffffffffu, int(threadIdx.x) >> 5, 0);
  const int lane = int(threadIdx.x) & 31;
  const int rank = int(blockIdx.x) % 2;
  const int64_t row0 = int64_t(blockIdx.x) * p.rows_per_cta;
  const int row_end =
      int(min(int64_t(p.M), row0 + p.rows_per_cta));  // may be <= row0

  if (warp == 4 && elect_sync()) {
    mbarrier_init(&sm.a_full, 2 * kCombine);
    mbarrier_init(&sm.a_empty, 1);
    mbarrier_init(&sm.tmem_full, 1);
    mbarrier_init(&sm.tmem_empty, 2 * 128);
    for (int i = 0; i < C::STAGES; ++i) {
      mbarrier_init(&sm.b_full[i], 2);
      mbarrier_init(&sm.b_empty[i], 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" : : : "memory");
  }
  cluster_sync();

  constexpr int BAR_TMEM_ALLOC = 1, BAR_GROUP0 = 2;
  if (warp >= C::kGroupWarp0) {
    cudaGridDependencySynchronize();
    const int group = (warp - C::kGroupWarp0) / 4;
    const int part = (warp - C::kGroupWarp0) % 4;
    const int col16 = part * 32 + lane, col = col16 * 16;
    constexpr int kRows = C::BM / C::kGroups;  // per group and stream
    const int steps = p.tiles * HC * kRows;

    struct Row {
      Bf16x16 res, first, block;
      float gate, first_gate;
    };
    // Step i: tile, stream, then every kGroups-th row of the tile.
    auto row_of = [&](int i, int& s, int& r) {
      s = (i / kRows) % HC;
      r = (i % kRows) * C::kGroups + group;
      const int m = int(row0) + (i / (kRows * HC)) * p.tile_rows + r;
      return r < p.tile_rows && m < row_end ? m : -1;
    };
    auto fetch = [&](int i, Row& x) {
      int s, r;
      const int64_t m = i < steps ? row_of(i, s, r) : -1;
      if (m < 0) return;
      x.res.load(p.residual + m * (HC * H) + s * H + col);
      x.block.load(p.block + m * p.stride_block + col);
      x.gate = inject_gate(p.inj[m * HC + s]);
      if constexpr (kMode == kTwice) {
        x.first.load(p.first + m * p.stride_first + col);
        x.first_gate = inject_gate(p.first_inj[m * HC + s]);
      }
    };

    Row now, next;
    Bf16x16 w;
    int live_rows = 0;
    fetch(0, next);
    for (int i = 0; i < steps; ++i) {
      int s, r;
      const int64_t m = row_of(i, s, r);
      now = next;
      fetch(i + 1, next);  // in flight while this row is worked on
      if (i % kRows == 0) w.load(p.norm_w + s * p.norm_w_stride + col);

      uint4 codes = make_uint4(0, 0, 0, 0);
      if (m >= 0) {
        float v[16];
        uint4 sum[2];
        auto* rounded = reinterpret_cast<__nv_bfloat162*>(sum);
        float2 square[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float2 res = now.res.pair(j);
          if constexpr (kMode == kTwice) {
            const float2 f = now.first.pair(j);
            res = __bfloat1622float2(
                __floats2bfloat162_rn(fmaf(now.first_gate, f.x, res.x),
                                      fmaf(now.first_gate, f.y, res.y)));
          }
          const float2 b = now.block.pair(j);
          // Rounded before the norm, as in vLLM.
          rounded[j] = __floats2bfloat162_rn(fmaf(now.gate, b.x, res.x),
                                             fmaf(now.gate, b.y, res.y));
          const float2 o = __bfloat1622float2(rounded[j]);
          v[2 * j] = o.x;
          v[2 * j + 1] = o.y;
          square[j] = make_float2(__fmul_rn(o.x, o.x), __fmul_rn(o.y, o.y));
        }
        if constexpr (kMode != kDefer) {
          __nv_bfloat16* out = p.out + m * (HC * H) + s * H + col;
          stg_l1na_b32x4(out, sum[0]);
          stg_l1na_b32x4(out + 8, sum[1]);
        }
        // Triton's reduction: even and odd columns in a tree, the two halves,
        // lanes 16, 8, 4, 2, 1 apart, then warps 2 and 1 apart.
#pragma unroll
        for (int n = 4; n > 0; n /= 2) {
#pragma unroll
          for (int j = 0; j < n; ++j) {
            square[j].x = __fadd_rn(square[2 * j].x, square[2 * j + 1].x);
            square[j].y = __fadd_rn(square[2 * j].y, square[2 * j + 1].y);
          }
        }
        float total = __fadd_rn(square[0].x, square[0].y);
#pragma unroll
        for (int d = 16; d > 0; d /= 2) {
          total = __fadd_rn(total, __shfl_xor_sync(0xffffffffu, total, d));
        }
        // Two buffers, alternating over the rows that exist (missing ones skip
        // the barrier): the next row's barrier orders this row's reads.
        float* sums = sm.sums[group][live_rows++ & 1];
        if (lane == 0) sums[part] = total;
        bar_sync(BAR_GROUP0 + group, 128);
        const uint4 bits = ld_shared_v4(smem_addr(sums));
        total = __fadd_rn(
            __fadd_rn(__uint_as_float(bits.x), __uint_as_float(bits.z)),
            __fadd_rn(__uint_as_float(bits.y), __uint_as_float(bits.w)));
        const float rrms =
            rsqrt_approx_ftz(__fadd_rn(__fmul_rn(total, 1.f / H), p.eps));
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const float2 g = w.pair(j);
          const float x = __fmul_rn(rrms, v[2 * j]);
          const float y = __fmul_rn(rrms, v[2 * j + 1]);
          v[2 * j] = __fmul_rn(fmaf(x, g.x, x), p.xn_scale);
          v[2 * j + 1] = __fmul_rn(fmaf(y, g.y, y), p.xn_scale);
        }
        codes = make_uint4(to_e4m3x4(v[0], v[1], v[2], v[3]),
                           to_e4m3x4(v[4], v[5], v[6], v[7]),
                           to_e4m3x4(v[8], v[9], v[10], v[11]),
                           to_e4m3x4(v[12], v[13], v[14], v[15]));
        stg_l1na_b32x4(p.xn + m * (HC * H) + s * H + col, codes);
      }
      // Fill number n of the operand waits for the MMAs of fill n - 1.
      const int fill = i / kRows;
      if (i % kRows == 0) mbarrier_wait(&sm.a_empty, (fill & 1) ^ 1);
      // As CU_TENSOR_MAP_SWIZZLE_128B places it.
      st_shared_v4(smem_addr(sm.a[col16 >> 3]) + r * 128 +
                       ((col16 ^ r) & 7) * 16,
                   codes);
      if (i % kRows == kRows - 1) {
        fence_proxy_async_cluster();
        mbarrier_arrive_leader(&sm.a_full);
      }
    }
    // Drain: no MMA commit may be in flight to this CTA when it exits.
    mbarrier_wait(&sm.a_empty, ((p.tiles * HC) & 1) ^ 1);
  } else if (warp == 5) {
    const int leader = elect_sync();
    int stage = 0, phase = 0;
    for (int t = 0; t < p.tiles; ++t) {
      for (int kb = 0; kb < HC * C::KB; ++kb) {
        mbarrier_wait(&sm.b_empty[stage], phase ^ 1);
        __syncwarp();
        mbarrier_expect_tx<2>(&sm.b_full[stage], int(sizeof(sm.b[0])), leader);
        tma_load_2d<2>(sm.b[stage], &tm_w0, kb * C::BK, rank * (C::BN0 / 2),
                       &sm.b_full[stage], kEvictNormal, leader);
        tma_load_2d<2>(sm.b[stage] + C::kB0, &tm_w1, kb * C::BK,
                       C::BN0 + rank * (C::BN1 / 2), &sm.b_full[stage],
                       kEvictNormal, leader);
        advance(stage, phase, C::STAGES);
      }
    }
    for (int i = 0; i < C::STAGES; ++i) {
      mbarrier_wait(&sm.b_empty[stage], phase ^ 1);
      advance(stage, phase, C::STAGES);
    }
  } else if (warp == 4) {
    bar_sync(BAR_TMEM_ALLOC, 5 * 32);
    tcgen05_after_thread_sync();
    const int tmem = sm.tmem_base;
    if (rank == 0) {
      constexpr int idesc0 = make_idesc(2 * C::BM, C::BN0, true);
      constexpr int idesc1 = make_idesc(2 * C::BM, C::BN1, true);
      const int leader = elect_sync();
      int stage = 0, phase = 0;
      for (int t = 0; t < p.tiles; ++t) {
        mbarrier_wait(&sm.tmem_empty, (t & 1) ^ 1);
        __syncwarp();
        tcgen05_after_thread_sync();
        for (int s = 0; s < HC; ++s) {
          mbarrier_wait(&sm.a_full, (t * HC + s) & 1);
          for (int kb = 0; kb < C::KB; ++kb) {
            mbarrier_wait(&sm.b_full[stage], phase);
            __syncwarp();
            tcgen05_after_thread_sync();
            const int a = smem_addr(sm.a[kb]), b = smem_addr(sm.b[stage]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              const int accum = (s | kb | k) > 0;
              const long ad = make_sw128_desc(a + 32 * k);
              tcgen05_mma<2, true>(tmem, ad, make_sw128_desc(b + 32 * k),
                                   idesc0, accum, leader);
              tcgen05_mma<2, true>(tmem + C::BN0 / 2, ad,
                                   make_sw128_desc(b + 2 * C::kB0 + 32 * k),
                                   idesc1, accum, leader);
            }
            tcgen05_commit<2>(&sm.b_empty[stage], leader);
            advance(stage, phase, C::STAGES);
          }
          tcgen05_commit<2>(&sm.a_empty, leader);
        }
        tcgen05_commit<2>(&sm.tmem_full, leader);
      }
      mbarrier_wait(&sm.tmem_empty, (p.tiles & 1) ^ 1);
    }
  } else {
    if (warp == 0) {
      cudaGridDependencySynchronize();
      tmem_alloc<2>(&sm.tmem_base, C::kTmemCols);
    }
    tcgen05_before_thread_sync();
    bar_sync(BAR_TMEM_ALLOC, 5 * 32);
    tcgen05_after_thread_sync();
    const int tmem = sm.tmem_base + ((warp * 32) << 16);
    // 64 rows per CTA: lanes 64-127 hold the upper half of each N tile.
    const int row = (warp & 1) * 32 + lane, half = warp >> 1;
    for (int t = 0; t < p.tiles; ++t) {
      const int m = int(row0) + t * p.tile_rows + row;
      const bool live = row < p.tile_rows && m < row_end;
      mbarrier_wait(&sm.tmem_full, t & 1);
      __syncwarp();
      tcgen05_after_thread_sync();
      auto chunk = [&](int tmem_col, int n) {
        float v[16];
        tmem_load<16>(tmem + tmem_col, v);
        tmem_load_wait();
#pragma unroll
        for (int j = 0; j < 16; ++j) v[j] *= p.alpha;
        if (live) store_silu_chunk<16>(p.lowrank, p.inj_out, m, n, v);
        __syncwarp();
      };
#pragma unroll
      for (int c = 0; c < C::BN0 / 2; c += 16) {
        chunk(c, half * (C::BN0 / 2) + c);
      }
#pragma unroll
      for (int c = 0; c < C::BN1 / 2; c += 16) {
        chunk(C::BN0 / 2 + c, C::BN0 + half * (C::BN1 / 2) + c);
      }
      tcgen05_before_thread_sync();
      mbarrier_arrive_relaxed<2>(&sm.tmem_empty);
    }
  }
  tcgen05_before_thread_sync();
  cluster_sync();
  tcgen05_after_thread_sync();
  if (warp == 0) tmem_free<2>(sm.tmem_base, C::kTmemCols);
#endif
}

// ---- Host ----

// Row-major tensor of `rows` x `cols` elements, `stride` bytes apart.
int make_map(CUtensorMap* map, const void* ptr, CUtensorMapDataType type,
             uint64_t rows, uint64_t cols, uint64_t stride, uint32_t box_cols,
             uint32_t box_rows, CUtensorMapSwizzle swizzle) {
  const cuuint64_t dims[2] = {cols, rows};
  const cuuint64_t strides[1] = {stride};
  const cuuint32_t box[2] = {box_cols, box_rows};
  const cuuint32_t elem_strides[2] = {1, 1};
  return cuTensorMapEncodeTiled(
      map, type, 2, const_cast<void*>(ptr), dims, strides, box, elem_strides,
      CU_TENSOR_MAP_INTERLEAVE_NONE, swizzle, CU_TENSOR_MAP_L2_PROMOTION_NONE,
      CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
}

// The largest dynamic shared memory of an SM100 CTA is 227 KB.
constexpr size_t kMaxSmem = 232448;

template <typename Kernel>
int configure(cudaLaunchConfig_t* config, cudaLaunchAttribute* attrs,
              Kernel* kernel, int64_t grid, int threads, size_t smem, int ctas,
              void* stream) {
  attrs[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attrs[0].val.programmaticStreamSerializationAllowed = 1;
  attrs[1].id = cudaLaunchAttributeClusterDimension;
  attrs[1].val.clusterDim.x = ctas;
  attrs[1].val.clusterDim.y = 1;
  attrs[1].val.clusterDim.z = 1;
  config->gridDim = dim3(static_cast<unsigned>(grid));
  config->blockDim = dim3(threads);
  config->dynamicSmemBytes = smem;
  config->stream = static_cast<cudaStream_t>(stream);
  config->attrs = attrs;
  config->numAttrs = 2;
  return cudaFuncSetAttribute(kernel,
                              cudaFuncAttributeMaxDynamicSharedMemorySize,
                              static_cast<int>(smem));
}

int sm_count(int* major) {
  int device = 0, sms = 0;
  if (cudaGetDevice(&device) != cudaSuccess) return 0;
  cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
  cudaDeviceGetAttribute(major, cudaDevAttrComputeCapabilityMajor, device);
  return sms;
}

struct DownArgs {
  void *lowrank, *inj;
  const void *xn, *w;
  int64_t M;
  float alpha;
  int sms;
  void* stream;
};

template <typename Cfg>
double down_cost(const DownArgs& a) {
  const int64_t tiles =
      (a.M + Cfg::BM * 2 - 1) / (Cfg::BM * 2) * Cfg::NUM_N_TILES;
  const int64_t slots = std::max(1, a.sms / 2);
  return double((tiles + slots - 1) / slots) *
         (double(Cfg::BM) + double(Cfg::BN) / 2);
}

template <typename Cfg>
int launch_down(const DownArgs& a) {
  CUtensorMap tm_xn, tm_w;
  const auto type = CU_TENSOR_MAP_DATA_TYPE_UINT16;
  int err = make_map(&tm_xn, a.xn, type, a.M, Cfg::KU, HC * H, Cfg::BK, Cfg::BM,
                     CU_TENSOR_MAP_SWIZZLE_128B);
  if (err) return 1000 + err;
  // Tiles reach past the DN rows; TMA zero-fills beyond the map.
  err = make_map(&tm_w, a.w, type, DN, Cfg::KU, HC * H, Cfg::BK, Cfg::kBRows,
                 CU_TENSOR_MAP_SWIZZLE_128B);
  if (err) return 1000 + err;
  static_assert(sizeof(typename Cfg::SharedStorage) <= kMaxSmem);
  auto* kernel = hc_down_fp8_kernel<Cfg>;
  const int64_t tiles =
      (a.M + Cfg::BM * 2 - 1) / (Cfg::BM * 2) * Cfg::NUM_N_TILES;
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attrs[2];
  err = configure(&config, attrs, kernel,
                  2 * std::min<int64_t>(tiles, std::max(1, a.sms / 2)),
                  Cfg::kThreads, sizeof(typename Cfg::SharedStorage), 2,
                  a.stream);
  if (err) return 2000 + err;
  int device = 0, l2 = 0;
  cudaGetDevice(&device);
  cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, device);
  return cudaLaunchKernelEx(
      &config, kernel, tm_xn, tm_w, static_cast<__nv_bfloat16*>(a.lowrank),
      static_cast<__nv_bfloat16*>(a.inj), static_cast<int>(a.M),
      a.M * HC * H <= int64_t(l2), a.alpha);
}

template <typename... Cfgs>
int best_down(const DownArgs& a) {
  const double costs[] = {down_cost<Cfgs>(a)...};
  int (*const launches[])(const DownArgs&) = {&launch_down<Cfgs>...};
  return launches[std::min_element(costs, costs + sizeof...(Cfgs)) - costs](a);
}

struct UpArgs {
  void* out;
  const void *lowrank, *xn, *w_up;
  int64_t M;
  float mix_scale;
  void *fp4, *fp4_sf;
  float fp4_global_scale;
  int sms;
  void* stream;
};

template <typename Cfg, int kFp4>
int launch_up(const UpArgs& a) {
  CUtensorMap tm_low, tm_w, tm_xn, tm_out, tm_values = {};
  const auto u16 = CU_TENSOR_MAP_DATA_TYPE_UINT16;
  int err = make_map(&tm_low, a.lowrank, u16, a.M, R, R * 2, UBK, UBM,
                     CU_TENSOR_MAP_SWIZZLE_128B);
  if (!err)
    err = make_map(&tm_w, a.w_up, u16, HC * H, R, R * 2, UBK, Cfg::BC,
                   CU_TENSOR_MAP_SWIZZLE_128B);
  if (!err)
    err = make_map(&tm_xn, a.xn, CU_TENSOR_MAP_DATA_TYPE_UINT8, a.M, HC * H,
                   HC * H, Cfg::BC, UBM, Cfg::kXSwizzle);
  if (!err)
    err = make_map(&tm_out, a.out, u16, a.M, H, H * 2, kChunk, UBM,
                   CU_TENSOR_MAP_SWIZZLE_32B);
  if (!err && kFp4 != kNoFp4 && Cfg::kValues)
    err = make_map(&tm_values, a.fp4, CU_TENSOR_MAP_DATA_TYPE_UINT8, a.M, H / 2,
                   H / 2, Cfg::BC / 2, UBM, CU_TENSOR_MAP_SWIZZLE_NONE);
  if (err) return 1000 + err;
  static_assert(sizeof(typename Cfg::SharedStorage) <= kMaxSmem);
  auto* kernel = hc_up_fp8_kernel<Cfg, kFp4>;
  constexpr int kCtas = Cfg::kCtas;
  const int64_t tiles =
      (a.M + UBM * kCtas - 1) / (UBM * kCtas) * Cfg::NUM_N_BLOCKS;
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attrs[2];
  err = configure(&config, attrs, kernel,
                  kCtas * std::min<int64_t>(tiles, a.sms / kCtas),
                  Cfg::kThreads, sizeof(typename Cfg::SharedStorage), kCtas,
                  a.stream);
  if (err) return 2000 + err;
  return cudaLaunchKernelEx(&config, kernel, tm_low, tm_w, tm_xn, tm_out,
                            tm_values, static_cast<int>(a.M), a.mix_scale,
                            static_cast<uint2*>(a.fp4),
                            static_cast<uint8_t*>(a.fp4_sf),
                            a.fp4_global_scale);
}

template <int kFp4>
int dispatch_up(const UpArgs& a) {
  // vLLM's crossover between the two tile shapes (1,600 rows, on a GB300).
  // The wide shape gives up a load stage to fit the NVFP4 values.
  if (a.M >= 1600) return launch_up<UpCfg<64, 3, 2, 2, 2, true>, kFp4>(a);
  return launch_up<UpCfg<32, 4, 4, 2, 1, true>, kFp4>(a);
}

int launch_fuse(FuseArgs a, const void* w, int mode, int sms, void* stream) {
  CUtensorMap w0, w1;
  const auto type = CU_TENSOR_MAP_DATA_TYPE_UINT16;
  constexpr int KU = HC * H / 2;
  int err = make_map(&w0, w, type, DN, KU, HC * H, FuseCfg::BK,
                     FuseCfg::BN0 / 2, CU_TENSOR_MAP_SWIZZLE_128B);
  if (!err)
    err = make_map(&w1, w, type, DN, KU, HC * H, FuseCfg::BK, FuseCfg::BN1 / 2,
                   CU_TENSOR_MAP_SWIZZLE_128B);
  if (err) return 1000 + err;
  static_assert(sizeof(FuseCfg::SharedStorage) <= kMaxSmem);
  // Every CTA gets an equal share of the rows, and at least half a tile.
  const int half_tile = FuseCfg::BM / 2;
  const int pairs = std::max(
      1, std::min(sms / 2, (a.M + 2 * half_tile - 1) / (2 * half_tile)));
  a.rows_per_cta = (a.M + 2 * pairs - 1) / (2 * pairs);
  a.tiles = (a.rows_per_cta + FuseCfg::BM - 1) / FuseCfg::BM;
  a.tile_rows = (a.rows_per_cta + a.tiles - 1) / a.tiles;
  auto* kernel = mode == kPlain   ? hc_fuse_fp8_kernel<kPlain>
                 : mode == kDefer ? hc_fuse_fp8_kernel<kDefer>
                                  : hc_fuse_fp8_kernel<kTwice>;
  cudaLaunchConfig_t config = {};
  cudaLaunchAttribute attrs[2];
  err = configure(&config, attrs, kernel, 2 * pairs, FuseCfg::kThreads,
                  sizeof(FuseCfg::SharedStorage), 2, stream);
  if (err) return 2000 + err;
  return cudaLaunchKernelEx(&config, kernel, w0, w1, a);
}

bool aligned(const void* p, uintptr_t bytes) {
  return reinterpret_cast<uintptr_t>(p) % bytes == 0;
}

}  // namespace

// All return 0, a cudaError_t, 1000 + a CUresult (tensor maps), 2000 + a
// cudaError_t (kernel attributes) or -1 (bad arguments or not SM100 family).
// All tensors are contiguous on the current device; `stream` is a
// cudaStream_t.
extern "C" int gleipnir_hc_down_fp8(void* lowrank, void* inj, const void* xn,
                                    const void* w, int64_t M, float alpha,
                                    void* stream) {
  int major = 0;
  const DownArgs args{lowrank, inj, xn, w, M, alpha, sm_count(&major), stream};
  if (major != 10 || M <= 0 || M > INT32_MAX - 512 || !aligned(lowrank, 16) ||
      !aligned(xn, 16) || !aligned(w, 16))
    return -1;
  //               BM   BN  STAGES kAccStages
  return best_down<DownCfg<64, 96, 14, 1>, DownCfg<64, 160, 11, 1>,
                   DownCfg<128, 96, 9, 2>, DownCfg<128, 160, 8, 2>>(args);
}

extern "C" int gleipnir_hc_up_fp8(void* out, const void* lowrank,
                                  const void* xn, const void* w_up, int64_t M,
                                  float xn_scale, int fp4_layout, void* fp4,
                                  void* fp4_sf, float fp4_global_scale,
                                  void* stream) {
  int major = 0;
  UpArgs args{out, lowrank, xn, w_up, M, 0.f, fp4, fp4_sf, fp4_global_scale,
              sm_count(&major), stream};
  if (major != 10 || M <= 0 || M > INT32_MAX - 512 || !(xn_scale > 0.f) ||
      !aligned(out, 16) || !aligned(lowrank, 16) || !aligned(xn, 16) ||
      !aligned(w_up, 16) || fp4_layout < 0 || fp4_layout > 2 ||
      (fp4_layout && (!fp4 || !fp4_sf || !aligned(fp4, 16) || !aligned(fp4_sf, 4))))
    return -1;
  args.mix_scale = 0x1p120f / (xn_scale * HC);
  if (fp4_layout == kFp4Swizzled) return dispatch_up<kFp4Swizzled>(args);
  if (fp4_layout == kFp4Linear) return dispatch_up<kFp4Linear>(args);
  return dispatch_up<kNoFp4>(args);
}

// Combine, norm and down in one kernel. `first`/`first_inj` (a deferred block
// output) and `out` (the stored residual) may be null, not both missing: with
// `first`, both blocks are added; without `out`, only the streams are stored.
extern "C" int gleipnir_hc_fuse_fp8(
    const void* residual, const void* first, const void* first_inj,
    int64_t stride_first, const void* block, const void* inj,
    int64_t stride_block, const void* norm_w, int64_t norm_w_stride, float eps,
    float xn_scale, const void* w, float alpha, void* out, void* xn,
    void* lowrank, void* inj_out, int64_t M, void* stream) {
  int major = 0;
  const int sms = sm_count(&major);
  const void* all[] = {residual, first, block, norm_w, w, out, xn, lowrank};
  for (const void* p : all) {
    if (!aligned(p, 16)) return -1;
  }
  if (major != 10 || sms < 2 || M <= 0 || M > INT32_MAX / 2 || !residual ||
      !block || !inj || !norm_w || !w || !xn || !lowrank || !inj_out ||
      (first && (!first_inj || !out)) || stride_first % 8 || stride_block % 8 ||
      (norm_w_stride != 0 && norm_w_stride != H))
    return -1;
  using In = const __nv_bfloat16*;
  using Out = __nv_bfloat16*;
  FuseArgs a = {};
  a.residual = In(residual), a.first = In(first), a.first_inj = In(first_inj);
  a.block = In(block), a.inj = In(inj), a.norm_w = In(norm_w);
  a.out = Out(out), a.lowrank = Out(lowrank), a.inj_out = Out(inj_out);
  a.xn = static_cast<uint8_t*>(xn);
  a.stride_first = stride_first, a.stride_block = stride_block;
  a.M = static_cast<int>(M), a.norm_w_stride = static_cast<int>(norm_w_stride);
  a.eps = eps, a.xn_scale = xn_scale, a.alpha = alpha;
  return launch_fuse(a, w, first ? kTwice : out ? kPlain : kDefer, sms, stream);
}

extern "C" int gleipnir_hc_fp8_abi() { return 4; }

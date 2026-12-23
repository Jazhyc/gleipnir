// Weighted sum of each token's expert rows, bit for bit FlashInfer's
// deterministic CuTe DSL MoeFinalize (FP32 multiply for slot 0, then ordered
// FP32 FMAs, rounded to BF16 once). That kernel gives each token its own block,
// leaves half of it idle at 2,048 columns and waits for every expert row before
// loading the next; this one issues all of a token's loads together and lets a
// block take several tokens.
//
// The E4M3 variant reads expert rows stored as E4M3(value / range), range a
// power of two: the same sum of those values, at half the memory traffic.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kThreads = 128, kVectors = 2;  // 128 x 2 x 8 = 2,048 columns

__device__ __forceinline__ float Lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float Hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

// Eight E4M3 values in the layout of eight BF16 ones: 2^-120 times each value,
// exact in BF16's bits (subnormals of E4M3 become BF16 subnormals). `scale`
// restores the factor. NaN codes do not occur: the conversion saturates.
__device__ __forceinline__ uint32_t Pair(uint32_t w) {  // bytes 0, 1 of w
  return ((w & 0x80u) << 8) | ((w & 0x7fu) << 4) | ((w & 0x8000u) << 16) | ((w & 0x7f00u) << 12);
}
__device__ __forceinline__ uint4 Widen(uint4 v) { return v; }
__device__ __forceinline__ uint4 Widen(uint2 v) {
  return make_uint4(Pair(v.x), Pair(v.x >> 16), Pair(v.y), Pair(v.y >> 16));
}

template <int K, typename Vec>  // Vec: eight values, uint4 (BF16) or uint2 (E4M3)
__global__ void __launch_bounds__(kThreads) Finalize(const Vec* __restrict__ rows,
                                                     uint4* __restrict__ out,
                                                     const int* __restrict__ map,
                                                     const float* __restrict__ scale, int tokens,
                                                     float factor, int per_block, bool expanded) {
  constexpr int kStride = kThreads * kVectors;  // vectors per row
  const int tid = threadIdx.x;
  // Routing is ready before FC2 signals this grid; expert rows are not.
  const int first = blockIdx.x * per_block, last = min(first + per_block, tokens);
  bool waited = false;
  for (int t = first; t < last; ++t) {
    int row[K];
    float w[K];
#pragma unroll
    for (int s = 0; s < K; ++s) {
      row[s] = map[t * K + s];
      if (expanded && row[s] >= 0) row[s] = t * K + s;
      w[s] = scale[t * K + s] * factor;  // a power of two: exact
    }
    if (!waited) {
      cudaGridDependencySynchronize();
      waited = true;
    }
    uint4 v[K][kVectors];
#pragma unroll
    for (int s = 0; s < K; ++s) {
      // A masked route has no row: read row 0 and drop it below.
      const Vec* p = rows + static_cast<int64_t>(max(row[s], 0)) * kStride + tid;
#pragma unroll
      for (int c = 0; c < kVectors; ++c) v[s][c] = Widen(p[c * kThreads]);
    }
#pragma unroll
    for (int c = 0; c < kVectors; ++c) {
      float a[8];
#pragma unroll
      for (int s = 0; s < K; ++s) {
        const uint32_t x[4] = {v[s][c].x, v[s][c].y, v[s][c].z, v[s][c].w};
        const bool keep = row[s] >= 0;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          if (s == 0) {
            a[2 * e] = keep ? Lo(x[e]) * w[0] : 0.f;
            a[2 * e + 1] = keep ? Hi(x[e]) * w[0] : 0.f;
          } else {
            a[2 * e] = keep ? __fmaf_rn(Lo(x[e]), w[s], a[2 * e]) : a[2 * e];
            a[2 * e + 1] = keep ? __fmaf_rn(Hi(x[e]), w[s], a[2 * e + 1]) : a[2 * e + 1];
          }
        }
      }
      union Out {
        __device__ Out() {}
        __nv_bfloat162 pair[4];
        uint4 word;
      } o;
#pragma unroll
      for (int e = 0; e < 4; ++e) o.pair[e] = __floats2bfloat162_rn(a[2 * e], a[2 * e + 1]);
      out[static_cast<int64_t>(t) * kStride + c * kThreads + tid] = o.word;
    }
  }
}

template <typename Vec>
int Launch(const void* rows, void* out, const void* map, const void* scale, int64_t tokens,
           int64_t k, float factor, int64_t per_block, int64_t pdl, int64_t expanded, void* stream) {
  if (tokens <= 0 || tokens > (1 << 24) || per_block <= 0 || (k != 8 && k != 9)) return -1;
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = dim3(static_cast<unsigned>((tokens + per_block - 1) / per_block));
  cfg.blockDim = dim3(kThreads);
  cfg.stream = static_cast<cudaStream_t>(stream);
  cfg.attrs = &attr;
  cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, k == 9 ? Finalize<9, Vec> : Finalize<8, Vec>,
                            static_cast<const Vec*>(rows), static_cast<uint4*>(out),
                            static_cast<const int*>(map), static_cast<const float*>(scale),
                            static_cast<int>(tokens), factor, static_cast<int>(per_block), expanded != 0);
}

}  // namespace

// rows [n, 2048] and out [tokens, 2048] BF16, map [tokens, k] int32 (negative:
// masked), scale [tokens, k] FP32; k is 8 or 9. pdl: start before FC2 ends.
// expanded: row token * k + slot, as the CuTe DSL MoE writes them; the map then
// only masks.
extern "C" int gleipnir_moe_finalize(const void* rows, void* out, const void* map,
                                     const void* scale, int64_t tokens, int64_t k,
                                     int64_t per_block, int64_t pdl, int64_t expanded,
                                     void* stream) {
  return Launch<uint4>(rows, out, map, scale, tokens, k, 1.f, per_block, pdl, expanded, stream);
}

// The same with rows [n, 2048] holding E4M3(value / range); range is a power of
// two up to 64, so that weights up to 1 times 2^120 * range stay finite.
extern "C" int gleipnir_moe_finalize_fp8(const void* rows, void* out, const void* map,
                                         const void* scale, int64_t tokens, int64_t k, float range,
                                         int64_t per_block, int64_t pdl, int64_t expanded,
                                         void* stream) {
  if (!(range > 0.f && range <= 64.f)) return -2;
  return Launch<uint2>(rows, out, map, scale, tokens, k, range * 0x1p120f, per_block, pdl, expanded, stream);
}

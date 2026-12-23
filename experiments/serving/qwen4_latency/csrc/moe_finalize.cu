// Weighted sum of each token's expert rows, bit for bit FlashInfer's
// deterministic CuTe DSL MoeFinalize (FP32 multiply for slot 0, then ordered
// FP32 FMAs, rounded to BF16 once). That kernel gives each token its own block,
// leaves half of it idle at 2,048 columns and waits for every expert row before
// loading the next; this one issues all of a token's loads together and lets a
// block take several tokens.
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

constexpr int kThreads = 128, kVectors = 2;  // 128 x 2 x 8 = 2,048 columns

__device__ __forceinline__ float Lo(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float Hi(uint32_t w) { return __uint_as_float(w & 0xffff0000u); }

template <int K>
__global__ void __launch_bounds__(kThreads) Finalize(const uint4* __restrict__ rows,
                                                     uint4* __restrict__ out,
                                                     const int* __restrict__ map,
                                                     const float* __restrict__ scale, int tokens,
                                                     int per_block) {
  constexpr int kStride = kThreads * kVectors;  // uint4 per row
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
      w[s] = scale[t * K + s];
    }
    if (!waited) {
      cudaGridDependencySynchronize();
      waited = true;
    }
    uint4 v[K][kVectors];
#pragma unroll
    for (int s = 0; s < K; ++s) {
      // A masked route has no row: read row 0 and drop it below.
      const uint4* p = rows + static_cast<int64_t>(max(row[s], 0)) * kStride + tid;
#pragma unroll
      for (int c = 0; c < kVectors; ++c) v[s][c] = p[c * kThreads];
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

}  // namespace

// rows [n, 2048] and out [tokens, 2048] BF16, map [tokens, k] int32 (negative:
// masked), scale [tokens, k] FP32; k is 8 or 9. pdl: start before FC2 ends.
extern "C" int gleipnir_moe_finalize(const void* rows, void* out, const void* map,
                                     const void* scale, int64_t tokens, int64_t k,
                                     int64_t per_block, int64_t pdl, void* stream) {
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
  return cudaLaunchKernelEx(&cfg, k == 9 ? Finalize<9> : Finalize<8>,
                            static_cast<const uint4*>(rows), static_cast<uint4*>(out),
                            static_cast<const int*>(map), static_cast<const float*>(scale),
                            static_cast<int>(tokens), static_cast<int>(per_block));
}

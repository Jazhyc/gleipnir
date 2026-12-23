// Fused QSA block selection for SM103: scores every prefill row against its
// visible compressed blocks and selects the top 512, ties to the lower block.
//
// The device code is FlashInfer v0.7.8's fp8_paged_mqa_topk_indexer_sm103
// (Apache-2.0, Copyright 2026 FlashInfer team), fetched and patched by
// build.sh. FlashInfer bounds a request's keys by its query span, which only
// fits full prefills; the patch bounds them by the block table instead (each
// row is limited by `visible` anyway), so a prompt with a cached prefix, and a
// CUDA graph padded with empty requests, select correctly too.
//
// This file replaces FlashInfer's launcher: no TVM FFI, a caller-owned score
// workspace, smaller key tasks (tables padded to the longest prompt leave
// most of a wide task empty), and vLLM's output of 512 block ids per row.
#include "qsa_device.cuh"

namespace gleipnir {

// Packed rows hold token ids, block * 4 in every fourth column. Rows that see
// at most 512 blocks keep them all.
static __global__ void Unpack(const int* packed, const int* visible, int* out,
                              int64_t rows) {
  for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
    const int seen = visible[r];
    for (int j = threadIdx.x; j < BTOPK; j += blockDim.x) {
      int block = j < seen ? j : -1;
      if (seen > BTOPK) block = packed[r * PWIDTH + CRATIO * j] >> 2;
      out[r * BTOPK + j] = block;
    }
  }
}

template <typename Kernel, typename... Args>
static cudaError_t Launch(cudaStream_t stream, dim3 grid, int threads, int smem, bool pdl,
                          Kernel kernel, Args... args) {
  cudaLaunchAttribute attr{};
  attr.id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr.val.programmaticStreamSerializationAllowed = 1;
  cudaLaunchConfig_t cfg{};
  cfg.gridDim = grid;
  cfg.blockDim = dim3(threads);
  cfg.dynamicSmemBytes = smem;
  cfg.stream = stream;
  cfg.attrs = &attr;
  cfg.numAttrs = pdl ? 1 : 0;
  return cudaLaunchKernelEx(&cfg, kernel, args...);
}

}  // namespace gleipnir

// q [T, 4, 128] E4M3; k: cache pages of page_rows contiguous 128-byte E4M3 rows,
// page_bytes apart; pages [B, table_cols]; max_pages counts 64-row tiles, not
// cache pages; cu [B + 1] row offsets from 0, pos and visible [T] absolute; packed [T, 2052]
// and ws are scratch; out [T, 512]. 0 on success, a cudaError_t, or -1 for
// arguments it does not take.
extern "C" int gleipnir_qsa_select(const void* q, const void* k, const void* pages,
                                   const void* cu, const void* pos, const void* visible,
                                   void* packed, void* ws, int64_t ws_bytes, void* out, int64_t T,
                                   int64_t B, int64_t max_pages, int64_t page_rows,
                                   int64_t page_bytes, int64_t table_cols, void* stream_ptr) {
  const cudaStream_t stream = static_cast<cudaStream_t>(stream_ptr);
  if (T <= 0 || B <= 0 || max_pages <= 0 || T > (1 << 22) || max_pages > (1 << 16)) return -1;
  if (page_rows <= 0 || page_bytes < page_rows * IDIM || table_cols <= 0) return -1;
  const auto* cu_ = static_cast<const int*>(cu);
  const auto* pos_ = static_cast<const int*>(pos);
  const auto* vis_ = static_cast<const int*>(visible);
  auto* packed_ = static_cast<int*>(packed);

  const long S = max_pages * CPAGE;  // score columns: one page is one tile
  if (S > BTOPK) {
    const int64_t fit = ws_bytes / (S * 4) / M_TILE * M_TILE;
    const int chunk = static_cast<int>(min(min(fit, T), int64_t{65535} * M_TILE));
    if (chunk <= 0) return -1;
    int per_cta = static_cast<int>((max_pages + 7) / 8);
    if (per_cta > 8) per_cta = 8;
    const int parts = static_cast<int>((max_pages + per_cta - 1) / per_cta);
    const int smem = QTILE_B + (per_cta >= 3 ? 3 : 2) * KTILE_B;
    auto score = B == 1 ? score_kernel<false, true, false> : score_kernel<false, false, false>;
    auto select = S <= 4096 ? (B == 1 ? select_kernel<true, false, true, 0, true>
                                      : select_kernel<true, false, true>)
                            : (B == 1 ? select_kernel<false, false, true, 0, true>
                                      : select_kernel<false, false, true>);
    cudaError_t err = cudaFuncSetAttribute(reinterpret_cast<const void*>(score),
                                           cudaFuncAttributeMaxDynamicSharedMemorySize,
                                           QTILE_B + 3 * KTILE_B);
    if (err != cudaSuccess) return err;
    for (int row0 = 0; row0 < T; row0 += chunk) {
      const int row1 = min(row0 + chunk, static_cast<int>(T));
      err = gleipnir::Launch(stream, dim3(parts, (row1 - row0 + M_TILE - 1) / M_TILE),
                             SCORE_THREADS, smem, false, score, static_cast<const uint8_t*>(q),
                             static_cast<const uint8_t*>(k), static_cast<const int*>(pages), cu_,
                             vis_, static_cast<float*>(ws), static_cast<int>(T),
                             static_cast<int>(B), static_cast<int>(max_pages), S, per_cta, row0,
                             row1, static_cast<int>(page_rows), static_cast<long>(page_bytes),
                             static_cast<int>(table_cols));
      if (err != cudaSuccess) return err;
      err = gleipnir::Launch(stream, dim3(row1 - row0), SEL_THREADS, 0, true, select,
                             static_cast<const uint32_t*>(ws), pos_, vis_, cu_, packed_,
                             static_cast<int>(T), static_cast<int>(B), static_cast<int>(S), 0, S,
                             row0);
      if (err != cudaSuccess) return err;
    }
  }
  return gleipnir::Launch(stream, dim3(static_cast<unsigned>(min(T, int64_t{2048}))), 256, 0,
                          false, gleipnir::Unpack, static_cast<const int*>(packed_), vis_,
                          static_cast<int*>(out), T);
}

#!/usr/bin/env bash
# Build libgleipnir_qwen4.so (hc_fp8.cu, qsa_select.cu) for the SM100 family;
# no GPU needed. NVCC defaults to a pinned nvcc 13.4 installed from PyPI into
# TOOLS: the image's nvcc 13.0 miscompiles loops of this kind (FlashInfer
# works around it at a cost). Usage: bash csrc/build.sh
set -euo pipefail
cd "$(dirname "$0")"
TOOLS=${TOOLS:-$HOME/.cache/gleipnir-kernel-build}
FI_COMMIT=00fe7abc3b326a3b68a71806ab5769f424490f61 # FlashInfer v0.7.8
FI_FILE=include/flashinfer/attention/fp8_paged_mqa_topk_indexer_sm103/device.cuh
FI_SHA256=486791c027bfed277cf970b8819a8b469e37fbd9d56f67524dfb426dbf2ff3d3
mkdir -p "$TOOLS/tmp"
export TMPDIR=$TOOLS/tmp
[ -f "$TOOLS/device.cuh" ] || curl -fsSL -o "$TOOLS/device.cuh" \
  "https://raw.githubusercontent.com/flashinfer-ai/flashinfer/$FI_COMMIT/$FI_FILE"
echo "$FI_SHA256  $TOOLS/device.cuh" | sha256sum -c --quiet
python3 - "$TOOLS/device.cuh" "$TOOLS/qsa_device.cuh" <<'PY'
import sys
source = open(sys.argv[1]).read()
for old, new in (
    ("const int nblk = min(max(0, (cu[r + 1] - cu[r]) / CRATIO), MAXCP * CPAGE);",
     "const int nblk = MAXCP * CPAGE;"),
    ("req_nblk = min(max((c1 - c0) / CRATIO, 0), max_nblk);", "req_nblk = max_nblk;"),
    # vLLM's cache pages hold any number of rows (528 here) at any stride, not
    # FlashInfer's 64: a 64-row tile reads from up to two pages, split at a row.
    ("""      const int pg =
          (nstart + tid * N_TILE < vmax)
              ? cpage[((COMPACT_B1_MAXCP64 || SINGLE_REQ) ? 0 : r * MAXCP) + (nstart >> 6) + tid]
              : 0;
      s_kptr[tid] = (uint64_t)(ckc + (size_t)pg * (CPAGE * IDIM));
""", """      const int krow = nstart + tid * N_TILE;
      const int* rpage = cpage + ((COMPACT_B1_MAXCP64 || SINGLE_REQ) ? 0 : r * tcols);
      const int pslot = krow / prows, poff = krow % prows, psplit = prows - poff;
      const bool live = krow < vmax, both = live && krow + psplit < vmax;
      s_kptr[tid] = (uint64_t)(live ? ckc + rpage[pslot] * pbytes + poff * IDIM : ckc);
      s_kptr[8 + tid] =
          (uint64_t)(both && psplit < N_TILE ? ckc + rpage[pslot + 1] * pbytes - psplit * IDIM : ckc);
      s_kptr[16 + tid] = live ? psplit : N_TILE;
"""),
    *(
        (f"const uint8_t* kb = (const uint8_t*)s_kptr[{i}];",
         f"const uint8_t *kb0 = (const uint8_t*)s_kptr[{i}], *kb1 = (const uint8_t*)s_kptr[8 + {i}];\n"
         f"      const int ksplit = (int)s_kptr[16 + {i}];")
        for i in ("0", "1", "ahead")
    ),
):
    if source.count(old) != 1:
        raise SystemExit(f"device.cuh changed: {old}")
    source = source.replace(old, new)
# The score kernel comes first in the file; its _w0 twin is not used.
head, tail = source.split("    score_kernel_w0(", 1)
for old, new, count in (
    ("long S, int ntiles_per_cta, int row0, int row1)",
     "long S, int ntiles_per_cta, int row0, int row1, int prows, long pbytes, int tcols)", 1),
    ("kb + n * IDIM + c * 16", "(n < ksplit ? kb0 : kb1) + n * IDIM + c * 16", 3),
):
    if head.count(old) != count:
        raise SystemExit(f"device.cuh changed: {old} x{head.count(old)}")
    head = head.replace(old, new)
source = head + "    score_kernel_w0(" + tail
open(sys.argv[2], "w").write(source)
PY
if [ -z "${NVCC:-}" ]; then
  if [ ! -x "$TOOLS/env/bin/python" ]; then
    uv venv -q --python 3.12 "$TOOLS/env"
    uv pip install -q --python "$TOOLS/env/bin/python" nvidia-cuda-nvcc==13.4.92 \
      nvidia-cuda-crt==13.4.92 nvidia-cuda-runtime==13.4.92 nvidia-nvvm==13.4.92 \
      nvidia-cuda-cccl==13.3.5.0.6
  fi
  CU=$(echo "$TOOLS"/env/lib/python3.12/site-packages/nvidia/cu13)
  NVCC=$CU/bin/nvcc
  set -- -I"$CU/include" -L"$CU/lib"
fi
FLAGS=(-O3 -std=c++20 --allow-unsupported-compiler --expt-relaxed-constexpr -Xcompiler -fPIC -gencode arch=compute_100f,code=sm_100f -I"$TOOLS")
# hc_fp8 reads E4M3 subnormals as float subnormals: no --use_fast_math there.
"$NVCC" "${FLAGS[@]}" "$@" -c hc_fp8.cu -o "$TOOLS/hc_fp8.o" & A=$!
"$NVCC" "${FLAGS[@]}" "$@" --use_fast_math -c qsa_select.cu -o "$TOOLS/qsa_select.o" & B=$!
"$NVCC" "${FLAGS[@]}" "$@" -c moe_finalize.cu -o "$TOOLS/moe_finalize.o" & C=$!
wait $A; wait $B; wait $C
"$NVCC" -shared -Xcompiler -fPIC --allow-unsupported-compiler "$@" "$TOOLS/hc_fp8.o" "$TOOLS/qsa_select.o" "$TOOLS/moe_finalize.o" \
  -o libgleipnir_qwen4.so -cudart=static
sha256sum libgleipnir_qwen4.so

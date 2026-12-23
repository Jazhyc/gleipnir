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
):
    if source.count(old) != 1:
        raise SystemExit(f"device.cuh changed: {old}")
    source = source.replace(old, new)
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
wait $A; wait $B
"$NVCC" -shared -Xcompiler -fPIC --allow-unsupported-compiler "$@" "$TOOLS/hc_fp8.o" "$TOOLS/qsa_select.o" \
  -o libgleipnir_qwen4.so -cudart=static
sha256sum libgleipnir_qwen4.so

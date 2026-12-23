#!/usr/bin/env bash
# Build the qsa_prims package (used by qsa_direct.py): FlashInfer's direct
# NVFP4 sparse-attention kernel and its metadata kernel (Apache-2.0, Copyright
# 2026 FlashInfer team) at a pinned commit, plus qsa_prims.patch. No GPU or
# compiler needed: CuTe and FlashInfer's JIT compile both on first use.
# Usage: bash csrc/build_qsa_prims.sh
set -euo pipefail
cd "$(dirname "$0")"
TOOLS=${TOOLS:-$HOME/.cache/gleipnir-kernel-build}
COMMIT=2a56e6ea1e4745ba2dfe129267356e1cf6c64b79 # v0.7.8 plus the race fixes of PR 10836
TS=flashinfer/attention/prims_ts
KERNEL=$TS/variants/q_token_kv_block_sparse_metadata/prims
FILES=(
  "$KERNEL"/{config,kv_loader,kv_transform,launch,nvfp4_tcgen05_kernel,ptx_intrinsics,split_kv_reduce}.py
  $TS/device/tensor_map.py $TS/common/tuning.py
  csrc/prims_ts_q_token_kv_block_sparse_metadata{,_jit_binding}.cu
  include/flashinfer/attention/prims_ts/q_token_kv_block_sparse_metadata.cuh
)
SRC=${FLASHINFER_SRC:-$TOOLS/flashinfer-$COMMIT}
if [ ! -f "$SRC/.fetched" ] && [ -z "${FLASHINFER_SRC:-}" ]; then
  mkdir -p "$SRC"
  git -C "$SRC" init -q
  # Git checks the content against the commit hash.
  git -C "$SRC" fetch -q --depth 1 --filter=blob:none \
    https://github.com/flashinfer-ai/flashinfer.git "$COMMIT"
  git -C "$SRC" checkout -q FETCH_HEAD -- "${FILES[@]}"
  touch "$SRC/.fetched"
fi
rm -rf qsa_prims.new
mkdir qsa_prims.new
for file in "${FILES[@]}"; do cp "$SRC/$file" qsa_prims.new/; done
if [ -z "${PRISTINE:-}" ]; then
  patch -s -p1 -d qsa_prims.new <qsa_prims.patch
  touch qsa_prims.new/__init__.py
fi
rm -rf qsa_prims
mv qsa_prims.new qsa_prims

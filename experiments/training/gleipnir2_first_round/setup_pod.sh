#!/usr/bin/env bash
# B300 Pod setup (image gleipnir-serve:1.3, no volume): the lock's `train`
# stack at /root/qwen4-train, started warm from the B300 kernel archive at
# /root/kernels.tar.zst (qwen4-train-b300-kernels-2026-12-15-r4.tar.zst);
# QuACK's pinned build; the pinned vLLM nightly at /root/qwen4-vllm with the
# canonical block selection; the BF16 checkpoint, fetched alongside.
set -euo pipefail
cd /workspace/gleipnir
L=logs/runpod/gleipnir2_first_round
RT=/root/qwen4-train VT=/root/qwen4-vllm
MODEL=Qwen/Qwen4-35B-A3B REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
COMMIT=926d5b192cb02c7aa6d46535c6791408bf7fca71
mkdir -p $L
if ! command -v uv >/dev/null; then
  command -v curl >/dev/null || { apt-get update -qq && apt-get install -y -qq curl; } >/dev/null
  U=https://github.com/astral-sh/uv/releases/download/0.13.5/uv-x86_64-unknown-linux-gnu.tar.gz
  curl -fsSL -o /root/uv.tar.gz $U && curl -fsSL -o /root/uv.tar.gz.sha256 $U.sha256
  (cd /root && sed 's#[^ ]*$#uv.tar.gz#' uv.tar.gz.sha256 | sha256sum -c -)
  tar -xzf /root/uv.tar.gz -C /usr/local/bin --strip-components=1
fi
command -v zstd >/dev/null || { apt-get update -qq && apt-get install -y -qq zstd; } >/dev/null
export HF_HOME=/root/hf-qwen4 HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1
uv venv -q --python 3.12 /root/hf-dl
uv pip install -q --python /root/hf-dl/bin/python huggingface_hub hf_xet
/root/hf-dl/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', max_workers=16))" \
  > $L/download.log 2>&1 &
DL=$!

export CUDA_HOME=/usr/local/cuda-13.0 PATH=/usr/local/cuda-13.0/bin:$PATH
# `uv sync` removes packages the lock does not name (the causal-conv1d build),
# so the archive is extracted afterwards.
UV_PROJECT_ENVIRONMENT=$RT uv sync -q --locked --python 3.12 \
  --no-group serve --group train --group cu130 > $L/install.log 2>&1
echo "training packages installed $(date -Is)"
zstd -dc /root/kernels.tar.zst | tar -x -C /
# The bring-up arm's TileLang lives in the isolated FlashQLA target
# (.cache/kernels/flashqla-da06429), which the B300 archive lacks; it is taken
# from qwen4-train-b200-kernels-2026-12-15.tar.zst and copied as
# /root/flashqla.tar.zst (TileLang builds for SM103 at run time).
[ -f /root/flashqla.tar.zst ] && zstd -dc /root/flashqla.tar.zst | tar -x -C /
PYTHONPATH=src $RT/bin/python -m gleipnir.kernels.quack_gemm fetch
uv pip freeze --python $RT/bin/python > $L/runtime_freeze.txt
$RT/bin/python -c "import torch, transformers, peft, fla, causal_conv1d; print('runtime', torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, fla.__version__, causal_conv1d.__version__, torch.cuda.get_device_name())"

uv venv -q --python 3.12 $VT
uv pip install -q --python $VT/bin/python "vllm==0.35.0rc1.dev879+g926d5b192" --prerelease=allow \
  --extra-index-url https://wheels.vllm.ai/$COMMIT --index-strategy unsafe-best-match > $L/install_vllm.log 2>&1
uv pip install -q --python $VT/bin/python pandas scikit-learn httpx >> $L/install_vllm.log 2>&1
uv pip freeze --python $VT/bin/python > $L/vllm_freeze.txt
PYTHONPATH=src:. $VT/bin/python -m experiments.evaluation.qwen4_ood.canonical_topk
PATH=$VT/bin:$PATH timeout 600 flashinfer download-kernels > $L/flashinfer.log 2>&1 || echo "flashinfer kernel download unavailable"
$VT/bin/python -c "import vllm, torch; print('vllm runtime', vllm.__version__, torch.__version__)"

wait $DL || { echo "download FAILED"; tail -5 $L/download.log; exit 1; }
echo "download done $(date -Is)"; du -sh /root/hf-qwen4
echo SETUP_DONE

#!/usr/bin/env bash
# B200 Pod setup for the Qwen 4 training profile: the bring-up's environment
# (experiments/systems/qwen4_training_bringup/setup_gpu.sh), started warm from
# its kernel archive (causal-conv1d build, FlashQLA/TileLang target, Triton,
# TileLang and Inductor caches), which must already be at /root/kernels.tar.zst
# (round 2: qwen4-train-b200-kernels-2026-12-14.tar.zst).
set -euo pipefail
cd /workspace/gleipnir
L=logs/runpod/qwen4_training_profile
RT=/root/qwen4-train
MODEL=Qwen/Qwen4-35B-A3B REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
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
# The lock's `train` stack (round 2 on; round 1 installed the bring-up's
# requirements file). Extract the kernel archive afterwards: `uv sync` removes
# packages the lock does not name, such as the causal-conv1d build.
UV_PROJECT_ENVIRONMENT=$RT uv sync -q --locked --python 3.12 \
  --no-group serve --group train --group cu130 > $L/install.log 2>&1
echo "python packages installed $(date -Is)"
# The archive's causal-conv1d build (torch 2.14.1+cu130, SM100), FlashQLA
# target and compiler caches.
zstd -dc /root/kernels.tar.zst | tar -x -C /
# SonicMoE's pinned Hub build, for QuACK's grouped GEMMs (`expert_gemm: quack`):
# downloaded, renamed for CUTLASS DSL 4.9 and checked against its tree hash.
PYTHONPATH=src $RT/bin/python -m gleipnir.kernels.quack_gemm fetch
uv pip freeze --python $RT/bin/python > $L/runtime_freeze.txt
$RT/bin/python -c "import torch, transformers, peft, fla, causal_conv1d; print('runtime', torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, fla.__version__, causal_conv1d.__version__, torch.cuda.get_device_name())"
PYTHONPATH=.cache/kernels/flashqla-da06429 $RT/bin/python -c "import tilelang; print('tilelang', tilelang.__version__)"
wait $DL || { echo "download FAILED"; tail -5 $L/download.log; exit 1; }
echo "download done $(date -Is)"; du -sh /root/hf-qwen4
echo SETUP_DONE

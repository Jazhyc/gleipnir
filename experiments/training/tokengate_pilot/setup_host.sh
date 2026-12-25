#!/usr/bin/env bash
# Lambda gpu_2x_h100_sxm5 setup, run as root so the kernel archive's absolute
# paths fit: the lock's `train` stack at /root/qwen4-train, causal-conv1d and
# the TileLang target from /root/kernels.tar.zst (the B200 archive
# qwen4-train-b200-kernels-2026-12-15.tar.zst; its Blackwell compiler caches
# are left out), CUDA 13.0's compiler, and the BF16 checkpoint.
set -euo pipefail
cd /workspace/gleipnir
L=logs/lambda/tokengate_pilot
RT=/root/qwen4-train
MODEL=Qwen/Qwen4-35B-A3B REV=c93e56b88723044caa5fb44d752795e41f7a0cc8
mkdir -p $L
export DEBIAN_FRONTEND=noninteractive HF_HOME=/root/hf-qwen4 HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1
if ! command -v uv >/dev/null; then
  U=https://github.com/astral-sh/uv/releases/download/0.13.5/uv-x86_64-unknown-linux-gnu.tar.gz
  curl -fsSL -o /root/uv.tar.gz $U && curl -fsSL -o /root/uv.tar.gz.sha256 $U.sha256
  (cd /root && sed 's#[^ ]*$#uv.tar.gz#' uv.tar.gz.sha256 | sha256sum -c -)
  tar -xzf /root/uv.tar.gz -C /usr/local/bin --strip-components=1
fi
uv venv -q --python 3.12 /root/hf-dl
uv pip install -q --python /root/hf-dl/bin/python huggingface_hub hf_xet
/root/hf-dl/bin/python -c "from huggingface_hub import snapshot_download as s; print(s('$MODEL', revision='$REV', max_workers=16))" > $L/download.log 2>&1 &
DL=$!
UV_PROJECT_ENVIRONMENT=$RT uv sync -q --locked --python 3.12 \
  --no-group serve --group train --group cu130 > $L/install.log 2>&1 &
SYNC=$!
. /etc/os-release
curl -fsSL -o /root/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb"
dpkg -i /root/cuda-keyring.deb > $L/apt.log 2>&1
apt-get update -qq >> $L/apt.log 2>&1
apt-get install -y -qq zstd cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 \
  libcublas-dev-13-0 libcusparse-dev-13-0 libcusolver-dev-13-0 libnvrtc-dev-13-0 >> $L/apt.log 2>&1 \
  || apt-get install -y -qq zstd cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 >> $L/apt.log 2>&1
wait $SYNC || { tail -5 $L/install.log; exit 1; }
# `uv sync` removes packages the lock does not name, so extract afterwards.
zstd -dc /root/kernels.tar.zst | tar -x -C / --wildcards \
  'workspace/gleipnir/.cache/kernels/flashqla-da06429/*' 'root/qwen4-train/*' 2> $L/extract.log || cat $L/extract.log
uv pip freeze --python $RT/bin/python > $L/runtime_freeze.txt
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv | tee $L/gpu.csv
$RT/bin/python -c "import torch, transformers, peft, fla, causal_conv1d; print('runtime', torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__, torch.cuda.get_device_name())"
wait $DL || { tail -5 $L/download.log; exit 1; }
echo SETUP_DONE

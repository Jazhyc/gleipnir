#!/usr/bin/env bash
# A new Lambda H100 (driver 580): CUDA 13.0 compilers, stable vLLM 0.36.0, both
# checkpoints, the canonical block selection and the FP8 export. Needs the
# adapter and data/b200_inference_benchmark/ from the box. Safe to rerun.
set -euo pipefail
. "$(dirname "$0")/env.sh"
VLLM=0.36.0
fetch() { python3 - "$1" "$2" <<'PY'
import sys
from huggingface_hub import snapshot_download
print(snapshot_download(sys.argv[1], revision=sys.argv[2], max_workers=16))
PY
}
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh > $L/uv.log 2>&1
(
  [ -x $CUDA_HOME/bin/nvcc ] && exit
  . /etc/os-release
  curl -fsSLo /tmp/cuda-keyring.deb "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID//./}/x86_64/cuda-keyring_1.1-1_all.deb"
  sudo dpkg -i /tmp/cuda-keyring.deb && sudo apt-get -qq update
  sudo DEBIAN_FRONTEND=noninteractive apt-get -qq install -y --no-install-recommends \
    cuda-nvcc-13-0 cuda-cudart-dev-13-0 cuda-cccl-13-0 libcublas-dev-13-0 libcusparse-dev-13-0 \
    libcusolver-dev-13-0 cuda-nvrtc-dev-13-0 cuda-profiler-api-13-0
) > $L/cuda.log 2>&1 & CUDA=$!
[ -d $HOME/dl ] || { uv venv -q --python 3.12 $HOME/dl; uv pip install -q --python $HOME/dl/bin/python huggingface_hub hf_xet; }
(PATH=$HOME/dl/bin:$PATH; fetch Qwen/Qwen4-35B-A3B-FP8 96ea0a8503cae69ab63ba4710bce595e50d2998e
 fetch Qwen/Qwen4-35B-A3B c93e56b88723044caa5fb44d752795e41f7a0cc8) > $L/download.log 2>&1 & DL=$!
[ -d $RT ] || uv venv -q --python 3.12 $RT
uv pip install -q --python $RT/bin/python "vllm==$VLLM" pandas scikit-learn httpx --torch-backend=cu132 > $L/install.log 2>&1
uv pip install -q --python $RT/bin/python --no-deps "gigatoken==0.11.0" >> $L/install.log 2>&1
uv pip freeze --python $RT/bin/python > $R/runtime_freeze.txt
wait $CUDA || { echo "cuda FAILED"; tail -5 $L/cuda.log; exit 1; }
python -c "import vllm, torch; print('runtime', vllm.__version__, torch.__version__, torch.version.cuda, torch.cuda.get_device_name())"
timeout 600 flashinfer download-kernels > $L/kernels.log 2>&1 || echo "kernel download unavailable"
python -m experiments.evaluation.qwen4_ood.canonical_topk
wait $DL || { echo "download FAILED"; tail -5 $L/download.log; exit 1; }
echo "downloads done $(date -Is)"
[ -f $MODEL/gleipnir_fp8_export.json ] || { rm -rf $MODEL; mkdir -p "$(dirname $MODEL)"; python -m experiments.serving.gleipnir2_h100.export --output $MODEL; }
if [ ! -f $GLEIPNIR_GIGATOKEN_JSON ]; then
  mkdir -p "$(dirname $GLEIPNIR_GIGATOKEN_JSON)"
  Q35=$(python -c "from huggingface_hub import hf_hub_download as h; print(h('Qwen/Qwen3.5-4B', 'tokenizer.json', revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a'))")
  python -m experiments.serving.qwen4_latency.gigatoken_json --qwen35 "$Q35" --model $MODEL --output $GLEIPNIR_GIGATOKEN_JSON > $L/gigatoken.log 2>&1
fi
nvidia-smi --query-gpu=name,driver_version,power.limit,clocks.max.sm --format=csv > $R/gpu.txt
echo SETUP_DONE

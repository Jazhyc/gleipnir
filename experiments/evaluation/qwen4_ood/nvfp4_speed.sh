#!/usr/bin/env bash
# NVFP4 experts speed check (README, "NVFP4 experts speed check"): Red Hat's
# NVFP4 checkpoint through the 96-trajectory benchmark and profile on the
# nightly installed by nightly.sh setup, same cache recipe and stock kernels as
# the nightly arm of nightly_20261217. Fetches the checkpoint first.
set -euo pipefail
cd /workspace/gleipnir
TAG=${TAG:-nvfp4_speed_20261217}
L=logs/runpod/qwen4_ood_$TAG R=results/qwen4_ood/$TAG
E=experiments/evaluation/qwen4_ood M=experiments.evaluation.qwen4_ood
RT=/root/qwen4-vllm-nightly C=/root/cache/qwen4_ood_nightly
mkdir -p $L $R
export HF_HOME=/root/hf-qwen4 PYTHONUNBUFFERED=1 PYTHONPATH=/workspace/gleipnir/src:/workspace/gleipnir
HF_HUB_DISABLE_TELEMETRY=1 HF_XET_HIGH_PERFORMANCE=1 /root/hf-dl/bin/python -c \
  "from huggingface_hub import snapshot_download as s; print(s('RedHatAI/Qwen4-35B-A3B-NVFP4', revision='151b6076f903ebae4044c9298e599ad7f8345619', max_workers=16))" \
  > $L/download.log 2>&1
echo "download done $(date -Is)"
export PATH=$RT/bin:/usr/local/cuda/bin:/usr/bin:/bin CUDA_HOME=/usr/local/cuda
export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton
export FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 HF_HUB_OFFLINE=1
$RT/bin/python -m $M.agent_bench --output $R/agent_bench --model RedHatAI/Qwen4-35B-A3B-NVFP4 --cache nvfp4 > $L/agent_bench.log 2>&1
echo "agent_bench done $(date -Is)"
$RT/bin/python -m $M.profile_prefill run --scores --config $E/qwen4_35b_a3b_nvfp4_speed.json --output $R/profile > $L/profile.log 2>&1
$RT/bin/python -m $M.profile_prefill summarize --output $R/profile > $L/profile_summary.txt 2>&1
echo "ALL_DONE $(date -Is)"

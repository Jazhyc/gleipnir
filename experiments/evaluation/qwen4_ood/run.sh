#!/usr/bin/env bash
# The whole Pod sequence: gates, full OOD suite, then the agent trajectories.
# CANARY_ONLY=1 stops after the gates.
set -euo pipefail
cd /workspace/gleipnir
PY=/root/qwen4-vllm/bin/python
export HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace/gleipnir/src:/workspace/gleipnir
C=/root/cache/qwen4_ood
export PATH=$(dirname $PY):/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton
export FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
L=logs/runpod/qwen4_ood; mkdir -p $L
{ nvidia-smi --query-gpu=name,uuid,driver_version,memory.used --format=csv,noheader; lscpu | grep 'Model name'; free -g | head -2; df -h /dev/shm | tail -1; } > $L/host.txt
$PY -m experiments.evaluation.qwen4_ood.canonical_topk
echo "score start $(date -Is)"
$PY -m experiments.evaluation.qwen4_ood.score ${CANARY_ONLY:+--stop-after-canary} > $L/score.log 2>&1
echo "score done $(date -Is)"
[ -z "${CANARY_ONLY:-}" ] || exit 0
# Speed is measured on the stock kernels, as for the other models.
$PY -m experiments.evaluation.qwen4_ood.canonical_topk --revert
$PY -m experiments.evaluation.qwen4_ood.agent_bench --output results/qwen4_ood/agent_bench > $L/agent_bench.log 2>&1
echo "ALL_DONE $(date -Is)"

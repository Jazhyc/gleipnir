#!/usr/bin/env bash
# Pod sequence: gates (canary, retrieval), then the full OOD suite, one arm.
# CANARY_ONLY=1 stops after the gates. Usage: run.sh [low]
set -euo pipefail
cd /workspace/gleipnir
PY=/root/nemochonk-vllm/bin/python
export HF_HOME=/dev/shm/hf-nemochonk HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
export PYTHONPATH=/workspace/gleipnir/src:/workspace/gleipnir
C=/root/cache/nemochonk_ood
export PATH=$(dirname $PY):/usr/local/cuda-13.0/bin:$PATH CUDA_HOME=/usr/local/cuda-13.0
export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton
export FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
E=experiments/evaluation/nemochonk_ood
NAME=nemochonk_nano_${1:-low}
L=logs/runpod/nemochonk_ood; mkdir -p $L
{ nvidia-smi --query-gpu=name,uuid,driver_version,memory.used --format=csv,noheader; lscpu | grep 'Model name'; free -g | head -2; df -h /dev/shm | tail -1; } > $L/host.txt
echo "score start $(date -Is)"
$PY -m experiments.evaluation.nemochonk_ood.score --config $E/$NAME.json --output results/nemochonk_ood/$NAME ${CANARY_ONLY:+--stop-after-canary} > $L/$NAME.log 2>&1
echo "ALL_DONE $(date -Is)"

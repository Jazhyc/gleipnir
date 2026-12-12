#!/usr/bin/env bash
# The whole Pod sequence: gates, full OOD suite, then the agent trajectories.
# CANARY_ONLY=1 stops after the gates. Usage: run.sh [bf16|fp8]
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
E=experiments/evaluation/qwen4_ood
case ${1:-bf16} in
  bf16) L=logs/runpod/qwen4_ood NAME=qwen4_35b_a3b ;;
  fp8) L=logs/runpod/qwen4_ood_fp8 NAME=qwen4_35b_a3b_fp8 ;;
  *) echo "unknown arm $1"; exit 2 ;;
esac
mkdir -p $L
{ nvidia-smi --query-gpu=name,uuid,driver_version,memory.used --format=csv,noheader; lscpu | grep 'Model name'; free -g | head -2; df -h /dev/shm | tail -1; } > $L/host.txt
$PY -m experiments.evaluation.qwen4_ood.canonical_topk
echo "score start $(date -Is)"
$PY -m experiments.evaluation.qwen4_ood.score --config $E/$NAME.json --output results/qwen4_ood/$NAME ${CANARY_ONLY:+--stop-after-canary} > $L/score.log 2>&1
echo "score done $(date -Is)"
[ -z "${CANARY_ONLY:-}" ] || exit 0
# Speed is measured on the stock kernels, as for the other models.
$PY -m experiments.evaluation.qwen4_ood.canonical_topk --revert
bench() { # output name, then agent_bench arguments
  $PY -m experiments.evaluation.qwen4_ood.agent_bench --output results/qwen4_ood/$1 "${@:2}" > $L/$1.log 2>&1
  echo "$1 done $(date -Is)"
}
if [ ${1:-bf16} = bf16 ]; then
  bench agent_bench
else
  # The BF16-cache runs isolate the cache's own cost on the same GPU.
  for cache in nvfp4 bf16; do
    bench agent_bench_fp8_$cache --model Qwen/Qwen4-35B-A3B-FP8 --cache $cache
    bench long_bench_fp8_$cache --model Qwen/Qwen4-35B-A3B-FP8 --cache $cache --long
  done
  P=results/qwen4_ood/profile_fp8_nvfp4
  $PY -m experiments.evaluation.qwen4_ood.profile_prefill run --config $E/$NAME.json --output $P > $L/profile.log 2>&1
  $PY -m experiments.evaluation.qwen4_ood.profile_prefill summarize --output $P > $L/profile_summary.txt 2>&1
  echo "profile done $(date -Is)"
fi
echo "ALL_DONE $(date -Is)"

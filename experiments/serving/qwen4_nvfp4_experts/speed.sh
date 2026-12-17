#!/usr/bin/env bash
# The candidate as served for scoring, BF16 merge against NVFP4 experts, on the
# 96 agent trajectories: agent_bench.py (one at a time; SINGLE=0 adds 8) and
# profile_prefill.py (PROFILE=0 skips it; traces SUBSET=24 length-spread rows), pinned vLLM, BF16 KV cache, fast canonical block
# selection (GLEIPNIR_CANONICAL_TOPK=stock).
set -euo pipefail
cd /workspace/gleipnir
TAG=${TAG:-speed_20261217} ARMS=${ARMS:-"bf16 fp4experts"} SINGLE=${SINGLE:-1} PROFILE=${PROFILE:-1} SUBSET=${SUBSET:-24}
L=logs/runpod/qwen4_nvfp4_experts/$TAG R=results/qwen4_nvfp4_experts/$TAG
E=experiments/serving/qwen4_nvfp4_experts M=experiments.evaluation.qwen4_ood
RT=/root/qwen4-vllm C=/root/cache/qwen4_vllm
mkdir -p $L $R
export PYTHONPATH=/workspace/gleipnir/src:/workspace/gleipnir PYTHONUNBUFFERED=1 HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1
export PATH=$RT/bin:/usr/local/cuda/bin:/usr/bin:/bin CUDA_HOME=/usr/local/cuda
export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton
export FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export GLEIPNIR_CANONICAL_TOPK=stock
for arm in $ARMS; do
  dir=$(python3 -c "import json; print(json.load(open('$E/profile_$arm.json'))['model']['path'])")
  $RT/bin/python -m $M.agent_bench --output $R/$arm/agent_bench --model-dir $dir --cache bf16 $([ $SINGLE = 1 ] && echo --single) > $L/$arm-agent_bench.log 2>&1
  echo "$arm agent_bench done $(date -Is)"
  if [ $PROFILE = 1 ]; then
    $RT/bin/python -m $M.profile_prefill run --subset $SUBSET --config $E/profile_$arm.json --output $R/$arm/profile > $L/$arm-profile.log 2>&1
    $RT/bin/python -m $M.profile_prefill summarize --output $R/$arm/profile > $L/$arm-profile_summary.txt 2>&1
    echo "$arm profile done $(date -Is)"
  fi
done
echo "ALL_DONE $(date -Is)"

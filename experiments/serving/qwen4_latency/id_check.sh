#!/usr/bin/env bash
# ID check of a latency configuration: MODEL (default the adopted NVFP4
# projection export; the experts-only export was deleted 2026-12-17) served with
# the NVFP4 KV cache, PATCHES applied, ENGINE (JSON LLM arguments merged into
# the cache arguments), scored as the first round scored ID and compared with
# its BF16 merge row by row ([`score_id.py`](../qwen4_nvfp4_experts/score_id.py)).
#   NAME=recipe PATCHES=gated_norm_strided_gate ENGINE='{"engram_config": {"cpu_offload": false}}' bash id_check.sh
set -euo pipefail
cd /workspace/gleipnir
NAME=${NAME:?name the check} PATCHES=${PATCHES:-} ENGINE=${ENGINE:-'{}'}
MODEL=${MODEL:-/root/merged/nvfp4-lr5e-5-s2-fp4proj}
REF=results/gleipnir2_first_round/nvfp4-lr5e-5-s2/predictions.jsonl
R=results/qwen4_latency/id_$NAME L=logs/runpod/qwen4_latency/id_$NAME
Q=experiments.serving.qwen4_latency
RT=/root/qwen4-vllm C=/root/cache/qwen4_vllm
mkdir -p $L
export PYTHONPATH=/workspace/gleipnir/src:/workspace/gleipnir PYTHONUNBUFFERED=1 HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1
export PATH=$RT/bin:/usr/local/cuda/bin:/usr/bin:/bin CUDA_HOME=/usr/local/cuda
export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton
export FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export GLEIPNIR_CANONICAL_TOPK=stock
$RT/bin/python -m $Q.patches revert > $L/patches.txt
[ -z "$PATCHES" ] || $RT/bin/python -m $Q.patches apply $PATCHES >> $L/patches.txt
trap '$RT/bin/python -m $Q.patches revert >> $L/patches.txt' EXIT
ARGS=$(python3 -c 'import json, sys
a = {"kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}}
a.update(json.loads(sys.argv[1]))
print(json.dumps(a))' "$ENGINE")
$RT/bin/python -m experiments.serving.qwen4_nvfp4_experts.score_id --model $MODEL \
  --reference $REF --output $R --engine-args "$ARGS" > $L/score.log 2>&1

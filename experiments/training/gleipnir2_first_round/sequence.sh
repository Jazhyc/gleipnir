#!/usr/bin/env bash
# Train, merge, reference-score and serve-score each named arm in turn; the
# first failure stops the sequence. Progress lines go to the status file.
#   sequence.sh fast-lr5e-5 bringup-lr5e-5
# SPLITS="id ood" scores OOD after ID on the same engine and merge.
set -uo pipefail
cd /workspace/gleipnir
L=logs/runpod/gleipnir2_first_round STATUS=$L/sequence.status
mkdir -p $L
export PYTHONPATH=/workspace/gleipnir/src:/workspace/gleipnir PYTHONUNBUFFERED=1
TP=/root/qwen4-train/bin/python VP=/root/qwen4-vllm/bin/python
M=experiments.training.gleipnir2_first_round
C=/root/cache/qwen4_vllm
step() { # arm, name, command...
  local arm=$1 name=$2; shift 2
  echo "$arm $name start $(date -Is)" >> $STATUS
  if "$@" > $L/$name-$arm.out 2>&1; then
    echo "$arm $name done $(date -Is)" >> $STATUS
  else
    echo "$arm $name FAILED $(date -Is)" >> $STATUS; exit 1
  fi
}
for arm in "$@"; do
  [ -f results/gleipnir2_first_round/$arm/complete.json ] || step $arm train $TP -m $M.run train $arm ${TRAIN_SET:-}
  step $arm merge $TP -m $M.run merge $arm
  step $arm reference env HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1 FLA_DISABLE_BACKEND_DISPATCH=1 USE_HUB_KERNELS=0 \
    $TP -m $M.run reference $arm
  step $arm score env HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1 PATH=/root/qwen4-vllm/bin:/usr/local/cuda/bin:$PATH \
    CUDA_HOME=/usr/local/cuda VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton \
    FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=3600 \
    TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 $VP -m $M.score $arm $(for x in ${SPLITS:-id}; do printf -- '--split %s ' $x; done)
  # The merge is reconstructable from the master and the pinned base; it
  # stays until every split in SPLITS is scored.
  rm -rf /root/merged/$arm
done
echo "sequence done $(date -Is)" >> $STATUS

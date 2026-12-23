#!/usr/bin/env bash
# Runtime and serving checkpoint of the latency trials on a new Pod: vLLM and
# the base model (qwen4_ood/setup.sh), the candidate's merge, and the NVFP4
# expert and projection exports. Needs from the box: the arm's causal_adapter/,
# complete.json and merge.json, results/qwen4_latency/fp4proj/scales.json,
# data/b200_inference_benchmark/. Finished steps are skipped.
set -euo pipefail
cd /workspace/gleipnir
ARM=nvfp4-lr5e-5-s2 M=/root/merged RT=/root/qwen4-vllm L=logs/runpod/qwen4_latency/setup
mkdir -p $L $M
[ -f $L/runtime.done ] || { bash experiments/evaluation/qwen4_ood/setup.sh bf16 && touch $L/runtime.done; }
export PYTHONPATH=$PWD/src:$PWD HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1 CUDA_HOME=/usr/local/cuda
export PATH=$RT/bin:/usr/local/cuda/bin:/usr/bin:/bin
step() { # output directory, command
  local out=$1; shift
  [ -f $out/.complete ] && return
  rm -rf "$out"; "$@"; touch "$out/.complete"; echo "$(basename $out) done $(date -Is)"
}
step $M/$ARM python -m experiments.training.gleipnir2_first_round.run merge $ARM
step $M/$ARM-fp4experts python -m experiments.serving.qwen4_nvfp4_experts.export --merged $M/$ARM \
  --adapter results/gleipnir2_first_round/$ARM/causal_adapter --output $M/$ARM-fp4experts --receipt $L/export.json
step $M/$ARM-fp4proj python -m experiments.serving.qwen4_latency.export_projections \
  --source $M/$ARM-fp4experts --scales results/qwen4_latency/fp4proj/scales.json --output $M/$ARM-fp4proj
echo "CHECKPOINT_READY $(date -Is)"

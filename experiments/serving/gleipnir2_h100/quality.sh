#!/usr/bin/env bash
# The stack's detection quality: ID, then OOD, each against the BF16 merge's
# predictions row by row. Frozen rule: docs/plans/gleipnir2_h100_serving.md.
#   NAME=fp8 bash quality.sh          (SPLITS="id ood" by default)
set -euo pipefail
. "$(dirname "$0")/env.sh"
NAME=${NAME:?name the run} SPLITS=${SPLITS:-id ood}
PATCHES=${PATCHES-gated_norm_strided_gate qsa_grouped_hopper trim_last_layer}
ARGS=${ARGS:-'{"kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}, "engram_config": {"cpu_offload": false}}'}
Q=experiments.serving.qwen4_latency.patches
export HF_HUB_OFFLINE=1
mkdir -p $L/quality_$NAME
[ -z "$PATCHES" ] || python -m $Q apply $PATCHES > $L/quality_$NAME/patches.txt
trap '[ -z "$PATCHES" ] || python -m $Q revert $PATCHES >> $L/quality_$NAME/patches.txt' EXIT
for split in $SPLITS; do
  suffix=; [ $split = id ] || suffix=-$split
  python -m experiments.serving.qwen4_nvfp4_experts.score_id --model $MODEL --split $split \
    --reference results/gleipnir2_first_round/nvfp4-lr5e-5-s2/predictions$suffix.jsonl \
    --output $R/quality_$NAME/$split --engine-args "$ARGS" > $L/quality_$NAME/$split.log 2>&1
done
echo QUALITY_DONE >> $L/quality_$NAME/patches.txt

#!/usr/bin/env bash
# The 200K-tokens/s round on one B300 (README, "Round 2"). Needs, in the
# checkout: csrc/libgleipnir_qwen4.so and csrc/qsa_prims/ (built off the Pod by
# csrc/build.sh and csrc/build_qsa_prims.sh) and,
# from the box, results/gleipnir2_first_round/nvfp4-lr5e-5-s2/ and
# results/qwen4_latency/{fp4proj/scales.json,graphs_16k_v2/}; the fp4proj
# checkpoint at $MODEL and the runtime of qwen4_ood/setup.sh. Steps are
# resumable: a finished one is skipped.
#   bash pod_200k.sh [step ...]
set -euo pipefail
cd /workspace/gleipnir
export MODEL=${MODEL:-/root/merged/nvfp4-lr5e-5-s2-fp4proj}
Q=experiments.serving.qwen4_latency E=experiments/serving/qwen4_latency
R=results/qwen4_latency L=logs/runpod/qwen4_latency/200k RT=/root/qwen4-vllm C=/root/cache/qwen4_vllm
mkdir -p $L
export VLLM_FLASHINFER_AUTOTUNE_SKIP_OPS=trtllm_batch_decode_mla
export GLEIPNIR_SHARED_SCALES=$PWD/$R/r2_shared_scales.json
export MOE=flashinfer_cutedsl ENGRAM='{"cpu_offload": false}' CACHE=nvfp4 TEXT=1
export COMPILATION=$(cat $E/graphs_16k.json)
KEEP="gated_norm_strided_gate trim_qsa_rows qsa_nvfp4_g16 qsa_fp8_query qwen4_fast_tokenize"
ADOPTED="$KEEP cutedsl_deterministic_finalize trim_last_layer_attn"
FOLD="$KEEP cutedsl_fold_shared trim_last_layer_attn_fold_shared"
NEW="$FOLD hc_fp8 nvfp4_from_mix qsa_fused_select"
# The selected stack: the residual written every second sublayer.
DEFER=${NEW/trim_last_layer_attn_fold_shared/defer_residual}
# The direct sparse-attention kernel (qsa_direct.py), E4M3 or BF16 queries.
QSA=${DEFER/qsa_nvfp4_g16 qsa_fp8_query/qsa_direct qsa_fp8_query_gate_view}
QSA_BF16=${DEFER/qsa_nvfp4_g16 qsa_fp8_query/qsa_direct qsa_gate_view}
EXPERTS=$PWD/$R/r2_expert_ranges.json
# CPU work prefix caching adds per prompt; no kernel or score may change.
META="share_checkpoint_metadata lazy_conv_tables lazy_conv_tables_fallback"
# CPU work and thread handoffs of one request at a time; exact as well.
PATHWAY=${PATHWAY-engine_direct_io output_event_spin hash_packed_tokens late_sampler_writes}
PATHWAY2=${PATHWAY2-pack_ids_once_check pack_ids_once_send triton_short_launch}
[ -f $E/csrc/libgleipnir_qwen4.so ] && [ -f $E/csrc/qsa_prims/__init__.py ] ||
  { echo "run csrc/build.sh and csrc/build_qsa_prims.sh first"; exit 1; }

runtime() {
  env PYTHONPATH=${EXTRA_PATH:-}$PWD/src:$PWD PATH=$RT/bin:/usr/local/cuda/bin:/usr/bin:/bin \
    CUDA_HOME=/usr/local/cuda VLLM_CACHE_ROOT=$C/vllm TRITON_CACHE_DIR=$C/triton \
    TORCHINDUCTOR_CACHE_DIR=$C/inductor FLASHINFER_WORKSPACE_BASE=$C/flashinfer \
    VLLM_WORKER_MULTIPROC_METHOD=spawn HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1 \
    GLEIPNIR_CANONICAL_TOPK=stock GLEIPNIR_CANONICAL_SETTLE=split ${PIN:+taskset -c $PIN} $RT/bin/python "$@"
}
# Scores to compare with: today's adopted stack once it has run, else the recorded one.
BASE_SCORES=$R/graphs_16k_v2/profile/scores.json
[ -f $R/r2_base/trial.json ] && BASE_SCORES=$R/r2_base/profile/scores.json
# Keep the server and engine on the GPU's CPU socket: vLLM's own NUMA binding is
# unavailable in Runpod containers.
PIN=${PIN-$(cat /sys/bus/pci/devices/$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | tr A-F a-f | sed 's/^0000//')/local_cpulist)}
trial() { # name, patches, FP4 hand-over, rows to trace
  [ -f $R/$1/trial.json ] && { echo "$1 already done"; return; }
  # trial.sh writes trial.json through tee, so check that it is complete.
  TRIAL=$1 PATCHES=$2 GLEIPNIR_HC_FP4=$3 SUBSET=$4 BASE=${5:-$BASE_SCORES} \
    ${PIN:+taskset -c $PIN} bash $E/trial.sh > $L/$1.log 2>&1 || { rm -f $R/$1/trial.json; echo "$1 FAILED"; tail -20 $L/$1.log; return 1; }
  echo "$1 $(cat $R/$1/trial.json)"
}

regular() { # name, patches, graph sizes, FP4 hand-over
  [ -f $R/$1/report.json ] && { echo "$1 already done"; return; }
  runtime -m $Q.patches revert > $L/$1.patches; runtime -m $Q.patches apply $2 >> $L/$1.patches
  local stamps=
  [ -z "${STAMPS:-}" ] || { stamps=/root/stamps/$1; mkdir -p /root/stamps; rm -f $stamps.*
    runtime -m $Q.request_timeline plugin /root/stamps/plugin; }
  GLEIPNIR_STAMPS=$stamps EXTRA_PATH=${stamps:+/root/stamps/plugin:} \
  GLEIPNIR_HC_FP4=$4 GLEIPNIR_GIGATOKEN_JSON=$C/gigatoken/qwen4-tokenizer.json TOKENIZERS_PARALLELISM=false \
    OMP_NUM_THREADS=4 VLLM_ENGINE_READY_TIMEOUT_S=3600 runtime -m $Q.regular_serving --output $R/$1 --model-dir $MODEL \
    --compilation-config "$(cat $E/$3)" ${SERVE:-} > $L/$1.log 2>&1 || echo "$1 FAILED"
  runtime -m $Q.patches revert >> $L/$1.patches; tail -45 $L/$1.log
  [ -z "$stamps" ] || runtime -m $Q.request_timeline report $R/$1/report.json $stamps | tee $R/$1/timeline.txt
}

trace() { # name, patches; kernel traces of six prompts, no server
  [ -f $R/$1/profile/timings.json ] && { echo "$1 already done"; return; }
  runtime -m $Q.patches revert > $L/$1.patches; runtime -m $Q.patches apply $2 >> $L/$1.patches
  mkdir -p $R/$1; python3 - "$MODEL" "$(cat $E/graphs_32k_fine.json)" > $R/$1/profile.json <<'PY'
import json, sys
print(json.dumps({"model": {"path": sys.argv[1], "dtype": "bfloat16"}, "engine": {
    "max_model_len": 32768, "gpu_memory_utilization": 0.9, "max_num_batched_tokens": 32768,
    "seed": 20260830, "cache_args": {"kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"},
        "engram_config": {"cpu_offload": False}, "moe_backend": "flashinfer_cutedsl",
        "compilation_config": json.loads(sys.argv[2])}}}))
PY
  GLEIPNIR_HC_FP4=1 GLEIPNIR_GIGATOKEN_JSON=$C/gigatoken/qwen4-tokenizer.json TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
    runtime -m experiments.evaluation.qwen4_ood.profile_prefill run --scores --subset 6 \
    --config $R/$1/profile.json --output $R/$1/profile > $L/$1.log 2>&1 || { echo "$1 FAILED"; tail -20 $L/$1.log; }
  runtime -m $Q.patches revert >> $L/$1.patches
}

host() { # name, options; the full stack, in-process
  local name=$1; shift
  runtime -m $Q.patches revert > $L/$name.patches
  runtime -m $Q.patches apply $NEW ${EXTRA:-} >> $L/$name.patches
  GLEIPNIR_HC_FP4=1 GLEIPNIR_GIGATOKEN_JSON=$C/gigatoken/qwen4-tokenizer.json TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
    runtime -m $Q.host_timeline --config $R/r2_all_sel2/profile.json --output $R/$name --trace 6 "$@" > $L/$name.log 2>&1 || echo "$name FAILED"
  runtime -m $Q.patches revert >> $L/$name.patches; grep -A80 "in-process untimed" $L/$name.log
}

runtime -m experiments.evaluation.qwen4_ood.canonical_topk > $L/canonical_topk.txt
for step in ${*:-check calibrate base hc fp4 select fold all}; do
  echo "== $step $(date -Is)"
  case $step in
    check) runtime -m $Q.check_200k > $L/check.jsonl 2> $L/check.err ||
      { grep -h '"ok": false\|FAILED' $L/check.jsonl; tail -5 $L/check.err; exit 1; }
      tail -1 $L/check.jsonl ;;
    calibrate) [ -f $GLEIPNIR_SHARED_SCALES ] || runtime -m $Q.calibrate_projections \
      --shared --model $MODEL --output $GLEIPNIR_SHARED_SCALES > $L/calibrate.log 2>&1 ;;
    # The adopted stack again: today's time, a fresh profile, and the scores
    # the arms below are compared with.
    base) trial r2_base "$ADOPTED" 0 24 $R/graphs_16k_v2/profile/scores.json ;;
    hc) trial r2_hc_fp8 "$ADOPTED hc_fp8" 0 4 ;;
    fp4) trial r2_hc_fp8_fp4 "$ADOPTED hc_fp8 nvfp4_from_mix" 1 4 $R/r2_hc_fp8/profile/scores.json ;;
    select) trial r2_select "$ADOPTED qsa_fused_select" 0 4 ;;
    fold) trial r2_fold "$FOLD" 0 4 ;;
    all) trial r2_all "$FOLD hc_fp8 nvfp4_from_mix qsa_fused_select" 1 24 ;;
    # The same with prefill graphs to 32K: eager prompts wait on kernel launches.
    all32) COMPILATION=$(cat $E/graphs_32k_fine.json) trial ${NAME:-r2_all_g32} "$FOLD hc_fp8 nvfp4_from_mix qsa_fused_select" 1 6 ;;
    # Prefix caching, overlapping requests and growing conversations, on the
    # adopted stack and on this one.
    regular_old) regular regular_old "$ADOPTED" graphs_16k.json 0 ;;
    regular_new) regular regular_new "$FOLD hc_fp8 nvfp4_from_mix qsa_fused_select" graphs_32k_fine.json 1 ;;
    # Where a request's CPU time goes, without and with prefix caching.
    host_off) host r2_host_off ;;
    host_on) host r2_host_on --prefix-caching ;;
    regular_meta) regular regular_meta "$NEW $META" graphs_32k_fine.json 1 ;;
    # The residual written every second sublayer: the selected new stack.
    regular_defer) regular regular_defer "$DEFER $META" graphs_32k_fine.json 1 ;;
    host_meta) EXTRA=$META host r2_host_meta --prefix-caching ;;
    # Combine + norm + down in one kernel; first check it is exact and faster.
    fuse_check) runtime -m $Q.check_fuse || exit 1 ;;
    regular_fuse) GLEIPNIR_HC_FUSE=1 regular regular_fuse "$DEFER $META" graphs_32k_fine.json 1 ;;
    # Expert outputs (expert_fp8.py): ranges, GPU check, then on the server the
    # faster BF16 sum (exact) and E4M3 rows (not exact), each against regular_defer.
    calibrate_experts) [ -f $EXPERTS ] || { runtime -m $Q.patches revert > $L/experts.patches
      runtime -m $Q.patches apply $FOLD >> $L/experts.patches
      runtime -m $Q.calibrate_projections --experts --model $MODEL --output $EXPERTS > $L/calibrate_experts.log 2>&1 ||
        { tail -20 $L/calibrate_experts.log; runtime -m $Q.patches revert >> $L/experts.patches; exit 1; }
      runtime -m $Q.patches revert >> $L/experts.patches; } ;;
    expert_check) runtime -m $Q.check_expert_fp8 || exit 1 ;;
    regular_sum) GLEIPNIR_EXPERT_FINALIZE=1 regular regular_sum "$DEFER $META" graphs_32k_fine.json 1 ;;
    regular_expert8) GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 regular regular_expert8 "$DEFER $META" graphs_32k_fine.json 1 ;;
    regular_expert8_fuse) GLEIPNIR_HC_FUSE=1 GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 regular regular_expert8_fuse "$DEFER $META" graphs_32k_fine.json 1 ;;
    # The direct sparse-attention kernel: GPU check, then both query types.
    qsa_check) runtime -m $Q.check_qsa_direct || exit 1 ;;
    regular_qsa) regular regular_qsa "$QSA $META" graphs_32k_fine.json 1 ;;
    regular_qsa_bf16) regular regular_qsa_bf16 "$QSA_BF16 $META" graphs_32k_fine.json 1 ;;
    # Round 4: the direct kernel's variants (qsa_direct.VARIANTS) on real
    # selections, then on the server with E4M3 expert outputs, each against
    # regular_expert8; expert8_repeat gives today's time and its cached pass.
    qsa_time) runtime -m $Q.check_qsa_direct --selections $R/r3_selections | tee $L/qsa_time.jsonl ;;
    expert8_repeat) GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 regular r4_expert8${REP:-} "$DEFER $META" graphs_32k_fine.json 1 ;;
    kernel_*) GLEIPNIR_QSA_KERNEL=${step#kernel_} GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 \
      regular r4_$step${REP:-} "$QSA $META" graphs_32k_fine.json 1 ;;  # REP=_b repeats an arm
    # The same kernel, its metadata built after the first layers are launched
    # (exact; compare with kernel_* of the same name).
    late_*) GLEIPNIR_QSA_KERNEL=${step#late_} GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 \
      regular r4_$step${REP:-} "${QSA/qsa_direct /qsa_direct_late } $META" graphs_32k_fine.json 1 ;;
    # The same kernel with a shorter request path and cheaper preparation
    # ($PATHWAY; exact). STAMPS=1 also records request_timeline.py's points.
    path_*) GLEIPNIR_QSA_KERNEL=${step#path_} GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 \
      regular r4_$step${REP:-} "${QSA/qsa_direct /qsa_direct_late } $META $PATHWAY" graphs_32k_fine.json 1 ;;
    launch_check) runtime -m $Q.triton_launch || exit 1 ;;
    # path_* with token ids packed once and shorter Triton launches.
    path2_*) GLEIPNIR_QSA_KERNEL=${step#path2_} GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 \
      regular r4_$step${REP:-} "${QSA/qsa_direct /qsa_direct_late } $META $PATHWAY $PATHWAY2" graphs_32k_fine.json 1 ;;
    # Short prompts (256 to 4,096 tokens), prefix caching off, adding the pieces of
    # the stack one group at a time.
    short_*) name=r4_$step; [ -d $R/$name ] && { echo "$name already done"; continue; }
      ALL="${QSA/qsa_direct /qsa_direct_late } $META"; FP4=1 RANGES=$EXPERTS GRAPHS=graphs_32k_fine.json
      case $step in *_16k) GRAPHS=graphs_16k.json ;; esac
      case ${step#short_} in
        adopted|adopted_16k) P=$ADOPTED FP4=0 RANGES= ;; fold) P=$FOLD FP4=0 RANGES= ;;
        hc) P="$FOLD hc_fp8 nvfp4_from_mix" RANGES= ;; new) P=$NEW RANGES= ;; defer) P=$DEFER ;;
        attention) P=$ALL ;; all|all_16k) P="$ALL $PATHWAY $PATHWAY2 gdn_cp_from_2048" ;;
      esac
      runtime -m $Q.patches revert > $L/$name.patches; runtime -m $Q.patches apply $P >> $L/$name.patches
      GLEIPNIR_QSA_KERNEL=lean GLEIPNIR_EXPERT_FP8=$RANGES GLEIPNIR_EXPERT_FINALIZE=${RANGES:+1} GLEIPNIR_HC_FP4=$FP4 \
        GLEIPNIR_GIGATOKEN_JSON=$C/gigatoken/qwen4-tokenizer.json TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
        VLLM_ENGINE_READY_TIMEOUT_S=3600 runtime -m experiments.evaluation.qwen4_ood.agent_bench --output $R/$name \
        --model-dir $MODEL --cache nvfp4 --sweep --sweep-max 4096 --text --engram-config "$ENGRAM" --moe-backend $MOE \
        --compilation-config "$(cat $E/$GRAPHS)" > $L/$name.log 2>&1 || { echo "$name FAILED"; tail -20 $L/$name.log; }
      runtime -m $Q.patches revert >> $L/$name.patches ;;
    # The whole stack with prefix caching on or off: ten text passes, one at a time.
    caching_*) case $step in *off*) off=--no-caching ;; *) off= ;; esac
      SERVE="--only text --text-passes 8 $off" GLEIPNIR_QSA_KERNEL=lean GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 \
      regular r4_$step "${QSA/qsa_direct /qsa_direct_late } $META $PATHWAY $PATHWAY2 gdn_cp_from_2048" graphs_32k_fine.json 1 ;;
    # The ID set on the whole stack, for quality and cost: prefix caching off
    # (CACHING=1 turns it on; every prompt stays fresh). The request path's exact
    # patches (PATHWAY*) are the server's, and this scores in-process.
    id_*) [ -f $R/id_r4_${step#id_}/report.json ] || ENGINE=$(python3 -c 'import json, sys
print(json.dumps({"engram_config": {"cpu_offload": False}, "moe_backend": "flashinfer_cutedsl",
    "enable_prefix_caching": sys.argv[2] == "1", "compilation_config": json.load(open(sys.argv[1]))}))' $E/graphs_32k_fine.json ${CACHING:-0}) \
      NAME=r4_${step#id_} PATCHES="${QSA/qsa_direct /qsa_direct_late } $META gdn_cp_from_2048" \
      GLEIPNIR_QSA_KERNEL=${step#id_} GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 GLEIPNIR_HC_FP4=1 \
      GLEIPNIR_CANONICAL_SETTLE=split GLEIPNIR_GIGATOKEN_JSON=$C/gigatoken/qwen4-tokenizer.json \
      ${PIN:+taskset -c $PIN} bash $E/id_check.sh || { tail -20 logs/runpod/qwen4_latency/id_r4_${step#id_}/score.log; exit 1; } ;;
    # The benchmark Gleipnir 1's price comes from: the 96 trajectories through the
    # server, one at a time, prefix caching off, on the whole stack. sweep_*: its
    # length sweep, 256 to 1M tokens, on the same server settings.
    price_*|sweep_*) name=r4_$step rows=--single; [ $step = "${step#sweep_}" ] || rows=--sweep; [ -d $R/$name ] && { echo "$name already done"; continue; }
      runtime -m $Q.patches revert > $L/$name.patches
      runtime -m $Q.patches apply ${QSA/qsa_direct /qsa_direct_late } $META $PATHWAY $PATHWAY2 gdn_cp_from_2048 >> $L/$name.patches
      GLEIPNIR_QSA_KERNEL=${step#*_} GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 GLEIPNIR_HC_FP4=1 \
        GLEIPNIR_GIGATOKEN_JSON=$C/gigatoken/qwen4-tokenizer.json TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 \
        VLLM_ENGINE_READY_TIMEOUT_S=3600 runtime -m experiments.evaluation.qwen4_ood.agent_bench --output $R/$name \
        --model-dir $MODEL --cache nvfp4 $rows --text --engram-config "$ENGRAM" --moe-backend $MOE \
        --compilation-config "$(cat $E/graphs_32k_fine.json)" > $L/$name.log 2>&1 || { echo "$name FAILED"; tail -20 $L/$name.log; }
      runtime -m $Q.patches revert >> $L/$name.patches ;;
    # 40K to 1M tokens, vLLM's attention against one of the variants.
    long_expert8) SERVE=--long GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 regular r4_long_expert8 "$DEFER $META" graphs_32k_fine.json 1 ;;
    long_kernel_*) SERVE=--long GLEIPNIR_QSA_KERNEL=${step#long_kernel_} GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 \
      regular r4_$step "$QSA $META" graphs_32k_fine.json 1 ;;
    trace_round4) GLEIPNIR_QSA_KERNEL=round4 GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 trace r4_trace "$QSA" ;;
    # Everything that was faster in the checks (not the fused kernel).
    regular_round3) GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 regular regular_round3 "$QSA $META" graphs_32k_fine.json 1 ;;
    # Kernel traces of the selected stack and of the combined one.
    trace_defer) trace r3_trace_defer "$DEFER" ;;
    trace_round3) GLEIPNIR_EXPERT_FP8=$EXPERTS GLEIPNIR_EXPERT_FINALIZE=1 trace r3_trace_all "$QSA" ;;
    host_profile) EXTRA=$META host r2_host_profile --prefix-caching --cprofile ;;
    server_profile) SERVE="--only text --profile-server" regular r2_server_profile "$NEW $META" graphs_32k_fine.json 1 ;;
    # Prompts of 40K to 1M tokens, where the new kernels hand over to vLLM's.
    long_new) SERVE=--long regular long_new "$NEW $META" graphs_32k_fine.json 1 ;;
    long_old) SERVE=--long regular long_old "$ADOPTED" graphs_16k.json 0 ;;
    *) echo "unknown step $step"; exit 2 ;;
  esac
done
echo "ALL_DONE $(date -Is)"

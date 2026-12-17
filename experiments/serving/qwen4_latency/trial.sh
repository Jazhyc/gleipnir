#!/usr/bin/env bash
# One latency trial of the NVFP4-experts candidate on the 96 trajectories:
# apply PATCHES (names in patches.py; empty = stock), the one-request
# benchmark, a profile of SUBSET rows with two score passes, and the scores
# against the baseline profile's (bitwise for exact patches). CACHE is the KV
# cache: nvfp4 (default, user 2026-12-17: the serving recipe, needed for
# prefix caching), fp8 or bf16; nvfp4 and fp8 add an FP8 indexer cache.
# BASE defaults to the unpatched NVFP4-cache trial, base_nvfp4. ENGRAM is a
# JSON engram config, e.g. '{"cpu_offload": false}' keeps the PLE table in HBM.
# MOE names a vLLM MoE backend (default: vLLM's choice). COMPILATION is a JSON
# vLLM compilation config (CUDA-graph mode and capture sizes); KERNEL a JSON
# vLLM kernel config (for example the linear GEMM backend). TEXT=1 sends the
# benchmark's prompts as text (server-side tokenization).
#   TRIAL=gated_norm PATCHES="gated_norm_strided_gate" bash trial.sh
set -euo pipefail
cd /workspace/gleipnir
TRIAL=${TRIAL:?name the trial} PATCHES=${PATCHES:-} SUBSET=${SUBSET:-4} CACHE=${CACHE:-nvfp4} ENGRAM=${ENGRAM:-} MOE=${MOE:-} COMPILATION=${COMPILATION:-} KERNEL=${KERNEL:-} TEXT=${TEXT:-}
BASE=${BASE:-results/qwen4_latency/base_nvfp4/profile/scores.json}
MODEL=${MODEL:-/root/merged/nvfp4-lr5e-5-s2-fp4proj}
R=results/qwen4_latency/$TRIAL L=logs/runpod/qwen4_latency/$TRIAL
Q=experiments.serving.qwen4_latency M=experiments.evaluation.qwen4_ood
RT=/root/qwen4-vllm C=/root/cache/qwen4_vllm
mkdir -p $R $L
export PYTHONPATH=/workspace/gleipnir/src:/workspace/gleipnir PYTHONUNBUFFERED=1 HF_HOME=/root/hf-qwen4 HF_HUB_OFFLINE=1
export PATH=$RT/bin:/usr/local/cuda/bin:/usr/bin:/bin CUDA_HOME=/usr/local/cuda
export VLLM_CACHE_ROOT=$C/vllm TORCHINDUCTOR_CACHE_DIR=$C/inductor TRITON_CACHE_DIR=$C/triton
export FLASHINFER_WORKSPACE_BASE=$C/flashinfer VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_ENGINE_READY_TIMEOUT_S=3600 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4
export GLEIPNIR_CANONICAL_TOPK=stock
# Tie settling after the stock top-k: triton (one row pass) or split (2026-12-17).
export GLEIPNIR_CANONICAL_SETTLE=${SETTLE:-triton}
# Gigatoken's checked tokenizer.json (setup.sh), used by qwen4_fast_tokenize.
export GLEIPNIR_GIGATOKEN_JSON=${GLEIPNIR_GIGATOKEN_JSON:-$C/gigatoken/qwen4-tokenizer.json}
$RT/bin/python -m $Q.patches revert > $L/patches.txt
[ -z "$PATCHES" ] || $RT/bin/python -m $Q.patches apply $PATCHES >> $L/patches.txt
trap '$RT/bin/python -m $Q.patches revert >> $L/patches.txt' EXIT
cat > $R/profile.json <<JSON
{"model": {"path": "$MODEL", "dtype": "bfloat16"},
 "engine": {"max_model_len": 32768, "gpu_memory_utilization": 0.9, "max_num_batched_tokens": 32768, "seed": 20260830,
  "cache_args": $(python3 -c 'import json, sys
cache, engram, moe, compilation, kernel = sys.argv[1:6]
a = {"kv_cache_dtype": cache, "attention_config": {"indexer_kv_dtype": "fp8"}} if cache in ("fp8", "nvfp4") else {}
if engram: a["engram_config"] = json.loads(engram)
if moe: a["moe_backend"] = moe
if compilation: a["compilation_config"] = json.loads(compilation)
if kernel: a["kernel_config"] = json.loads(kernel)
print(json.dumps(a))' "$CACHE" "$ENGRAM" "$MOE" "$COMPILATION" "$KERNEL")}}
JSON
$RT/bin/python -m $M.agent_bench --output $R/agent_bench --model-dir $MODEL --cache $CACHE --single ${ENGRAM:+--engram-config "$ENGRAM"} ${MOE:+--moe-backend "$MOE"} ${COMPILATION:+--compilation-config "$COMPILATION"} ${KERNEL:+--kernel-config "$KERNEL"} ${TEXT:+--text} > $L/agent_bench.log 2>&1
$RT/bin/python -m $M.profile_prefill run --scores --subset $SUBSET --config $R/profile.json --output $R/profile > $L/profile.log 2>&1
$RT/bin/python -m $M.profile_prefill summarize --output $R/profile > $L/profile_summary.txt 2>&1
python3 - $R $BASE <<'PY' | tee $R/trial.json
import json, statistics, sys
r, base = sys.argv[1], json.load(open(sys.argv[2]))
new = json.load(open(f"{r}/profile/scores.json"))
diff = [abs(new[k][0] - base[k][0]) for k in base]
bench = [json.load(open(f"{r}/agent_bench/full_c1_repeat{i}.json"))["seconds"] for i in range(3)]
timed = json.load(open(f"{r}/profile/timings.json"))["pass_seconds"]
print(json.dumps({"bench_c1_seconds_median": statistics.median(bench), "bench_c1_seconds": bench,
  "offline_pass_seconds": timed, "scores_identical": sum(d == 0 for d in diff), "rows": len(diff),
  "max_score_diff": max(diff), "own_repeat_max": max(abs(v[0] - v[1]) for v in new.values())}))
PY

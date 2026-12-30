#!/usr/bin/env bash
# One configuration on the 96 agent trajectories, one request at a time. The
# default is a fast offline pass (3 timed passes, two score passes, SUBSET
# traces); HTTP=1 adds the served benchmark, TEXT=1 its text requests.
#   TRIAL=fi_cutlass ENGINE='{"moe_backend": "flashinfer_cutlass"}' bash trial.sh
# ENGINE: LLM arguments (JSON) over the recipe's caches. SERVE: the same
# settings as `agent_bench.py` flags. PATCHES: names in qwen4_latency/patches.py.
set -euo pipefail
. "$(dirname "$0")/env.sh"
TRIAL=${TRIAL:?name the trial} ENGINE=${ENGINE:-'{}'} PATCHES=${PATCHES:-} SUBSET=${SUBSET:-4}
BASE=${BASE:-$R/base/profile/scores.json}
O=$R/$TRIAL T=$L/$TRIAL; mkdir -p $O $T
Q=experiments.serving.qwen4_latency M=experiments.evaluation.qwen4_ood
export HF_HUB_OFFLINE=1
[ -z "$PATCHES" ] || python -m $Q.patches apply $PATCHES > $T/patches.txt
trap '[ -z "$PATCHES" ] || python -m $Q.patches revert $PATCHES >> $T/patches.txt' EXIT
python3 - "$MODEL" "$ENGINE" > $O/profile.json <<'PY'
import json, sys
args = {"kv_cache_dtype": "nvfp4", "attention_config": {"indexer_kv_dtype": "fp8"}}
args.update(json.loads(sys.argv[2]))
args = {k: v for k, v in args.items() if v is not None}
print(json.dumps({"model": {"path": sys.argv[1], "dtype": "bfloat16"}, "engine": {
    "max_model_len": 32768, "gpu_memory_utilization": 0.9,
    "max_num_batched_tokens": 32768, "seed": 20260830, "cache_args": args}}))
PY
if [ -z "${ONLY_HTTP:-}" ]; then
  rm -rf $O/profile
  python -m $M.profile_prefill run --scores --subset $SUBSET --config $O/profile.json --output $O/profile > $T/profile.log 2>&1
  python -m $M.profile_prefill summarize --output $O/profile > $T/profile_summary.txt 2>&1 || true
fi
if [ -n "${HTTP:-}${ONLY_HTTP:-}" ]; then
  rm -rf $O/agent_bench
  python -m $M.agent_bench --output $O/agent_bench --model-dir $MODEL --cache nvfp4 --single ${TEXT:+--text} ${SERVE:-} > $T/agent_bench.log 2>&1
fi
python3 - $O $BASE <<'PY' | tee $O/trial.json
import json, os, statistics, sys
out, base = sys.argv[1:3]
report = {"trial": os.path.basename(out)}
if os.path.exists(f"{out}/profile/timings.json"):
    timed = json.load(open(f"{out}/profile/timings.json"))
    tokens = sum(r["prompt_tokens"] for r in timed["rows"])
    seconds = statistics.median(timed["pass_seconds"])
    report |= {"offline_seconds": timed["pass_seconds"], "offline_tokens_per_second": round(tokens / seconds)}
    new = json.load(open(f"{out}/profile/scores.json"))
    report["own_repeat_max"] = max(abs(a - b) for a, b in new.values())
    if os.path.exists(base):
        old = json.load(open(base))
        diff = [abs(new[k][0] - old[k][0]) for k in old]
        report |= {"identical_to_base": sum(d == 0 for d in diff), "mean_diff": sum(diff) / len(diff), "max_diff": max(diff)}
if os.path.exists(f"{out}/agent_bench/summary.json"):
    report["http"] = json.load(open(f"{out}/agent_bench/summary.json"))["levels"]["c1"]
print(json.dumps(report))
PY

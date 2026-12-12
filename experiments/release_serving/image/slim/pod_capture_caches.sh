#!/bin/bash
# capture_caches.sh for a Pod started from the image (no Docker daemon): serve
# each configuration in place, then tar the files written under the cache
# prefixes (and the bytecode imports compiled) since the capture started.
#
#   bash pod_capture_caches.sh OUT
#
# Run inside the image, from /workspace/gleipnir, with the checkpoints fetched
# and GLEIPNIR_MODEL_CACHE set. OUT gets per-case logs, the files written outside
# the prefixes (to spot a missed cache) and `caches.tar` for the next build.
set -uo pipefail
OUT=$(realpath -m "$1")
PY=/tmp/gleipnir-vllm031-runtime/bin/python
PREFIXES=(/root/.cache /root/.triton /root/.nv /root/.tilelang /tmp/torchinductor_root /workspace/gleipnir/.cache)
BYTECODE=(/tmp/gleipnir-vllm031-runtime /tmp/gleipnir-serving-runtime /workspace/gleipnir/src /workspace/gleipnir/experiments)
mkdir -p "$OUT/cases"; rm -f "$OUT/capture.jsonl"
marker="$OUT/.started"; touch "$marker"; sleep 1
export PYTHONPATH=src:. VLLM_SERVER_DEV_MODE=1
run() {
  name=$1; model=$2; smoke=$3; shift 3
  log="$OUT/cases/${name}_server.log"; start=$(date +%s)
  $PY -m experiments.release_serving.serve "$model" --port 8000 "$@" > "$log" 2>&1 &
  server=$!
  until $PY -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health', timeout=5)" 2> /dev/null; do
    sleep 2; kill -0 $server 2>/dev/null || break
  done
  ready=$(( $(date +%s) - start ))
  $PY -m experiments.release_serving.image.smoke --port 8000 $smoke > "$OUT/cases/${name}_smoke.log" 2>&1
  code=$?
  kill $server; wait $server 2>/dev/null
  compile=$(grep -o 'torch.compile took [0-9.]* s' "$log" | head -1)
  echo "{\"case\": \"$name\", \"ready_s\": $ready, \"smoke_exit\": $code, \"compile\": \"${compile:-none}\"}" | tee -a "$OUT/capture.jsonl"
}
run 4b_default 4b "--long-tokens 20000"
run 4b_prefix 4b "--prefix-caching" --prefix-caching
run 4b_prefix_tier 4b "--prefix-caching --offload" --prefix-caching --kv-offload-gib 32
run 27b_default 27b "--long-tokens 20000"
run 27b_prefix 27b "--prefix-caching" --prefix-caching
run 27b_prefix_tier 27b "--prefix-caching --offload" --prefix-caching --kv-offload-gib 32
{ find "${PREFIXES[@]}" -type f -newer "$marker" 2>/dev/null
  find "${BYTECODE[@]}" -type f -name '*.pyc' -newer "$marker" 2>/dev/null; } | sort -u | sed 's#^/##' > "$OUT/captured.txt"
find / -xdev -type f -newer "$marker" 2>/dev/null | grep -v -E "^($(IFS='|'; echo "${PREFIXES[*]}"))/|\.pyc$|^$OUT/|^/proc/|^/sys/|^/tmp/gleipnir-release/" \
  | cut -d/ -f1-4 | sort | uniq -c | sort -rn > "$OUT/uncaptured.txt"
tar -C / --owner=0 --group=0 -cf "$OUT/caches.tar" -T "$OUT/captured.txt"
echo "{\"files\": $(wc -l < "$OUT/captured.txt"), \"mb\": $(( $(stat -c %s "$OUT/caches.tar") / 1000000 ))}" | tee "$OUT/merged.json"

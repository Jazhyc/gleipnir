#!/bin/bash
# Capture the compile and kernel caches an image writes on this GPU, for baking
# into the next build (`caches.tar` beside the Dockerfile).
#
#   bash capture_caches.sh IMAGE OUT [MODELS]
#
# For each served configuration it starts IMAGE, scores a short prompt and a
# long one (from the checkout this runs in, with its .venv), lists what the
# container wrote under the cache prefixes plus the bytecode its imports
# compiled, and tars exactly those files out of the running container. OUT gets
# per-case logs, the file lists, what was written outside the prefixes (to spot
# a missed cache) and the merged `caches.tar`. Run it on the GPU the caches are
# for; caches are keyed by code and configuration, so capture from the image
# the release is built from.
set -uo pipefail
IMG=$1; OUT=$(realpath -m "$2"); MODELS=${3:-$HOME/models-release}
ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
CAPTURED='^/(root/\.cache|root/\.triton|root/\.nv|root/\.tilelang|tmp/torchinductor_root|workspace/gleipnir/\.cache)/|^/(tmp/gleipnir-vllm031-runtime|tmp/gleipnir-serving-runtime|workspace/gleipnir/src|workspace/gleipnir/experiments)/.*\.pyc$'
mkdir -p "$OUT/cases"; rm -f "$OUT/capture.jsonl"
run() {
  name=$1; model=$2; smoke=$3; shift 3
  docker rm -f "cap-$name" > /dev/null 2>&1
  start=$(date +%s)
  docker run -d --name "cap-$name" --gpus all -p 8000:8000 -v "$MODELS:/models" \
    -e GLEIPNIR_MODEL_CACHE=/models -e VLLM_SERVER_DEV_MODE=1 "$IMG" "$model" --port 8000 "$@" > /dev/null
  until curl -sf localhost:8000/health > /dev/null; do
    sleep 2; docker ps -q -f "name=cap-$name" | grep -q . || break
  done
  ready=$(( $(date +%s) - start ))
  (cd "$ROOT" && PYTHONPATH=src:. .venv/bin/python -m experiments.release_serving.image.smoke --port 8000 $smoke) \
    > "$OUT/cases/${name}_smoke.log" 2>&1
  code=$?
  docker logs "cap-$name" > "$OUT/cases/${name}_server.log" 2>&1
  docker diff "cap-$name" | awk '$1=="A"||$1=="C"{print $2}' > "$OUT/cases/${name}_written.txt"
  grep -E "$CAPTURED" "$OUT/cases/${name}_written.txt" > "$OUT/cases/${name}_captured.txt"
  grep -v -E "$CAPTURED" "$OUT/cases/${name}_written.txt" | cut -d/ -f1-4 | sort | uniq -c | sort -rn \
    > "$OUT/cases/${name}_uncaptured.txt"
  # Regular files only; tar recreates their directories.
  docker exec -i "cap-$name" bash -c 'while read -r p; do [ -f "$p" ] && echo "${p#/}"; done | tar -C / -cf - -T -' \
    < "$OUT/cases/${name}_captured.txt" > "$OUT/cases/${name}.tar"
  docker stop -t 120 "cap-$name" > /dev/null; docker rm "cap-$name" > /dev/null
  compile=$(grep -o 'torch.compile took [0-9.]* s' "$OUT/cases/${name}_server.log" | head -1)
  echo "{\"case\": \"$name\", \"ready_s\": $ready, \"smoke_exit\": $code, \"compile\": \"${compile:-none}\", \"files\": $(tar -tf "$OUT/cases/${name}.tar" | grep -vc '/$'), \"mb\": $(( $(stat -c %s "$OUT/cases/${name}.tar") / 1000000 ))}" \
    | tee -a "$OUT/capture.jsonl"
}
run 4b_default 4b "--long-tokens 20000"
run 4b_prefix 4b "--prefix-caching" --prefix-caching
run 4b_prefix_tier 4b "--prefix-caching --offload" --prefix-caching --kv-offload-gib 32
run 27b_default 27b "--long-tokens 20000"
run 27b_prefix 27b "--prefix-caching" --prefix-caching
run 27b_prefix_tier 27b "--prefix-caching --offload" --prefix-caching --kv-offload-gib 32
# Merge (identical keys hold identical content; later cases win) into one tar.
merged=$(mktemp -d)
for t in "$OUT"/cases/*.tar; do tar -C "$merged" -xf "$t"; done
# Files only: directory entries would reset /, /root and /tmp to this temporary
# directory's modes when the image unpacks the tar (rc6 shipped / as 700 and
# /tmp as 775).
(cd "$merged" && find . -type f | sort > "$OUT/files.txt")
tar -C "$merged" --owner=0 --group=0 --no-recursion -cf "$OUT/caches.tar" -T "$OUT/files.txt"
echo "{\"merged_mb\": $(( $(stat -c %s "$OUT/caches.tar") / 1000000 )), \"zstd_mb\": $(( $(zstd -3 -T0 -c "$OUT/caches.tar" | wc -c) / 1000000 ))}" | tee "$OUT/merged.json"
rm -rf "$merged"

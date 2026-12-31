#!/usr/bin/env bash
# Build the version 2 image on a Docker host.
#   TAG=gleipnir-serve:2.0-rc1 TOKENIZER=<qwen4-tokenizer.json> \
#   [CACHES="<h100.tar> <b300.tar> ..."] bash build.sh
# It needs the Blackwell kernels, built without a GPU by csrc/build.sh and
# csrc/build_qsa_prims.sh in experiments/serving/qwen4_latency, and checks them.
# A host without the git checkout gets the commit's archive and those kernels:
#   git archive -o repository.tar HEAD src experiments pyproject.toml
#   bash build.sh native native.tar
#   REPOSITORY=repository.tar NATIVE=native.tar REVISION=<commit> ... bash build.sh
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd)

native() { # output: the kernels as a tar, if they are the measured ones
  local csrc=$D/../../serving/qwen4_latency/csrc
  (cd "$csrc" && sha256sum --quiet -c "$D/native.sha256")
  tar -C "$csrc" --exclude=__pycache__ --sort=name --owner=0 --group=0 --mtime=@0 \
    -cf "$1" libgleipnir_qwen4.so qsa_prims
}
if [ "${1:-}" = native ]; then native "$2"; exit; fi

W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
if [ -n "${REPOSITORY:-}" ]; then
  cp "$REPOSITORY" "$W/repository.tar"
else
  ROOT=$(git -C "$D" rev-parse --show-toplevel) REVISION=$(git -C "$D" rev-parse HEAD)
  git -C "$ROOT" archive -o "$W/repository.tar" HEAD src experiments pyproject.toml
fi
if [ -n "${NATIVE:-}" ]; then cp "$NATIVE" "$W/native.tar"; else native "$W/native.tar"; fi
cp "$D/requirements.txt" "$D/Dockerfile" "$D/entrypoint.sh" "$D/../image/slim/start.sh" "$W/"
cp "${TOKENIZER:?}" "$W/qwen4-tokenizer.json"
tar -cf "$W/caches.tar" -T /dev/null
for caches in ${CACHES:-}; do tar -Af "$W/caches.tar" "$caches"; done
${DOCKER:-docker} build -t "${TAG:?}" --label org.opencontainers.image.revision="${REVISION:?}" "$W"

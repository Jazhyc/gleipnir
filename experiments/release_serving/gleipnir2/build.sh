#!/usr/bin/env bash
# Build the version 2 image on a Docker host.
#   TAG=gleipnir-serve:2.0-rc1 FREEZE=results/gleipnir2_h100/runtime_freeze.txt \
#   TOKENIZER=<qwen4-tokenizer.json> [CACHES=<caches.tar>] bash build.sh
# A host without the git checkout (Lambda) gets the commit's archive instead:
#   git archive -o repository.tar HEAD src experiments pyproject.toml
#   REPOSITORY=repository.tar REVISION=<commit> ... bash build.sh
set -euo pipefail
D=$(cd "$(dirname "$0")" && pwd) W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
if [ -n "${REPOSITORY:-}" ]; then
  cp "$REPOSITORY" "$W/repository.tar"
else
  ROOT=$(git -C "$D" rev-parse --show-toplevel) REVISION=$(git -C "$D" rev-parse HEAD)
  git -C "$ROOT" archive -o "$W/repository.tar" HEAD src experiments pyproject.toml
fi
cp "${FREEZE:?}" "$W/requirements.txt"
cp "${TOKENIZER:?}" "$W/qwen4-tokenizer.json"
if [ -n "${CACHES:-}" ]; then cp "$CACHES" "$W/caches.tar"; else tar -cf "$W/caches.tar" -T /dev/null; fi
cp "$D/Dockerfile" "$W/Dockerfile"
${DOCKER:-docker} build -t "${TAG:?}" --label org.opencontainers.image.revision="${REVISION:?}" "$W"

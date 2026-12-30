#!/usr/bin/env bash
# Build the version 2 image on a Docker host with this checkout at a commit.
#   TAG=gleipnir-serve:2.0-rc1 FREEZE=results/gleipnir2_h100/runtime_freeze.txt \
#   TOKENIZER=<qwen4-tokenizer.json> [CACHES=<caches.tar>] bash build.sh
set -euo pipefail
cd "$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
D=experiments/release_serving/gleipnir2 W=$(mktemp -d)
trap 'rm -rf "$W"' EXIT
git archive -o "$W/repository.tar" HEAD src experiments pyproject.toml
cp "${FREEZE:?}" "$W/requirements.txt"
cp "${TOKENIZER:?}" "$W/qwen4-tokenizer.json"
if [ -n "${CACHES:-}" ]; then cp "$CACHES" "$W/caches.tar"; else tar -cf "$W/caches.tar" -T /dev/null; fi
cp $D/Dockerfile "$W/Dockerfile"
${DOCKER:-docker} build -t "${TAG:?}" --label org.opencontainers.image.revision="$(git rev-parse HEAD)" "$W"

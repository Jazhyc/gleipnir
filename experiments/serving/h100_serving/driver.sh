#!/bin/bash
# Run H100 serving conditions in order, detached from SSH.
# Usage: driver.sh SESSION "MODEL:STEP[:evaluate] ..."; progress goes to
# logs/lambda/h100_serving/SESSION_driver.log.
cd ~/gleipnir
set -a; . ~/.config/gleipnir/runtime.env; [ -f ~/.config/gleipnir/secrets.env ] && . ~/.config/gleipnir/secrets.env; set +a
export PYTHONPATH=src:.
mkdir -p logs/lambda/h100_serving
for item in $2; do
  # MODEL:STEP, or MODEL:STEP:evaluate for frozen ID/OOD scoring
  IFS=: read -r model step mode <<< "$item"
  extra=(); [ "$mode" = evaluate ] && extra=(--evaluate)
  .venv/bin/python -m experiments.serving.h100_serving.run --model "$model" --step "$step" --session "$1" "${extra[@]}" \
    >> "logs/lambda/h100_serving/$1_driver.log" 2>&1 || echo "H100_RUN_FAILED $model $step" >> "logs/lambda/h100_serving/$1_driver.log"
done
echo H100_SEQUENCE_DONE >> "logs/lambda/h100_serving/$1_driver.log"

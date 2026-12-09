#!/bin/bash
# Run admission policies in order, detached from SSH.
# Usage: driver.sh SESSION "MODEL:POLICY ..." [RUN ARGS...] (calibrated first);
# progress goes to logs/lambda/prefill_scheduling/SESSION_driver.log.
cd ~/gleipnir
set -a; . ~/.config/gleipnir/runtime.env; [ -f ~/.config/gleipnir/secrets.env ] && . ~/.config/gleipnir/secrets.env; set +a
export PYTHONPATH=src:.
mkdir -p logs/lambda/prefill_scheduling
for item in $2; do
  IFS=: read -r model policy <<< "$item"
  .venv/bin/python -m experiments.serving.prefill_scheduling.run --model "$model" --policy "$policy" --session "$1" "${@:3}" \
    >> "logs/lambda/prefill_scheduling/$1_driver.log" 2>&1 || echo "PREFILL_RUN_FAILED $model $policy" >> "logs/lambda/prefill_scheduling/$1_driver.log"
done
echo PREFILL_SEQUENCE_DONE >> "logs/lambda/prefill_scheduling/$1_driver.log"

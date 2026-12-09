#!/bin/bash
# Run H100 serving conditions in order, detached from SSH.
# Usage: driver.sh SESSION "MODEL:STEP[:FLAG...] ..."; progress goes to
# logs/lambda/h100_serving/SESSION_driver.log. Flags: evaluate (frozen ID/OOD
# scoring, not timing), yarn (static YaRN x4), id or ood (that split only).
cd ~/gleipnir
set -a; . ~/.config/gleipnir/runtime.env; [ -f ~/.config/gleipnir/secrets.env ] && . ~/.config/gleipnir/secrets.env; set +a
export PYTHONPATH=src:.
mkdir -p logs/lambda/h100_serving
for item in $2; do
  IFS=: read -r model step flags <<< "$item"
  extra=(); splits=()
  for flag in ${flags//:/ }; do
    case "$flag" in
      evaluate) extra+=(--evaluate) ;;
      yarn) extra+=(--yarn) ;;
      id|ood) splits+=("$flag") ;;
      *) echo "H100_RUN_FAILED unknown flag $flag" >> "logs/lambda/h100_serving/$1_driver.log"; continue 2 ;;
    esac
  done
  [ ${#splits[@]} -gt 0 ] && extra+=(--splits "${splits[@]}")
  .venv/bin/python -m experiments.serving.h100_serving.run --model "$model" --step "$step" --session "$1" "${extra[@]}" \
    >> "logs/lambda/h100_serving/$1_driver.log" 2>&1 || echo "H100_RUN_FAILED $model $step" >> "logs/lambda/h100_serving/$1_driver.log"
done
echo H100_SEQUENCE_DONE >> "logs/lambda/h100_serving/$1_driver.log"

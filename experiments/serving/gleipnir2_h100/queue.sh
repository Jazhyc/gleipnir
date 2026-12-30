#!/usr/bin/env bash
# Run trials in order, one line of JSON each in logs/.../queue.log; a failed
# trial is recorded and the queue goes on. Lines of FILE: TRIAL|ENGINE JSON|PATCHES
. "$(dirname "$0")/env.sh"
until grep -qE "SETUP_DONE|^exit" $L/setup.log; do sleep 3; done
while IFS='|' read -r -u 3 trial engine patches; do
  [ -n "$trial" ] || continue
  TRIAL=$trial ENGINE=${engine:-'{}'} PATCHES=$patches bash experiments/serving/gleipnir2_h100/trial.sh >> $L/queue.log 2>&1 \
    || echo "{\"trial\": \"$trial\", \"failed\": true}" >> $L/queue.log
done 3< "$1"
echo QUEUE_DONE >> $L/queue.log

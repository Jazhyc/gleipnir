#!/bin/bash
# Usage: <image> [server options]    serve Gleipnir 2 (default)
#        <image> <command> [args]    run another command, e.g. bash, or /start.sh for SSH only
# With PUBLIC_KEY set (Runpod's convention), SSH starts beside the server.
set -euo pipefail
case "${1:-}" in
  "" | -*) ;;
  *) exec "$@" ;;
esac
if [ -n "${PUBLIC_KEY:-}" ]; then
  /start.sh > /var/log/gleipnir-ssh-start.log 2>&1 &
fi
cd /opt/gleipnir/repo
exec /opt/gleipnir/venv/bin/python -m experiments.release_serving.gleipnir2.serve "$@"

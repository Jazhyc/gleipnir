#!/bin/bash
# Route test for nginx.conf with two echo backends (no GPU): each session ID must
# always reach one backend, and header-less requests must reach both.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
# The example's ports moved by 1000, so a server on 8000 can keep running.
conf=$(mktemp); sed 's/:8001;/:9001;/; s/:8002;/:9002;/; s/listen 8000;/listen 9000;/' "$here/nginx.conf" > "$conf"
chmod 644 "$conf"
for port in 9001 9002; do
  docker run -d --rm --name echo-$port --network host python:3.12-slim \
    python -m http.server $port --bind 127.0.0.1 > /dev/null
done
docker run -d --rm --name router --network host -v "$conf:/etc/nginx/nginx.conf:ro" nginx:1.27 > /dev/null
trap 'docker rm -f echo-9001 echo-9002 router > /dev/null 2>&1; rm -f "$conf"' EXIT
sleep 3
upstream() { curl -s -o /dev/null -D - "$@" http://127.0.0.1:9000/ | tr -d '\r' | awk -F': ' 'tolower($1)=="x-gleipnir-upstream"{print $2}'; }
fail=0
for s in alpha beta gamma delta epsilon; do
  seen=$(for i in 1 2 3 4 5 6; do upstream -H "X-Session-ID: $s"; done | sort -u)
  echo "session $s -> $(echo $seen)"
  [ "$(echo "$seen" | wc -l)" = 1 ] || fail=1
done
plain=$(for i in $(seq 1 40); do upstream; done | sort | uniq -c)
echo "no header:"; echo "$plain"
[ "$(echo "$plain" | wc -l)" = 2 ] || fail=1
[ $fail = 0 ] && echo ROUTER_OK || { echo ROUTER_FAIL; exit 1; }

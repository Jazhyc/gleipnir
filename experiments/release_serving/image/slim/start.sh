#!/bin/bash
# SSH for Runpod's PUBLIC_KEY convention (replaces the old base image's /start.sh).
set -eu
if [ -n "${PUBLIC_KEY:-}" ]; then
  mkdir -p /root/.ssh && chmod 700 /root/.ssh
  echo "$PUBLIC_KEY" >> /root/.ssh/authorized_keys && chmod 600 /root/.ssh/authorized_keys
  ssh-keygen -A > /dev/null
  /usr/sbin/sshd
fi
exec sleep infinity

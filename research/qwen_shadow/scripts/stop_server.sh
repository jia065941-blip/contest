#!/usr/bin/env bash
set -euo pipefail

PID_FILE=/home/ubuntu/yunpan/contest-cz/runtime/qwen3-4b/qwen3-4b.pid
UNIT=qwen3-shadow.service
if ! systemctl --user is-active --quiet "$UNIT"; then
  rm -f "$PID_FILE"
  echo "Qwen3-4B server is not running"
  exit 0
fi
systemctl --user stop "$UNIT"
rm -f "$PID_FILE"
echo "stopped Qwen3-4B server"


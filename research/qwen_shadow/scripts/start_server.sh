#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/yunpan/contest-cz
RUNTIME="$ROOT/runtime/qwen3-4b"
PID_FILE="$RUNTIME/qwen3-4b.pid"
LOG_FILE="$RUNTIME/logs/server.log"
GPU="${QWEN3_GPU:-0}"
UNIT=qwen3-shadow.service

mkdir -p \
  "$RUNTIME/logs" \
  "$RUNTIME/tmp" \
  "$RUNTIME/cache/huggingface" \
  "$RUNTIME/cache/torch" \
  "$RUNTIME/cache/xdg"
if systemctl --user is-active --quiet "$UNIT"; then
  pid="$(systemctl --user show --property=MainPID --value "$UNIT")"
  echo "Qwen3-4B server already running with pid $pid"
  exit 0
fi
rm -f "$PID_FILE"
systemctl --user reset-failed "$UNIT" 2>/dev/null || true

systemd-run --user \
  --unit="$UNIT" \
  --property="WorkingDirectory=$ROOT" \
  --property=Restart=on-failure \
  --property=RestartSec=5 \
  --property="StandardOutput=append:$LOG_FILE" \
  --property="StandardError=append:$LOG_FILE" \
  --setenv="CUDA_VISIBLE_DEVICES=$GPU" \
  --setenv="HF_HOME=$RUNTIME/cache/huggingface" \
  --setenv="HUGGINGFACE_HUB_CACHE=$RUNTIME/cache/huggingface/hub" \
  --setenv="TRANSFORMERS_CACHE=$RUNTIME/cache/huggingface/transformers" \
  --setenv="TORCH_HOME=$RUNTIME/cache/torch" \
  --setenv="XDG_CACHE_HOME=$RUNTIME/cache/xdg" \
  --setenv="TMPDIR=$RUNTIME/tmp" \
  --setenv="QWEN3_MODEL_PATH=$RUNTIME/model" \
  --setenv="QWEN3_ADAPTER_PATH=${QWEN3_ADAPTER_PATH:-}" \
  "$RUNTIME/env/bin/python" -m uvicorn research.qwen_shadow.server:app \
    --app-dir "$ROOT" --host 127.0.0.1 --port 18080 --workers 1

for _ in $(seq 1 20); do
  pid="$(systemctl --user show --property=MainPID --value "$UNIT")"
  if [[ "$pid" != 0 ]]; then
    break
  fi
  sleep 0.1
done
if [[ "${pid:-0}" == 0 ]]; then
  echo "systemd did not publish a Qwen3-4B main pid" >&2
  exit 1
fi
echo "$pid" > "$PID_FILE"
echo "started Qwen3-4B server pid=$pid gpu=$GPU log=$LOG_FILE"


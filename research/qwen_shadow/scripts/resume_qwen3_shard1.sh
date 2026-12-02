#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/yunpan/contest-cz
MODEL="$ROOT/runtime/qwen3-4b/model"
PARTIAL="$MODEL/.cache/huggingface/download/Y6g195DXbsCiN_Ka1NwH6jyLkvc=.328a91d3122359d5547f9d79521205bc0a46e1f79a792dfe650e99fc2d651223.incomplete"
TARGET="$MODEL/model-00001-of-00003.safetensors"
URL=https://huggingface.co/Qwen/Qwen3-4B/resolve/main/model-00001-of-00003.safetensors
EXPECTED=3957900840

mkdir -p "$(dirname "$PARTIAL")"
touch "$PARTIAL"
while true; do
  current="$(stat -c %s "$PARTIAL")"
  if [[ "$current" -eq "$EXPECTED" ]]; then
    mv "$PARTIAL" "$TARGET"
    echo "completed $TARGET ($EXPECTED bytes)"
    exit 0
  fi
  if [[ "$current" -gt "$EXPECTED" ]]; then
    echo "partial file exceeds expected size: $current > $EXPECTED" >&2
    exit 1
  fi
  echo "resuming at $current / $EXPECTED"
  curl --fail --location --continue-at - --output "$PARTIAL" \
    --connect-timeout 20 --speed-time 60 --speed-limit 1024 \
    --retry 2 --retry-delay 2 --retry-all-errors "$URL" || true
  updated="$(stat -c %s "$PARTIAL")"
  if [[ "$updated" -le "$current" ]]; then
    echo "download made no progress at $current bytes" >&2
    exit 1
  fi
done


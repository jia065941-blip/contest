#!/usr/bin/env bash
set -euo pipefail

ROOT=/home/ubuntu/yunpan/contest-cz
IMAGE=docker.m.daocloud.io/library/python:3.11-slim-trixie

exec docker run --rm \
  --network host \
  --tmpfs /dev/shm:rw,exec,size=64g \
  --user 1000:1000 \
  -v /home/ubuntu/yunpan:/home/ubuntu/yunpan \
  -w "$ROOT" \
  --entrypoint "$ROOT/research/qwen_shadow/scripts/native_container_entry.sh" \
  -e QWEN_CHUNK_ENDPOINT="${QWEN_CHUNK_ENDPOINT:-http://127.0.0.1:18080}" \
  -e QWEN_CHUNK_HORIZON="${QWEN_CHUNK_HORIZON:-4}" \
  -e QWEN_CHUNK_TIMEOUT="${QWEN_CHUNK_TIMEOUT:-30}" \
  "$IMAGE" \
  releases/merged_hp_seed2_20261101/.venv/bin/python \
  -m research.qwen_shadow.qwen_evaluate "$@"

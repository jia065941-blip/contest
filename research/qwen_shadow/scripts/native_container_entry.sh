#!/bin/sh
set -eu

SOURCE=/home/ubuntu/yunpan/contest-cz/runtime/qwen3-4b/native/521a3321d10e36a4.cpython-311-x86_64-linux-gnu.so
TARGET_DIR=/dev/shm/merged_hp_release_copy
mkdir -p "$TARGET_DIR"
cp "$SOURCE" "$TARGET_DIR/521a3321d10e36a4.cpython-311-x86_64-linux-gnu.so"
exec "$@"


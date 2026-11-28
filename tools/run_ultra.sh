#!/usr/bin/env bash
set -euo pipefail
ultra_root="$(cd "$(dirname "$0")/.." && pwd)"
release_root="${CZ_RUNTIME_RELEASE:-/home/ubuntu/yunpan/contest-cz/releases/merged_hp_seed2_20261101}"
exec docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v /home/ubuntu/yunpan:/home/ubuntu/yunpan \
  -w "$ultra_root" \
  -e PYTHONPATH="$ultra_root:$ultra_root/.runtime-deps" \
  -e LD_LIBRARY_PATH="$ultra_root:$release_root/.python/lib" \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -e CUDA_VISIBLE_DEVICES= \
  docker.m.daocloud.io/library/python:3.11-slim-trixie \
  "$release_root/.venv/bin/python" -B tools/run_cz_ultra.py "$@"

#!/usr/bin/env bash
set -euo pipefail
ultra_root="$(cd "$(dirname "$0")/.." && pwd)"
release_root="${CZ_RUNTIME_RELEASE:-/home/ubuntu/yunpan/contest-cz/releases/merged_hp_seed2_20261101}"
run_name="${ULTRA_RUN_NAME:-competition-ultra-j431-all20-seed2-20261126}"
output="${ULTRA_OUTPUT:-$ultra_root/results/j431_all20_seed2_20261126}"
image="${ULTRA_IMAGE:-sha256:d1e9ca7c4e78d1e8ecadb5d44bfc8e956e7a65b659a9950f569f243d72b326d0}"
exec docker run -d --init --name "$run_name" --network none \
  --user "$(id -u):$(id -g)" --log-opt max-size=10m --log-opt max-file=2 \
  -v /home/ubuntu/yunpan:/home/ubuntu/yunpan -w "$ultra_root" \
  -e PYTHONPATH="$ultra_root:$ultra_root/.runtime-deps" \
  -e LD_LIBRARY_PATH="$ultra_root:$release_root/.python/lib" \
  -e PYTHONDONTWRITEBYTECODE=1 -e PYTHONUNBUFFERED=1 -e PYTHONHASHSEED=0 \
  -e OMP_NUM_THREADS=1 -e OPENBLAS_NUM_THREADS=1 -e MKL_NUM_THREADS=1 \
  -e NUMEXPR_NUM_THREADS=1 -e CUDA_VISIBLE_DEVICES= \
  "$image" "$release_root/.venv/bin/python" -B tools/run_ultra_matrix.py \
  --out "$output" --seed 2 --workers 2 "$@"

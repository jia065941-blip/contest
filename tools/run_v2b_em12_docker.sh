#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "$0")/.." && pwd)"
image_name="${COMPETITION_ULTRA_IMAGE:-competition-ultra-v2b:20261128}"
output_name="${1:-results/reproduced_v2b_em_seed2}"

if [[ "$output_name" = /* ]]; then
  echo "output path must be relative to the repository root" >&2
  exit 2
fi
if [[ -e "$project_root/$output_name" ]]; then
  echo "output already exists: $project_root/$output_name" >&2
  exit 2
fi

docker build -t "$image_name" "$project_root"
docker run --rm --init \
  --user "$(id -u):$(id -g)" \
  -v "$project_root:/workspace" \
  -w /workspace \
  -e PYTHONPATH=/workspace:/workspace/.runtime-deps \
  -e LD_LIBRARY_PATH=/workspace \
  -e PYTHONDONTWRITEBYTECODE=1 \
  -e PYTHONUNBUFFERED=1 \
  -e PYTHONHASHSEED=0 \
  -e OMP_NUM_THREADS=1 \
  -e OPENBLAS_NUM_THREADS=1 \
  -e NUMEXPR_NUM_THREADS=1 \
  -e MKL_NUM_THREADS=1 \
  -e CUDA_VISIBLE_DEVICES= \
  --entrypoint python \
  "$image_name" -B tools/run_ultra_matrix.py \
  --out "/workspace/$output_name" \
  --seed 2 --workers 4 --l-phase-v2b --smoke-steps 750 \
  --maps E01 E02 E03 E04 E05 E06 M01 M02 M03 M04 M05 M06

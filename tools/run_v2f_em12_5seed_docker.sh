#!/usr/bin/env bash
set -euo pipefail

project_root="$(cd "$(dirname "$0")/.." && pwd)"
image_name="${COMPETITION_ULTRA_IMAGE:-competition-ultra-v2f:20261130}"
output_root="${1:-results/reproduced_v2f_em_5seed}"

if [[ "$output_root" = /* ]]; then
  echo "output path must be relative to the repository root" >&2
  exit 2
fi
if [[ -e "$project_root/$output_root" ]]; then
  echo "output already exists: $project_root/$output_root" >&2
  exit 2
fi

mkdir -p "$project_root/$output_root"
docker build -t "$image_name" "$project_root"

pids=()
for seed in 0 1 2 3 4; do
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
    --out "/workspace/$output_root/seed${seed}" \
    --seed "$seed" --workers 2 --l-phase-v2f \
    --maps E01 E02 E03 E04 E05 E06 M01 M02 M03 M04 M05 M06 &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failed=1
  fi
done
if [[ "$failed" -ne 0 ]]; then
  echo "one or more seed matrices failed; inspect per-seed status.json" >&2
  exit 1
fi

docker run --rm --init \
  --user "$(id -u):$(id -g)" \
  -v "$project_root:/workspace" \
  -w /workspace \
  --entrypoint python \
  "$image_name" -B tools/aggregate_ultra_multiseed.py \
  --out "/workspace/$output_root/aggregate" \
  --runs \
    "/workspace/$output_root/seed0" \
    "/workspace/$output_root/seed1" \
    "/workspace/$output_root/seed2" \
    "/workspace/$output_root/seed3" \
    "/workspace/$output_root/seed4"

echo "complete: $project_root/$output_root/aggregate/REPORT_ZH.md"

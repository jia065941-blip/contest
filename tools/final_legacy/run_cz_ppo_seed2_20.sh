#!/bin/sh
set -eu

ROOT=/workspace/competition-final
RELEASE=/workspace/contest-cz/releases/merged_hp_seed2_20261101
PYTHON=$RELEASE/.python/bin/python3.11
SITE=$RELEASE/.venv/lib/python3.11/site-packages
OFFICIAL_SITE=/workspace/miniconda3/envs/competition/lib/python3.11/site-packages

export PYTHONPATH=$ROOT:$SITE:$OFFICIAL_SITE
export LD_LIBRARY_PATH=$ROOT:$RELEASE/.python/lib
export PYTHONDONTWRITEBYTECODE=1
export PYTHONUNBUFFERED=1
export CZ_RELEASE=$RELEASE

exec "$PYTHON" -B "$ROOT/tools/run_cz_ppo_seed2_20.py" "$@"

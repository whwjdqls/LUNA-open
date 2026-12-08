#!/usr/bin/env bash
set -euo pipefail
work=/vast/projects/lingjie6/impossible/jungbinc
repo=${FROZEN_LHM_REPO:-/vast/home/j/jungbinc/LUNA-open}
export PYTHONPATH="$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export TORCH_HOME="$work/cache/torch"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export MAX_JOBS=4
export TORCH_EXTENSIONS_DIR="$work/cache/comparison-extensions-lhm-sm100"
cd "$repo"
exec "$work/envs/lhm-animator/bin/python" "$@"

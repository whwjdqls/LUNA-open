#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/parcc_env.sh
export PYTHONPATH="$PWD:$PWD/src" HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1
exec "$LUNA_PYTHON" -m uv_gaussian_avatar.train_render_diffusion \
  --config configs/lunav2_identity.yaml \
  --wan-source "$LUNA_WORK/references/Wan2.2-20261028" \
  --wan-checkpoint "$LUNA_WORK/assets/wan22-ti2v-5b-20261028" \
  --wan-deps "$LUNA_WORK/envs/wan22-20261028/lib/python3.11/site-packages" \
  --cuda-extension "$LUNA_WORK/cache/comparison-extensions-lhm-sm100/gsplat_cuda" "$@"

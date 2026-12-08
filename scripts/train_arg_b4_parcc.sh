#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/parcc_env.sh
export PYTHONPATH="$PWD:$PWD/src"
export HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 MOMENTUM_ENABLED=0
arg_runtime="$LUNA_WORK/outputs/arg-animator-tta-20261128"
exec "$LUNA_PYTHON" -u -c '
import runpy, sys
sys.path.extend(sys.argv[1:5])
del sys.argv[1:5]
runpy.run_module("uv_gaussian_avatar.train_arg_b4", run_name="__main__")
' "$arg_runtime/upstream" "$arg_runtime/deps" "$arg_runtime/hf-deps" "$LUNA_WORK/envs/sam3d-neuman/lib/python3.11/site-packages" \
 --config configs/lunav2_identity.yaml --wan-source "$LUNA_WORK/references/Wan2.2-20261028" \
 --wan-checkpoint "$LUNA_WORK/assets/wan22-ti2v-5b-20261028" \
 --wan-deps "$LUNA_WORK/envs/wan22-20261028/lib/python3.11/site-packages" \
 --mhr-model "$LUNA_WORK/assets/mhr-neuman-20261102/assets/mhr_model.pt" \
 --fit-root /ceph/projects/lingjie6/impossible/jungbinc/data/arg-framewise-mhr-v1 \
 --cuda-extension "$LUNA_WORK/cache/comparison-extensions-lhm-sm100/gsplat_cuda" "$@"

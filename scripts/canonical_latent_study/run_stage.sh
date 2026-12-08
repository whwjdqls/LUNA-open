#!/usr/bin/env bash
# Run one evaluation script inside the pinned ARG inference environment.
set -euo pipefail
repo=/vast/home/j/jungbinc/LUNA-open
base=/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-animator-tta-20261128
stage=$1
shift
case "$stage" in
  study|post|apose_masks|fixed_cameras) ;;
  *) echo "Unknown study stage $stage" >&2; exit 2 ;;
esac
exec bash "$base/worker.sh" bash -c 'export PYTHONPATH="$1/scripts/mhr:$1/scripts/arg_avatar_finetune:$1/src:$1:$2:$PYTHONPATH"; shift 2; exec python -u "$@"' bash "$repo" /vast/projects/lingjie6/impossible/jungbinc/outputs/arg-framewise-mhr-20261202-v1/deps "$repo/scripts/canonical_latent_study/$stage.py" "$@"

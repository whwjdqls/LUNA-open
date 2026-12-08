#!/usr/bin/env bash
set -eu
root=/ceph/projects/lingjie6/impossible/jungbinc/experiments/canonical_latent_study
id=$1
folder=$(/usr/bin/python3 -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1]);c=json.loads((p/"sampling_manifest.json").read_text())["outfits"][int(sys.argv[2])];print(p/c["dataset"]/c["id"])' "$root" "$id")
while [[ ! -s "$folder/selection.json" || ! -s "$root/latent_statistics/plot_ranges.pt" ]]; do sleep 12; done
exec bash /vast/projects/lingjie6/impossible/jungbinc/outputs/arg-animator-tta-20261128/worker.sh bash -c 'export PYTHONPATH="/vast/home/j/jungbinc/LUNA-open/scripts/mhr:/vast/home/j/jungbinc/LUNA-open/scripts/arg_avatar_finetune:/vast/home/j/jungbinc/LUNA-open/src:/vast/home/j/jungbinc/LUNA-open:/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-framewise-mhr-20261202-v1/deps:$PYTHONPATH"; exec python -u /vast/home/j/jungbinc/LUNA-open/scripts/canonical_latent_study/post.py "$1"' bash "$id"

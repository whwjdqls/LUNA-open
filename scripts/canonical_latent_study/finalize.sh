#!/usr/bin/env bash
set -eu
r=/ceph/projects/lingjie6/impossible/jungbinc/experiments/canonical_latent_study
folder=$(/usr/bin/python3 -c 'import json,sys;from pathlib import Path;p=Path(sys.argv[1]);c=json.loads((p/"sampling_manifest.json").read_text())["outfits"][int(sys.argv[2])];print(p/c["dataset"]/c["id"])' "$r" "$1")
while [[ ! -s "$folder/post.done.json" ]]; do sleep 12; done
if grep -q '"E_configuration": "C0"' "$folder/selection.json"; then
exec bash /vast/projects/lingjie6/impossible/jungbinc/outputs/arg-animator-tta-20261128/worker.sh bash -c 'export PYTHONPATH="/vast/home/j/jungbinc/LUNA-open/scripts/mhr:/vast/home/j/jungbinc/LUNA-open/scripts/arg_avatar_finetune:/vast/home/j/jungbinc/LUNA-open/src:/vast/home/j/jungbinc/LUNA-open:/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-framewise-mhr-20261202-v1/deps:$PYTHONPATH"; exec python -u /vast/home/j/jungbinc/LUNA-open/scripts/canonical_latent_study/finalize_case.py "$1"' bash "$1"
fi
echo '{"multi_timestamp":true}' > "$folder/final.done.json"

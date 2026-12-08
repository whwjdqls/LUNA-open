#!/usr/bin/env bash
set -eu
r=/ceph/projects/lingjie6/impossible/jungbinc/experiments/canonical_latent_study
while [[ $(find "$r"/{MVHumanNet++,DNA-Rendering} -name S9.pt | wc -l) -lt 10 ]]; do sleep 8; done
exec /vast/projects/lingjie6/impossible/jungbinc/envs/luna/bin/python -u /vast/home/j/jungbinc/LUNA-open/scripts/canonical_latent_study/statistics_uv.py "$r"

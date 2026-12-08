# Reference-count benchmark

Run the evaluation on an allocated B200 with the pinned ARG and native LHM runtimes. The scripts use the previous nine-capture manifest and the released ARG NeuMan list. All image and pose paths are recorded in `observations.json`. The primary run used one held-out camera protocol per dataset. Only references enter the appearance encoders.

```bash
code=/vast/home/j/jungbinc/LUNA-open/scripts/viewcount_baselines
arg=/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-animator-tta-20261128/worker.sh
native=/vast/home/j/jungbinc/LUNA-open/scripts/run_official_mvh.sh
root=/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207
py=/vast/projects/lingjie6/impossible/jungbinc/envs/sam3d-neuman/bin/python
```

Run the three captures sweeps separately. Run NeuMan once for each reference count. The NeuMan wrapper executes the released evaluator after adding one per-image metric recorder. It uses the release's dataset, masks, cameras, averaging and visualization code.

```bash
for dataset in dress dna mvh; do bash "$arg" python "$code/arg_capture.py" "$dataset"; done
for n in 1 3 6; do bash "$arg" python "$code/arg_neuman.py" "$n"; done
```

The capture keys are in the preceding study's `dress-cases.json`, `dna-cases.json` and `mvh-cases.json`. NeuMan keys are `neu/bike`, `neu/citron`, `neu/jogging`, `neu/lab`, `neu/parkinglot` and `neu/seattle`. Shard the following commands by key. Separate workers handle LHM and LHM++.

```bash
bash "$arg" python "$code/prepare.py" "$key"
bash "$native" "$code/native.py" lhm 1,3,6 "$key"
bash "$native" "$code/native.py" lhmpp 1,3,6 "$key"
"$py" "$code/gallery.py" "$key"
"$py" "$code/verify_gallery.py" "$key"
```

Use `BENCH_ARG_CROP=1` on the two native commands to reproduce the optional common-ARG-crop control. Its outputs reside separately under `shared_arg_crop_control`. Fresh result roots can be set by replacing the declared experiment root in the study scripts. The released evaluation wrapper refuses to append duplicate NeuMan records.

Once all 15 galleries have passed their file checks, run the report validator.

```bash
"$py" "$code/report.py"
```

`per_view.csv` keeps the reported model, fusion method, input prefix, exact target image, metrics and membership of the common cross-view set. `neuman_scores.csv` contains the official input and cross reductions alongside the common 393-frame reduction. `pose_transfer.csv` records mean and 95th-percentile correspondence errors for the SMPL-X approximation. Cameras in `observations.json` act on the SMPL-X coordinate frame in metres.


## Matched foreground and framing

The released ARG NeuMan evaluator applies its mask to both reference scales immediately before reconstruction and overrides the render background to white. The earlier capture wrapper scored ARG with scene backgrounds, and the original NeuMan LHM scores used the loader's pale background. The historical metrics remain available. Use the commands below to reproduce the corrected control.

For each key, run `bash "$arg" python "$code/audit_refs.py" "$key"` before any matched inference. This writes exact FP32 masked body tensors alongside per-view source bounds and processed foreground masks' measurements. In the matched pass all models use the same 1024-square body RGB in the same affine crop. ARG also uses its corresponding 512-square branch. LHM retains its native head branch from the same original photograph. NeuMan uses white as its captured and rendered background. For the other captures, all methods preserve the original scoring background. Run `BENCH_INPUT_MODE=matched` with the earlier ARG capture and both native inference commands. NeuMan ARG reuses the released results. Run the two native commands with `BENCH_INPUT_MODE=portrait-white` on the six NeuMan scenes to measure background and framing separately. The matched results live in `matched_foreground/`.

Run `compare_inputs.py` and `matched_results.py` without arguments to export the figure, measurements and complete paired scores. Run `matched_galleries.py` with the capture keys for matched turntables and held-out image grids. The historical NeuMan input sheets should be regenerated with `BENCH_INPUTS_ONLY=1` after reference audits, which corrects the ARG row originally exported before compositing.

Use `BENCH_INPUT_MODE=square-scene-white` for the additional NeuMan arm that retains the scene in the square reference and uses the same white render and evaluation background. The portrait-white and masked-square arms measure the combined change in framing and native input resolution. The two white-background-scoring square arms isolate foreground removal.

## Public NeuMan SMPL-X tracks

Use the six subject ZIPs linked under “Preprocessing of NeuMan videos” in the ExAvatar avatar README. Store them in `public_smplx/source/` below the study root. The adapter loads a JSON by original filename for all 429 observations. The supplied posed meshes are camera-space, so an identity extrinsic replaces the MHR-specific body-to-camera transform. The benchmark arm keeps the previous per-frame intrinsics. The COLMAP arm reads the original NeuMan camera calibration used by ExAvatar. Both score the identical matched square references under a white render background, with the same target photos and masks. The released shape has 100 coefficients, and the native LHM renderers accept the first 10. The adapter carries jaw and eye rotations, adds the fitting model's hand mean for the native flat-hand convention, pads the 50 FLAME expression coefficients to 100, and omits ExAvatar-specific vertex and joint offsets. Subject shape comes from the released full-sequence fit.

```bash
for camera in benchmark colmap; do
  for model in lhm lhmpp; do
    BENCH_INPUT_MODE=matched BENCH_EXAVATAR_CAMERA="$camera" bash "$native" "$code/native.py" "$model" 1,3,6 neu/bike neu/citron neu/jogging neu/lab neu/parkinglot neu/seattle
  done
done
"$py" "$code/public_neuman_report.py" audit
"$py" "$code/public_neuman_report.py"
```

## NeuMan with official LHM-Track body poses

Use the public aigc3d/LHM_Track checkout at commit 9537db621e1e3ba381e6b4e8aaf1b29255169ac2. Its README links the prior and tracking archives. The checkpoints used by these body stages are BiRefNet-general-epoch_244.pth, sam2.1_hiera_large.pt, sapiens_1b_coco_wholebody_best_coco_wholebody_AP_727_torchscript.pt2 and multiHMR_896_L.pt, together with smpl_mean_params.npz and the neutral SMPL-X file. Use the bundled SAMURAI copy of sam2. Run the commands from the tracker checkout. The native scorer uses the existing LHM environment.

```bash
code=/vast/home/j/jungbinc/LUNA-open/scripts/viewcount_baselines
native=/vast/home/j/jungbinc/LUNA-open/scripts/run_official_mvh.sh
root=/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-lhm-viewcount-20261207
work=/vast/projects/lingjie6/impossible/jungbinc
weights=$work/assets/lhm_track_official/pretrained_models
cd "$work/references/LHM_Track"
for scene in bike citron jogging lab parkinglot seattle; do
  ( export PATH="$work/envs/lhm-animator/bin:$PATH"
    export PYTHONPATH="$work/assets/lhm_track_official/pydeps:$PWD:$PWD/engine/samurai/sam2"
    export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1 TORCH_HOME="$work/cache/torch"
    python "$code/track_neuman.py" "$scene" --benchmark "$root" --weights "$weights" )
  bash "$native" "$code/tracked_report.py" --audit "$scene"
  BENCH_LHM_TRACK=1 BENCH_INPUT_MODE=matched bash "$native" "$code/native.py" lhmpp 2,4,1,3,6 "neu/$scene"
  BENCH_LHM_TRACK=1 BENCH_INPUT_MODE=matched bash "$native" "$code/native.py" lhm 1,3,6 "neu/$scene"
  BENCH_LHM_TRACK=1 BENCH_INPUT_MODE=portrait-white bash "$native" "$code/native.py" lhmpp 2,4 "neu/$scene"
done
"$work/envs/sam3d-neuman/bin/python" "$code/tracked_report.py"
"$work/envs/sam3d-neuman/bin/python" "$code/tracked_gallery.py"
```

The chronological frame map preserves the original PNGs without video re-encoding. Each scene uses upstream first-frame detection, SAMURAI segmentation, Sapiens 133 keypoints and Video2MotionPipeline with the upstream body settings (20% padding, smoothing disabled). The 30 FPS argument only sets the minimum track length for this unsmoothed mode. The tracker produces SMPL-X jaw, neutral eyes, flat-hand rotations and body parameters. Independent FLAME face tracking is omitted. The environment used the released SAM2 fallback for its optional CUDA hole-filling kernel. All 2D scoring masks are the original benchmark masks. Track preprocessing uses RGB only.

The adapter uses each frame's camera-space SMPL-X parameters, shifts its tracker principal point by the exact integer image padding, and uses identity camera extrinsics. Both reference and target frames have tracked poses. Native LHM++ reference encoding consumes RGB; the pose fields drive animation at the output views. The matched arm uses the previous ARG-framed, white-composited RGB and common scoring path. The portrait control uses the existing native reference preprocessing with the same tracker, score masks, white rendering and full target canvas. Treat it as a reference framing/resolution control. LHM-500M is a single-reference method. Its 3/6-view scores use the previously described feature fusion extension. The paper comparison uses the released cross-view frame selection and per-image mean. The secondary common split uses 393 identical targets at every view count.

### Body detector precision control

After the tracked FP16 run, add `--body-fp32` to the tracking command and set `BENCH_LHM_TRACK=fp32` on the projection audit, both native scorers, summary, and gallery. The FP32 run reads the original SAMURAI masks and Sapiens keypoints, runs the same Multi-HMR forward pass without autocast and uses highest FP32 matmul precision. It writes separate SMPL-X fits and scores under `lhm_track_fp32/`. Both arms use the same target camera convention. To obtain the identical released MHR/ARG reference controls, run the ARG evaluator for 2 and 4 views as in the first command block.

```bash
BENCH_LHM_TRACK=fp32 "$py" "$code/tracked_report.py"
BENCH_LHM_TRACK=fp32 "$py" "$code/tracked_gallery.py"
BENCH_LHM_TRACK=fp32 "$py" "$code/tracked_archive.py"
"$py" "$code/tracked_precision_gallery.py"
```

The per-scene logs record every forward fill of a missing initial body detection in the released function `empty_frame_pad`. The archive script reads `logs/track3-{scene}.log` for the default arm and `logs/track-fp32-{scene}.log` for the FP32 arm. The SMPLify refinement runs on every frame, including ones that required an initial forward fill.

### NeuMan source crops with FP32 LHM-Track

Across all six sequences, single-image LHM-500M with its released parser and crop scored 26.98 dB on 423 held-out images. LHM++-700M scored 27.56 dB with the authors’ six verified source crops. Regenerating the tight white foreground at 616 × 1036 gave 27.33, 27.62, 27.62 and 27.69 dB at 1, 2, 4 and 6 views, respectively. The mean absolute difference across those four counts was 0.38 dB. [ARG-Avatar Table 1](https://arxiv.org/html/2611.22207v1#S4.T1)

Use the existing full-frame FP32 LHM-Track records for all six sequences. The source experiment lives in `lhm_track_fp32/source_crop_study/`. The same released ARG reference ordering, intrinsics, poses, image masks, white evaluation background, full-frame render path and ARG scoring functions are used for each source configuration. At one view, each released-model identity encoder receives a single image. The LHM face branch receives its usual independent crop from that original photograph.

- `matched` reuses the shared square body input. `portrait-white` reuses the prior common portrait implementation.
- `released-input` runs the official LHM-500M BiRefNet + SAM2.1 parser and float portrait crop at 1022 × 1694. LHM++ uses its upstream raw-video-frame preparation on the selected photos, with U2Net foreground localization, scene RGB inside the crop and the 504 × 840 validation letterbox.
- `benchmark-input` uses the common benchmark masks for the source. LHM keeps its released float crop. For LHM++ the white-masked source is tightly cropped, letterboxed and resized to 616 × 1036. This regenerates an input from the original frame.
- `pack-input` loads the LHM++ authors' distributed NeuMan reference PNGs, then applies their benchmark letterbox and 616 × 1036 area resize. Only verified matches to the selected source photographs qualify. Published artifacts include different preprocessing and may include super-resolution. This arm changes source preparation only. It uses our shared evaluation, including the same body shapes and poses used for the other LHM++ scores.

Prepare the model dependencies described in the FP32 section above. Install the LHM upstream SAM2 dependency and use the two released parser checkpoints. The U2Net mask script requires rembg 2.0.63, ONNX Runtime and u2net.onnx (MD5 60024c5c889badc19c04ad937298a77b). Extract the published LHM++ archive's `dynamic_benchmark/neuman` directory under `$study/runtime`. With the model-specific environments activated as needed, run the following commands. The source match audit compares each pack crop against all available photographs of its scene.

```bash
scenes=(bike citron jogging lab parkinglot seattle)
study="$root/lhm_track_fp32/source_crop_study"
export U2NET_HOME="$study/runtime/u2net"
python "$code/released_reference_masks.py" "$root" "${scenes[@]}"
"$py" "$code/match_reference_pack.py" "$root" "${scenes[@]}"
"$py" "$code/verify_pack_pixels.py" "$root"
for mode in released-input benchmark-input; do
  "$work/envs/lhm-animator/bin/python" "$code/released_inputs.py" lhm "$mode" "${scenes[@]}"
  "$work/envs/lhm-animator/bin/python" "$code/released_inputs.py" lhmpp "$mode" "${scenes[@]}"
done
"$work/envs/lhm-animator/bin/python" "$code/released_inputs.py" lhmpp pack-input "${scenes[@]}"
export BENCH_LHM_TRACK=fp32
for scene in "${scenes[@]}"; do
  for mode in benchmark-input released-input; do
    BENCH_INPUT_MODE="$mode" bash "$native" "$code/native.py" lhm 1 "neu/$scene"
    BENCH_INPUT_MODE="$mode" bash "$native" "$code/native.py" lhmpp 1,2,3,4,6 "neu/$scene"
  done
  case "$scene" in bike) ns=1,2,3 ;; citron|seattle) ns=1,2 ;; *) ns=1 ;; esac
  BENCH_INPUT_MODE=pack-input bash "$native" "$code/native.py" lhmpp "$ns" "neu/$scene"
done
"$py" "$code/source_crop_report.py"
```

The report validates the ordered target filenames and input flags against the square run at each view count. It provides both the original held-out split at each count and the 393 identical targets held out at every count. The released reference package covers all six scenes only at one view. The two- and three-view pack subsets are explicitly labeled in the exported scores.

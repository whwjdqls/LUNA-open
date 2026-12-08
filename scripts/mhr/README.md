# Framewise multiview MHR fits for ARG-Avatar

One record describes one outfit at one synchronized source timestamp. The fitter runs SAM 3D Body full-body and hand inference from each synchronized RGB view with known intrinsics and extrinsics. DNA-Rendering cameras use rectified images and masks. When available, foreground masks supply person boxes. For additional cameras, a preliminary mesh from the same timestamp projects a person box into that camera with 12.5% padding per side. Each additional view supplies its own SAM predictions for the final multiview fit. For captures without masks, the optional YOLO person detector initializes boxes in up to four successful views. Each NPZ records the box and its source for each fitting camera. It estimates the world pose, 45 shape coefficients and 28 skeletal scale coefficients independently at each timestamp. Dataset SMPL-X parameters are unnecessary.

## Run

Use an environment with the Meta SAM 3D Body DINOv3 checkpoint and MHR rig, CUDA-enabled PyTorch and PyTorch3D, OpenCV, h5py, scipy, trimesh and tqdm. Obtain the weights following the [Meta release instructions](https://github.com/facebookresearch/sam-3d-body). Prepare the numerical routines from the pinned [NVIDIA multiview implementation](https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/reconstruction/modules/v2d_sam3d_body/lib/mv_optimize_mhr_params.py).

```bash
git clone https://github.com/nvidia-isaac/video_to_data.git
git -C video_to_data checkout 1e862a8984bf28474c324c1b49db99b2da7ece80
python scripts/mhr/prepare_fitter.py video_to_data /scratch/mhr-adapter
python scripts/mhr/inventory.py \
  --dress "$DRESS_EXTRACTED" --dress-packs "$DRESS_PACKS" \
  --dna "$DNA_SMC_ROOT" --dna-manifest "$DNA_CAPTURE_MANIFEST" \
  --mvh "$MVH_TRAIN_TEST_ROOT" --output captures.json
python scripts/mhr/fit_framewise.py --manifest captures.json --weights "$SAM_WEIGHTS" \
  --fitter /scratch/mhr-adapter --output "$MHR_OUTPUT" --person-detector "$YOLO_WEIGHTS"
```

Supply the dataset switches for the local sources you have. For mask-free captures the detector uses Ultralytics and local YOLOv8x weights trained on COCO. We tested Ultralytics 8.3.253. For inventories with embedded DNA calibrations, use `--unavailable-json paths.json` to record unreadable source files. Repeat roots to combine partially overlapping exports. 4D-DRESS input is an extracted capture or a take ZIP with cameras.json and per-camera images/masks. DNA accepts paired SMCs and the manifest for the separately packed cropped masks. The inventory also reads local `Part N/*_apose/apose_main/*.smc` sequences using their embedded calibration. Each A-pose take retains its original name and timestamps in `dna/<part>/<subject>_apose<id>/`. MVHumanNet++ preserves named A-pose samples as distinct from numeric frames. Use a fixed manifest with zero-based `--shard k --shards n` to distribute captures. `--limit-per-capture 1` checks the first eligible frame of each listed capture. The output path incorporates dataset, source capture and original frame ID. Workers publish each NPZ by atomic replacement. Use a separate output root when changing the fit configuration.

## Fit and replay

By default SAM evaluates one camera at a time. Use `--view-batch-size 4` to batch the body and hand network passes across up to four cameras from a single frame. Each camera keeps its own intrinsics, crop and single-person wrist-prompt refinement. The final fit uses all accepted cameras together. The output records the requested batch size. GPU batching can change floating-point predictions, particularly for articulated extremities. Set `--view-batch-min-cameras 47 --view-batch-size 4` to use four crops per pass only on timestamps with at least 47 calibrated cameras. The smaller rigs use one crop per pass. Every usable camera still contributes to the same framewise objective.

Use `--cache-hand-layout` to reuse the released rig's hand channel indices during geometric fitting. The PCA coefficients, angle conversions and all 200 optimizer steps are the same. This option also applies during camera-to-world initialization. The input SAM estimator uses its original hand inference code in both modes. New NPZs record the choice in `cached_hand_layout`.

Use `--frame-batch-size 4` to evaluate the MHR rig for up to four timestamps together during optimization. The default is one. By default, SAM inference runs separately at each timestamp. Camera consensus is always framewise. Each frame owns its pose, hands, shape, skeletal scales and Adam moments. The optimizer sums the independently normalized per-frame reprojection losses. The batch can contain different camera counts and named A-pose frames. Each NPZ records the actual `frame_batch_size`. The fitter retries individual frames if a batch fails and publishes completed fits atomically.

The camera-to-world initialization composes the dataset rotation with the MHR root rotation in the rig's coordinate basis. MHR applies the extrinsic XYZ angles as `Rz(yaw) @ Ry(pitch) @ Rx(roll)`. Translation aligns the joint centroids. The fitter verifies every transformed joint against its rigidly transformed camera-space counterpart. Residuals above 0.05 mm trigger the numerical initializer, which must reproduce the joints within 2 mm. Visibility weighting and consensus initialization follow the pinned NVIDIA solver. Adam runs 200 updates with a learning rate of 0.003 on the robust multiview 2D joint reprojection objective. Each frame has its own identity and optimizer state. The output includes the per-view mean pixel errors before and after fitting. They measure agreement with the input SAM detections.

During optimization, the adapter switches the ZYX pitch calculation to `atan2(-R20, norm([R00, R10]))` within eight machine epsilons of a pole. This keeps the gradient finite when FP32 rounds the sine of pitch to ±1. At exact gimbal lock it uses an equivalent rotation with roll zero. Rerun `prepare_fitter.py` to update an existing adapter.

Use `--view-batch-size 4 --view-batch-min-cameras 47 --view-batch-masked-camera-count 16` to also batch fully masked 16-camera timestamps. On 12 DNA-Rendering frames from four takes, fitting time on a shared B200 averaged 22.91 seconds with single-camera passes and 15.29 seconds with four-camera passes. All 16 cameras contributed in both cases. Mean bidirectional distance to the official SMPL-X surfaces was 15.203 and 15.195 mm, respectively. Mean silhouette IoU across 192 camera-frame pairs was 0.81087 and 0.81095. These measurements cover masked 16-camera rigs.

Use `--cuda-graph-solver` with the released TorchScript MHR rig on CUDA to accelerate the 200-step optimizer. Each solver batch captures the forward and backward pass of the multiview reprojection loss and runs Adam with fresh parameters and moments. Timestamps may have different numbers of cameras. The capture uses the rig's fixed pose-corrective weights in dense form, creates its rotation workspace on the GPU and reuses hand and body channel indices. SAM inference, visibility, final packing and replay still use the original model. Each saved frame from this path has `cuda_graph_solver=True`. `cached_hand_layout` continues to describe the fitting layer used during initialization and final checks.

With fixed SAM observations on a B200, five solver comparisons included batches of one, two and four timestamps with 4–60 cameras. The median optimizer speedup was 4.97× including graph setup. The largest vertex difference after 200 updates was below 0.015 mm. End-to-end time also includes image loading and SAM inference.

A second comparison repeated the complete fit from the original images on four frames from one take per dataset. The table reports elapsed seconds per frame on a shared B200. Mask IoU compares each fitted mesh with the captured silhouette in every camera.

| Dataset | Cameras per frame | Original seconds | CUDA graph seconds | Original mean IoU | CUDA graph mean IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4D-DRESS | 4 | 8.95 | 6.82 | 0.69968 | 0.69971 |
| MVHumanNet++ | 16 | 12.82 | 11.42 | 0.85426 | 0.85426 |
| DNA-Rendering | 16 | 21.63 | 14.43 | 0.75072 | 0.75073 |

Across these 12 frames, the largest change in a frame's mean silhouette IoU was 0.00010. The largest mean displacement between corresponding meshes was 0.213 mm, and the largest displacement of an individual vertex was 3.01 mm or less. The end-to-end test covered fully masked camera rigs.

| NPZ field | Shape | Meaning |
| --- | --- | --- |
| `mhr_model_params`, `full_model_params` | 204 each | Native pose vector with its first six root entries zeroed, and the fitted vector with root |
| `shape`, `scale`, `hand`, `body` | 45, 28, 108, 133 | Per-frame SAM/MHR coefficients |
| `world_rot`, `world_trans` | 3×3, 3 | Root-free OpenCV-oriented mesh to dataset world, in metres |
| `camera_ids`, `K`, `world_to_camera` | V, V×3×3, V×4×4 | Ordered fitting cameras, rectified intrinsics and dataset extrinsics |
| `available_camera_ids`, `selected_camera_ids`, `camera_limit` | lists, scalar | Source cameras, cameras requested for fitting, and configured limit (0 means all). Earlier records used all available cameras. |
| `available_world_to_camera` | A×3×4 | Source extrinsics in available-camera order when a fit uses a capped subset. |
| `cam_rot`, `pred_cam_t` | V×3×3, V×3 | Root-free mesh to each camera, in metres |
| `factorized_vertex_max_m` | scalar | Maximum vertex replay error against the full fitted rig |

The MHR layer returns centimetres. To reproduce the world-space mesh, evaluate the MHR rig using the root-free parameters, shape and 72 zeros for expression, convert to metres, flip the Y and Z axes, then apply `world_rot` and `world_trans`. Every saved frame passes a maximum replay-error threshold of 0.1 mm.

### Fitting with a camera budget

Pass `--max-cameras 8 --view-batch-size 8 --frame-batch-size 8 --cuda-graph-solver` for an eight-camera fit. Each timestamp retains its own pose, shape and Adam state. A four-camera capture uses all four observations. The optional camera limit defaults to using every camera. A resumed capped export reuses existing all-camera fits. Returning to the full-view setting refits capped timestamps; use a separate output directory to keep both versions.

The selection uses the calibrated camera centers at each timestamp, projects them onto the rig's two principal axes, and assigns distinct cameras to equally spaced azimuths by minimum total wrapped angular distance. The first target azimuth is the lowest-ID camera's direction. This scheme was tested on surround rigs. A limited-arc or nearly collinear camera array merits separate evaluation. The NPZ stores the ordered fitting cameras, the complete physical camera inventory and the extrinsics required to reconstruct ARG poses for omitted views.

The comparison below used eight timestamps in one take per dataset on shared B200s. The optimizer ran 200 steps in each fit. Time covers input preparation, SAM inference, refinement and packing. IoU compares the projected body surface with the photographed foreground. On the 16-camera rigs, both fits were scored on the same eight cameras omitted from the smaller fit.

| Dataset | Fitting cameras | Seconds/frame, previous → optimized | Mean silhouette IoU, previous → optimized |
| --- | --- | ---: | ---: |
| 4D-DRESS | 4 → 4 | 7.42 → 3.25 | 0.7123 → 0.7122 |
| MVHumanNet++ | 16 → 8 | 11.09 → 5.31 | 0.8512 → 0.8509 |
| DNA-Rendering | 16 → 8 | 15.60 → 7.25 | 0.7555 → 0.7641 |

On the eight MVHumanNet++ timestamps, the mean bidirectional surface distance to the provided SMPL-X mesh in world coordinates was 15.91 mm with 16 cameras and 15.93 mm with eight.

On a separate 60-camera DNA frame, mean silhouette IoU on four omitted cameras was 0.7750 with all 60, 0.7581 with eight, and 0.7605 with twelve. The eight- and twelve-camera meshes differed from the full-view mesh by 17.8 and 10.4 mm, respectively, on average across corresponding vertices. For four maskless frames on a 47-camera DNA rig, the eight-view mesh differed by 8.6–11.6 mm on average per frame. These mesh differences compare fitted poses; calibrated foreground masks or source scans provide separate accuracy measurements.

### Batching SAM keypoint refinement

Use `--sam-crop-batch-size 32` together with `--frame-batch-size 8` to combine SAM image crops from multiple timestamps of the same capture. This applies when at least two timestamps satisfy the view-batching policy, have masks on every selected camera, and use a smaller per-frame camera batch. Each prediction returns to its original timestamp and calibrated camera before multiview fitting. Mixed or unmasked timestamps use the existing per-frame crop selection. A packed result records `sam_crop_batch_limit` and the actual `sam_crop_batch_sizes` in saved camera order. Partially filled final batches are supported.

For fully masked cross-timestamp batches, `--view-read-workers 4` reads and decodes camera images on four CPU threads ahead of SAM inference. Views are consumed in their original order, including after empty masks are discarded. The default is one reader. `--cache-rectification` reuses up to eight OpenCV remap pairs per source capture, keyed by calibrated camera and image dimensions. This also helps DNA captures with detector-derived boxes. RGB uses linear interpolation and masks use nearest-neighbor interpolation in both modes. Peak host memory includes the read window and the retained distortion maps. The same GPU runs SAM and all 200 fitting updates.

On eight fixed timestamps per take, mean full-fit time per frame with serial input versus four readers and cached rectification was 2.42 versus 2.34 seconds on DRESS `00122_outer_12`, 4.13 versus 3.73 on DNA `0738_03`, and 3.05 versus 2.49 and 2.68 versus 2.50 on MVHumanNet++ `104031` and `103028`. Each configuration ran twice after warmup on a shared B200, with the same cameras, solver and SAM crop batch of 32. Timing includes inference and fitting through final parameter packing. It excludes file writes. In a separate check of 160 inputs, the parallel reader produced identical pixel, box and camera-matrix bytes.

With multiple cameras per SAM pass, `--group-keypoint-prompts` also batches the body decoder's wrist and elbow refinement. The released single-camera routine selects the valid keypoints for each view. Cameras with equal prompt lengths share one decoder call. Each camera keeps its own keypoint IDs, image embedding, intrinsics, previous pose, and shape. The original routine then reruns its wrist gate with the cached body and hand predictions and completes inverse kinematics. A changed gate triggers a single-camera refinement for that observation. A camera with zero valid prompts bypasses the refinement. The saved `group_keypoint_prompts` field records whether the option was enabled. Earlier records used single-camera refinement.

In a paired benchmark on four timestamps per take, mean camera-preparation time fell by 25% on 4D-DRESS, 21% on MVHumanNet++ and 19% on DNA-Rendering. Final mean silhouette IoU differed by less than 0.00002 on each take. The test used all four DRESS cameras, eight of sixteen cameras for the other datasets, and 200 optimizer updates. Both methods used the same cameras. The MVHumanNet++ and DNA silhouette comparisons used the eight omitted cameras. These timings exclude the final optimizer and disk write.

For RGB-only frames, `--rgb-seed-batch-size 4 --view-read-workers 4` decodes camera images in parallel and groups up to four same-size images per YOLO invocation. The fitter still accepts the first four successful detections in the original camera order. It uses their fitted body to project prompts into the remaining cameras at the same timestamp. Mixed-size images retain individual detector preprocessing. Omitting the seed batch option keeps unmasked reads and detections serial.

### Supply poses to ARG-Avatar

`FramewiseFitStore(fit_root).path(relative_frame_path)` resolves the verified pose variant for a capture using `_provenance/preferred-captures.json`. The reader takes a snapshot at construction. Captures without a selection use their original NPZ. To replay an original benchmark, use `FramewiseFitStore(fit_root, use_preferred=False)`. Explicit absolute paths open the specified file.

Use `store.verified_frames()` when choosing fitting cameras or held-out cameras from the verified frame list. It yields each logical frame path with the camera IDs used by the pose returned by `store.path(row["path"])`. For a take upgraded from eight cameras to sixteen, all sixteen appear in `camera_ids`. The original on-disk audit index describes the original fit. Use `store.capture_path(capture)` to open the matching per-capture directory.

A restored DNA take can finish verification between corpus audits. Its entry in `_provenance/cold-dna/additions.json` contains a `verified_index` path. Pass that path to `store.verified_frames(entry["verified_index"])` to open its verified frames immediately. Each NPZ lists all calibrated cameras in `available_camera_ids`.

For an independent camera holdout, sample `row.get("intentionally_unselected_camera_ids", [])`. `unused_camera_ids` also includes any requested camera that supplied no usable observation.

`camera_pose` returns the fitted geometry as CPU tensors for one physical camera ID. It works with both early and current frame records. In capped exports it also reconstructs an omitted camera’s pose from the saved world pose and source extrinsic. ARG's dataset reader recognizes a factorized pose when both `cam_rot` and `cam_trans` exist. Its renderer adds `cam_trans` to `pred_cam_t`. Our latter field already contains the full camera-space translation, so the adapter supplies a zero residual and the neutral 72-channel expression used during fitting.

```python
import numpy as np
from scripts.mhr.arg_pose import camera_pose

with np.load(frame_path, allow_pickle=False) as fit:
    pose = camera_pose(fit, camera_id)

# In ARG's standard raw per-view cache, keep the image crop and SAM observations.
raw_camera_record.update(pose)

# Or fill one slot of the input_pose_dic allocated by ARG's build_subject_batch.
for key, value in pose.items():
    batch["input_pose_dic"][key][batch_index, view_index] = value
```

The frame NPZ stores the shared fit once across cameras. The stock `sam3db.pth` loader also reads per-image preprocessing tensors and SAM observations from the raw camera record. Supply those from the corresponding source image when using that loader.

## Independent replay

`check_replay.py` reopens saved fits with the released TorchScript MHR rig on CPU. It reconstructs all vertices both ways, checks the captured and stored cameras, and writes silhouette overlays and per-camera CSV measurements. Withheld camera IDs can be requested using `--cameras`. IoU compares a body rig with the dressed foreground at a maximum image dimension of 960 pixels. Cameras without a captured matte retain the replay measurements and an empty IoU field.

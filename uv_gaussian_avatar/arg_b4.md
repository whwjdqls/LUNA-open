# Single-photo Wan diffusion supervised by multiview ARG-Avatar UV maps

The reference experiment is the [full Wan B4 Euler run](https://wandb.ai/jungbinc-upenn/luna-identity/runs/83ce987ceaf8). At update 6,000 its single-outfit first-pose PSNR was 17.2448006 dB. The full 666-outfit PSNR at the same update was 17.3847562 dB.

## Inputs and targets

Wan receives one face-valid reference photo through the original front-camera selector, white padded to 512² and encoded by the frozen Wan VAE. The canonical target is the released, frozen ARG-Avatar prediction for the same outfit using 12 calibrated cameras at one synchronized timestamp and the saved multiview MHR fit. An outfit's teacher timestamp is fixed. The student's training photos, target poses, and target views are sampled by the B4 protocol on each update. The teacher is needed for cache generation only.

The exact B4 MVHumanNet++ splits contain 5,992 training outfits and 666 validation outfits. Both are partitions of the source dataset's official train directory. The official 400-outfit test set is separate. All maps use ARG's released MHR LOD1 layout and canonical anchor order. Each of the 569,633 valid texels stores a 3D offset in meters, a hemisphere-normalized quaternion, three natural-log physical scales, and 12 degree-one SH coefficients. Opacity is fixed at the teacher's value of one. The student patchifies the 12 charts into 2,395 nonempty 16×16 patches. No SMPL-X transfer is used.

## Training

At every update draw four distinct outfits. A single GPU processes all four in sequence, two GPUs process two outfits each, and four GPUs process one outfit each. The sampler and the per-outfit noise seeds depend on the global batch position. Sample an independent integer timestep uniformly from 1 through 1,000 for each outfit. Set sigma to timestep / 1,000 and form the noisy map as (1 − sigma) times the clean map plus sigma times fresh standard Gaussian noise. Convert offsets to units of 3 cm, center quaternion at identity, center log scales at the logarithm of 2 mm and use the original SH units. All transforms are fixed, reversible and independent of the evaluation data.

Wan input per GPU has 256 image tokens and 2,395 UV tokens. Each UV patch carries 16 × 16 × 22 = 5,632 input values. Wan uses its pretrained image patch embedding, global/local UV and chart embeddings, explicit heterogeneous RoPE and image timestep zero. All transformer parameters are trainable. Wan outputs 259 channels per UV patch. The first 256 feed the fresh shared island CNN. The other three provide coarse canonical offsets that are averaged on the original MHR mesh with barycentric weights and interpolated back to texels. The CNN provides a fine offset residual, Gaussian rotation, log scales and SH color. The original B4 coarse and fine ranges are 13.5 cm and 1.5 cm per axis. The experiment has 5,016,754,435 trainable Wan and projection parameters and 2,591,446 CNN parameters.

Supervise the prediction of the clean map with weight-one MSE on the 22 normalized channels at valid texels. Animate the predicted map with the saved factorized MHR fit for each target pose. Use the same four training poses and four calibrated cameras per pose, GT crops at 848 × 512, and the original B4 rendering objective (0.8 masked RGB L1, 1.0 VGG LPIPS, 0.2 one-minus-SSIM, 0.5 alpha L1). Evaluate degree-one SH in the root-factored ARG camera coordinates and splat with the original B4 gsplat backend. Only the multiview teacher performs image-based multiview fusion. The student uses MHR fits for animation and evaluation. Gradients from all four poses accumulate on the physical Gaussian map, then combine with the UV loss in a single backward pass through the CNN and Wan. Divide the local gradient sum by the number of outfits per rank and average across ranks before one optimizer update.

Inference begins with pure Gaussian noise and uses 50 uniform Euler steps. Given clean prediction x and current state z with k steps remaining, the update is z + (x − z)/k. The final step returns x. The training schedule uses one sampled noise level and one forward/backward per outfit. The production budget is 20,000 optimizer updates, including the original 3,000-step warmup to 4e−5 and cosine decay. AdamW, BF16 autocast, the FP32 optimizer and global gradient clip of 0.1 follow B4. Full checkpoints rotate every 100 updates. Data export can overlap training. The trainer waits for its exact scheduled outfit if necessary.

## Validation and reproduction

Validation uses the exact B4 reference photos, poses, cameras 2/6/10/14, crop, metrics, and noise seeds. The first-pose four-camera score for outfit 100850 is reported under validation/psnr. The four gallery outfits appear after the first update and at 500-update intervals. Full evaluations use all 666 outfits and 7,992 views every 1,000 updates, with equal outfit weighting and metrics under validation/1ref. Changes to the body rig are part of this comparison.

The four PARCC allocation wrappers and logs for this run are under
`/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-b4-uv-20261207-v1`.
The dense target maps, topology and retained model checkpoints are under
`/ceph/projects/lingjie6/impossible/jungbinc/experiments/arg-b4-uv-20261207-v1`.
Generate targets via `uv_gaussian_avatar.export_arg_uv --capture-protocol ...` in the pinned ARG environment. Export the exact MHR correspondence once via `uv_gaussian_avatar.export_arg_topology`; the exporter checks it reconstructs all teacher anchors.

For single-GPU training, use the entry point below with WORLD_SIZE=1 and RANK=0. For two or four GPUs, run it on each rank with a shared distributed rendezvous. Start a separate output and checkpoint directory when changing the world size.

```bash
bash scripts/train_arg_b4_parcc.sh --cache "$arg_cache" --output "$arg_run" \
    --checkpoint-root "$arg_checkpoints" --inference-steps 50
```

Run the W&B publisher alongside the trainer with `scripts/watch_uv_render_diffusion_wandb.py --output "$arg_run" --config configs/lunav2_identity.yaml`. The publisher distinguishes this experiment by the model configuration. To verify the renderer and both parameter groups on one GPU, pass `--smoke-outfit 100831 --stop-after 1` with separate output and checkpoint directories.

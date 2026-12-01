# End-to-end UV diffusion through rendering

A single reference portrait conditions a pretrained Wan2.2 TI2V-5B transformer. The supervised prediction is a set of posed multiview renders. A fresh native-island Gaussian decoder and the full diffusion transformer learn together. This applies DRaFT’s full sampling-trajectory differentiation to paired reconstruction. The objective and the output representation are specific to this experiment. [DRaFT](https://arxiv.org/abs/2309.17400)

## Model and sampling

| Stage | Per-outfit shape | Operation |
|---|---|---|
| Conditioning | RGB 3 × 1024 × 768 → VAE 48 × 1 × 32 × 32 | Use the established reference selector, white padding and 512² resize. Encode once with the frozen Wan VAE. |
| Initial state | 1,253 × 259 | Draw independent FP32 standard normal values for every outfit and update. |
| Transformer input | (256 + 1,253) × 3,072 | Reuse the Wan image patch embedding, native UV input projections, 2D global/local UV embedding, island IDs, image cross-attention and heterogeneous Wan RoPE from UV flow. |
| Each velocity | 1,253 × 259 | The same 30 Wan blocks and output projections run at every step. Image timestep is zero. UV timesteps for four steps are 1000, 750, 500 and 250. |
| Final UV state | 1,253 × (256 + 3) | Use the first 256 channels directly as island CNN features. The three remaining channels are canonical coarse-offset preactivations. |
| Decoder | 265,936 Gaussians | Scatter tokens into their own rectangular islands, use the shared 16× upsampling CNN and gather the 14 attributes at valid texels. Mesh aggregation and barycentric interpolation share the coarse offsets across seams. |

For K steps, sigma at evaluation i is 1 − i/K for i from 0 through K−1. Euler subtracts the predicted velocity divided by K from the current state. Only the final state enters the decoder. Wan’s upstream shared configuration sets 1,000 training timesteps and its flow scheduler constructs timesteps as sigma × 1,000. The experiment supplies the desired sigmas directly, with no shift or UniPC solver. Training, validation and replay call the same rollout. [Upstream Wan configuration](https://github.com/Wan-Video/Wan2.2/blob/main/wan/configs/shared_config.py) · [Upstream timestep mapping](https://github.com/Wan-Video/Wan2.2/blob/main/wan/utils/fm_solvers_unipc.py)

The full transformer and UV input/output/position parameters total 5,000,254,723 trainable parameters. The shared CNN adds 2,591,182. Its original residual blocks use the native initialization, with normal standard deviation 0.002 and zero bias on the last convolution. The coarse displacement uses 0.135 × tanh(token), and the pixel residual uses 0.015 × tanh(pixel), in meters per axis. The last three state channels already supply the coarse preactivations in the 259-channel representation. Consequently, random initial features can produce coarse displacement even with a freshly initialized CNN. Quaternions retain the identity bias, scales retain the surface-derived log prior and bounds, opacity logits retain the +1.1 bias, and RGB uses sigmoid. [Gaussian activation](canonical_geometry.py) · [Native decoder and Wan network](uv_flow.py)

## Objective and memory

Each update averages four outfits per GPU by default. The existing training protocol selects one reference and four target poses × four target cameras per outfit. SMPL-X shape, motion, and calibrated cameras enter animation and rendering. Render resolution is 848 × 512. The only objective is

    0.8 × masked RGB L1 + VGG LPIPS + 0.2 × (1 − SSIM) + 0.5 × alpha L1

RGB L1 uses the GT mask and the existing full-canvas denominator. Target captures supply both colour and silhouette supervision. The previous UV flow mode also needed cached teacher UVs, training-channel statistics, a frozen exported decoder, a forward-noised latent, a velocity MSE and a 50-step inference sampler. The new mode needs the released Wan weights, the dataset/protocol assets, the anatomical assets and the existing perceptual metric weights. The UV coordinates, Gaussian priors and Wan image-latent preprocessing are geometric/model inputs. [Existing UV flow experiment](uv_flow.md)

The trainer evaluates one complete trajectory per outfit. It checkpoints every Wan block and the outer velocity calls using non-reentrant PyTorch checkpointing. The small Euler states stay connected. Rendering groups the four cameras of each pose. Each pose backpropagates its share of the loss to temporary leaves holding the final Gaussian fields. One vector–Jacobian product carries their summed gradients through the decoder, the final UV tensor and every Euler call. This realizes the multiview gradient with one active pose graph at a time. Joint DDP accumulation synchronizes the transformer and decoder on the final outfit. Both participate in the same global gradient clip and FP32 AdamW update. [Rollout and staged backward](render_diffusion.py) · [Trainer](train_render_diffusion.py)

Production uses BF16 Wan/CNN mixed precision with FP32 master parameters, AdamW moments and UV states. Defaults match the UV experiment’s 20,000 updates, peak LR 4e−5, 3,000 warmup updates, cosine schedule, weight decay 0.0005, betas (0.9, 0.95) and joint gradient norm clip 0.1.

## PARCC commands

From the checkout, assuming an existing one-B200 allocation and writable Ceph checkpoint storage, set the allocation and fresh run name:

```bash
allocation=11422889                  # replace with your active B200 allocation
uv_root=/vast/projects/lingjie6/impossible/jungbinc/outputs
uv_ckpt=/ceph/projects/lingjie6/impossible/jungbinc/checkpoint-storage
uv_job=(srun --jobid="$allocation" --overlap --exact -A lingjie6-impossible -p dgx-b200 -q dgx
        -N1 -n1 -c28 --gres=gpu:1 --mem=224G --gpu-bind=none)

run_uv() {
    local command
    printf -v command '%q ' bash "$PWD/scripts/train_uv_render_diffusion_parcc.sh" "$@"
    "${uv_job[@]}" sg lingjie6ImpossibleCeph -c "$command"
}

run_uv --steps 4 --batch 4 --output "$uv_root/uv-render-euler4" --checkpoint-root "$uv_ckpt/uv-render-euler4"
```

For the one-step baseline, run the same command with `--steps 1` and new output and checkpoint directories. Steps 2 and 8 are also supported. Repeating a training command restores both trainable modules and the optimizer from its own checkpoint. Steps and training batch/geometry contracts are validated on resume. A joint checkpoint occupies approximately 60.0 GB, and storage should allow two retained files plus an in-progress temporary file during rotation. The launcher also accepts standard torchrun rank variables from a distributed launch.

```bash
# Short diagnostic with fresh training noise and fixed real supervision, one outfit per GPU.
run_uv --steps 4 --batch 1 --overfit --verify --stop-after 4 \
    --output "$uv_root/uv-render-smoke" --checkpoint-root "$uv_ckpt/uv-render-smoke"
# Restart the process, restore step 4 and continue to step 32.
run_uv --steps 4 --batch 1 --overfit --verify --stop-after 32 \
    --output "$uv_root/uv-render-smoke" --checkpoint-root "$uv_ckpt/uv-render-smoke"
# Standalone evaluation uses the same Euler step count as the saved run.
run_uv --steps 4 --evaluate full --output "$uv_root/uv-render-euler4"
```

The overfit diagnostic uses the production peak LR immediately and fixes only the sampled outfit/reference/targets. Its before/after measurement renders the same 16 captured targets with evaluation noise seed 331. Every actual training update still receives new Gaussian noise. The normal training command retains warmup and resamples the outfits and observations.

## Reading the outputs

- Each rank writes `rank-N/training.jsonl` with all four unweighted component losses, their weighted sum, both parameter-group gradient norms before clipping, LR and noise seeds. UV mean and population standard deviation are reported at every state, including both endpoints. Timing covers conditioning and rollout/decoding, loading and rendering/pose backward, and the final decoder/trajectory backward. Update time also includes sampling, clipping and the optimizer. Allocated and reserved GPU peaks are in GiB. Diagnostic replays add overhead on verification steps.
- `--verify` records activation gradients at every Euler state and velocity, sampled weight changes in the first Wan self-attention and CNN output layer, and maximum train/eval replay differences. Local validation artifacts include the reference, generated UV RGB, four targets and matching renders for the original four fixed gallery outfits, at seeds 331 and 332.
- Validation uses the existing three poses, cameras 2/6/10/14, full-crop RGB L1, PSNR, SSIM, AlexNet LPIPS and mask IoU. Primary scalars use seed 331 with equal outfit weight. Preview covers four outfits. The full command covers 666 outfits and 7,992 views for primary metrics. The second seed is a qualitative comparison and is excluded from that average.
- CPU tests compare Euler gradients with an independent direct unroll, verify two-rank Gloo accumulation and exact optimizer continuation, and cover 1/2/4/8 steps. The opt-in GPU test compares the streamed gradient with a single real 16-view loss for both all CNN weights and the UV tensor. Use the cluster Python under `scripts/parcc_env.sh` with `PYTHONPATH="$PWD:$PWD/src"`. Set `LUNA_UV_RENDER_ADJOINT=1` to enable the capture integration test. [Tests](../tests/test_uv_render_diffusion.py) · [Real rendering gradient check](../tests/test_uv_render_adjoint.py)

## Live W&B reporting

The matched production runs use `--initial-preview --full-validation-every 1000`. They publish the four-outfit gallery at step 1 and every 500 updates. At multiples of 1,000 the trainer evaluates all 666 outfits and includes the same fixed gallery. Both runs target 20,000 updates.

Start the publisher alongside each trainer with the same output directory:

```bash
"$LUNA_PYTHON" scripts/watch_uv_render_diffusion_wandb.py \
    --output "$uv_root/uv-render-euler4" --config configs/lunav2_identity.yaml
```

The publisher tails the rank-zero journal, validates the original fixed outfit IDs, and writes to the private `jungbinc-upenn/luna-identity` project. Run IDs are stable across restarts. The training launcher for this pair writes `trainer-exit.json` with the process exit code for publisher shutdown. `validation/examples` and `validation/examples_seed332` are seed-specific four-outfit galleries. Use `validation/fixed4/*` for four-outfit means, `validation/1ref/*` scalar curves for full-split means, and `validation/*` scalar curves for the historical four-view subject 100850 comparison. All use the optimizer update as the horizontal axis.

## B200 verification, 2026-12-01

The 29-test suite passed, including Gloo gradient synchronization, CPU optimizer continuation, historical UV regression tests and the opt-in full-density GPU rendering check. On training outfit 102000, all 16 real targets contributed to the staged versus direct backward comparison. With identical Gaussian fields, relative L2 gradient discrepancies were 0.000196 for the 2,591,182 CNN parameters together and 0.000052 for the UV state. Reapplying an identical Gaussian cotangent gave 0 and 0.00000026 respectively. An earlier comparison regenerated the canonical fields for its second rendering and saw 1.25% UV-gradient disagreement. The final check holds the fields fixed to isolate the backward calculation.

Three independent properties were checked with the real Wan and Gaussian decoder:

- In the first four-step optimization update, the four velocity gradient norms were all approximately 0.00330. The initial noise and every subsequent Euler state had finite, nonzero gradients. Both a pretrained Wan attention weight and a CNN output weight changed. The maximum absolute train/eval difference over all states and activated Gaussian fields was below 1.4e−7 across the audited four-step updates.
- The one-outfit fit used 16 real views and fresh noise per update. On a fixed evaluation noise draw, the objective moved from 0.557782 before training to 0.475452 after four updates and 0.469105 after 32. A new process restored the step-4 decoder, transformer and AdamW state and reproduced the 0.475452 loss before taking step 5.
- The matched production-sampling smoke runs each completed two optimizer updates, with four outfits and 64 target renders per update. The table records the second update on one B200. Its elapsed time includes data loading. These are capacity checks with two updates, so sustained training throughput remains unmeasured.

| Euler steps | Peak allocated | Peak reserved | Forward | Render and pose backward | Decoder and trajectory backward | Total update |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 87.9 GiB | 95.6 GiB | 0.31 s | 7.27 s | 0.88 s | 9.81 s |
| 4 | 106.6 GiB | 113.2 GiB | 1.00 s | 5.89 s | 3.59 s | 12.39 s |

The short fit establishes that rendering supervision can optimize the complete trajectory. Its fixed-noise improvement slows after the first four updates. On the four held-out gallery outfits at step 32, seed 331 gave PSNR 10.53 dB, SSIM 0.732, AlexNet LPIPS 0.392 and silhouette IoU 0.563. The outfit 100870 render still has a largely gray surface and irregular silhouette. Generalization to unseen identities, usage of different seeds, and the effect of more denoising steps require matched training budgets.

On PARCC, logs and paired seed galleries are under `$LUNA_WORK/outputs/uv-euler-render-smoke-20261201-v1`. The overfit run uses the root directory; the two production-sampling checks use `batch4-1step` and `batch4-4step`. Fresh standalone evaluations restored both step 4 and step 32. Across all four outfits, two seeds and 12 views each, the largest per-view metric difference from the in-process validation was 8.2e−6. The final paired panels are under `replay-step32/validation/000032`. The suite output is `suite-final.log`, and the real rendering gradient measurements are in `real-adjoint-2.log`.

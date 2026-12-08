# Synchronized multi-camera ARG-Avatar fine-tuning

This trainer initializes from the released ARGAvatar-Final checkpoint at upstream commit
`19a6583b262ca6238b8926742b4393748a523468`. It uses the release's image preprocessing,
avatar training parameter selection, two-phase forward and raw-camera renderer. The
frozen SAM 3D Body backbone supplies image features. The saved multiview MHR fit
supplies shape, pose and camera transforms.

## Sampling

An example chooses a capture and one timestamp from the verified camera index.
It selects distinct cameras with captured foreground masks at that timestamp.
Two cameras are withheld for rendering supervision on a wide rig.
`--reference-counts 6 8 10 12` cycles through those four reference widths
independently for DNA-Rendering and MVHumanNet++. A 4D-DRESS frame supplies
three references and one held-out camera. Without `--reference-counts` the
sampler uses up to `--max-refs` remaining cameras. All reference and target
views use the same frame fit. Some held-out cameras contributed to that
precomputed fit.

DNA-Rendering and 4D-DRESS use a deterministic identity split. MVHumanNet++
uses its official train/test split, with the test side used for validation.
Training cycles through DNA, MVHumanNet++, DNA, MVHumanNet++ and 4D-DRESS.
Validation fixes identity, timestamp, and target camera IDs. The 6-, 8-,
10-, and 12-view variants use nested prefixes of the same reference order,
so each count is compared against identical held-out targets.

## Optimization

The reconstruction loss on the held-out images combines masked RGB L1
(0.8), masked VGG LPIPS (1.0), one minus masked SSIM (0.2), and alpha L1 (0.5).
The avatar forward uses BF16 autocast. Rendering, image losses and AdamW run
in FP32. AdamW uses weight decay `1e-4`, global gradient clipping at 1.0,
a 50-step warmup to `1e-5`, and cosine decay to one tenth of the peak rate.
The four coefficients match the published photometric loss. The paper
specifies SmoothL1 with a transition of 0.05 for both the background-composited
RGB error and alpha error. This trainer uses a foreground-normalized
absolute RGB error and an absolute alpha error. It supervises the final
posed render. The published objective also includes face crops, canonical
rendering, intermediate token renders, and geometry regularization.
[ARG-Avatar Appendix D](https://arxiv.org/pdf/2611.22207v1#page=15)

Logs include the source capture, exact timestamp, camera IDs, losses, gradient
norm, peak GPU memory and step time. Validation saves reference contact sheets
and ground-truth/prediction pairs. Checkpoints save the trainable state, its
buffers, AdamW state and RNG state. Restart with the original release checkpoint
configured and pass `--resume` to restore the fine-tuned state.

## Cluster entry point

Invoke the trainer from the ARG-Avatar checkout with its validated environment
and LUNA-open's `scripts/mhr` on `PYTHONPATH`. Pass the SQLite file named by the
MHR final release manifest to `--database`. For the current PARCC experiment,
the launcher selects that release automatically.

```bash
bash /vast/projects/lingjie6/impossible/jungbinc/outputs/arg-synchronized-finetune-20261207-v1/run.sh \
  --output /path/to/separate-output --steps 2000 --reference-counts 6 8 10 12 --held-out 2
```

Keep the planned step count fixed when resuming so the cosine schedule is
reproduced.

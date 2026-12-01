# Single-image diffusion over native UV Gaussian features

A reference portrait conditions a rectified-flow model over **1,253 native SMPL-X UV patches**. Sampling produces one canonical avatar with **265,936 Gaussians**. Target pose, subject shape, and camera calibration enter the rendering pipeline. A generated identity can be reused for new poses and views. [Architecture diagram and checkpoint notes in Notion](https://app.notion.com/p/binne/Diffusion-identity-encoder-429d2a44f44b80ec8327de97a959b895)

The separate [end-to-end rendering experiment](render_diffusion.md) jointly trains the full transformer and a fresh Gaussian decoder through a four-step Euler trajectory.

## Full Wan architecture

| Stage | Shape per outfit | Operation |
|---|---|---|
| Reference | `3 × 1024 × 768` | White-pad the body crop to a square, antialias-resize to 512² and scale to [−1,1]. |
| Frozen Wan2.2 VAE | `48 × 1 × 32 × 32` | Encode one frame using the normalized posterior mean. |
| Image tokens | `256 × 3072` | A trainable 1×2×2 patch embedding produces a 16×16 grid at timestep zero. |
| Noisy UV state | `1253 × 259 → 1253 × 3072` | Reuse the flattened Wan patch kernel for the first 192 channels and add a new bias-free projection of the other 67. Add a learned island embedding and a projection of global and island-local UV coordinates. |
| Wan transformer | `1509 × 3072` | The 256 image tokens and 1,253 UV tokens attend jointly through 30 blocks, with 24 heads of width 128 and an FFN width of 14,336. Each block also cross-attends to 256 image tokens projected through Wan’s text-conditioning MLP after zero-padding to width 4,096. |
| UV velocity | `1253 × 259` | Keep the UV positions. Wan’s timestep-modulated head emits 192 channels. A second linear layer reads the normalized hidden states for the final 67. |
| Canonical avatar | `265936 × 14` dense CNN outputs plus a coarse offset field | Undo normalization, decode per island, combine geometry, then animate and splat Gaussians to RGB and alpha. |

The UV inputs are noisy features. Independently learned patch queries were used in the earlier one-pass teacher. Self-attention rotates image Q/K at `(0,row,col)` and UV Q/K at `(1,15(1−v),15u)`. UV timesteps vary with the noise level. Learned island IDs distinguish charts that overlap in global UV space. The baseline uses 2D UV coordinates. [Flow network](uv_flow.py) · [Wan rotary positions](wan_rope.py)

| Run | Trainable parameters | Conditioning |
|---|---:|---|
| [Full Wan, batch 4](https://wandb.ai/jungbinc-upenn/luna-identity/runs/71c896d3678f) | 5,000,254,723 | 4,999,787,712 pretrained Wan transformer parameters plus 467,011 added UV parameters. The image VAE and the Gaussian CNN are frozen. |
| [Wan LoRA, batch 4](https://wandb.ai/jungbinc-upenn/luna-identity/runs/fb4ab7e043ea) | 20,619,331 | Rank-8 adapters on self- and cross-attention Q/K/V/O and both FFN projections, plus the same UV additions. |
| [Scratch, batch 4](https://wandb.ai/jungbinc-upenn/luna-identity/runs/d0ef87ce431d) | 344,218,883 | A new 20-block, width-1,024 transformer with 16 heads and width-4,096 FFNs. The UV sequence cross-attends to a frozen LHM-500M DINOv2-L fusion encoder. |

## Where the decoder and training targets came from

Our **earlier one-pass native-island run** trained its CNN jointly with the rest of the avatar model through real multiview rendering losses. The flow cache exporter copied `head.cnn` from its unregularized, coarse-to-fine **step-14,000** checkpoint into `targets/decoder.pt`. All **50 parameter tensors** changed between steps 13,900 and 14,000. All 50 tensors in the export exactly match step 14,000, totaling **2,591,182 parameters**. Freezing this particular decoder gives the three flow runs a common feature-to-Gaussian mapping. Its independent quality and the benefit of joint fine-tuning remain untested. [Teacher training run](https://wandb.ai/jungbinc-upenn/luna-identity/runs/6dcf7151) · [Target export](flow_targets.py) · [Frozen feature codec](uv_flow.py)

Each of the 5,992 training outfits has one deterministic front-view teacher portrait. The teacher’s projected hidden features (256 channels) and coarse offset preactivations (3 channels) are cached as FP16. Channel statistics are computed across **7,507,976 training token rows** in FP64, then stored in FP32. The variance floor is 10⁻⁶. An online training update draws a separate reference portrait of the same outfit.

| Artifact | SHA-256 for the published run |
|---|---|
| Teacher checkpoint | `e216e0524044ccfed7047a64e254866d0bec5c7c9bba9980883b3fd12d075cda` |
| Exported Gaussian CNN | `0cd4de62d32f365e5d43d2e5ef9807256e047f8ae067c22726db570d1bd82453` |
| Channel statistics | `6cbe36e6aaf75a1ec3e63ce8a6b4a41662589120b6b1dabd59b450546e8c21be` |

To verify the decoder export from the original run, the following CPU check compares the checkpoint tensors directly. Set `uv_teacher` and `uv_cache` as in the reproduction section.

```bash
"$LUNA_PYTHON" - "$uv_teacher" "$uv_cache/decoder.pt" <<'PY'
import sys
from pathlib import Path
import torch

teacher, cache = map(Path, sys.argv[1:])
def cnn_at(path):
    weights = torch.load(path, map_location="cpu", mmap=True, weights_only=True)["trainable"]
    return {k.removeprefix("head.cnn."): v for k, v in weights.items() if k.startswith("head.cnn.")}

previous = cnn_at(teacher.with_name("step-013900.pt"))
current = cnn_at(teacher)
export = torch.load(cache, map_location="cpu", weights_only=True)
assert len(current) == 50 and previous.keys() == current.keys() == export.keys()
assert sum(v.numel() for v in current.values()) == 2_591_182
assert all(torch.equal(v.float(), export[k]) for k, v in current.items())
assert all(not torch.equal(v, previous[k]) for k, v in current.items())
PY
```

The 14 charts use a base atlas resolution of 528, with hand/head/body resolutions 264/528/634. Each valid 16×16 patch contributes one token. The decoder scatters the first 256 features into rectangular island grids, fills empty slots with zero, and applies the shared CNN separately to each island. Four residual stages upsample 2× each, with output widths 256, 128, 64, and 32. The 14 output channels encode fine offset (3), rotation (4), log-scale (3), opacity logit (1), and RGB logits (3). The last three token features yield a coarse offset of `0.135 × tanh(x)` metres per axis. Barycentric aggregation over original SMPL-X vertices shares this field across seams. The fine offset adds `0.015 × tanh(x)` metres per axis. SMPL-X carries each combined offset and rotation to the target pose. [Gaussian parameterization and animation](canonical_geometry.md)

## Learning and sampling

One update draws four distinct outfits and one portrait per outfit. For each standardized clean target `x`, sample noise `ε ~ N(0,I)` and an index from Wan’s 1,000-entry shifted schedule (shift 5). The model estimates velocity in **one** denoiser evaluation during training.

```text
noisy UV state  z = (1 − σ)x + σε
velocity target   = ε − x
predicted clean   = z − σ × predicted_velocity
```

The objective is velocity MSE plus **0.8 masked RGB L1 + 1.0 VGG LPIPS + 0.2 (1 − SSIM) + 0.5 alpha L1**. Masked RGB L1 multiplies by the ground-truth mask and averages over the full canvas. Each outfit contributes four poses × four calibrated cameras at 848×512, for 64 rendered views per update. Each outfit has equal weight. Image gradients propagate through the frozen decoder into the predicted clean state. All canonical regularizer weights are zero.

Training uses fused AdamW with FP32 trainable parameters and optimizer moments, BF16 autocast, β=(0.9, 0.95), weight decay 0.0005, gradient clipping at 0.1, 3,000 linear warmup updates to 4×10⁻⁵ and cosine decay to zero at step 20,000. The one-GPU full run **restored both weights and optimizer state** from the two-GPU parent’s step 200 (70 outfits per GPU at that checkpoint). Its first batch-4 update was step 201.

At inference the UV state starts as standard Gaussian noise. Run **50 Wan UniPC evaluations** conditioned on the single photo, step the state through to zero noise, and decode the final state once. The reference has timestep zero throughout. Validation uses seed 331 per outfit. [Training loop](train_uv_flow.py) · [Wan source revision](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff)

## Reproduce on PARCC

Use a GPU job in the prepared LUNA environment, from the repository root. The configuration points to the licensed MVHumanNet++ captures, SMPL-X assets, and saved front-camera and validation reference selections. Scratch additionally requires the official LHM checkout, checkpoint, and dependencies. Choose fresh output and checkpoint roots for a reproduction. The trainer resumes an existing `latest.json` and retains the two newest checkpoints in each variant directory.

```bash
source scripts/parcc_env.sh
export PYTHONPATH="$PWD:$PWD/src"
export HF_HUB_OFFLINE=1
uv_run="$LUNA_WORK/outputs/uv-flow-reproduction"
uv_checkpoints="/ceph/projects/lingjie6/impossible/jungbinc/checkpoint-storage/uv-flow-reproduction"
uv_capture_cfg="$PWD/configs/lunav2_identity.yaml"
uv_teacher="$LUNA_WORK/outputs/wan-native-c2f-noreg-20261125-v1/train-C/checkpoints/step-014000.pt"
uv_cache="$LUNA_WORK/outputs/uv-flow-20261201-v1/targets"
mkdir -p "$uv_run"
cp configs/uv_flow_experiment.json "$uv_run/experiment.json"
uv_common=(
  --config "$uv_capture_cfg" --entity jungbinc-upenn
  --wan-source "$LUNA_WORK/references/Wan2.2-20261028"
  --wan-checkpoint "$LUNA_WORK/assets/wan22-ti2v-5b-20261028"
  --wan-deps "$LUNA_WORK/envs/wan22-20261028/lib/python3.11/site-packages"
  --cuda-extension "$LUNA_WORK/cache/comparison-extensions-lhm-sm100/gsplat_cuda"
  --uv-representation native-islands --uv-patch-size 16 --image-side 16
  --atlas-size 528 --adaptive-body-scale 1.2 --coarse-to-fine
)
```

**Targets.** The existing cache above contains the full train split. To rebuild it, choose a new cache directory and run the following before training. The single-shard command covers every outfit. For four workers, use `--shards 4`, one distinct shard index and output directory per GPU, and compute statistics once all four finish.

```bash
uv_cache="$uv_run/targets"
"$LUNA_PYTHON" -m uv_gaussian_avatar.flow_targets "${uv_common[@]}" \
  --target-cache "$uv_cache" --teacher "$uv_teacher" --shards 1 --shard 0 \
  --output "$uv_run/cache-worker-0"
"$LUNA_PYTHON" - "$uv_cache" "$uv_capture_cfg" <<'PY'
import json
import sys
from pathlib import Path
import yaml
from uv_gaussian_avatar.flow_targets import statistics

cache, config = map(Path, sys.argv[1:])
protocol = Path(yaml.safe_load(config.read_text())["protocol"])
ids = json.loads(protocol.read_text())["splits"]["train"]
assert len(ids) == len(set(ids)) == 5992
statistics(cache, ids)
PY
```

**Training.** To reproduce the full run’s lineage, point to the original parent checkpoint and a separate child checkpoint directory. Omitting the two fork flags starts a fresh full-Wan trajectory when the output is new. For LoRA and scratch, use `--variant lora` or `--variant scratch`, a matching `--output "$uv_run/lora"` or `"$uv_run/scratch"`, batch 4, and omit the two fork flags.

```bash
uv_parent="/ceph/projects/lingjie6/impossible/jungbinc/checkpoint-storage/uv-flow-20261201-v1/full/step-000200.pt"
"$LUNA_PYTHON" -m uv_gaussian_avatar.train_uv_flow "${uv_common[@]}" \
  --variant full --target-cache "$uv_cache" --batch 4 --output "$uv_run/full-b4" \
  --checkpoint-root "$uv_checkpoints" --fork-checkpoint "$uv_parent" --resume-smaller-batch
```

**Evaluation.** Use a stable saved checkpoint for a concurrent or resumable evaluation. On the cluster the evaluator pins the selected file by hard-linking it on the checkpoint filesystem before training rotates it. The example takes a user-supplied path to that checkpoint. The evaluator also accepts the run’s `latest.json` for a quiescent run. `--scope preview` scores the four gallery outfits. `--scope full --gallery fixed` scores all 666 and saves panels for the fixed four. Per-outfit JSON files, reference and target selections, scope manifests, and aggregate metrics are written under `evaluation-1ref/STEP/`.

```bash
"$LUNA_PYTHON" -m uv_gaussian_avatar.evaluate_uv_flow "${uv_common[@]}" \
  --variant full --output "$uv_run/full-b4" --target-cache "$uv_cache" \
  --checkpoint "${UV_FLOW_PIN:?set to the saved step checkpoint}" \
  --scope full --gallery fixed --eval-batch 4
```

**W&B.** Start the CPU publisher alongside training to tail the original run and its evaluator. It expects `experiment.json` in the parent of the run output, as prepared above. Run IDs are derived from the absolute output path. The bridge requires the private project for captured images. Use the verifier after the requested checkpoint’s local evaluation is complete and W&B has indexed it.

```bash
"$LUNA_PYTHON" scripts/watch_uv_flow_wandb.py --output "$uv_run/full-b4" \
  --name "Full Wan UV flow · batch 4" --entity jungbinc-upenn --project luna-identity \
  --follow-evaluations-after-training
# In another shell, with the same environment and uv_run
"$LUNA_PYTHON" scripts/verify_uv_flow_wandb.py --output "$uv_run/full-b4" --step 2100
```

## Fixed validation comparison

The original run records live under `$LUNA_WORK/outputs/uv-flow-20261201-v1`. Each trainer writes `rank-0/model.json`, `rank-0/training.jsonl`, and `latest.json`. A fourth B200 evaluates checkpoints alongside the three one-GPU trainers. The cluster-specific `validation-driver.py` selects recent checkpoints with minimum gaps of 100 steps for previews and 1,000 for full evaluation, subject to GPU availability. Its selections and completion history are in `validation-driver-state.json`. The persisted `evaluation-1ref/STEP/provenance.json` records the checkpoint and data hashes. The first full sweeps were independently verified against W&B and their receipts are in `wandb-audit-full-scalars.json` and `wandb-audit-dedicated-fixed.json` inside those step directories.

One reference per outfit, three poses, and cameras 2, 6, 10 and 14 give **7,992 views across 666 outfits**. Each metric averages frames within an outfit and then weights outfits equally. Evaluation uses full-crop RGB L1, PSNR, SSIM, AlexNet LPIPS and mask IoU. The following are the first complete flow evaluations compared with the named LUNAv2 checkpoint. Optimizer steps and training budgets differ.

| Model | Optimizer step | PSNR ↑ | SSIM ↑ | LPIPS ↓ | RGB L1 ↓ | Mask IoU ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Full Wan | 2,100 | 16.6582 | 0.8594 | 0.2032 | 0.0472 | 0.8720 |
| Wan LoRA | 7,600 | 16.1129 | 0.8488 | 0.2218 | 0.0519 | 0.8582 |
| Scratch | 7,300 | 16.4295 | 0.8549 | 0.2092 | 0.0490 | 0.8670 |
| [LUNAv2 reference](https://wandb.ai/jungbinc-upenn/luna-identity/runs/124cfdb2) | 20,000 | 18.5666 | 0.8748 | 0.1924 | 0.0353 | 0.9018 |

Full metrics are logged under `validation/1ref/{psnr,ssim,lpips,l1,mask_iou}` on the true `optimizer_step` axis. Qualitative panels show exactly **100850, 100856, 100857, 100870** at each evaluated checkpoint. Each panel shows the conditioning image, generated UV RGB, and four matched captures and renders at the first target pose. `validation/examples` and `validation/1ref/fixed_examples` contain the four panels, and `validation/1ref/fixed_outfit_index` contains their searchable table. The original single-outfit monitor for 100850 (one pose, four cameras) retains its `validation/*` scalar history and uses `validation/canary_examples` for new images. [Live validation comparison](https://wandb.ai/jungbinc-upenn/luna-identity/reports/UV-avatar-validation-comparison--VmlldzoxODM5MzUyMg==) · [Four-outfit gallery](https://wandb.ai/jungbinc-upenn/luna-identity/reports/UV-flow-qualitative-results--VmlldzoxODM5MzMyMg==)

The verifier recomputes all five metrics from the 7,992 per-view records, checks the fixed source reference and camera/frame selections, and compares the four downloaded W&B images and table cells with their local renders. Run the CPU tests with the same environment:

```bash
"$LUNA_PYTHON" -m pytest -q tests/test_uv_flow_evaluation.py tests/test_wan_native_uv.py tests/test_uv_canonical_geometry.py
```

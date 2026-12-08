# Single-image diffusion with ARG-Avatar UV supervision

The released ARGAvatar-Final checkpoint at upstream commit
`19a6583b262ca6238b8926742b4393748a523468` generates one canonical avatar from
12 synchronized cameras on DNA-Rendering and MVHumanNet++, or three on
4D-DRESS. The exporter supplies the verified framewise MHR fit and leaves
the teacher frozen. It stores the canonical Gaussian attributes and up to three
candidate conditioning crops. One crop conditions each student example.
The cache records capture, timestamp, teacher camera IDs, and candidate camera IDs.

The teacher's MHR atlas contains 569,633 canonical Gaussian samples. The student
groups these into 2,395 nonempty 16 × 16 patches on the teacher's native charts.
Patchification preserves the dense sampling order, anchors, and attribute values.
Each texel stores 22 channels: offset in meters, a unit quaternion in a consistent
hemisphere, log physical scale, and the 12 degree-one spherical harmonic
coefficients. Opacity is fixed at the released value. The renderer recovers the
canonical Gaussians by unpacking the dense values, normalizing rotation and
exponentiating scale. It uses the original MHR anchor correspondence for posing.
No learned Gaussian decoder is required.

## Objective

Attribute standardization is fitted only on valid training texels. Let
`x` be the standardized clean teacher map and `ε` be Gaussian noise.
The trainer samples one index of Wan's 1,000-entry shifted schedule,
forms `z = (1 − σ)x + σε`, and minimizes MSE against `ε − x` on
valid texels. Padding is zeroed in training and sampling. Each training
sample evaluates Wan once. Validation samples from Gaussian noise with
50 UniPC denoising steps, then unpacks the canonical avatar for rendering.

The velocity prediction adds a direct linear term
`[(2σ − 1) / (σ² + (1 − σ)²)]z` to Wan's output in both phases.
This is the conditional mean velocity for standardized Gaussian data.
The residual learned by Wan represents departures from that baseline.
The direct connection lets the velocity retain input details even though
a patch has more attribute channels than Wan's hidden width.

The student starts from Wan2.2 TI2V-5B with a frozen image VAE and rank-8
LoRA on the attention projections and feed-forward layers. The UV projections
and positional embeddings are trainable. There are 256 photo tokens followed
by 2,395 UV tokens. Each UV token holds 5,632 standardized attribute channels
before the transformer projection. Four B200 ranks use one sample each
per optimizer update. AdamW uses peak LR `4e-5`, 100-step warmup,
cosine decay, betas `(0.9, 0.95)`, and gradient clipping at 0.1.

## PARCC run

The pilot caches 128 distinct captures per dataset for training and four
per dataset for validation. Identity splitting follows the synchronized MHR
loader. The teacher jobs write separate shards and compare the rendered
canonical avatar before and after cache quantization. Preparing the
manifest verifies all shards use the same layout and computes training
normalization statistics.

The cluster launchers live in
`/vast/projects/lingjie6/impossible/jungbinc/outputs/arg-teacher-uv-flow-20261207-v1`.
Each of its four GPU sessions runs `export.sh --output CACHE --shards 4 --shard RANK`.
Once all exports finish, run `student.sh --prepare` and
`launch-student.sh RUN_NAME`. Checkpoints retain the cache manifest digest,
trainable model weights, and optimizer state. Preview tensors contain the
generated UV attributes with their exact source example. The preview renderer
uses the same captured target cameras for the teacher and student.

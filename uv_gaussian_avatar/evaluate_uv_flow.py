"""Fixed, single-reference MVHumanNet++ evaluation for trained UV flow checkpoints."""
import fcntl
import hashlib
import json
import os
from contextlib import ExitStack, contextmanager
from copy import copy
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from luna_open.metrics import aggregate_records, image_metrics
from luna_open.official_mvh import atomic_json
from luna_open.perceptual import build_lpips
from luna_open.provenance import file_sha256

from .fit import render, stack_views
from .flow_targets import setup
from .native_islands import resolve_uv_arguments
from .representation import PosedSurface
from .train_wan_mvh import CaptureProtocol, training_parser
from .uv_flow import FeatureCodec, FlowNetwork, sample, wan_schedule
from .visualize import as_rgb, panel
from .wan_avatar import animate_prediction

SEED, STEPS = 331, 50
HISTORICAL = ['100850', '100856', '100857', '100870']
CAMERAS = [2, 6, 10, 14]
METRICS = {'psnr', 'ssim', 'lpips', 'l1', 'mask_iou'}
TOLERANCES = {key: .02 if key == 'psnr' else .002 for key in METRICS}


def digest(doc):
    return hashlib.sha256(json.dumps(doc, sort_keys=True).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text())


@contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a') as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        yield


def target_groups(selection):
    observations = selection['targets']
    groups = {stamp: [] for _, stamp in observations}
    for camera, stamp in observations:
        groups[stamp].append([camera, stamp])
    if len(groups) != 3 or any([camera for camera, _ in obs] != CAMERAS for obs in groups.values()):
        raise ValueError(f'Expected the fixed three poses and four cameras, got {observations}')
    return groups


def select_ids(ids, scope, explicit):
    if len(ids) != 666 or len(set(ids)) != 666 or ids[:4] != HISTORICAL:
        raise ValueError('Unexpected historical validation split or preview order')
    if explicit:
        if len(set(explicit)) != len(explicit) or set(explicit) - set(ids):
            raise ValueError(f'Duplicate or unknown held-out IDs: {explicit}')
        return explicit
    return ids if scope == 'full' else ids[:4]


def batches(ids, size):
    # Single-item kernels and the exact trainer sampler for the original canary.
    if HISTORICAL[0] in ids:
        yield [HISTORICAL[0]]
    others = [outfit for outfit in ids if outfit != HISTORICAL[0]]
    for start in range(0, len(others), size):
        yield others[start:start + size]


def sample_outfits(model, source, conditions, tokens):
    if len(conditions) == 1:
        return sample(model, source, conditions, tokens, seed=SEED, steps=STEPS)
    # Same initial Gaussian noise and UniPC updates as uv_flow.sample. Drawing a
    # full batch in one call would change each outfit's noise under reshuffling.
    device = conditions.device
    rng = torch.Generator(device=device).manual_seed(SEED)
    state = torch.randn(1, tokens, 259, device=device, generator=rng).expand(len(conditions), -1, -1).clone()
    schedule = wan_schedule(source, STEPS)
    for timestep in schedule.timesteps:
        velocity = model(state, conditions, timestep.expand(len(conditions)))
        state = schedule.step(velocity, timestep, state, return_dict=False)[0]
    if not state.isfinite().all():
        raise FloatingPointError('Nonfinite generated UV features')
    return state


def restore(model, codec, protocol, saved, variant):
    params = {name: value for name, value in model.named_parameters() if value.requires_grad}
    expected = dict(variant=variant, source=codec.source, protocol=protocol.protocol_hash,
                    tokens=protocol.layout.num_tokens, gaussians=len(codec.base), features=259,
                    trainable=sum(p.numel() for p in params.values()), inference_steps=STEPS, shift=5)
    for key, value in expected.items():
        if saved['header'][key] != value:
            raise ValueError(f'Checkpoint {key} mismatch: {saved["header"][key]} versus {value}')
    weights = saved['weights']
    if weights.keys() != params.keys():
        raise ValueError('Checkpoint trainable parameter names differ')
    for name, param in params.items():
        if weights[name].shape != param.shape or weights[name].dtype != param.dtype:
            raise ValueError(f'Incompatible parameter {name}')
        param.copy_(weights[name])


def make_panel(destination, outfit, meta, reference, atlas, fields, observations, gt, rgb):
    def rgb8(tensor):
        return as_rgb(tensor.float().cpu().numpy())
    uv = atlas.to_map(fields['rgb'])
    uv[~atlas.valid] = .85
    camera, stamp = reference['observation']
    sampler = meta.get('panel_sampler', '50 steps from noise')
    ref_label = f'Reference cam {camera} · frame {stamp}'
    title = f'{meta["variant"]} UV flow · step {meta["step"]:,} · outfit {outfit}'
    if 'panel_sampler' in meta:
        ref_label = f'Ref {camera} · frame {stamp}'
        title = f'Wan Euler · step {meta["step"]:,} · outfit {outfit}'
    gallery = panel([
        [(ref_label, rgb8(reference['body'].permute(1, 2, 0))),
         ('Generated UV RGB', rgb8(uv))],
        [(f'Capture {c}', rgb8(t)) for (c, _), t in zip(observations, gt)],
        [(f'Render {c}', rgb8(t)) for (c, _), t in zip(observations, rgb)]],
        title=title,
        subtitle=f'1 reference · target frame {observations[0][1]} · {sampler}',
        thumbnail=(195, 245))
    gallery.save(destination)


def score_outfit(protocol, reference, selection, outfit, fields, meta, panel_path):
    groups = target_groups(selection)
    stamps = list(groups)
    # Preserve the old canary's single-pose SMPL-X forward for its first four cameras.
    stamp_batches = [stamps[:1], stamps[1:]] if outfit == HISTORICAL[0] else [stamps]
    rows = []
    for subset in stamp_batches:
        pairs = [pair for stamp in subset for pair in groups[stamp]]
        _, surfaces, views = protocol.load_outfit('val', outfit, reference, subset, pairs)
        for index, stamp in enumerate(subset):
            obs = groups[stamp]
            views_i = [v for v in views if v['observation'][1] == stamp]
            if [list(v['observation']) for v in views_i] != obs:
                raise ValueError(f'Unexpected target order for {outfit}/{stamp}')
            target = stack_views(views_i)
            posed = PosedSurface(surfaces.anchors[index], surfaces.rotation[index])
            rgb, alpha = render(animate_prediction(fields, posed), target, protocol.size)
            scores = image_metrics(dict(rgb=rgb.permute(0, 3, 1, 2), alpha=alpha.permute(0, 3, 1, 2)),
                                   target['rgb'].permute(0, 3, 1, 2), target['mask'].permute(0, 3, 1, 2),
                                   protocol.eval_perceptual)
            if set(scores) != METRICS or not all(v.isfinite().all() for v in scores.values()):
                raise ValueError(f'Incomplete or nonfinite metrics for {outfit}/{stamp}')
            if stamp == stamps[0]:
                first = {k: float(v.mean()) for k, v in scores.items()}
                if panel_path is not None:
                    make_panel(panel_path, outfit, meta, reference, protocol.atlas, fields, obs, target['rgb'], rgb)
            values = {k: v.tolist() for k, v in scores.items()}
            for j, (camera, frame_time) in enumerate(obs):
                rows.append(dict(scene=outfit, frame=f'{camera:02}-{frame_time:06}', camera=camera,
                                 time=frame_time, sources=views_i[j]['sources'],
                                 metrics={k: v[j] for k, v in values.items()}))
    return dict(step=meta['step'], outfit=outfit, evaluation_id=meta['evaluation_id'],
                reference=selection['references'][0], observations=selection['targets'], seed=meta.get('seed', SEED),
                first_pose_metrics=first, first_pose_observations=groups[stamps[0]],
                metrics=aggregate_records(rows)['mean_over_scenes'], frames=rows)


def check_canary(run, folder, record):
    path = run / 'preview' / folder.name / 'summary.json'
    if not path.exists():
        return
    old = read(path)
    if (old['outfit'], old['observations'], old['seed'], old['step']) != (
            record['outfit'], record['first_pose_observations'], record['seed'], record['step']):
        raise ValueError('Historical canary selections disagree')
    delta = {key: record['first_pose_metrics'][key] - old['metrics'][key] for key in METRICS}
    # Allow small accelerator-dependent roundoff, expose exact deltas to the caller.
    passed = all(abs(v) <= TOLERANCES[k] for k, v in delta.items())
    atomic_json(folder / 'canary.json', dict(source=str(path), historical=old['metrics'],
                                            evaluated=record['first_pose_metrics'], delta=delta,
                                            tolerances=TOLERANCES, passed=passed))
    if not passed:
        raise ValueError(f'Historical four-view canary differs: {delta}; see {folder / "canary.json"}')


def commit_outfit(run, folder, record, panel_path):
    outfit = record['outfit']
    score_path = folder / 'outfits' / f'{outfit}.json'
    if score_path.exists():
        previous = read(score_path)
        for key in ('evaluation_id', 'outfit', 'reference', 'observations', 'first_pose_observations'):
            if previous[key] != record[key]:
                raise ValueError(f'Panel backfill {key} differs for {outfit}')
        for key, tolerance in TOLERANCES.items():
            delta = abs(previous['first_pose_metrics'][key] - record['first_pose_metrics'][key])
            if not delta <= tolerance:
                raise ValueError(f'Panel backfill {key} differs by {delta} for {outfit}')
        # Keep the original scored prediction authoritative, including after a
        # batched backfill whose render differs slightly between hardware kernels.
        if panel_path is not None:
            panel_path.replace(folder / f'{outfit}.png')
        return
    if outfit == HISTORICAL[0]:
        check_canary(run, folder, record)
    if panel_path is not None:
        panel_path.replace(folder / f'{outfit}.png')
    atomic_json(score_path, record)


def subset_summary(folder, ids, meta, dest, full=False):
    paths = [folder / 'outfits' / f'{outfit}.json' for outfit in ids]
    if not all(path.exists() for path in paths):
        return
    records = []
    for outfit, path in zip(ids, paths):
        item = read(path)
        if item['outfit'] != outfit or item['evaluation_id'] != meta['evaluation_id'] or len(item['frames']) != 12:
            raise ValueError(f'Invalid persisted result {path}')
        records.extend(item['frames'])
    summary = aggregate_records(records)
    # Full per-frame records (including capture hashes) are in outfits/ID.json.
    summary.pop('frames')
    summary.update(step=meta['step'], variant=meta['variant'], reference_count=1,
                   complete=True, full_split=full, outfits=len(ids), views=len(records),
                   subject_ids=ids, evaluation_id=meta['evaluation_id'],
                   protocol_sha256=meta['protocol_sha256'], fixed_validation_sha256=meta['fixed_validation_sha256'],
                   per_frame_records='outfits/{outfit}.json')
    atomic_json(folder / dest, summary)


def update_manifests(folder, ids, requested, meta, explicit=False, gallery='fixed'):
    fixed = ids[:4]
    with lock(folder / '.locks' / 'manifests'):
        manifest = folder / 'qualitative.json'
        prior = read(manifest) if manifest.exists() else None
        if prior and prior['evaluation_id'] != meta['evaluation_id']:
            raise ValueError(f'Incompatible gallery at {manifest}')
        previous = set(prior['subject_ids']) if prior else set()
        candidates = set(ids if gallery == 'all' else fixed) | previous
        if explicit:
            candidates.update(requested)
        images = {path.stem for path in folder.glob('*.png')}
        scores = {path.stem for path in (folder / 'outfits').glob('*.json')}
        available = candidates & images & scores
        if previous - available:
            raise ValueError(f'Published gallery members lost their score or PNG: {previous - available}')
        # Preserve the historical first gallery as a single four-image event. An
        # explicitly requested subset may be disjoint from those four subjects.
        if (set(fixed) <= available or explicit) and available != previous:
            for outfit in available - previous:
                path = folder / 'outfits' / f'{outfit}.json'
                item = read(path)
                if item['outfit'] != outfit or item['evaluation_id'] != meta['evaluation_id'] or len(item['frames']) != 12:
                    raise ValueError(f'Unmatched gallery record {path}')
            ordered = [outfit for outfit in ids if outfit in available]
            atomic_json(manifest, dict(step=meta['step'], subject_ids=ordered,
                        reference_count=1, evaluation_id=meta['evaluation_id'],
                        panels=[dict(outfit=o, path=f'{o}.png') for o in ordered]))
        if set(fixed) <= available and not (folder / 'preview-summary.json').exists():
            subset_summary(folder, fixed, meta, 'preview-summary.json')
        if explicit and requested:
            subset_id = digest(requested)[:12]
            dest = f'subsets/{subset_id}.json'
            if not (folder / dest).exists():
                subset_summary(folder, requested, meta, dest)
        if not (folder / 'summary.json').exists() and len(list((folder / 'outfits').glob('*.json'))) >= len(ids):
            subset_summary(folder, ids, meta, 'summary.json', full=True)


@torch.no_grad()
def evaluate(args):
    cfg = setup(args)
    torch.manual_seed(cfg['seed'])
    training_output = args.output
    checkpoint = args.checkpoint.resolve()
    if checkpoint.suffix == '.json':
        checkpoint = Path(read(checkpoint)['path']).resolve()
    stat = checkpoint.stat()
    saved = torch.load(checkpoint, mmap=True, map_location='cpu', weights_only=True)
    step = int(saved['step'])
    folder = training_output / 'evaluation-1ref' / f'{step:06d}'
    (folder / 'outfits').mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='evaluation-face-') as tmp:
        local = copy(args)
        local.output = Path(tmp)
        protocol = CaptureProtocol(local, cfg)
        try:
            ids = protocol.data['val'].ids
            requested = select_ids(ids, args.scope, args.outfits)
            assigned = requested[args.shard_index::args.num_shards]
            panel_ids = set(requested if args.gallery == 'all' or args.outfits else ids[:4])
            meta = dict(schema=1, variant=args.variant, step=step, training_header=saved['header'],
                        checkpoint_bytes=stat.st_size, checkpoint_inode=stat.st_ino, checkpoint_mtime_ns=stat.st_mtime_ns,
                        seed=SEED, inference_steps=STEPS, schedule='Wan UniPC shift 5', noise='same seed per outfit',
                        reference_count=1, heldout_outfits=len(ids), preview_outfits=ids[:4], target_cameras=CAMERAS,
                        protocol_sha256=protocol.protocol_hash, fixed_validation_sha256=protocol.fixed_hash,
                        front_cameras_sha256=protocol.front_hash, decoder_sha256=file_sha256(args.target_cache/'decoder.pt'),
                        normalization_sha256=file_sha256(args.target_cache/'normalization.pt'), input_size=protocol.input_size,
                        render_size=protocol.size, fixed_validation_file=str(Path(cfg['output']) / 'validation-references.json'),
                        config_file=str(args.config.resolve()), wan_source=str(args.wan_source.resolve()),
                        wan_checkpoint=str(args.wan_checkpoint.resolve()), checkpoint=str(checkpoint),
                        aggregation='arithmetic mean per frame, then per outfit; equal outfit weight')
            # An alternate hard link to the same checkpoint is a valid resumption.
            meta['evaluation_id'] = digest({k: v for k, v in meta.items() if k != 'checkpoint'})
            with lock(folder / '.locks' / 'provenance'):
                path = folder / 'provenance.json'
                if path.exists() and read(path)['evaluation_id'] != meta['evaluation_id']:
                    raise ValueError(f'Incompatible evaluation already exists at {folder}')
                if not path.exists():
                    atomic_json(path, meta)

            def needed(outfit):
                return (not (folder / 'outfits' / f'{outfit}.json').exists() or
                        (outfit in panel_ids and not (folder / f'{outfit}.png').exists()))

            remaining = [outfit for outfit in assigned if needed(outfit)]
            if remaining:
                codec = FeatureCodec(protocol, args.target_cache).cuda().eval()
                model = FlowNetwork(args, protocol.layout).cuda().eval()
                restore(model, codec, protocol, saved, args.variant)
                protocol.eval_perceptual = build_lpips()
            del saved
            print(f'{args.variant} {step} | shard {args.shard_index}/{args.num_shards} | '
                  f'{len(remaining)}/{len(assigned)} outfits pending', flush=True)
            committed = 0
            for group in batches(remaining, args.eval_batch):
                with ExitStack() as locks:
                    for outfit in sorted(group):
                        locks.enter_context(lock(folder / '.locks' / outfit))
                    group = [o for o in group if needed(o)]
                    if not group:
                        continue
                    refs = [protocol.fixed_reference(o, protocol.fixed[o]['references'][0]) for o in group]
                    cond = torch.stack([model.encoder.encode_image(ref['body'].cuda()) for ref in refs])
                    latent = sample_outfits(model, args.wan_source, cond, protocol.layout.num_tokens)
                    for i, (outfit, ref) in enumerate(zip(group, refs)):
                        panel_path = folder / f'.{outfit}.{os.getpid()}.png' if outfit in panel_ids else None
                        try:
                            record = score_outfit(protocol, ref, protocol.fixed[outfit], outfit, codec(latent[i]),
                                                  meta, panel_path)
                            record['sampling_batch_size'] = len(group)
                            record['sampling_batch_outfits'] = group
                            commit_outfit(training_output, folder, record, panel_path)
                        finally:
                            if panel_path is not None:
                                panel_path.unlink(missing_ok=True)
                        print(f'Finished {outfit} | {len(record["frames"])} frames | '
                              f'PSNR {record["metrics"]["psnr"]:.5f}', flush=True)
                        committed += 1
                        if outfit in ids[:4] or committed % 16 == 0:
                            update_manifests(folder, ids, [], meta, gallery=args.gallery)
            update_manifests(folder, ids, requested, meta, explicit=bool(args.outfits), gallery=args.gallery)
        finally:
            protocol.pool.shutdown()
            protocol.detector.db.close()


def main():
    parser = training_parser()
    parser.description = __doc__
    parser.add_argument('--variant', choices=['lora', 'scratch', 'full'], required=True)
    parser.add_argument('--target-cache', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True, help='Pinned step checkpoint or latest.json')
    parser.add_argument('--scope', choices=['preview', 'full'], default='preview')
    parser.add_argument('--outfits', nargs='+', action='extend', help='Explicit held-out IDs, overrides --scope')
    parser.add_argument('--gallery', choices=['fixed', 'all'], default='fixed')
    parser.add_argument('--eval-batch', type=int, default=4)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--shard-index', type=int, default=0)
    work = Path(os.environ.get('LUNA_WORK', '.'))
    parser.add_argument('--lhm-source', type=Path, default=work / 'references/LHM')
    parser.add_argument('--lhm-checkpoint', type=Path, default=work / 'assets/lhm_500m')
    parser.add_argument('--lhm-deps', type=Path, default=work / 'envs/lhm/lib/python3.11/site-packages')
    args = resolve_uv_arguments(parser, parser.parse_args())
    if args.eval_batch < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('Require positive evaluation batch and a valid shard index')
    if args.uv_representation != 'native-islands' or not args.coarse_to_fine:
        parser.error('UV flow checkpoints require native islands and coarse-to-fine geometry')
    evaluate(args)


if __name__ == '__main__':
    main()

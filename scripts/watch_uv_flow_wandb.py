#!/usr/bin/env python3
"""Replay and tail a native UV flow trainer's rank-zero JSONL and held-out renders."""
import argparse
import fcntl
import json
import math
import os
import signal
import sys
from pathlib import Path
import time
import uuid

import wandb

EVAL_PREFIX = 'validation/1ref'
EVAL_METRICS = ('psnr', 'ssim', 'lpips', 'l1', 'mask_iou')
FIXED_VALIDATION_SHA256 = 'e8c5637edbf64f1d089ed4146cdca3fd25c020a50b0737a316b78c858e55f18e'
FIXED_GALLERY = ('100850', '100856', '100857', '100870')


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, obj):
    temp = path.with_name(f'.{path.name}.{os.getpid()}.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def stable_id(output):
    return uuid.uuid5(uuid.NAMESPACE_URL, str(output.resolve())).hex[:12]


def private_project(entity, project):
    query = ('query Visibility($entity:String!,$name:String!)'
             '{project(entityName:$entity,name:$name){access}}')
    result = wandb.Api(timeout=45)._service_api.execute_graphql(query, {'entity': entity, 'name': project})
    if result['project']['access'] != 'PRIVATE':
        raise RuntimeError(f'MVHumanNet++ previews require the existing private {entity}/{project} project')


def training_metrics(row, weights):
    metrics = {'optimizer_step': row['step']}
    metrics.update({f'train/{k}': v for k, v in row.items() if k != 'step'})
    for key, weight in weights.items():
        metrics[f'loss/raw/{key}'] = row[key]
        metrics[f'loss/weighted/{key}'] = row[key] * weight
    return metrics


def add_validation(metrics, directory, step, previous_media=None):
    summary = read_json(directory / 'summary.json')
    if summary['step'] != step:
        raise ValueError(f'Unexpected preview step at {directory}')
    metrics.update({f'validation/{k}': v for k, v in summary['metrics'].items()})
    caption = (f"Outfit {summary['outfit']} · optimizer update {step} · seed {summary['seed']}. "
               "Reference image and generated UV RGB above matched captures and renders.")
    # Historical W&B previews already own a private image file. The image descriptor
    # references that same file in the run and preserves the existing captions.
    metrics['validation/canary_examples'] = previous_media or [wandb.Image(str(directory / 'comparison.png'), caption=caption)]


def publish_evaluations(run, directory, protocol_hash, fixed_sets, seen_full, fixed_examples):
    """Publish only the four chosen outfits. Scalar scores still require the complete split."""
    for manifest in sorted(directory.glob('*/qualitative.json')):
        step = int(manifest.parent.name)
        if step in fixed_sets and step in fixed_examples:
            continue
        doc = read_json(manifest)
        if doc['step'] != step:
            raise ValueError(f'Checkpoint identity mismatch in {manifest}')
        ids = [str(item['outfit']) for item in doc['panels']]
        if len(ids) != len(set(ids)) or ids != list(map(str, doc['subject_ids'])):
            raise ValueError(f'Invalid evaluation outfit list in {manifest}')
        selected = {str(p['outfit']): manifest.parent/p['path'] for p in doc['panels']
                    if str(p['outfit']) in FIXED_GALLERY}
        if not all(subject in selected and selected[subject].is_file() for subject in FIXED_GALLERY):
            continue
        images = [wandb.Image(str(selected[subject]), caption=f'Outfit {subject} · 1 reference · update {step:,}')
                  for subject in FIXED_GALLERY]
        event = {'optimizer_step': step}
        if step not in fixed_sets:
            table = wandb.Table(columns=['Outfit ID', 'Optimizer step', 'Panel'])
            for subject, image in zip(FIXED_GALLERY, images, strict=True):
                table.add_data(subject, step, image)
            event.update({f'{EVAL_PREFIX}/fixed_examples': images, f'{EVAL_PREFIX}/fixed_outfit_index': table,
                          f'{EVAL_PREFIX}/fixed_outfit_ids': ','.join(FIXED_GALLERY)})
        if step not in fixed_examples:
            event.update({'validation/examples': images, 'validation/example_outfit_ids': ','.join(FIXED_GALLERY)})
        run.log(event)
        fixed_sets.add(step)
        fixed_examples.add(step)
    for manifest in sorted(directory.glob('*/summary.json')):
        step = int(manifest.parent.name)
        if step in seen_full:
            continue
        doc = read_json(manifest)
        if not doc.get('complete'):
            continue
        if (doc['step'] != step or doc['reference_count'] != 1 or doc['outfits'] != 666
                or doc['views'] != 7992 or doc['protocol_sha256'] != protocol_hash
                or doc['fixed_validation_sha256'] != FIXED_VALIDATION_SHA256):
            raise ValueError(f'Full single-reference validation protocol differs in {manifest}')
        scores = {k: float(doc['mean_over_scenes'][k]) for k in EVAL_METRICS}
        if not all(map(math.isfinite, scores.values())):
            raise ValueError(f'Nonfinite evaluation in {manifest}')
        run.log({'optimizer_step': step, f'{EVAL_PREFIX}/outfit_count': doc['outfits'],
                 f'{EVAL_PREFIX}/view_count': doc['views'],
                 **{f'{EVAL_PREFIX}/{k}': value for k, value in scores.items()}})
        seen_full.add(step)


def complete_rows(handle):
    """Consume complete records only. JSONL can be read concurrently with the trainer."""
    while True:
        position = handle.tell()
        line = handle.readline()
        if not line.endswith(b'\n'):
            handle.seek(position)
            return
        yield json.loads(line)


def evaluation_pending(directory, fixed_sets, seen_full):
    for path in directory.glob('*/summary.json'):
        if int(path.parent.name) not in seen_full and read_json(path).get('complete'):
            return True
    for path in directory.glob('*/qualitative.json'):
        if int(path.parent.name) not in fixed_sets:
            present = {str(p['outfit']) for p in read_json(path)['panels']
                       if str(p['outfit']) in FIXED_GALLERY and (path.parent/p['path']).is_file()}
            if present == set(FIXED_GALLERY):
                return True
    return False


def main(args):
    output = args.output.resolve()
    folder = output / 'wandb-monitor'
    folder.mkdir(parents=True, exist_ok=True)
    lock = (folder / 'bridge.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    rank = output / 'rank-0'
    while not (rank / 'model.json').exists():
        time.sleep(5)
    header = read_json(rank / 'model.json')
    manifest = read_json(output.parent / 'experiment.json')
    config = {k: manifest[k] for k in ('dataset', 'targets', 'geometry', 'features', 'training')}
    config.update(header)
    variant = manifest['variants'].get(output.name, {})
    config.update({k: v for k, v in variant.items() if k in ('layers','width','heads','ffn','condition')})
    if output.name == 'lora':
        config['lora_rank'] = variant['rank']
    config['validation_scope'] = 'One held-out outfit (100850), pose 25, four cameras (2, 6, 10, 14); mean over views'
    config['validation_1ref_scope'] = 'Separate checkpoint evaluator: qualitative outfits are labeled; scalar metrics require 666 outfits, 3 poses and 4 cameras per outfit.'
    config['fixed_qualitative_outfits'] = list(FIXED_GALLERY)
    config['logging'] = 'External rank-0 JSONL mirror; optimizer_step is the training axis'
    if args.parent:
        config.update(parent_url=f'https://wandb.ai/{args.entity}/{args.project}/runs/{stable_id(args.parent)}',
                      parent_checkpoint_step=args.parent_step)
    if args.archive:
        config['training_status'] = 'Stopped for the single-GPU batch-4 experiment'
    private_project(args.entity, args.project)
    run = wandb.init(entity=args.entity, project=args.project, id=stable_id(output), name=args.name,
                     resume='allow', mode='online', group=output.parent.name, job_type='training',
                     tags=['uv-flow', 'archived' if args.archive else 'single-GPU', header['variant']],
                     config=config, dir=str(folder),
                     settings=wandb.Settings(x_disable_stats=True, disable_git=True, save_code=False, console='off'))
    run.define_metric('optimizer_step')
    run.define_metric('*', step_metric='optimizer_step')
    receipt = dict(id=run.id, url=run.url, project=run.project, entity=run.entity, visibility='PRIVATE',
                   source=str(rank / 'training.jsonl'), pid=os.getpid(), group=run.group)
    save_json(output / 'wandb-run.json', receipt)
    print(json.dumps(receipt), flush=True)
    # A separate preview event can arrive after a training row on distributed storage.
    # Each stream has an authoritative identity, including across bridge restarts.
    uploaded_rows = set()
    uploaded_validations = set()
    fixed_sets, full_evaluations = set(), set()
    fixed_examples = set()
    previous_media = {}
    if run.resumed:
        api = wandb.Api(timeout=90)
        prior_path = folder / 'heartbeat.json'
        prior = read_json(prior_path) if prior_path.exists() else {}
        previous_rows = prior.get('emitted_training_rows', 0)
        previous_validations = prior.get('emitted_validations', 0)
        # Server-side media/history indexing can trail the resumed SDK cursor. Wait
        # for the previous bridge's known events before deciding what needs replay.
        for attempt in range(24):
            remote = api.run(f'{args.entity}/{args.project}/{run.id}')
            if remote.lastHistoryStep + 1 >= run.step:
                uploaded_rows.update(row['train/utc_epoch'] for row in remote.scan_history(
                    keys=['train/utc_epoch'], page_size=5000, use_cache=False)
                    if row.get('train/utc_epoch') is not None)
                uploaded_validations.update(row['optimizer_step'] for row in remote.scan_history(
                    keys=['optimizer_step','validation/psnr','validation/examples'], page_size=5000, use_cache=False)
                    if isinstance(row.get('validation/examples'), dict) and row.get('validation/psnr') is not None)
                uploaded_validations.update(row['optimizer_step'] for row in remote.scan_history(
                    keys=['optimizer_step','validation/psnr','validation/canary_examples'], page_size=5000, use_cache=False)
                    if isinstance(row.get('validation/canary_examples'), dict) and row.get('validation/psnr') is not None)
                fixed_examples.update(row['optimizer_step'] for row in remote.scan_history(
                    keys=['optimizer_step','validation/example_outfit_ids','validation/examples'],
                    page_size=5000, use_cache=False) if row.get('validation/example_outfit_ids') == ','.join(FIXED_GALLERY))
                fixed_sets.update(row['optimizer_step'] for row in remote.scan_history(
                    keys=['optimizer_step', f'{EVAL_PREFIX}/fixed_outfit_ids', f'{EVAL_PREFIX}/fixed_examples',
                          f'{EVAL_PREFIX}/fixed_outfit_index'], page_size=5000, use_cache=False)
                    if row.get(f'{EVAL_PREFIX}/fixed_outfit_ids') == ','.join(FIXED_GALLERY))
                full_evaluations.update(row['optimizer_step'] for row in remote.scan_history(
                    keys=['optimizer_step', f'{EVAL_PREFIX}/psnr', f'{EVAL_PREFIX}/view_count'],
                    page_size=5000, use_cache=False) if row.get(f'{EVAL_PREFIX}/view_count') == 7992)
                if (len(uploaded_rows) >= previous_rows and len(uploaded_validations) >= previous_validations
                        and len(fixed_sets) >= prior.get('dedicated_fixed_checkpoints', 0)
                        and len(fixed_examples) >= prior.get('fixed_gallery_checkpoints', 0)
                        and len(full_evaluations) >= prior.get('emitted_full_evaluations', 0)):
                    break
            api.flush()
            time.sleep(5)
        else:
            # The old process may have stopped between enqueue and delivery. The
            # trainer's original JSONL and PNGs supply any events still missing.
            print('Replaying the remaining local events after W&B indexing wait', flush=True)
        for row in remote.scan_history(keys=['optimizer_step','preview/examples'], page_size=5000, use_cache=False):
            if isinstance(row.get('preview/examples'), dict) and row['optimizer_step'] not in uploaded_validations:
                previous_media[row['optimizer_step']] = row['preview/examples']

    stop = []
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda signum, frame: stop.append(signum))
    while not (rank / 'training.jsonl').exists() and not stop:
        time.sleep(5)
    if stop:
        run.finish()
        return
    with (rank / 'training.jsonl').open('rb') as handle:
        pending = list(complete_rows(handle))
        # During backfill keep the authoritative record for any update replayed by the
        # trainer. During live operation keep both attempts, identified by training time.
        pending = list({row['step']: row for row in pending}.values())
        last_step = None
        while not stop:
            pending.extend(complete_rows(handle))
            for row in pending:
                last_step = row['step']
                if row['utc_epoch'] in uploaded_rows:
                    continue
                run.log(training_metrics(row, header['loss']))
                uploaded_rows.add(row['utc_epoch'])
            pending.clear()
            # Directory enumeration also refreshes cached directory entries on NFS.
            # Re-scan every poll; an ENOENT or an incomplete panel stays eligible.
            for summary in sorted((output/'preview').glob('*/summary.json')):
                step = int(summary.parent.name)
                if step in uploaded_validations or not (summary.parent/'comparison.png').is_file():
                    continue
                metrics = {'optimizer_step': step}
                add_validation(metrics, summary.parent, step, previous_media.get(step))
                run.log(metrics)
                uploaded_validations.add(step)
            publish_evaluations(run, output/'evaluation-1ref', header['protocol'],
                                fixed_sets, full_evaluations, fixed_examples)
            save_json(folder/'heartbeat.json', dict(time=time.time(), pid=os.getpid(),
                      emitted_training_rows=len(uploaded_rows), emitted_validations=len(uploaded_validations),
                      emitted_outfit_panels=len(FIXED_GALLERY)*len(fixed_sets), emitted_full_evaluations=len(full_evaluations),
                      dedicated_fixed_checkpoints=len(fixed_sets),
                      fixed_gallery_checkpoints=len(fixed_examples),
                      latest_emitted_optimizer_step=last_step))
            finished = args.archive or (rank/'finished.json').exists()
            health = output.parent/'health.json'
            if health.exists():
                status = read_json(health).get('experiments',{}).get(output.name,{})
                finished = finished or status.get('state') == 'allocation-ended'
            if finished:
                break
            time.sleep(5)
    run.finish()
    # The independent validation GPU can finish after the last training update.
    # Keep the cloud run finished between evaluations and retain this process's
    # exclusive local lock. Restarting the bridge reconciles cloud history before
    # it appends the late checkpoint results to the same run.
    if args.follow_evaluations_after_training and not args.archive:
        while not stop:
            if evaluation_pending(output/'evaluation-1ref', fixed_sets, full_evaluations):
                os.execv(sys.executable, [sys.executable, '-u', *sys.argv])
            time.sleep(15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--name', required=True)
    parser.add_argument('--entity', default='jungbinc-upenn')
    parser.add_argument('--project', default='luna-identity')
    parser.add_argument('--archive', action='store_true')
    parser.add_argument('--follow-evaluations-after-training', action='store_true')
    parser.add_argument('--parent', type=Path)
    parser.add_argument('--parent-step', type=int)
    args = parser.parse_args()
    if bool(args.parent) != (args.parent_step is not None):
        parser.error('Supply --parent and --parent-step together')
    main(args)

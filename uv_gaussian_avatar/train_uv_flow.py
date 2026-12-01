"""Train conditional flow matching using cached clean UV targets and real multiview rendering."""
import json
import os
import random
import time
from copy import copy
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from luna_open.identity_rgb import learning_rate
from luna_open.identity_v2_data import sample_references, sample_targets
from luna_open.metrics import image_metrics
from luna_open.official_mvh import atomic_json

from .fit import render, stack_views
from .flow_targets import setup
from .native_islands import resolve_uv_arguments
from .representation import PosedSurface
from .train_wan_mvh import CaptureProtocol, render_terms, training_parser
from .uv_flow import FeatureCodec, FlowNetwork, sample, wan_schedule
from .visualize import as_rgb, panel
from .wan_avatar import animate_prediction


def write_line(path, row):
    with path.open('a') as out:
        out.write(json.dumps(row, allow_nan=False) + '\n')


def select_batch(protocol, seed, step, batch, rank, world):
    train = protocol.data['train']
    rng = random.Random(seed + step)
    all_outfits = rng.sample(train.ids, batch * world)
    records = []
    for outfit in all_outfits[rank*batch:(rank+1)*batch]:
        sub = random.Random(f'{seed}/{step}/{outfit}')
        ref = sample_references(train, outfit, 1, protocol.front, protocol.detector, sub)
        stamps, obs = sample_targets(train, outfit, ref, protocol.train_settings['target_frames'],
                                     protocol.train_settings['target_cameras'], sub)
        records.append((outfit, ref[0], stamps, obs))
    return records


def appearance_gradient(protocol, codec, clean, record):
    """Exact chain rule at the predicted clean features. Release each pose's renderer graph immediately."""
    outfit, ref, stamps, obs = record
    _, surface, views = protocol.load_outfit('train', outfit, ref, stamps, obs)
    leaf = clean.detach().requires_grad_(True)
    fields = codec(leaf)
    appearance = {name: value.detach().requires_grad_(True) for name, value in fields.items()}
    totals = dict.fromkeys(protocol.weights, 0.)
    for i, stamp in enumerate(stamps):
        target = stack_views([v for v in views if v['observation'][1] == stamp])
        posed = PosedSurface(surface.anchors[i], surface.rotation[i])
        rgb, alpha = render(animate_prediction(appearance, posed), target, protocol.size)
        terms = render_terms(rgb, alpha, target, protocol.perceptual)
        (sum(protocol.weights[k] * v for k, v in terms.items()) / len(stamps)).backward()
        for k, v in terms.items():
            totals[k] += v.detach() / len(stamps)
    gradient, = torch.autograd.grad(tuple(fields.values()), leaf,
                                    grad_outputs=tuple(v.grad for v in appearance.values()))
    return gradient, totals


@torch.no_grad()
def preview(protocol, model, codec, args, step):
    outfit = protocol.data['val'].ids[0]
    chosen = protocol.fixed[outfit]
    ref = protocol.fixed_reference(outfit, chosen['references'][0])
    stamp = chosen['targets'][0][1]
    obs = [pair for pair in chosen['targets'] if pair[1] == stamp]
    image, surfaces, views = protocol.load_outfit('val', outfit, ref, [stamp], obs)
    latent = sample(model, args.wan_source, model.encoder.encode_image(image)[None], protocol.layout.num_tokens,
                    seed=331, steps=50)[0]
    fields = codec(latent)
    target = stack_views(views)
    rgb, alpha = render(animate_prediction(fields, PosedSurface(surfaces.anchors[0], surfaces.rotation[0])),
                        target, protocol.size)
    metrics = image_metrics(dict(rgb=rgb.permute(0,3,1,2),alpha=alpha.permute(0,3,1,2)),
                            target['rgb'].permute(0,3,1,2), target['mask'].permute(0,3,1,2), protocol.eval_perceptual)
    scores = {k: float(v.mean()) for k, v in metrics.items()}
    if not all(torch.isfinite(v).all() for v in metrics.values()):
        raise FloatingPointError('Nonfinite held-out render metrics')
    dest = args.output / 'preview' / f'{step:06d}'
    dest.mkdir(parents=True, exist_ok=True)
    def rgb8(t):
        return as_rgb(t.float().cpu().numpy())
    uv = protocol.atlas.to_map(fields['rgb'])
    uv[~protocol.atlas.valid] = .85
    panel([[('Reference', rgb8(image.permute(1,2,0))), ('Generated UV RGB', rgb8(uv))],
           [(f'Capture {o[0]}', rgb8(t)) for o,t in zip(obs,target['rgb'])],
           [(f'Render {o[0]}', rgb8(t)) for o,t in zip(obs,rgb)]],
          title=f'{args.variant} UV flow · update {step}', subtitle=f'Outfit {outfit} · 50 steps from noise',
          thumbnail=(195,245)).save(dest/'comparison.png')
    atomic_json(dest/'summary.json',dict(step=step,outfit=outfit,observations=obs,seed=331,metrics=scores))


def train(args):
    cfg = setup(args)
    rank, world = args.ddp_rank, args.ddp_world
    if args.probe_render_outfits is not None and (not args.probe or not 1 <= args.probe_render_outfits <= args.batch):
        raise ValueError('A render subset is supported only in memory screening')
    torch.cuda.set_device(0)
    if world > 1:
        dist.init_process_group('nccl', init_method=f'tcp://127.0.0.1:{args.ddp_port}', rank=rank,
                                world_size=world, timeout=timedelta(minutes=20), device_id=torch.device('cuda:0'))
    args.output.mkdir(parents=True, exist_ok=True)
    local = copy(args)
    local.output = args.output / f'rank-{rank}'
    local.output.mkdir(exist_ok=True)
    torch.manual_seed(cfg['seed'])
    protocol = CaptureProtocol(local, cfg)
    if any(protocol.reg_weights.values()):
        raise ValueError('This flow experiment uses reconstruction and velocity losses only')
    codec = FeatureCodec(protocol,args.target_cache).cuda().eval()
    model = FlowNetwork(args,protocol.layout).cuda().train()
    protocol.build_perceptual()
    schedule = wan_schedule(args.wan_source, 1000)
    sigmas, times = schedule.sigmas.cuda(), schedule.timesteps.cuda()
    parameters = {n:p for n,p in model.named_parameters() if p.requires_grad}
    backbone = getattr(model, 'wan', None)
    if backbone is not None and args.variant == 'full':
        assert all(p.requires_grad for p in backbone.parameters())
    ddp = (DistributedDataParallel(model,device_ids=[0],broadcast_buffers=False,gradient_as_bucket_view=True)
           if world > 1 else model)
    optimizer = torch.optim.AdamW(parameters.values(),lr=cfg['training']['learning_rate'],
                                  weight_decay=cfg['training']['weight_decay'],betas=cfg['training']['betas'],fused=True)
    gpu = torch.cuda.get_device_properties(0)
    header = dict(variant=args.variant,world=world,batch_per_gpu=args.batch,device=str(gpu.uuid),rank=rank,
                  job=os.environ.get('SLURM_JOB_ID'),host=os.uname().nodename,source=codec.source,
                  trainable=sum(p.numel() for p in parameters.values()),gaussians=len(codec.base),
                  tokens=protocol.layout.num_tokens,train_outfits=len(protocol.data['train'].ids),
                  conditioning='LHM DINOv2 fusion' if model.scratch else 'Wan2.2 TI2V 5B',
                  timesteps=1000,shift=5,inference_steps=50,features=259,loss=dict(flow=1.,**protocol.weights),
                  regularization={},protocol=protocol.protocol_hash,
                  render_outfits_per_rank=args.probe_render_outfits or args.batch)
    start = 0
    latest = args.output/'latest.json'
    source_path = args.fork_checkpoint
    if source_path is not None:
        if args.probe or source_path.resolve().parent == (args.checkpoint_root / args.variant).resolve():
            raise ValueError('A fork requires a separate production checkpoint directory')
    forked = source_path is not None and not latest.exists()
    if latest.exists() and not args.probe:
        source_path = Path(json.loads(latest.read_text())['path'])
    if source_path is not None:
        saved = torch.load(source_path,mmap=True,map_location='cpu',weights_only=True)
        previous = saved['header']
        previous_batch = previous['batch_per_gpu']
        if previous_batch != args.batch and not (args.resume_smaller_batch and args.batch < previous_batch):
            raise ValueError('A batch change requires an explicit smaller-batch recovery')
        if world != previous['world'] and not (forked and args.resume_smaller_batch and world < previous['world']):
            raise ValueError('Changing DDP world size requires an explicit smaller-batch checkpoint fork')
        for key in ('variant','source','protocol','trainable','gaussians','tokens','features','loss','regularization'):
            if header[key] != previous[key]: raise ValueError(f'Incompatible checkpoint {key}')
        if forked:
            header['parent_checkpoint'] = dict(path=str(source_path.resolve()),step=saved['step'],
                                               world=previous['world'],batch_per_gpu=previous_batch)
        elif 'parent_checkpoint' in previous:
            header['parent_checkpoint'] = previous['parent_checkpoint']
        with torch.no_grad():
            if parameters.keys() != saved['weights'].keys(): raise ValueError('Checkpoint weights differ')
            for k,p in parameters.items(): p.copy_(saved['weights'][k])
        optimizer.load_state_dict(saved['optimizer'])
        start = saved['step']
        del saved
    atomic_json(local.output/'model.json',header)
    print(json.dumps(header),flush=True)
    stop = 2 if args.probe else (args.stop_after or cfg['training']['updates'])
    for step in range(start+1,stop+1):
        tick = time.monotonic()
        atomic_json(local.output/'live.json',dict(step=step,phase='load',time=time.time()))
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.reset_peak_memory_stats()
        records = select_batch(protocol,cfg['seed'],step,args.batch,rank,world)
        cond = torch.stack([model.encoder.encode_image(ref['body'].cuda()) for _,ref,_,_ in records])
        clean = []
        for outfit,*_ in records:
            row = torch.load(args.target_cache/'train'/f'{outfit}.pt',weights_only=True)
            if row['source'] != codec.source or row['outfit'] != outfit: raise ValueError(outfit)
            clean.append((row['features'].float().cuda() - codec.mean)/codec.std)
        clean = torch.stack(clean)
        rng = torch.Generator(device='cuda').manual_seed(cfg['seed'] + 100003 * step + rank)
        idx = torch.randint(1000,(args.batch,),device='cuda',generator=rng)
        sigma = sigmas[idx,None,None]
        noise = torch.randn(clean.shape,generator=rng,device='cuda')
        noisy = (1-sigma)*clean + sigma*noise
        atomic_json(local.output/'live.json',dict(step=step,phase='denoise',time=time.time()))
        velocity = ddp(noisy,cond,times[idx])
        for key, tensor in (('reference encoding',cond),('UV velocity',velocity)):
            if not tensor.detach().isfinite().all():
                raise FloatingPointError(f'Nonfinite {key} on step {step}, refs {[r[0] for r in records]}')
        flow_loss = (velocity - (noise-clean)).square().mean()
        predicted = noisy - sigma*velocity
        grad = torch.zeros_like(predicted)
        totals = dict.fromkeys(protocol.weights,0.)
        atomic_json(local.output/'live.json',dict(step=step,phase='render',time=time.time()))
        # Rendering is streamed one outfit at a time. Capacity screening can exercise the
        # complete concurrent DiT batch and optimizer with fewer serial render repetitions.
        render_count = args.probe_render_outfits or len(records)
        for i,record in enumerate(records[:render_count]):
            grad[i], parts = appearance_gradient(protocol,codec,predicted[i],record)
            for k,v in parts.items(): totals[k] += v / render_count
        if not grad.isfinite().all():
            bad = (~grad.isfinite()).flatten(1).any(1).nonzero().flatten().tolist()
            raise FloatingPointError(f'Nonfinite decoded render derivative: {[(records[i][0],float(sigma[i])) for i in bad]}, terms={totals}')
        atomic_json(local.output/'live.json',dict(step=step,phase='backward',time=time.time()))
        torch.autograd.backward((flow_loss,predicted),(None,grad / render_count))
        if step == start+1:
            unused = [n for n,p in parameters.items() if p.grad is None]
            if unused: raise ValueError(f'Inactive trainable weights: {unused}')
        try:
            norm = torch.nn.utils.clip_grad_norm_(parameters.values(),cfg['training']['gradient_clip'],
                                                  error_if_nonfinite=True)
        except RuntimeError as error:
            if 'non-finite' not in str(error):
                raise
            bad = [n for n,p in parameters.items() if not p.grad.isfinite().all()]
            raise FloatingPointError(f'Nonfinite gradient; {bad[:12]}; flow={flow_loss.item()}') from error
        lr = learning_rate(step,cfg['training'])
        for pg in optimizer.param_groups: pg['lr'] = lr
        optimizer.step()
        # Compare a deterministic slice of updated weights across ranks after every optimizer step.
        first = next(iter(parameters.values())).detach().flatten()[:1024].float().sum()
        if world > 1:
            snapshots = [torch.zeros_like(first) for _ in range(world)]
            dist.all_gather(snapshots,first)
            if any(not torch.equal(snapshots[0],s) for s in snapshots[1:]): raise ValueError('DDP weights diverged')
        values = torch.stack([flow_loss.detach(),norm.detach(),*totals.values()])
        if world > 1: dist.all_reduce(values); values /= world
        vals = dict(zip(['flow','grad_norm',*totals],values.tolist()))
        row = dict(step=step,loss=vals['flow']+sum(vals[k]*w for k,w in protocol.weights.items()),**vals,
                   lr=lr,seconds=time.monotonic()-tick,batch_per_gpu=args.batch,global_batch=args.batch*world,
                   renders=render_count*world*16,peak_GiB=torch.cuda.max_memory_allocated()/2**30,
                   reserved_GiB=torch.cuda.max_memory_reserved()/2**30,utc_epoch=time.time())
        write_line(local.output/'training.jsonl',row)
        atomic_json(local.output/'progress.json',row)
        if rank==0: print(json.dumps(row,allow_nan=False),flush=True)
        if not args.probe and (step == 1 or step%100==0 or step == stop or (forked and step == start+1)):
            if rank==0:
                folder = args.checkpoint_root / args.variant
                folder.mkdir(parents=True,exist_ok=True)
                path = folder / f'step-{step:06d}.pt'
                temp = path.with_suffix('.tmp')
                torch.save(dict(step=step,header=header,weights={n:p.detach() for n,p in parameters.items()},
                                optimizer=optimizer.state_dict()),temp)
                temp.replace(path)
                atomic_json(latest,dict(path=str(path),step=step))
                for expired in sorted(folder.glob('step-*.pt'))[:-2]: expired.unlink()
                preview(protocol,model,codec,args,step)
            if world>1: dist.barrier()
    atomic_json(local.output/'finished.json',dict(step=stop,probe=args.probe))
    protocol.pool.shutdown()
    if world>1: dist.destroy_process_group()


if __name__=='__main__':
    parser = training_parser()
    parser.add_argument('--variant',choices=['lora','scratch','full'],required=True)
    parser.add_argument('--target-cache',type=Path,required=True)
    parser.add_argument('--batch',type=int,required=True)
    parser.add_argument('--checkpoint-root',type=Path,required=True)
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--probe-render-outfits',type=int)
    parser.add_argument('--resume-smaller-batch',action='store_true')
    parser.add_argument('--ddp-world',type=int,default=1)
    parser.add_argument('--ddp-rank',type=int,default=0)
    parser.add_argument('--ddp-port',type=int,default=29720)
    work = Path(os.environ['LUNA_WORK'])
    parser.add_argument('--lhm-source',type=Path,default=work/'references/LHM')
    parser.add_argument('--lhm-checkpoint',type=Path,default=work/'assets/lhm_500m')
    parser.add_argument('--lhm-deps',type=Path,default=work/'envs/lhm/lib/python3.11/site-packages')
    train(resolve_uv_arguments(parser,parser.parse_args()))

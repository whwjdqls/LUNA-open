"""Fixed clean canonical UV states for conditional flow matching."""
import argparse
import hashlib
import json
import os
import random
from pathlib import Path

import cv2
import torch
import yaml

from luna_open.identity_v2_data import portrait_box, warp
from luna_open.official_mvh import atomic_json
from luna_open.provenance import file_sha256
from .fit import load_rasterizer
from .native_islands import resolve_uv_arguments
from .train_wan_mvh import CaptureProtocol, training_parser
from .wan_avatar import WanUVAvatar, load_wan


def body_reference(data, outfit, camera, stamp):
    raw = data.raw(outfit, camera, stamp)
    return warp(raw['rgb'], raw['alpha'], portrait_box(raw['alpha'], data.input_size), data.input_size)['rgb']


def atomic_torch(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f'.{os.getpid()}.tmp')
    torch.save(obj, tmp)
    tmp.replace(path)


def setup(args):
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    load_rasterizer(args.cuda_extension)
    return yaml.safe_load(args.config.read_text())


def extract(args):
    cfg = setup(args)
    target_dir = args.target_cache
    folder = target_dir/'train'
    folder.mkdir(parents=True, exist_ok=True)
    data = CaptureProtocol(args, cfg)
    backbone, vae, time_embed = load_wan(args.wan_source, args.wan_checkpoint, args.wan_deps)
    teacher = WanUVAvatar(backbone, vae, time_embed, data.atlas, data.base_log_scale,
                          image_side=16, native_layout=data.layout, geometry=data.geometry,
                          coarse_to_fine=True).cuda().eval()
    state = torch.load(args.teacher, mmap=True, weights_only=True, map_location='cpu')
    p = state['provenance']
    assert p['protocol_sha256']==data.protocol_hash and p['gaussians']==len(data.atlas.face_ids)
    assert not any(p['canonical_geometry']['weights'].values()) and p['canonical_geometry']['coarse_to_fine']
    teacher.load_trainable_state(state['trainable'])
    del state
    teacher.requires_grad_(False)
    digest = file_sha256(args.teacher)
    train = data.data['train']
    ids = sorted(train.ids)
    random.Random(31609).shuffle(ids)
    my_ids = ids[args.shard::args.shards]
    signature = dict(teacher_sha256=digest, teacher_step=p.get('step',int(args.teacher.stem.split('-')[-1])),
                     protocol_sha256=data.protocol_hash, gaussians=len(data.atlas.face_ids),
                     patches=data.layout.num_tokens, features=259, selector='fixed-front-v1')
    if args.shard==0:
        atomic_json(target_dir/'source.json', dict(**signature,outfits=len(ids)))
        atomic_torch({k:v.detach().cpu().float() for k,v in teacher.head.cnn.state_dict().items()},
                     target_dir/'decoder.pt')
    def read(outfit):
        rng=random.Random('UV flow clean reference '+outfit)
        camera=rng.choice(data.front);stamp=rng.choice(train.document['outfits'][outfit]['times'])
        return body_reference(train,outfit,camera,stamp),[camera,stamp]
    @torch.no_grad()
    def pack(items):
        observations=list(data.pool.map(read,items))
        images=torch.stack([teacher.encode_image(obs[0].cuda()) for obs in observations])
        hidden=teacher.transform_tokens(images)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            feature=teacher.head.projection(hidden)
            coarse=teacher.head.coarse_head(hidden)
        clean=torch.cat([feature,coarse],-1).to(device='cpu',dtype=torch.float16)
        assert clean.shape==(len(items),1253,259) and torch.isfinite(clean).all()
        for outfit,row,obs in zip(items,clean,observations):
            atomic_torch(dict(features=row.clone(),outfit=outfit,reference=obs[1],source=digest),folder/f'{outfit}.pt')
    missing=[s for s in my_ids if not (folder/f'{s}.pt').exists()]
    print('extracting',args.shard,len(missing),signature,flush=True)
    for i in range(0,len(missing),4):
        pack(missing[i:i+4])
        if i%80==0:print('cached',args.shard,i+len(missing[i:i+4]),'of',len(missing),flush=True)
    atomic_json(target_dir/f'shard-{args.shard}.json',dict(**signature,count=len(my_ids),shards=args.shards))


def statistics(folder, ids):
    """Normalize each channel using only the training split, including coarse preactivations."""
    source=json.loads((folder/'source.json').read_text())
    total=0
    sums=squares=None
    for outfit in sorted(ids):
        record=torch.load(folder/'train'/f'{outfit}.pt',weights_only=True)
        if record['outfit']!=outfit or record['source']!=source['teacher_sha256']:raise ValueError(outfit)
        x=record['features'].double()
        if sums is None:sums=torch.zeros(x.shape[-1],dtype=torch.float64);squares=torch.zeros_like(sums)
        sums+=x.sum(0);squares+=x.square().sum(0);total+=len(x)
    mean=sums/total;std=(squares/total-mean.square()).clamp_min(1e-6).sqrt()
    atomic_torch(dict(mean=mean.float(),std=std.float(),source=source,count=len(ids)),folder/'normalization.pt')


if __name__=='__main__':
    parser=training_parser()
    parser.add_argument('--target-cache',type=Path,required=True)
    parser.add_argument('--teacher',type=Path,required=True)
    parser.add_argument('--shard',type=int,required=True)
    parser.add_argument('--shards',type=int,default=4)
    args=resolve_uv_arguments(parser,parser.parse_args())
    extract(args)

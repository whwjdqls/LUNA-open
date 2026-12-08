"""Run released LHM-Track body stages on the actual NeuMan PNG sequence."""
import argparse
import json
import subprocess
import sys
from pathlib import Path



def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('scene')
    p.add_argument('--benchmark', type=Path, required=True)
    p.add_argument('--weights', type=Path, required=True)
    p.add_argument('--body-fp32',action='store_true',help='Disable AMP only during Multi-HMR body inference')
    args = p.parse_args()
    base = args.benchmark / 'lhm_track/tracks' / args.scene
    if args.body_fp32:
        cached = base
        base = args.benchmark/'lhm_track_fp32/tracks'/args.scene
        base.mkdir(parents=True,exist_ok=True)
        for stage in ('imgs_png','bbox','samurai_seg','sapiens_pose'):
            src=cached/stage
            assert src.is_dir(),src
            if not (base/stage).exists():
                (base/stage).symlink_to(src,target_is_directory=True)
    observations = json.loads((args.benchmark / 'prep/neu' / args.scene / 'manifest.json').read_text())['observations']
    ordered = sorted(observations, key=lambda rec: int(Path(rec['rel']).stem))
    stems = [Path(r['rel']).stem for r in ordered]
    assert len(set(stems)) == len(stems)
    frames = base / 'imgs_png'
    frames.mkdir(parents=True, exist_ok=True)
    frame_map = {}
    for i, rec in enumerate(ordered, 1):
        idx = f'{i:05d}'
        dest = frames / (idx + '.png')
        src = Path(rec['path'])
        if not dest.exists():
            dest.symlink_to(src)
        assert dest.resolve() == src.resolve()
        frame_map[Path(rec['rel']).stem] = idx
    (base/'frame-map.json').write_text(json.dumps(frame_map,indent=2))
    def ensure(stage, ext):
        expected = {idx+ext for idx in frame_map.values()}
        return expected == {f.name for f in (base/stage).glob('*'+ext)}
    if not ensure('samurai_seg','.png'):
        from engine.predict_box import init_box_model, predict_box
        if not (base/'bbox/first_frame.txt').exists():
            predict_box(init_box_model(str(args.weights)), str(base))
        samurai = Path.cwd()/'engine/samurai'
        subprocess.run([sys.executable, 'scripts/demo.py','--video_path',str(frames),
                        '--txt_path',str(base/'bbox/first_frame.txt'),'--model_path',str(args.weights/'sam2/sam2.1_hiera_large.pt'),
                        '--output',str(base/'samurai_seg'),'--video_output_path',str(base/'samurai.mp4'),'--save_img'],cwd=samurai,check=True)
        assert ensure('samurai_seg','.png')
    if not ensure('sapiens_pose','.json'):
        checkpoint, = (args.weights/'sapiens/poses').glob('*.pt2')
        subprocess.run([sys.executable,'engine/sapiens_api/core/vis_pose.py',str(checkpoint),
                        '--num_keypoints','133','--batch-size','1','--input',str(frames),
                        '--output-root',str(base/'sapiens_pose'),'--radius','6','--kpt-thr','0.3'],check=True)
        for idx in frame_map.values():
            assert (base/'sapiens_pose'/(idx+'.json')).is_file()
    if not ensure('smplx_params','.json'):
        from engine.pose_estimation.video2motion import Video2MotionPipeline
        if args.body_fp32:
            import torch
            from engine.pose_estimation import video2motion
            torch.set_float32_matmul_precision('highest')
            @torch.no_grad()
            def forward_fp32(model, image, camera, det_thresh=0.3, nms_kernel_size=1,
                             pseudo_idx=None, max_dist=None):
                with torch.autocast('cuda',enabled=False):
                    return model(image.float(),is_training=False,nms_kernel_size=int(nms_kernel_size),
                                 det_thresh=det_thresh,K=camera.float(),idx=pseudo_idx,max_dist=max_dist)
            video2motion.forward_model=forward_fp32
        model = Video2MotionPipeline(str(args.weights/'human_model_files'), device='cuda:0',
                    kp_mode='sapiens', track_mode='samurai', is_smooth=False, pad_ratio=0.2, visualize=False)
        model(str(base), str(base.parent), 30)
    assert ensure('smplx_params','.json')
    print('Tracked',args.scene,len(ordered),flush=True)
if __name__=='__main__':
    main()

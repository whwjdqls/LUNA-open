import json
from unittest.mock import patch

import pytest
import torch

from luna_open.official_mvh import atomic_json
from uv_gaussian_avatar import evaluate_uv_flow as evaluation
from uv_gaussian_avatar import uv_flow


def test_fixed_selection_and_canary_batching():
    ids = evaluation.HISTORICAL + [str(200000 + i) for i in range(662)]
    assert evaluation.select_ids(ids, 'preview', None) == ids[:4]
    assert evaluation.select_ids(ids, 'full', None) == ids
    custom = [ids[3], ids[0], ids[-1]]
    assert evaluation.select_ids(ids, 'full', custom) == custom
    assert list(evaluation.batches(custom, 8)) == [[ids[0]], [ids[3], ids[-1]]]
    for invalid in ([ids[0], ids[0]], ['no-such-outfit']):
        with pytest.raises(ValueError):
            evaluation.select_ids(ids, 'full', invalid)
    obs = [[c, t] for t in (25, 75, 200) for c in evaluation.CAMERAS]
    groups = evaluation.target_groups({'targets': obs})
    assert list(groups) == [25, 75, 200]
    with pytest.raises(ValueError):
        evaluation.target_groups({'targets': obs[:-1]})


def test_batched_noise_matches_individual_reference_draw():
    class Schedule:
        timesteps = torch.tensor([3., 2., 1.])

        def step(self, velocity, timestep, state, return_dict):
            return (state - .05 * velocity,)

    def model(state, conditions, timestep):
        return state + timestep[:, None, None] * conditions[:, None, None]

    conditions = torch.tensor([1., 2., 3.])
    with patch.object(evaluation, 'wan_schedule', return_value=Schedule()), \
         patch.object(uv_flow, 'wan_schedule', return_value=Schedule()):
        batch = evaluation.sample_outfits(model, None, conditions, 8)
        expected = torch.cat([evaluation.sample_outfits(model, None, c[None], 8) for c in conditions])
        torch.testing.assert_close(batch, expected, atol=0, rtol=0)
        reverse = evaluation.sample_outfits(model, None, conditions.flip(0), 8).flip(0)
        torch.testing.assert_close(batch, reverse, atol=0, rtol=0)


def test_atomic_partial_and_full_aggregation(tmp_path):
    ids = evaluation.HISTORICAL + ['101234']
    meta = dict(step=10, variant='lora', evaluation_id='case', protocol_sha256='protocol', fixed_validation_sha256='fixed')
    for i, outfit in enumerate(ids):
        frames = [dict(scene=outfit, metrics={'psnr': 10 * i + n}) for n in range(12)]
        record = dict(outfit=outfit, evaluation_id='case', frames=frames)
        atomic_json(tmp_path / 'outfits' / f'{outfit}.json', record)
        if i < 4:
            (tmp_path / f'{outfit}.png').touch()
        evaluation.update_manifests(tmp_path, ids, [], meta)
        assert (tmp_path / 'qualitative.json').exists() == (i >= 3)
        assert (tmp_path / 'summary.json').exists() == (i == 4)
    gallery = json.loads((tmp_path / 'qualitative.json').read_text())
    assert [p['path'] for p in gallery['panels']] == [f'{o}.png' for o in ids[:4]]
    preview = json.loads((tmp_path / 'preview-summary.json').read_text())
    assert preview['views'] == 48 and preview['mean_over_scenes']['psnr'] == 20.5
    result = json.loads((tmp_path / 'summary.json').read_text())
    assert result['reference_count'] == 1 and result['outfits'] == 5 and result['views'] == 60
    assert result['mean_over_scenes']['psnr'] == 25.5
    assert result['fixed_validation_sha256'] == 'fixed'


def test_canary_blocks_mismatched_metrics(tmp_path):
    run, step = tmp_path, 100
    folder = run / 'evaluation-1ref' / f'{step:06d}'
    scores = dict.fromkeys(evaluation.METRICS, .5)
    scores['psnr'] = 15.
    obs = [[c, 25] for c in evaluation.CAMERAS]
    old = dict(step=step, observations=obs, outfit='100850', seed=331, metrics=scores)
    atomic_json(run / 'preview' / folder.name / 'summary.json', old)
    record = dict(step=step, first_pose_observations=obs, outfit='100850', seed=331, first_pose_metrics=scores.copy())
    evaluation.check_canary(run, folder, record)
    assert json.loads((folder / 'canary.json').read_text())['passed']
    record['first_pose_metrics']['psnr'] += .3
    with pytest.raises(ValueError):
        evaluation.check_canary(run, folder, record)

def test_gallery_expands_in_split_order_across_shards_and_resume(tmp_path):
    ids = evaluation.HISTORICAL + ['200005', '200006', '200007', '200008']
    meta = dict(step=12, variant='full', evaluation_id='a', protocol_sha256='p', fixed_validation_sha256='f')

    def commit(o, identity='a', image=True):
        atomic_json(tmp_path / 'outfits' / f'{o}.json', dict(
            outfit=o, evaluation_id=identity, frames=[dict(scene=o, metrics={'psnr': 12})] * 12))
        if image:
            (tmp_path / f'{o}.png').touch()

    def gallery():
        return evaluation.read(tmp_path / 'qualitative.json')['subject_ids']

    for outfit in ids[:4]:
        commit(outfit)
    evaluation.update_manifests(tmp_path, ids, [], meta)
    assert gallery() == ids[:4]
    commit(ids[6])
    (tmp_path / f'{ids[5]}.png').touch()  # PNG without a committed score
    commit(ids[4], image=False)  # Score without its PNG
    evaluation.update_manifests(tmp_path, ids, [], meta, gallery='all')
    assert gallery() == ids[:4] + [ids[6]]
    commit(ids[4])
    commit(ids[5])
    evaluation.update_manifests(tmp_path, ids, [], meta, gallery='all')
    assert gallery() == ids[:7]
    evaluation.update_manifests(tmp_path, ids, [], meta)  # Fixed-only rerun cannot truncate.
    assert gallery() == ids[:7]
    commit(ids[7], identity='wrong')
    with pytest.raises(ValueError, match='Unmatched gallery record'):
        evaluation.update_manifests(tmp_path, ids, [], meta, gallery='all')
    assert gallery() == ids[:7]
    commit(ids[7])
    evaluation.update_manifests(tmp_path, ids, [], meta, gallery='all')
    assert gallery() == ids


def test_media_backfill_preserves_original_score_and_rejects_drift(tmp_path):
    outfit = '100856'
    path = tmp_path / 'outfits' / f'{outfit}.json'
    record = dict(evaluation_id='e', outfit=outfit, reference={'camera': 1}, observations=[[2, 25]],
                  first_pose_observations=[[2, 25]], first_pose_metrics=dict.fromkeys(evaluation.METRICS, .5))
    evaluation.commit_outfit(tmp_path, tmp_path, record, None)
    before = path.read_bytes(), path.stat().st_mtime_ns
    new = dict(record, first_pose_metrics={**record['first_pose_metrics'], 'psnr': .501})
    png = tmp_path / '.temp.png'
    png.write_bytes(b'first')
    evaluation.commit_outfit(tmp_path, tmp_path, new, png)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert (tmp_path / f'{outfit}.png').read_bytes() == b'first'
    new['first_pose_metrics']['ssim'] += .1
    png.write_bytes(b'invalid')
    with pytest.raises(ValueError, match='backfill ssim differs'):
        evaluation.commit_outfit(tmp_path, tmp_path, new, png)
    assert (path.read_bytes(), path.stat().st_mtime_ns) == before
    assert (tmp_path / f'{outfit}.png').read_bytes() == b'first'

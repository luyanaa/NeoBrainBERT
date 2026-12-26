"""Exploratory frozen-checkpoint depth/norm/spatial readouts; originals immutable."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ['MNE_DONTWRITE_HOME'] = 'true'
import numpy as np
import torch
from safetensors.torch import load_file
from p0_1 import ROOT, REPO, config, now, sha, json_sha, EEGNeoBERT, _pool_representation
from neobert.eeg.block import RMSNorm

REPS = ('M-pre', 'M-post', 'L-pre', 'L-post')
READOUTS = tuple(f'V{i}' for i in range(7))
ARMS = ('C5', 'R0_seed42', 'R0_seed43', 'R0_seed44')
SEED = 20261225
DIMS = {'V0': 448, 'V1': 448, 'V2': 896, 'V3': 896, 'V4': 1792, 'V6': 1792}
NATIVE = {'M-pre': 'mid', 'L-post': 'last'}


def dump(relative, value):
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def representations(model, states):
    assert len(states) == 13
    return {'M-pre': states[5], 'M-post': model.norm(states[5]),
            'L-pre': states[11], 'L-post': states[12]}


def manual_norm(norm, hidden):
    x = hidden.float()
    return (x * torch.rsqrt(x.square().mean(-1, keepdim=True) + norm.eps)
            * norm.weight.float()).to(hidden.dtype)


def partition_montages(coords):
    """One label-independent electrode partition per exact coordinate montage."""
    n, times, channels, width = coords.shape
    assert width == 4 and times > 0
    members, row_ids, lookup = [], [], {}
    for i in range(n):
        xyz = np.asarray(coords[i, 0, :, :3], dtype=np.float32)
        if not np.array_equal(coords[i, :, :, :3], np.broadcast_to(xyz, (times, channels, 3))):
            raise AssertionError('Electrode coordinates vary across time tokens')
        key = hashlib.sha256(np.ascontiguousarray(xyz).tobytes()).hexdigest()
        if key not in lookup:
            x = xyz[:, 0]
            anatomical = [np.flatnonzero(x < -0.015), np.flatnonzero(x > 0.015),
                          np.flatnonzero(np.abs(x) <= 0.015)]
            counts = [len(g) for g in anatomical]
            assert sum(counts) == channels and min(counts) > 0
            perm = np.random.default_rng(SEED).permutation(channels)
            random = np.split(perm, np.cumsum(counts)[:-1])
            assert sorted(np.concatenate(random).tolist()) == list(range(channels))
            entry = {'montage_sha256': key, 'anatomical': [g.tolist() for g in anatomical],
                     'random': [g.tolist() for g in random], 'cardinalities': counts}
            entry['membership_sha256'] = json_sha(entry)
            lookup[key] = len(members)
            members.append(entry)
        row_ids.append(lookup[key])
    return members, np.asarray(row_ids, dtype=np.int64)


def random_masks(members, row_ids, times, channels, device):
    masks = np.zeros((len(row_ids), 3, times, channels), dtype=bool)
    for i, mid in enumerate(row_ids):
        for g, electrodes in enumerate(members[int(mid)]['random']):
            masks[i, g, :, electrodes] = True
    return torch.tensor(masks, device=device)


def random_pool(hidden, valid, masks):
    v = valid.reshape(len(hidden), -1)
    pools = []
    for group in range(3):
        weights = (masks[:, group].reshape(v.shape) & v).unsqueeze(-1).float()
        pools.append((hidden * weights).sum(1) / weights.sum(1).clamp_min(1))
    a, b, c = pools
    return torch.cat((a, b, a - b, c), dim=-1).cpu().numpy()


def derived(mean, lat):
    d = mean.shape[1]
    left_right, difference = lat[:, :2*d], lat[:, 2*d:3*d]
    return {'V0': mean, 'V1': difference, 'V2': left_right,
            'V3': np.concatenate((mean, difference), axis=1), 'V4': lat}


def norm_checks(model, states):
    reps = representations(model, states)
    torch.testing.assert_close(model.norm(states[11]), states[12], rtol=0, atol=0)
    result = {}
    for rep, pre in (('M-post', 'M-pre'), ('L-post', 'L-pre')):
        expected = manual_norm(model.norm, reps[pre])
        torch.testing.assert_close(reps[rep], expected, rtol=2e-4, atol=2e-5)
        result[rep] = float((reps[rep] - expected).abs().max().item())
    return reps, result


def verify():
    torch.set_num_threads(1)
    h = torch.tensor([[[2., 0.], [0., 1.], [3., 4.], [0., 0.]]])
    xyz = torch.tensor([[[[-.02, 0., 0., 0.], [.02, 0., 0., 0.],
                          [.015, 0., 0., 0.], [-.02, 0., 0., 0.]]]])
    valid = torch.tensor([[[True, True, True, False]]])
    mean, lat = _pool_representation(h, valid, xyz)
    np.testing.assert_allclose(mean, [[5/3, 5/3]])
    np.testing.assert_array_equal(lat, [[2., 0., 0., 1., 2., -1., 3., 4.]])
    ro = derived(mean, lat)
    np.testing.assert_array_equal(ro['V1'], [[2., -1.]])
    np.testing.assert_array_equal(ro['V2'], [[2., 0., 0., 1.]])
    np.testing.assert_array_equal(ro['V3'], np.concatenate((mean, ro['V1']), 1))
    reflected = xyz.clone()
    reflected[..., 0] *= -1
    reflected_mean, reflected_lat = _pool_representation(h, valid, reflected)
    np.testing.assert_array_equal(reflected_mean, mean)
    np.testing.assert_array_equal(reflected_lat[:, :2], lat[:, 2:4])
    np.testing.assert_array_equal(reflected_lat[:, 2:4], lat[:, :2])
    np.testing.assert_array_equal(reflected_lat[:, 4:6], -ro['V1'])
    norm = RMSNorm(2, 1e-5, use_native=False)
    norm.requires_grad_(False)
    with torch.no_grad():
        norm.weight.copy_(torch.tensor([1.5, .5]))
        tokenwise = norm(h)
        torch.testing.assert_close(tokenwise, manual_norm(norm, h))
        after_mean = norm(torch.tensor(mean))
        before_mean = torch.tensor(_pool_representation(tokenwise, valid, xyz)[0])
        assert not torch.allclose(before_mean, after_mean), 'Norm must precede pooling'
        fake = [h.clone() for _ in range(13)]
        fake[11] = h * 2
        fake[12] = norm(fake[11])
        class Model:
            pass
        model = Model(); model.norm = norm
        reps, _ = norm_checks(model, fake)
        assert reps['M-pre'] is fake[5] and reps['L-pre'] is fake[11]
    members, ids = partition_montages(xyz.numpy())
    members2, ids2 = partition_montages(xyz.numpy().copy())
    assert members == members2
    np.testing.assert_array_equal(ids, ids2)
    masks = random_masks(members, ids, 1, 4, 'cpu')
    assert torch.all(masks.sum(1) == 1)
    assert [int(masks[:, g].sum()) for g in range(3)] == members[0]['cardinalities']
    actual = random_pool(h, valid, masks)
    independent = []
    for electrodes in members[0]['random']:
        selected = [j for j in electrodes if bool(valid[0, 0, j])]
        independent.append(h[0, selected].mean(0).numpy() if selected else np.zeros(2))
    a, b, c = independent
    np.testing.assert_allclose(actual, np.concatenate((a, b, a-b, c))[None, :])
    # Changing observations cannot choose another partition: only coordinates enter.
    _ = random_pool(h * -7, valid, masks)
    assert partition_montages(xyz.numpy())[0] == members
    print(json.dumps({'status': 'passed', 'exploratory': True, 'checks': [
        'left_right_sign_midline_boundary_padding', 'all_derived_readouts',
        'tokenwise_checkpoint_norm', 'norm_before_pool_not_after', 'state_tuple_indices',
        'fixed_random_partition_membership_cardinalities', 'independent_random_pool',
        'partition_independent_of_observations']}))


def run(device, batch_size):
    if not 1 <= batch_size <= 8:
        raise ValueError('Unified-memory budget requires batch size 1..8')
    torch.set_num_threads(4)
    if device == 'mps' and not torch.backends.mps.is_available():
        raise RuntimeError('MPS unavailable; no silent CPU fallback')
    cfg, cfg_dict = config()
    patches = np.load(ROOT / 'data/p0_1/patches.npy', mmap_mode='r')
    coords = np.load(ROOT / 'data/p0_1/coords.npy', mmap_mode='r')
    rows = json.loads((ROOT / 'splits/p0_1_rows.json').read_text())
    assert len(rows) == 940 and patches.shape == (940, 8, 64, 128)
    assert coords.shape == (940, 8, 64, 4)
    assert np.isfinite(coords).all() and np.isfinite(patches).all()
    row_sha = sha(ROOT / 'splits/p0_1_rows.json')
    original = json.loads((ROOT / 'features/p0_1_manifest.json').read_text())
    old = {(r['checkpoint_id'], r['tap'], r['pooling']): r for r in original}
    members, row_ids = partition_montages(coords)
    entries, arm_checks = [], {}
    for arm in ARMS:
        start_time = time.perf_counter()
        weights = ROOT / f'checkpoints/{arm}/student.safetensors'
        weight_sha = sha(weights)
        torch.manual_seed(42 if arm == 'C5' else int(arm.removeprefix('R0_seed')))
        model = EEGNeoBERT(cfg).eval().requires_grad_(False)
        model.load_state_dict(load_file(str(weights)), strict=True)
        arrays = {rep: {ro: np.empty((940, dim), dtype=np.float32)
                        for ro, dim in DIMS.items()} for rep in REPS}
        with torch.inference_mode():
            p = torch.tensor(patches[:1]); c = torch.tensor(coords[:1])
            valid = torch.ones(p.shape[:3], dtype=torch.bool)
            cpu_states = model(p, coords=c, valid=valid, mask=None)
            cpu_reps, cpu_norm = norm_checks(model, cpu_states)
            cpu_reps = {k: v.clone() for k, v in cpu_reps.items()}
            del cpu_states
            model.to(device)
            dev_states = model(p.to(device), coords=c.to(device), valid=valid.to(device), mask=None)
            dev_reps, dev_norm = norm_checks(model, dev_states)
            parity = {}
            for rep in REPS:
                actual = dev_reps[rep].cpu()
                torch.testing.assert_close(actual, cpu_reps[rep], rtol=2e-3, atol=2e-4)
                parity[rep] = float((actual-cpu_reps[rep]).abs().max().item())
            del dev_states, dev_reps, cpu_reps
            for start in range(0, 940, batch_size):
                stop = min(start+batch_size, 940)
                p = torch.tensor(patches[start:stop], device=device)
                c = torch.tensor(coords[start:stop], device=device)
                valid = torch.ones(p.shape[:3], dtype=torch.bool, device=device)
                states = model(p, coords=c, valid=valid, mask=None)
                reps = representations(model, states)
                masks = random_masks(members, row_ids[start:stop], 8, 64, device)
                for rep, hidden in reps.items():
                    mean, lat = _pool_representation(hidden.float(), valid, c)
                    features = derived(mean, lat)
                    features['V6'] = random_pool(hidden.float(), valid, masks)
                    for ro, value in features.items():
                        arrays[rep][ro][start:stop] = value
                del states, reps, hidden, masks
                if start % (batch_size*20) == 0:
                    print('FEATURES', arm, stop, '/ 940 elapsed', round(time.perf_counter()-start_time, 1), flush=True)
        native_parity = {}
        for rep, tap in NATIVE.items():
            for ro, pool in (('V0', 'valid_mean'), ('V4', 'lateralized')):
                record = old[arm, tap, pool]
                path = ROOT / record['path']
                assert sha(path) == record['feature_sha256']
                assert record['weights_sha256'] == weight_sha and record['split_sha256'] == row_sha
                frozen = np.load(path, mmap_mode='r')
                np.testing.assert_allclose(arrays[rep][ro], frozen, rtol=2e-3, atol=2e-4)
                native_parity[f'{rep}/{ro}'] = float(np.max(np.abs(arrays[rep][ro]-frozen)))
                # Native C=1 input stays bitwise original; no regenerated rounding drift.
                arrays[rep][ro] = frozen
            arrays[rep].update(derived(arrays[rep]['V0'], arrays[rep]['V4']))
        for rep in REPS:
            paths = {}
            for ro in DIMS:
                array = arrays[rep][ro]
                assert array.shape == (940, DIMS[ro]) and np.isfinite(array).all()
                if rep in NATIVE and ro in ('V0', 'V4'):
                    pool = 'valid_mean' if ro == 'V0' else 'lateralized'
                    paths[ro] = old[arm, NATIVE[rep], pool]['path']
                else:
                    paths[ro] = f'features/p0_1x_{arm}_{rep}_{ro}.npy'
                    np.save(ROOT / paths[ro], array)
            paths['V5'] = paths['V4']
            for ro in READOUTS:
                path = ROOT / paths[ro]
                entries.append({'arm': arm, 'representation': rep, 'readout': ro,
                    'path': paths[ro], 'shape': list(arrays[rep]['V4' if ro == 'V5' else ro].shape),
                    'feature_sha256': sha(path), 'weights_sha256': weight_sha,
                    'depth': 6 if rep.startswith('M-') else 12,
                    'normalization': 'pre_final_norm' if rep.endswith('pre') else 'tokenwise_final_RMSNorm',
                    'intervention': 'diagnostic_non_native_intermediate_norm' if rep == 'M-post' else 'none',
                    'state_tuple_index': {'M-pre': 5, 'M-post': 5, 'L-pre': 11, 'L-post': 12}[rep],
                    'transform': 'train_only_standard_scaler_then_PCA448_then_standard_scaler' if ro == 'V5' else 'train_only_standard_scaler',
                    'split_sha256': row_sha, 'preprocess_sha256': rows[0]['preprocess_sha256'],
                    'device': device, 'dtype': 'float32', 'exploratory': True})
        arm_checks[arm] = {'weights_sha256': weight_sha, 'strict_load': True,
            'CPU_device_max_abs_by_rep': parity, 'CPU_manual_norm_max_abs': cpu_norm,
            'device_manual_norm_max_abs': dev_norm, 'native_regenerated_max_abs': native_parity,
            'native_features_bitwise_reused': True, 'elapsed_seconds': round(time.perf_counter()-start_time, 3)}
        del model, arrays, p, c, valid
        gc.collect()
        if device == 'mps':
            torch.mps.empty_cache()
    partition = {'seed': SEED, 'shared_across_arms_representations_time': True,
                 'label_use': False, 'montages': members, 'row_montage_indices': row_ids.tolist()}
    provenance = {'created_at': now(), 'split_name': 'legacy_s1_dev',
        'locked_test_evaluated': False, 'overlap_status': 'unresolved', 'pretraining_runs': 1,
        'rows_sha256': row_sha, 'patches_sha256': sha(ROOT / 'data/p0_1/patches.npy'),
        'coords_sha256': sha(ROOT / 'data/p0_1/coords.npy'),
        'model_config_sha256': sha(REPO / 'conf/eeg_pretraining_29m_musa.yaml'),
        'implementation_sha256': sha(Path(__file__)), 'model_config': cfg_dict}
    dump('features/p0_1x_manifest.json', {'analysis_status': 'exploratory_post_P0_1',
         'entries': entries, 'representations': list(REPS), 'readouts': list(READOUTS),
         'provenance': provenance, 'random_partition': partition})
    dump('diagnostics/p0_1x_features_validation.json', {'status': 'passed', 'exploratory': True,
         'completed_at': now(), 'feature_entries': len(entries), 'arm_checks': arm_checks,
         'random_partition': partition, 'all_finite': True, 'provenance': provenance})
    print(json.dumps({'status': 'passed', 'exploratory': True, 'feature_entries': len(entries),
                      'montages': len(members), 'completed_at': now()}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify', action='store_true')
    parser.add_argument('--device', choices=('cpu', 'mps'), default='mps')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.verify:
        verify()
    else:
        run(args.device, args.batch_size)

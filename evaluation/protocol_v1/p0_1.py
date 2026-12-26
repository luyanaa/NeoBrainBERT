"""Isolated P0-1 MI development evaluation; never opens a live trainer."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from enum import IntEnum
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import pickle
import sys
import time
import types

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
sys.path.insert(0, str(REPO))
os.environ['MNE_DONTWRITE_HOME'] = 'true'
os.environ['MNE_DATA'] = str(ROOT / 'data/eegmmidb_raw')
sys.dont_write_bytecode = True

import numpy as np
import torch
import yaml
from safetensors.torch import save_file, load_file
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from scripts.run_eegmmidb_ablation import (
    _select_subjects, _read_and_standardize_raw, _extract_coords_from_raw,
    _epoch_tokens, _eegbci_run_path, _pool_representation,
)

SUBJECTS = [1, 3, 5, 19, 26, 28, 29, 34, 38, 39, 47, 51, 56, 57, 62, 80, 82, 84, 86, 104, 109]
SEEDS = [42, 43, 44]
TAPS = {'mid': (5, 6, 'pre_final_norm'), 'last': (12, 12, 'final_norm')}
PREPROCESS = {
    'source': 'scripts/run_eegmmidb_ablation.py:_epoch_tokens',
    'dataset': 'eegmmidb/1.0.0', 'runs': [4, 8, 12],
    'annotations': {'T1': 0, 'T2': 1}, 'epoch_tmin': 0.0, 'epoch_tmax_inclusive': 4.0,
    'target_sfreq': 256, 'patch_len': 128, 'epoch_samples': 1024,
    'bandpass': [0.5, 45.0], 'notch': [50.0, 60.0], 'reference': 'average',
    'normalization': 'robust', 'clamp': 10.0, 'asinh': False,
    'channels': 'all 64 EEG; standard_1005 montage; canonical RAS metres',
    'truncation': 'preprocess native inclusive epoch, take first 1024 resampled samples',
}


def now():
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def json_sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def emit(path, obj):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def config():
    obj = yaml.safe_load((REPO / 'conf/eeg_pretraining_29m_musa.yaml').read_text())['model']
    obj.pop('model_type')
    return EEGModelConfig(**obj), obj


class ZeroStageEnum(IntEnum):
    disabled = 0
    optimizer_states = 1
    gradients = 2
    weights = 3
    max_stage = 3


@dataclass
class fragment_address:
    numel: int
    start: int


class LossScaler:
    """Serialized metadata container only; optimizer/loss scaling is never run."""


class CheckpointUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        metadata = {
            ('deepspeed.runtime.zero.config', 'ZeroStageEnum'): ZeroStageEnum,
            ('deepspeed.utils.tensor_fragment', 'fragment_address'): fragment_address,
            ('deepspeed.runtime.fp16.loss_scaler', 'LossScaler'): LossScaler,
        }
        if (module, name) in metadata:
            return metadata[module, name]
        return super().find_class(module, name)


PICKLE = types.ModuleType('checkpoint_metadata_pickle')
PICKLE.Unpickler = CheckpointUnpickler
PICKLE.load = pickle.load


def checkpoint_load(path):
    return torch.load(path, map_location='cpu', weights_only=False, mmap=True, pickle_module=PICKLE)


def prepare():
    src = ROOT / 'checkpoints/C5_l0'
    manifest = json.loads((src / 'manifest.json').read_text())
    assert sha(src / 'manifest.json') == (src / 'COMMITTED').read_text().strip()
    assert (src / 'COMMITTED').read_text().strip() == 'fc29d158509227826d9d18142b07fcc330e84db1914a57f21747bfb3740ed1ed'
    for name, digest in manifest.items():
        assert sha(src / name) == digest, f'checksum mismatch: {name}'
    state = checkpoint_load(src / 'pytorch_model/mp_rank_00_model_states.pt')
    rank_states = [checkpoint_load(src / f'pytorch_model/bf16_zero_pp_rank_{r}_mp_rank_00_optim_states.pt')['optimizer_state_dict'] for r in range(4)]
    for rank in rank_states:
        assert rank['zero_stage'] == 2
        count = rank['partition_count']
        assert (max(count) if isinstance(count, list) else count) == 4
    shapes = state['param_shapes']
    recovered = {}
    group_records = []
    for g, group in enumerate(shapes):
        partitions = [rank['single_partition_of_fp32_groups'][g] for rank in rank_states]
        assert all(p.dtype == torch.float32 for p in partitions)
        flat = torch.cat(partitions)
        paddings = rank_states[0].get('param_alignment_paddings')
        padding = None if paddings is None else paddings[g]
        if padding is not None:
            assert len(padding) == len(group)
        offset = 0
        for i, (name, shape) in enumerate(group.items()):
            n = math.prod(shape)
            if name.startswith('trunk.'):
                recovered[name.removeprefix('trunk.')] = flat[offset:offset+n].view(shape).clone()
            offset += n + (0 if padding is None else padding[i])
        # Same ZeRO-2 trailing alignment validation as checkpoint zero_to_fp32.py.
        assert math.ceil(offset / 8) == math.ceil(flat.numel() / 8)
        group_records.append({'group': g, 'parameters': len(group), 'consumed_numel': offset, 'available_numel': flat.numel()})
    for name in state['buffer_names']:
        if name.startswith('trunk.'):
            t = state['module'][name]
            recovered[name.removeprefix('trunk.')] = t.float() if t.is_floating_point() else t
    for alias, original in state['shared_params'].items():
        if alias.startswith('trunk.'):
            recovered[alias.removeprefix('trunk.')] = recovered[original.removeprefix('trunk.')].clone()
    cfg, cfg_dict = config()
    model = EEGNeoBERT(cfg)
    model.load_state_dict(recovered, strict=True)
    parameter_count = sum(p.numel() for p in model.parameters())
    max_diff = 0.0
    mismatched_rounding = []
    for key, tensor in recovered.items():
        bf16 = state['module']['trunk.' + key]
        if bf16.dtype == torch.bfloat16:
            max_diff = max(max_diff, (tensor - bf16.float()).abs().max().item())
            if not torch.equal(tensor.to(torch.bfloat16), bf16):
                mismatched_rounding.append(key)
    assert not mismatched_rounding, mismatched_rounding
    out = ROOT / 'checkpoints/C5/student.safetensors'
    out.parent.mkdir(parents=True, exist_ok=True)
    save_file(recovered, str(out), metadata={'checkpoint': 'C5', 'source': 'four ZeRO-2 fp32 master parameter shards', 'step': '19872'})
    lineage = {
        'created_at': now(), 'checkpoint_id': 'C5', 'step': 19872, 'generation': 1090,
        'source_manifest_sha256': sha(src / 'manifest.json'), 'verified_source_files': manifest,
        'reconstruction': 'ZeRO-2 rank concatenation per ordered parameter group; fp32 master values, not bf16 upcast',
        'metadata_unpickling': 'only LossScaler, ZeroStageEnum, fragment_address class metadata remapped; no optimizer execution',
        'groups': group_records, 'parameter_count': parameter_count, 'strict_load': True,
        'bf16_roundtrip_exact': True, 'max_abs_fp32_vs_saved_bf16': max_diff,
        'student_sha256': sha(out), 'model_config': cfg_dict,
        'model_config_sha256': sha(REPO / 'conf/eeg_pretraining_29m_musa.yaml'),
        'pretraining_runs': 1,
    }
    emit('checkpoints/C5/lineage.json', lineage)
    audit = {
        'created_at': now(), 'overlap_status': 'unresolved',
        'pretraining_exposure_sha256': sha(src / 'exposure_state.npz'),
        'dataset_manifest_sha256': sha(ROOT / 'checkpoints/provenance/dataset_manifest.json'),
        'identity_audit': 'Pinned generation 1090 registry checked; explicit dataset names absent; source-alias/release/dedup audit remains unresolved.',
        'claim_limit': 'Legacy S1 development description only; no OOD or locked-test claim.',
    }
    pin = ROOT / 'checkpoints/provenance/C5_pin'
    ds = json.loads((pin / 'build_meta.json').read_text())
    assert ds['generation'] == 1090
    assert sha(pin / 'splits.json') == ds['splits_sha256']
    split = json.loads((pin / 'splits.json').read_text())
    assert not set(split['train_subjects']) & set(split['val_subjects'])
    audit['pinned_build_meta_sha256'] = sha(pin / 'build_meta.json')
    audit['pinned_splits_sha256'] = sha(pin / 'splits.json')
    audit['pinned_train_subjects'] = len(split['train_subjects'])
    audit['pinned_val_subjects'] = len(split['val_subjects'])
    registry = ds['identity_registry']['dataset']
    audit['explicit_eegmmidb_registry_matches'] = {k: v for k, v in registry.items() if any(t in k.lower() for t in ('eegmmidb', 'physionetmi', 'eegbci'))}
    audit['registry_generation'] = ds['generation']
    audit['registry_datasets'] = len(registry)
    emit('splits/p0_1_e0_audit.json', audit)
    print('PREPARED', parameter_count, 'parameters;', len(manifest), 'source hashes verified;', sha(out), flush=True)


def dataset():
    import mne
    assert _select_subjects(105, 42)[2] == SUBJECTS
    cfg, _ = config()
    prep = dict(PREPROCESS)
    prep['implementation_hashes'] = {name: sha(REPO / name) for name in ['scripts/run_eegmmidb_ablation.py', 'neobert/eeg/data.py']}
    digest = json_sha(prep)
    emit('splits/p0_1_preprocess.json', prep)
    centres = (torch.arange(8, dtype=torch.float32) * 128 + 64 - 512) / 256
    patches, coordinates, rows, coverage = [], [], [], []
    for subject in SUBJECTS:
        for run in PREPROCESS['runs']:
            path = _eegbci_run_path(ROOT / 'data/eegmmidb_raw', subject, run)
            assert path.is_file(), f'missing MI run: {path}'
            raw = _read_and_standardize_raw(str(path))
            sfreq = float(raw.info['sfreq'])
            assert sfreq >= 159.0 and len(raw.ch_names) == 64
            events, event_id = mne.events_from_annotations(raw, event_id={'T1': 0, 'T2': 1}, verbose=False)
            epochs = mne.Epochs(raw, events, event_id=event_id, tmin=0.0, tmax=4.0, baseline=None, preload=True, verbose=False)
            xyz = _extract_coords_from_raw(raw)
            source_digest = sha(path)
            per_class = [0, 0]
            for signal, event in zip(epochs.get_data() * 1e6, epochs.events, strict=True):
                label = int(event[-1])
                p, c = _epoch_tokens(signal, sfreq, xyz, raw.ch_names, subject, 1024, 128, centres)
                assert p.shape == (8, 64, 128) and torch.isfinite(p).all()
                patches.append(p.numpy()); coordinates.append(c.numpy())
                recording = f'eegmmidb/1.0.0/S{subject:03d}R{run:02d}'
                start = round(int(event[0]) * 256 / sfreq)
                uid = f'{recording}:{start}-{start+1024}'
                rows.append({
                    'row_uid': uid, 'row_index': len(rows), 'subject': subject, 'run': run,
                    'dataset_id': 'eegmmidb/1.0.0', 'canonical_subject_id': f'eegmmidb:S{subject:03d}',
                    'recording_uid': recording, 'window_uid': uid, 'start_sample': start, 'stop_sample': start+1024,
                    'sampling_frequency': 256, 'native_start_sample': int(event[0]),
                    'split': 'dev', 'split_name': 'legacy_s1_dev', 'label': label,
                    'label_source': 'EDF annotation T1=left fist imagery=0; T2=right fist imagery=1; runs4/8/12',
                    'source_sha256': source_digest, 'preprocess_sha256': digest, 'overlap_status': 'unresolved',
                })
                per_class[label] += 1
            assert all(per_class), (subject, run, per_class)
            coverage.append({'subject': subject, 'run': run, 'path': str(path.relative_to(ROOT)), 'source_sha256': source_digest,
                             'trials': len(epochs), 'per_class': per_class, 'annotation_events': len(events),
                             'drop_log': [list(x) for x in epochs.drop_log if x], 'complete': True})
        print('DECODED', subject, 'cumulative trials', len(rows), flush=True)
    assert len({r['window_uid'] for r in rows}) == len(rows)
    data_dir = ROOT / 'data/p0_1'; data_dir.mkdir(parents=True, exist_ok=True)
    np.save(data_dir / 'patches.npy', np.stack(patches))
    np.save(data_dir / 'coords.npy', np.stack(coordinates))
    emit('splits/p0_1_rows.json', rows)
    emit('splits/p0_1_coverage.json', {'subjects': SUBJECTS, 'n_subjects': len(SUBJECTS), 'n_recordings': len(coverage),
        'n_trials': len(rows), 'files': coverage, 'missing_runs': [], 'missing_subjects': [],
        'split_name': 'legacy_s1_dev', 'locked_test_evaluated': False, 'split_sha256': sha(ROOT / 'splits/p0_1_rows.json')})
    print('DATASET COMPLETE', len(rows), flush=True)


def features(device, batch_size):
    cfg, cfg_dict = config()
    data_dir = ROOT / 'data/p0_1'
    patches = np.load(data_dir / 'patches.npy', mmap_mode='r')
    coords = np.load(data_dir / 'coords.npy', mmap_mode='r')
    rows = json.loads((ROOT / 'splits/p0_1_rows.json').read_text())
    row_sha = sha(ROOT / 'splits/p0_1_rows.json')
    manifests = []
    for arm in ['C5'] + [f'R0_seed{s}' for s in SEEDS]:
        seed = None if arm == 'C5' else int(arm.removeprefix('R0_seed'))
        torch.manual_seed(42 if seed is None else seed)
        model = EEGNeoBERT(cfg).eval()
        if arm == 'C5':
            weights = ROOT / 'checkpoints/C5/student.safetensors'
            model.load_state_dict(load_file(str(weights)), strict=True)
        else:
            weights = ROOT / f'checkpoints/{arm}/student.safetensors'
            weights.parent.mkdir(parents=True, exist_ok=True)
            save_file(model.state_dict(), str(weights), metadata={'initialization_seed': str(seed), 'pretraining': 'none'})
        weight_sha = sha(weights)
        model.requires_grad_(False)
        acc = {pool: {tap: np.empty((len(rows), 448 if pool == 'valid_mean' else 1792), np.float32) for tap in TAPS}
               for pool in ['valid_mean', 'lateralized']}
        # A real-data CPU/MPS numerical affordance, checked before any readout.
        p = torch.tensor(patches[:1]); c = torch.tensor(coords[:1]); v = torch.ones(p.shape[:3], dtype=torch.bool)
        with torch.inference_mode():
            cpu_states = model(p, coords=c, valid=v, mask=None)
            assert len(cpu_states) == 13
            cpu_readouts = {tap: cpu_states[spec[0]].clone() for tap, spec in TAPS.items()}
            del cpu_states
            model.to(device)
            device_states = model(p.to(device), coords=c.to(device), valid=v.to(device), mask=None)
            parity = {}
            for tap, spec in TAPS.items():
                out = device_states[spec[0]].cpu()
                delta = (out - cpu_readouts[tap]).abs()
                parity[tap] = {'max_abs': delta.max().item(), 'rms': delta.square().mean().sqrt().item()}
                torch.testing.assert_close(out, cpu_readouts[tap], rtol=2e-3, atol=2e-4)
            del device_states, cpu_readouts
            start_time = time.perf_counter()
            for start in range(0, len(rows), batch_size):
                stop = min(start+batch_size, len(rows))
                p = torch.tensor(patches[start:stop], device=device)
                c = torch.tensor(coords[start:stop], device=device)
                v = torch.ones(p.shape[:3], dtype=torch.bool, device=device)
                states = model(p, coords=c, valid=v, mask=None)
                for tap, spec in TAPS.items():
                    mean, lat = _pool_representation(states[spec[0]].float(), v, c)
                    acc['valid_mean'][tap][start:stop] = mean
                    acc['lateralized'][tap][start:stop] = lat
                del states
                if start % (batch_size*20) == 0:
                    print('FEATURES', arm, stop, '/', len(rows), 'elapsed', round(time.perf_counter()-start_time, 1), flush=True)
        emit(f'diagnostics/{arm}_device_parity.json', {'device': device, 'tolerance': {'rtol': 0.002, 'atol': 0.0002}, 'taps': parity})
        for pool, taps in acc.items():
            for tap, arr in taps.items():
                assert np.isfinite(arr).all()
                path = ROOT / f'features/{arm}_{pool}_{tap}.npy'
                np.save(path, arr)
                manifests.append({'checkpoint_id': arm, 'weights_sha256': weight_sha, 'component': 'student' if seed is None else 'random',
                    'depth': TAPS[tap][1], 'normalization': TAPS[tap][2], 'pooling': pool, 'mask_policy': 'none; all native 64 channels valid',
                    'split_sha256': row_sha, 'preprocess_sha256': rows[0]['preprocess_sha256'], 'intervention': 'none', 'seed': seed,
                    'dtype': 'float32', 'shape': list(arr.shape), 'row_index_sha256': row_sha, 'feature_sha256': sha(path),
                    'path': str(path.relative_to(ROOT)), 'tap': tap, 'state_tuple_index': TAPS[tap][0], 'parameter_count': sum(p.numel() for p in model.parameters()),
                    'model_config': cfg_dict, 'device': device})
        del model, acc
        gc.collect()
        if device == 'mps': torch.mps.empty_cache()
    emit('features/p0_1_manifest.json', manifests)


def probe():
    from p0_1_probe import evaluate
    rows = json.loads((ROOT / 'splits/p0_1_rows.json').read_text())
    manifests = json.loads((ROOT / 'features/p0_1_manifest.json').read_text())
    arrays = {}
    hashes = {}
    for item in manifests:
        path = ROOT / item['path']
        assert sha(path) == item['feature_sha256']
        arm, pool, tap = item['checkpoint_id'], item['pooling'], item['tap']
        arrays.setdefault(arm, {}).setdefault(pool, {})[tap] = np.load(path, mmap_mode='r')
        hashes[f'{arm}/{pool}/{tap}'] = item['feature_sha256']
    result = evaluate(arrays, np.array([r['label'] for r in rows]), np.array([r['subject'] for r in rows]), rows, ROOT, hashes)
    result['completed_at'] = now()
    result['coverage'] = json.loads((ROOT / 'splits/p0_1_coverage.json').read_text())
    result['lineage'] = json.loads((ROOT / 'checkpoints/C5/lineage.json').read_text())
    result['e0_audit'] = json.loads((ROOT / 'splits/p0_1_e0_audit.json').read_text())
    result['versions'] = {k: importlib.metadata.version(k) for k in ['torch', 'numpy', 'scikit-learn', 'mne', 'scipy', 'safetensors']}
    emit('reports/p0_1_results.json', result)
    print('P0-1 RESULTS', result.get('comparisons', result.get('summary', 'saved')), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=['prepare', 'dataset', 'features', 'probe'])
    parser.add_argument('--device', choices=['cpu', 'mps'], default='mps')
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(4)
    if args.stage == 'prepare': prepare()
    elif args.stage == 'dataset': dataset()
    elif args.stage == 'features': features(args.device, args.batch_size)
    else: probe()

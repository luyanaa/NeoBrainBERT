"""Independent exploratory artifact validation, without modifying originals."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import os
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_var] = '1'
import joblib
import numpy as np
from p0_1x_report import subject_metrics
from p0_1_probe import _sha256_json

ROOT = Path(__file__).resolve().parent


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def verify_frozen():
    source = ROOT / 'diagnostics/p0_1x_original_full_fingerprints.json'
    entries = json.loads(source.read_text())
    for path, expected in entries.items():
        if sha(path) != expected:
            raise AssertionError(f'Original artifact changed: {path}')
    protected = ROOT / 'diagnostics/protected_final.sha256'
    count = 0
    for line in protected.read_text().splitlines():
        if not line.strip():
            continue
        expected, path = line.split(maxsplit=1)
        path = path.removeprefix('*')
        if sha(path) != expected:
            raise AssertionError(f'Protected artifact changed: {path}')
        count += 1
    return {'original_artifacts': len(entries), 'protected_artifacts': count, 'all_sha256_unchanged': True}


def finite_json(value, path='root'):
    if isinstance(value, dict):
        for k, v in value.items():
            finite_json(v, f'{path}.{k}')
    elif isinstance(value, list):
        for i, v in enumerate(value):
            finite_json(v, f'{path}[{i}]')
    elif isinstance(value, float) and not np.isfinite(value):
        raise AssertionError(f'Non-finite value at {path}')


def verify_features():
    manifest = json.loads((ROOT / 'features/p0_1x_manifest.json').read_text())
    finite_json(manifest)
    entries = manifest['entries']
    lookup = {(r['arm'], r['representation'], r['readout']): r for r in entries}
    expected = {(a, r, f'V{i}') for a in ('C5', 'R0_seed42', 'R0_seed43', 'R0_seed44') for r in ('M-pre', 'M-post', 'L-pre', 'L-post') for i in range(7)}
    assert set(lookup) == expected and len(entries) == len(expected), 'Incomplete or duplicate feature manifest'
    dims = {'V0': 448, 'V1': 448, 'V2': 896, 'V3': 896, 'V4': 1792, 'V5': 1792, 'V6': 1792}
    cached = {}
    for key, row in lookup.items():
        path = ROOT / row['path']
        if path not in cached:
            assert sha(path) == row['feature_sha256']
            cached[path] = np.load(path, mmap_mode='r')
            assert np.isfinite(cached[path]).all()
        array = cached[path]
        assert list(array.shape) == row['shape'] == [940, dims[row['readout']]]
        assert row['weights_sha256'] == sha(ROOT / 'checkpoints' / row['arm'] / 'student.safetensors')
        if row['readout'] == 'V5':
            assert row['path'] == lookup[key[0], key[1], 'V4']['path']
            assert 'PCA448' in row['transform']
    for arm, rep in {(a, r) for a, r, _ in expected}:
        def get(v):
            return cached[ROOT / lookup[arm, rep, v]['path']]
        lat = get('V4')
        np.testing.assert_allclose(get('V1'), lat[:, 896:1344], atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(get('V2'), lat[:, :896], atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(get('V3')[:, :448], get('V0'), atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(get('V3')[:, 448:], get('V1'), atol=2e-6, rtol=2e-5)
        np.testing.assert_allclose(lat[:, 896:1344], lat[:, :448] - lat[:, 448:896], atol=2e-6, rtol=2e-5)
        for native_rep, tap in (('M-pre', 'mid'), ('L-post', 'last')):
            if rep == native_rep:
                for readout, pooling in (('V0', 'valid_mean'), ('V4', 'lateralized')):
                    original = np.load(ROOT / 'features' / f'{arm}_{pooling}_{tap}.npy', mmap_mode='r')
                    np.testing.assert_array_equal(get(readout), original)
    return lookup, {'feature_entries': len(entries), 'unique_arrays': len(cached), 'all_finite': True, 'native_arrays_bitwise_equal': True}


def _model_parts(model):
    """Decode the original and extension's explicit ordered transform payloads."""
    steps = [model['scaler']]
    if model.get('pca') is not None:
        steps.extend((model['pca'], model['post_scaler']))
    return model['classifier'], steps


def _verify_scalers(model, x_train, y_train, readout):
    classifier, steps = _model_parts(model)
    x = x_train
    pca_count = 0
    for step in steps:
        if hasattr(step, 'var_'):
            assert np.all(np.asarray(step.n_samples_seen_) == len(x))
            np.testing.assert_allclose(step.mean_, np.mean(x, axis=0, dtype=np.float64), atol=1e-7, rtol=1e-6)
            np.testing.assert_allclose(step.var_, np.var(x.astype(np.float64, copy=False), axis=0), atol=1e-6, rtol=1e-5)
        elif hasattr(step, 'components_'):
            assert readout == 'V5' and step.n_components_ == 448
            assert len(x) >= 448 and step.n_samples_ == len(x)
            np.testing.assert_allclose(step.mean_, np.mean(x, axis=0), atol=2e-5, rtol=1e-4)
            np.testing.assert_allclose(step.components_ @ step.components_.T, np.eye(448), atol=5e-5, rtol=1e-4)
            pca_count += 1
        else:
            raise AssertionError(f'Unexpected preprocessing transform {type(step).__name__}')
        x = step.transform(x)
    assert pca_count == (1 if readout == 'V5' else 0)
    assert classifier.C > 0 and classifier.max_iter == 5000 and np.max(classifier.n_iter_) < 5000
    assert classifier.solver == 'lbfgs' and classifier.penalty == 'l2' and classifier.tol == 1e-4
    assert classifier.class_weight is None
    assert classifier.n_features_in_ == (448 if readout == 'V5' else x_train.shape[1])
    np.testing.assert_array_equal(classifier.classes_, np.unique(y_train))
    return classifier, steps


def _verify_inner(model, nested, fold, feature, subjects, readout):
    audit = model['inner_audit']
    assert audit['nested_fold_split_sha256'] == nested['nested_fold_split_sha256']
    assert len(audit['inner_folds']) == nested['n_inner_folds'] == 4
    assert audit['c_grid'] == [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
    outer_train = set(fold['train_row_indices'])
    outer_test_subjects = set(fold['test_subjects'])
    seen_val = []
    for actual, expected in zip(audit['inner_folds'], nested['inner_folds'], strict=True):
        tr, va = expected['train_row_indices'], expected['val_row_indices']
        assert set(tr).isdisjoint(va) and set(tr) | set(va) == outer_train
        assert set(actual['train_subjects']) == set(subjects[tr].tolist()) == set(expected['train_subjects'])
        assert set(actual['val_subjects']) == set(subjects[va].tolist()) == set(expected['val_subjects'])
        assert set(actual['train_subjects']).isdisjoint(actual['val_subjects'])
        assert outer_test_subjects.isdisjoint(actual['train_subjects'] + actual['val_subjects'])
        ta = actual['transform_audit']
        assert actual['train_row_indices_sha256'] == _sha256_json(tr)
        assert actual['val_row_indices_sha256'] == _sha256_json(va)
        assert ta['bounds']['train_row_indices_sha256'] == _sha256_json(tr)
        assert ta['bounds']['eval_row_indices_sha256'] == _sha256_json(va)
        assert ta['bounds']['n_train_samples'] == len(tr)
        assert ta['bounds']['n_eval_samples'] == len(va)
        x = np.asarray(feature[tr], dtype=np.float64)
        if readout == 'V5':
            assert ta['raw_scaler_n_samples_seen'] == ta['post_scaler_n_samples_seen'] == len(tr)
            assert ta['pca_n_samples'] == len(tr) >= 448
            assert ta['pca_n_components_actual'] == ta['pca_n_components_requested'] == ta['output_dim'] == 448
            mean_key, var_key = 'raw_scaler_mean_sha256', 'raw_scaler_var_sha256'
        else:
            assert ta['scaler_n_samples_seen'] == len(tr)
            mean_key, var_key = 'scaler_mean_sha256', 'scaler_var_sha256'
        # Reconstruct train-only sufficient statistics independently of the producer.
        mean = np.sum(x, axis=0) / len(tr)
        assert hashlib.sha256(np.ascontiguousarray(mean).tobytes()).hexdigest() == ta[mean_key]
        centered = x - mean
        correction = np.sum(centered, axis=0)
        variance = (np.sum(centered * centered, axis=0) - correction ** 2 / len(tr)) / len(tr)
        assert hashlib.sha256(np.ascontiguousarray(variance).tobytes()).hexdigest() == ta[var_key]
        seen_val.extend(va)
    assert sorted(seen_val) == sorted(outer_train)
    for c, score in audit['c_scores'].items():
        per_subject = audit['c_per_subject_ba'][c]
        assert set(map(int, per_subject)) == set(fold['train_subjects'])
        assert all(np.isfinite(v) for v in per_subject.values())
        np.testing.assert_allclose(score, np.mean(list(per_subject.values())), atol=1e-15, rtol=0)
    choice = min(audit['c_grid'], key=lambda c: (-audit['c_scores'][repr(c)], c))
    assert choice == audit['selected_C'] == model['classifier'].C


def verify_oof(lookup):
    path = ROOT / 'predictions/p0_1x_oof.csv'
    rows = json.loads((ROOT / 'splits/p0_1_rows.json').read_text())
    folds = json.loads((ROOT / 'splits/p0_1_folds.json').read_text())['folds_by_readout_seed']
    nested_folds = json.loads((ROOT / 'splits/p0_1x_nested_folds.json').read_text())['nested_by_readout_seed']
    subject_array = np.asarray([r['subject'] for r in rows], dtype=np.int64)
    subjects, metrics = subject_metrics(path, rows)
    labels = np.array([r['label'] for r in rows], dtype=np.int64)
    old_oof = {}
    with (ROOT / 'predictions/p0_1_mi_oof.csv').open(newline='') as handle:
        for row in csv.DictReader(handle):
            old_oof[row['arm'], row['pooling'], row['tap'], row['readout_seed'], int(row['row_index'])] = row
    by_model = defaultdict(list)
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            by_model[row['model_path']].append(row)
    cache = {}
    max_error = 0.0
    predictions_checked = 0
    pipelines_checked = 0
    inner_models_checked = 0
    for model_path, predictions in by_model.items():
        first = predictions[0]
        key = first['arm'], first['representation'], first['readout']
        feature_path = ROOT / lookup[key]['path']
        if feature_path not in cache:
            cache[feature_path] = np.load(feature_path, mmap_mode='r')
        feature = cache[feature_path]
        seed = first['readout_seed']
        fold_index = int(first.get('outer_fold', first.get('fold')))
        fold = next(f for f in folds[str(seed)]['folds'] if int(f['fold']) == fold_index)
        train = np.array(fold['train_row_indices'], dtype=np.int64)
        test = np.array(fold['test_row_indices'], dtype=np.int64)
        assert not set(fold['train_subjects']) & set(fold['test_subjects'])
        model = joblib.load(ROOT / model_path)
        assert sha(ROOT / model_path) == first['model_sha256']
        native_dtype = first['reused_from_p0_1'] == 'true'
        x_train = feature[train] if native_dtype else np.asarray(feature[train], dtype=np.float64)
        assert all(r['reused_from_p0_1'] == first['reused_from_p0_1'] for r in predictions)
        classifier, steps = _verify_scalers(model, x_train, labels[train], key[2])
        if model.get('mode') == 'nested_C':
            _verify_inner(model, nested_folds[str(seed)][str(fold_index)], fold, feature, subject_array, key[2])
            inner_models_checked += 1
        for mode in {r['mode'] for r in predictions}:
            group = [r for r in predictions if r['mode'] == mode]
            idx = np.array([int(r['row_index']) for r in group], dtype=np.int64)
            np.testing.assert_array_equal(np.sort(idx), np.sort(test))
            assert all((r['arm'], r['representation'], r['readout'], r['readout_seed'], int(r.get('outer_fold', r.get('fold')))) == (*key, seed, fold_index) for r in group)
            x = feature[idx] if native_dtype else np.asarray(feature[idx], dtype=np.float64)
            for step in steps:
                x = step.transform(x)
            expected_prob = classifier.predict_proba(x)
            actual_prob = np.array([[float(r['prob_0']), float(r['prob_1'])] for r in group])
            error = float(np.max(np.abs(expected_prob - actual_prob)))
            max_error = max(max_error, error)
            np.testing.assert_allclose(expected_prob, actual_prob, atol=1e-10, rtol=1e-9)
            np.testing.assert_array_equal(classifier.predict(x), [int(r['prediction']) for r in group])
            c = classifier.C
            assert all(float(r['C']) == c for r in group)
            if mode == 'fixed_C1':
                assert c == 1.0
                if key[1] in ('M-pre', 'L-post') and key[2] in ('V0', 'V4'):
                    pooling = {'V0': 'valid_mean', 'V4': 'lateralized'}[key[2]]
                    tap = {'M-pre': 'mid', 'L-post': 'last'}[key[1]]
                    for r in group:
                        original = old_oof[key[0], pooling, tap, seed, int(r['row_index'])]
                        assert r['reused_from_p0_1'] == 'true'
                        assert r['prediction'] == original['prediction']
                        assert float(r['prob_0']) == float(original['prob_0'])
                        assert float(r['prob_1']) == float(original['prob_1'])
                        assert int(r['outer_fold']) == int(original['fold'])
            predictions_checked += len(group)
        pipelines_checked += 1
    return {'subjects': len(subjects), 'metric_cells': len(metrics), 'predictions_replayed': predictions_checked, 'pipelines_validated': pipelines_checked, 'inner_models_validated': inner_models_checked, 'max_probability_error': max_error, 'outer_training_scaler_and_PCA_bounds_passed': True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fingerprints-only', action='store_true')
    args = parser.parse_args()
    result = {'status': 'passed', 'exploratory': True, **verify_frozen()}
    if not args.fingerprints_only:
        lookup, features = verify_features()
        result['features'] = features
        result['OOF'] = verify_oof(lookup)
        for name in ('p0_1b_results.json', 'p0_1x_results.json', 'p0_1x_diagnostics.json'):
            finite_json(json.loads((ROOT / 'reports' / name).read_text()))
        report = json.loads((ROOT / 'reports/p0_1x_diagnostics.json').read_text())
        assert len(report['tables']) == 56 and len(report['normalization_depth_contrasts']) == 48
        assert len(report['selected_C_by_arm']) == 28
        for cell in report['selected_C_by_arm']:
            assert sum(cell['counts']['C5'].values()) == 15
            assert sum(cell['counts']['Random'].values()) == 45
    target = ROOT / 'diagnostics/p0_1x_independent_validation.json'
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()

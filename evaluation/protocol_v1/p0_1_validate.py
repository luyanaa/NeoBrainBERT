"""Validate P0-1 measured artifacts against concrete protocol definitions."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
from jsonschema import Draft202012Validator
from sklearn.metrics import balanced_accuracy_score, f1_score, cohen_kappa_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
ARMS = {'C5', 'R0_seed42', 'R0_seed43', 'R0_seed44'}
POOLS = {'valid_mean': 448, 'lateralized': 1792}
TAPS = {'mid': (5, 6, 'pre_final_norm'), 'last': (12, 12, 'final_norm')}
SEEDS = {42, 43, 44}


def sha(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def load(path):
    def invalid(value):
        raise ValueError(f'Non-finite JSON token {value} in {path}')
    return json.loads(Path(path).read_text(), parse_constant=invalid)


def validate():
    schema = load(ROOT / 'manifests/contracts.schema.json')
    validators = {
        name: Draft202012Validator({**schema, '$ref': f'#/$defs/{name}'})
        for name in ['split_row', 'feature_manifest', 'prediction_row', 'metric_record']
    }
    rows = load(ROOT / 'splits/p0_1_rows.json')
    coverage = load(ROOT / 'splits/p0_1_coverage.json')
    split_sha = sha(ROOT / 'splits/p0_1_rows.json')
    prep = load(ROOT / 'splits/p0_1_preprocess.json')
    prep_sha = hashlib.sha256(json.dumps(prep, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    assert len(rows) == coverage['n_trials'] == 940
    by_uid = {row['window_uid']: row for row in rows}
    assert len(by_uid) == len(rows)
    assert {row['subject'] for row in rows} == set(coverage['subjects'])
    assert coverage['n_subjects'] == 21 and coverage['n_recordings'] == 63
    assert coverage['missing_runs'] == coverage['missing_subjects'] == []
    assert coverage['split_name'] == 'legacy_s1_dev' and not coverage['locked_test_evaluated']
    for index, row in enumerate(rows):
        validators['split_row'].validate(row)
        assert row['row_index'] == index
        assert row['split'] == 'dev' and row['overlap_status'] == 'unresolved'
        assert row['stop_sample'] - row['start_sample'] == 1024
        assert row['preprocess_sha256'] == prep_sha
    for file in coverage['files']:
        assert sha(ROOT / file['path']) == file['source_sha256']
        selected = [row for row in rows if row['subject'] == file['subject'] and row['run'] == file['run']]
        assert len(selected) == file['trials']
        assert [sum(row['label'] == label for row in selected) for label in [0, 1]] == file['per_class']
        assert all(row['source_sha256'] == file['source_sha256'] for row in selected)
    manifest = load(ROOT / 'features/p0_1_manifest.json')
    arrays = {}
    feature_keys = set()
    for item in manifest:
        validators['feature_manifest'].validate(item)
        arm, pool, tap = item['checkpoint_id'], item['pooling'], item['tap']
        assert arm in ARMS and pool in POOLS and tap in TAPS
        feature_keys.add((arm, pool, tap))
        assert item['split_sha256'] == item['row_index_sha256'] == split_sha
        assert item['preprocess_sha256'] == prep_sha
        assert (item['state_tuple_index'], item['depth'], item['normalization']) == TAPS[tap]
        assert item['parameter_count'] == 29201294
        assert sha(ROOT / item['path']) == item['feature_sha256']
        assert sha(ROOT / f'checkpoints/{arm}/student.safetensors') == item['weights_sha256']
        array = np.load(ROOT / item['path'], mmap_mode='r')
        assert list(array.shape) == item['shape'] == [len(rows), POOLS[pool]]
        assert array.dtype == np.float32 and np.isfinite(array).all()
        arrays[(arm, pool, tap)] = array
    assert len(manifest) == len(feature_keys) == 16
    assert feature_keys == {(arm, pool, tap) for arm in ARMS for pool in POOLS for tap in TAPS}
    for arm in ARMS:
        parity = load(ROOT / f'diagnostics/{arm}_device_parity.json')
        assert set(parity['taps']) == set(TAPS)
        assert all(np.isfinite(stat).all() for stat in [[v['max_abs'], v['rms']] for v in parity['taps'].values()])
    lineage = load(ROOT / 'checkpoints/C5/lineage.json')
    assert lineage['strict_load'] and lineage['bf16_roundtrip_exact']
    assert lineage['pretraining_runs'] == 1 and lineage['parameter_count'] == 29201294
    assert sha(ROOT / 'checkpoints/C5/student.safetensors') == lineage['student_sha256']
    source = ROOT / 'checkpoints/C5_l0'
    assert sha(source / 'manifest.json') == (source / 'COMMITTED').read_text().strip() == lineage['source_manifest_sha256']
    assert len(lineage['verified_source_files']) == 19
    for path, digest in lineage['verified_source_files'].items():
        assert sha(source / path) == digest
    audit = load(ROOT / 'splits/p0_1_e0_audit.json')
    assert audit['overlap_status'] == 'unresolved' and audit['registry_generation'] == 1090
    assert audit['registry_datasets'] == 99 and audit['explicit_eegmmidb_registry_matches'] == {}
    pin = ROOT / 'checkpoints/provenance/C5_pin'
    assert sha(pin / 'build_meta.json') == audit['pinned_build_meta_sha256']
    assert sha(pin / 'splits.json') == audit['pinned_splits_sha256']
    json_files = 0
    for directory in ['checkpoints', 'splits', 'features', 'probes', 'diagnostics', 'reports']:
        for path in (ROOT / directory).rglob('*.json'):
            load(path)
            json_files += 1
    predictions = 0
    groups = {}
    run_outputs = {}
    folds = load(ROOT / 'splits/p0_1_folds.json')
    assert folds['split_sha256'] == split_sha and folds['n_folds_used'] == 5
    assert set(folds['folds_by_readout_seed']) == {'42', '43', '44'}
    for seed_doc in folds['folds_by_readout_seed'].values():
        heldout = []
        for fold in seed_doc['folds']:
            train, test = set(fold['train_row_indices']), set(fold['test_row_indices'])
            assert not train & test and train | test == set(range(len(rows)))
            assert {rows[i]['subject'] for i in train} == set(fold['train_subjects'])
            assert {rows[i]['subject'] for i in test} == set(fold['test_subjects'])
            assert not set(fold['train_subjects']) & set(fold['test_subjects'])
            heldout.extend(test)
        assert sorted(heldout) == list(range(len(rows)))
    with (ROOT / 'predictions/p0_1_mi_oof.csv').open(newline='') as stream:
        for raw in csv.DictReader(stream):
            record = dict(raw)
            for key in ['class_order', 'probabilities']:
                record[key] = json.loads(record[key])
            for key in ['label', 'prediction', 'readout_seed']:
                record[key] = int(record[key])
            validators['prediction_row'].validate(record)
            row = by_uid[record['window_uid']]
            assert record['class_order'] == [0, 1]
            probs = np.asarray(record['probabilities'])
            assert probs.shape == (2,) and np.isfinite(probs).all()
            assert np.isclose(probs.sum(), 1, atol=1e-10)
            assert record['prediction'] == int(probs.argmax())
            assert record['split_sha256'] == split_sha
            assert record['label'] == row['label'] and record['canonical_subject_id'] == row['canonical_subject_id']
            assert record['dataset_id'] == row['dataset_id'] and record['recording_uid'] == row['recording_uid']
            assert record['split'] == 'dev' and record['intervention'] == 'none'
            assert record['checkpoint_id'] in ARMS and record['readout_seed'] in SEEDS
            key = record['run_id']
            branch = (record['checkpoint_id'], record['pooling'], record['tap'], record['readout_seed'])
            assert record['run_id'] == f'p0_1_mi_random/{branch[0]}/{branch[1]}/{branch[2]}/seed{branch[3]}'
            index = int(record['row_index'])
            assert rows[index]['window_uid'] == record['window_uid']
            fold = folds['folds_by_readout_seed'][str(branch[3])]['folds'][int(record['fold'])]
            assert row['subject'] in fold['test_subjects']
            assert record['fold_split_sha256'] == folds['folds_by_readout_seed'][str(branch[3])]['fold_split_sha256']
            if branch not in run_outputs:
                run_outputs[branch] = np.empty((len(rows), 3))
            run_outputs[branch][index] = [record['prediction'], *probs]
            members = groups.setdefault(key, set())
            assert record['window_uid'] not in members
            members.add(record['window_uid'])
            predictions += 1
    assert predictions == 48 * len(rows)
    assert len(groups) == 48 and all(members == set(by_uid) for members in groups.values())
    result = load(ROOT / 'reports/p0_1_results.json')
    assert result['status'] == 'measured_development' and result['split_name'] == 'legacy_s1_dev'
    assert result['pretraining_runs'] == 1 and result['inference_unit'] == 'subject'
    assert result['bootstrap']['replicates'] == 10000 and result['bootstrap']['seed'] == 20261225
    metric_count = 0
    for record in result['metric_records'] + result['comparison_records']:
        validators['metric_record'].validate(record)
        assert record['status'] == 'measured' and record['split_name'] == 'legacy_s1_dev'
        assert record['inference_unit'] == 'subject' and record['pretraining_runs'] == 1
        assert record['n_subjects'] == 21 and record['n_recordings'] == 63 and record['n_windows'] == len(rows)
        assert record['split_sha256'] == split_sha
        assert np.isfinite(record['estimate']) and np.isfinite(record['ci95']).all()
        assert record['ci95'][0] <= record['ci95'][1]
        metric_count += 1
    assert metric_count > 0
    for pool, endpoints in result['endpoint_results'].items():
        assert pool in POOLS and set(endpoints) == set(TAPS)
        for endpoint in endpoints.values():
            for metric in endpoint['comparison']['metrics'].values():
                assert metric['paired_subject_n'] == 21
                assert np.isclose(metric['c5_estimate'] - metric['random_estimate'], metric['delta'])
                assert np.isfinite(metric['delta_ci95']).all() and metric['delta_ci95'][0] <= metric['delta_ci95'][1]
    assert len(result['fitted_models']) == 240
    for model in result['fitted_models']:
        assert np.asarray(model['n_iter']).max() < 5000
        assert sha(ROOT / model['model_path']) == model['model_sha256']
        saved = joblib.load(ROOT / model['model_path'])
        branch = (model['arm'], model['pooling'], model['tap'], model['readout_seed'])
        fold = folds['folds_by_readout_seed'][str(branch[3])]['folds'][model['fold']]
        train, test = fold['train_row_indices'], fold['test_row_indices']
        scaler = saved['scaler']
        expected = StandardScaler().fit(arrays[branch[:3]][train])
        np.testing.assert_allclose(scaler.mean_, expected.mean_, rtol=0, atol=1e-12)
        np.testing.assert_allclose(scaler.var_, expected.var_, rtol=0, atol=1e-12)
        assert scaler.n_samples_seen_ == len(train)
        classifier = saved['classifier']
        assert classifier.C == 1.0 and classifier.penalty == 'l2' and classifier.max_iter == 5000
        assert classifier.n_iter_.max() == model['n_iter']
        probabilities = classifier.predict_proba(scaler.transform(arrays[branch[:3]][test]))
        np.testing.assert_allclose(probabilities, run_outputs[branch][test, 1:], rtol=1e-12, atol=1e-12)
    assert result['readout_seeds'] == [42, 43, 44] and result['random_init_seeds'] == [42, 43, 44]
    assert result['lineage']['student_sha256'] == lineage['student_sha256']
    assert result['coverage']['n_trials'] == len(rows)
    with (ROOT / 'reports/p0_1_mi_random.csv').open(newline='') as stream:
        summaries = list(csv.DictReader(stream))
    assert summaries
    assert len(summaries) == 4
    per_subject = {}
    labels = np.array([row['label'] for row in rows])
    subjects = np.array([row['subject'] for row in rows])
    for branch, output in run_outputs.items():
        for subject in coverage['subjects']:
            mask = subjects == subject
            truth, prediction, probability = labels[mask], output[mask, 0], output[mask, 2]
            per_subject[(*branch, subject)] = np.array([
                balanced_accuracy_score(truth, prediction),
                f1_score(truth, prediction, average='macro'),
                cohen_kappa_score(truth, prediction), roc_auc_score(truth, probability),
            ])
    names = ['balanced_accuracy', 'macro_f1', 'cohen_kappa', 'auroc']
    with (ROOT / 'probes/p0_1_per_subject.csv').open(newline='') as stream:
        subject_rows = list(csv.DictReader(stream))
    assert len(subject_rows) == 5 * 4 * 21
    combined = {}
    for row in subject_rows:
        arm, pool, tap, subject = row['arm'], row['pooling'], row['tap'], int(row['subject'])
        arms = sorted(ARMS - {'C5'}) if arm == 'Random' else [arm]
        values = np.mean([per_subject[(a, pool, tap, seed, subject)] for a in arms for seed in sorted(SEEDS)], axis=0)
        np.testing.assert_allclose(values, [float(row[name]) for name in names], rtol=0, atol=1e-12)
        combined[(arm, pool, tap, subject)] = values
    for pool in POOLS:
        p_values = []
        for tap in TAPS:
            a = np.array([combined[('C5', pool, tap, s)] for s in coverage['subjects']])
            b = np.array([combined[('Random', pool, tap, s)] for s in coverage['subjects']])
            rng = np.random.default_rng(20261225)
            indices = rng.integers(0, 21, size=(10000, 21))
            for k, name in enumerate(names):
                metric = result['endpoint_results'][pool][tap]['comparison']['metrics'][name]
                for values, estimate_key, ci_key in [(a[:, k], 'c5_estimate', 'c5_ci95'), (b[:, k], 'random_estimate', 'random_ci95'), ((a-b)[:, k], 'delta', 'delta_ci95')]:
                    np.testing.assert_allclose(values.mean(), metric[estimate_key], rtol=0, atol=1e-12)
                    np.testing.assert_allclose(np.percentile(values[indices].mean(axis=1), [2.5, 97.5]), metric[ci_key], rtol=0, atol=1e-12)
            diff = (a-b)[:, 0]
            halves = []
            for half in [diff[:10], diff[10:]]:
                sums = np.zeros(1)
                for value in half:
                    sums = np.concatenate([sums - value, sums + value])
                halves.append(sums)
            right = np.sort(halves[1])
            threshold = abs(diff.sum()) - 1e-12 * max(1.0, abs(diff.sum()))
            count = np.searchsorted(right, -threshold - halves[0], side='right').sum()
            count += (len(right) - np.searchsorted(right, threshold - halves[0], side='left')).sum()
            p = float(count / 2**21) if threshold > 0 else 1.0
            ba = result['endpoint_results'][pool][tap]['comparison']['metrics']['balanced_accuracy']
            assert ba['paired_test']['method'] == 'exact_sign_flip' and ba['paired_test']['n_patterns'] == 2**21
            np.testing.assert_allclose(p, ba['paired_test']['p_value'], rtol=0, atol=1e-12)
            p_values.append(p)
        order = np.argsort(p_values)
        adjusted = np.empty(2)
        adjusted[order] = np.minimum(1.0, np.maximum.accumulate(np.asarray(p_values)[order] * [2, 1]))
        for tap, p in zip(TAPS, adjusted):
            np.testing.assert_allclose(p, result['endpoint_results'][pool][tap]['comparison']['metrics']['balanced_accuracy']['holm']['holm_p'], rtol=0, atol=1e-12)
    for item in result['readout_outputs'].values():
        if 'path' in item:
            assert sha(ROOT / item['path']) == item['sha256']
    report = {
        'status': 'passed', 'n_subjects': 21, 'n_recordings': 63, 'n_trials': len(rows),
        'n_features': len(manifest), 'n_prediction_rows': predictions, 'n_readout_runs': len(groups),
        'n_finite_json_files': json_files, 'source_hashes': 19,
        'n_metric_records': metric_count, 'n_fitted_models': len(result['fitted_models']),
        'concrete_schema_definitions': ['split_row', 'feature_manifest', 'prediction_row', 'metric_record'],
        'semantic_checks': ['source/weight/feature/split/preprocess hashes', 'one-to-one feature and prediction rows',
                            'finite normalized probabilities', 'depth normalization mapping', 'shared subject coverage',
                            'strict-load fp32 reconstruction and exact bf16 roundtrip', 'unresolved development labeling',
                            'subject-disjoint folds and saved train-only scalers', 'saved-model OOF probability reproduction',
                            'independent subject metrics and seed aggregation', 'independent bootstrap/sign-flip/Holm reconstruction'],
    }
    (ROOT / 'diagnostics/p0_1_validation.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    validate()

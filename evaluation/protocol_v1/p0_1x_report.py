"""Exploratory depth/normalization contrasts; never changes P0-1 results."""
from __future__ import annotations

import csv
import hashlib
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np
from p0_1_probe import (
    ALL_ARMS, RANDOM_ARMS, READOUT_SEEDS, _bootstrap_mean_ci,
    _holm_adjust, _subject_binary_metrics,
)
from p0_1x_stats import exact_sign_flip as _sign_flip_p_value

ROOT = Path(__file__).resolve().parent
REPS = ('M-pre', 'M-post', 'L-pre', 'L-post')
READOUTS = tuple(f'V{i}' for i in range(7))
MODES = ('fixed_C1', 'nested_C')
METRICS = ('balanced_accuracy', 'macro_f1', 'cohen_kappa', 'auroc')
SHIFTS = (
    ('mid_norm', 'M-post', 'M-pre'),
    ('last_norm', 'L-post', 'L-pre'),
    ('depth_pre', 'L-pre', 'M-pre'),
    ('depth_post', 'L-post', 'M-post'),
)


def sha(path):
    with Path(path).open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def subject_metrics(path, source_rows):
    """Rebuild each subject's metrics before either seed aggregation."""
    n = len(source_rows)
    subjects = np.array([r['subject'] for r in source_rows], dtype=np.int64)
    labels = np.array([r['label'] for r in source_rows], dtype=np.int64)
    expected = set(itertools.product(MODES, REPS, READOUTS, ALL_ARMS, READOUT_SEEDS))
    runs = {}
    with path.open(newline='') as f:
        for row in csv.DictReader(f):
            key = (row['mode'], row['representation'], row['readout'], row['arm'], int(row['readout_seed']))
            if key not in expected:
                raise ValueError(f'Unexpected readout run {key}')
            if key not in runs:
                runs[key] = (np.full(n, -1, dtype=np.int8), np.full(n, np.nan), np.zeros(n, dtype=np.int8))
            pred, prob, seen = runs[key]
            i = int(row['row_index'])
            if not 0 <= i < n or row['row_uid'] != source_rows[i]['row_uid']:
                raise ValueError('OOF row identity mismatch')
            if int(row['subject']) != subjects[i] or int(row['label']) != labels[i] or seen[i]:
                raise ValueError('OOF subject/label mismatch or duplicate')
            p0, p1 = float(row['prob_0']), float(row['prob_1'])
            if not np.isfinite([p0, p1]).all() or min(p0, p1) < 0 or max(p0, p1) > 1 or abs(p0 + p1 - 1) > 1e-8:
                raise ValueError('Invalid OOF probability')
            prediction = int(row['prediction'])
            if prediction not in (0, 1):
                raise ValueError('Invalid class prediction')
            pred[i], prob[i], seen[i] = prediction, p1, 1
    if set(runs) != expected or any(not np.all(v[2] == 1) for v in runs.values()):
        raise ValueError('Incomplete exploratory OOF coverage')
    unique = sorted(set(subjects.tolist()))
    per_seed = {}
    for key, (pred, prob, _) in runs.items():
        per_seed[key] = {
            s: _subject_binary_metrics(labels[subjects == s], pred[subjects == s], prob[subjects == s])
            for s in unique
        }
    values = {}
    for mode, rep, readout, arm in itertools.product(MODES, REPS, READOUTS, ALL_ARMS):
        values[mode, rep, readout, arm] = {
            metric: np.array([
                np.mean([per_seed[mode, rep, readout, arm, seed][s][metric] for seed in READOUT_SEEDS])
                for s in unique
            ], dtype=np.float64) for metric in METRICS
        }
    for mode, rep, readout in itertools.product(MODES, REPS, READOUTS):
        values[mode, rep, readout, 'Random'] = {
            metric: np.mean([values[mode, rep, readout, arm][metric] for arm in RANDOM_ARMS], axis=0)
            for metric in METRICS
        }
    if any(not np.isfinite(v).all() for metrics in values.values() for v in metrics.values()):
        raise ValueError('Undefined subject metric; do not silently drop subjects')
    return unique, values


def summarize_difference(values):
    result = _sign_flip_p_value(values)
    return {
        'estimate': float(np.mean(values)), 'estimate_pp': float(np.mean(values) * 100),
        'ci95': _bootstrap_mean_ci(values), 'test': result,
        'n_subjects': len(values), 'inference_unit': 'subject',
    }


def run():
    from datetime import datetime, timezone, timedelta
    source = ROOT / 'predictions/p0_1x_oof.csv'
    rows = json.loads((ROOT / 'splits/p0_1_rows.json').read_text())
    subjects, values = subject_metrics(source, rows)
    tables = []
    for mode, rep, readout in itertools.product(MODES, REPS, READOUTS):
        c5 = values[mode, rep, readout, 'C5']
        random = values[mode, rep, readout, 'Random']
        tables.append({
            'mode': mode, 'representation': rep, 'readout': readout,
            'C5': {m: float(v.mean()) for m, v in c5.items()},
            'Random': {m: float(v.mean()) for m, v in random.items()},
            'delta_BA_pp': float(100 * np.mean(c5['balanced_accuracy'] - random['balanced_accuracy'])),
            'Random_by_init': {arm: float(values[mode, rep, readout, arm]['balanced_accuracy'].mean()) for arm in RANDOM_ARMS},
        })
    contrasts = []
    subject_rows = []
    for mode in MODES:
        families = defaultdict(list)
        for readout, (name, positive, negative) in itertools.product(('V0', 'V4'), SHIFTS):
            c5_shift = values[mode, positive, readout, 'C5']['balanced_accuracy'] - values[mode, negative, readout, 'C5']['balanced_accuracy']
            random_shift = values[mode, positive, readout, 'Random']['balanced_accuracy'] - values[mode, negative, readout, 'Random']['balanced_accuracy']
            for arm, vector in (('C5', c5_shift), ('Random', random_shift), ('G', c5_shift - random_shift)):
                rec = {'mode': mode, 'readout': readout, 'contrast': name, 'positive': positive, 'negative': negative, 'arm': arm, **summarize_difference(vector)}
                families[arm].append(rec)
                contrasts.append(rec)
                for s, effect in zip(subjects, vector, strict=True):
                    subject_rows.append({'mode': mode, 'readout': readout, 'contrast': name, 'arm': arm, 'subject': s, 'effect': float(effect), 'effect_pp': float(effect * 100)})
        for arm, family in families.items():
            adjusted = _holm_adjust([r['test']['p_value'] for r in family])
            for rec, p in zip(family, adjusted, strict=True):
                rec['holm_p'] = p
                rec['holm_family'] = f'p0_1c_{mode}_{arm}_eight_normalization_depth_contrasts'
    selected_by_cell = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    seen_folds = set()
    with source.open(newline='') as handle:
        for row in csv.DictReader(handle):
            if row['mode'] != 'nested_C':
                continue
            fold_key = (row['representation'], row['readout'], row['arm'], row['readout_seed'], row['outer_fold'])
            if fold_key in seen_folds:
                continue
            seen_folds.add(fold_key)
            cell = row['representation'], row['readout']
            arm = 'C5' if row['arm'] == 'C5' else 'Random'
            selected_by_cell[cell][arm][str(float(row['C']))] += 1
    result = {
        'analysis_status': 'exploratory_post_P0_1',
        'completed_at': datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),
        'split_name': 'legacy_s1_dev', 'locked_test_evaluated': False, 'overlap_status': 'unresolved',
        'pretraining_runs': 1, 'n_subjects': len(subjects), 'n_trials': len(rows),
        'source_oof_sha256': sha(source), 'subject_ids': subjects,
        'bootstrap': {'replicates': 10000, 'seed': 20261225, 'method': 'subject paired percentile', 'confidence_level': 0.95},
        'normalization_order': 'checkpoint final RMSNorm per token BEFORE spatial pooling; M-post is diagnostic non-native intermediate representation',
        'tables': tables, 'normalization_depth_contrasts': contrasts,
        'selected_C_by_arm': [
            {'representation': rep, 'readout': readout, 'counts': selected_by_cell[rep, readout],
             'fold_counts': {'C5': 15, 'Random': 45}}
            for rep, readout in itertools.product(REPS, READOUTS)
        ],
        'limitations': [
            'Post hoc exploratory; original P0-1 is unchanged.',
            'Subject bootstrap and sign-flip are conditional on frozen cross-fitted OOF predictions; overlapping training folds induce dependence.',
            'Exact sign-flip requires joint subject sign-exchangeability under the null; not a randomized causal test of pretraining.',
            'Intervals are unadjusted; Holm is separate for each eight-contrast arm/mode family, not across all exploratory experiments.',
            'One pretraining run; no interval includes pretraining-run variability.',
            'Single fixed random electrode partition is a diagnostic control, not a null distribution over partitions.',
        ],
    }
    dump(ROOT / 'reports/p0_1x_diagnostics.json', result)
    with (ROOT / 'probes/p0_1x_normalization_subjects.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(subject_rows[0]))
        writer.writeheader(); writer.writerows(subject_rows)
    print(json.dumps({'status': 'passed', 'tables': len(tables), 'normalization_contrasts': len(contrasts), 'subjects': len(subjects)}))


if __name__ == '__main__':
    run()

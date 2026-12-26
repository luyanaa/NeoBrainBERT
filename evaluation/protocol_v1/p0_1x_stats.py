"""Exact exploratory subject sign-flip via meet-in-the-middle enumeration."""
from __future__ import annotations
import sys
sys.dont_write_bytecode = True
import itertools
import json
import numpy as np


def _signed_sums(values):
    sums = np.zeros(1, dtype=np.float64)
    for value in values:
        sums = np.concatenate((sums + value, sums - value))
    return sums


def exact_sign_flip(diffs):
    d = np.asarray(diffs, dtype=np.float64)
    if d.ndim != 1 or not np.isfinite(d).all() or not 2 <= d.size <= 21:
        raise ValueError('Expected 2..21 finite paired subject differences')
    n = len(d)
    observed = abs(float(d.sum()))
    tolerance = 1e-12 * max(1.0, observed)
    threshold = observed - tolerance
    total = 1 << n
    if threshold <= 0:
        count = total
    else:
        left = _signed_sums(d[:n // 2])
        right = np.sort(_signed_sums(d[n // 2:]))
        low = np.searchsorted(right, -threshold - left, side='right')
        high = len(right) - np.searchsorted(right, threshold - left, side='left')
        count = int(np.sum(low + high))
    return {
        'method': 'exact_sign_flip', 'alternative': 'two_sided',
        'statistic': 'mean_paired_difference', 'n_subjects': n,
        'observed_mean_difference': float(d.mean()), 'p_value': count / total,
        'n_patterns': total, 'algorithm': 'meet_in_the_middle_exact_enumeration',
    }


def verify():
    rng = np.random.default_rng(20261225)
    cases = [np.zeros(5), np.ones(6), -np.ones(6), np.array([1., -1., 0.]), np.array([.1, .2, .3])]
    cases.extend(rng.integers(-5, 6, n).astype(float) / 20 for n in range(2, 13))
    for d in cases:
        observed = abs(float(d.sum()))
        tol = 1e-12 * max(1.0, observed)
        count = sum(abs(float(np.dot(s, d))) >= observed - tol for s in itertools.product((-1, 1), repeat=len(d)))
        result = exact_sign_flip(d)
        assert result['p_value'] == count / (1 << len(d))
    assert exact_sign_flip(np.ones(21))['p_value'] == 2 / (1 << 21)
    assert exact_sign_flip(np.zeros(21))['p_value'] == 1.0
    print(json.dumps({'status': 'passed', 'exhaustive_small_n_cases': len(cases), 'n21_boundary_cases': 2}))


if __name__ == '__main__':
    verify()

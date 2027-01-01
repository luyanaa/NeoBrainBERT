"""Subject-level paired bootstrap, exact sign-flip, Holm FWER, and equivalence tests.

Implements the statistical inference rules of ``PROTOCOL_v1.0.md`` §11.2:
- Independent unit is always the canonical subject (never folds, windows, or seeds).
- Paired bootstrap resamples canonical subjects (`seed=20261225`, `n_boot=10000`).
- Two-sided exact sign-flip p-value for ``N <= 21``; 10,000-draw sign-flip
  permutation p-value for ``N > 21``.
- Holm step-down FWER adjustment across each predeclared comparison family.
- Bonferroni simultaneous confidence intervals ``[alpha/(2k), 1 - alpha/(2k)]``
  for equivalence/superiority/inferiority against ``[-delta, +delta]``.
"""

from __future__ import annotations

import itertools
import math
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "DEFAULT_BOOTSTRAP_SEED",
    "DEFAULT_BOOTSTRAP_REPLICATES",
    "aggregate_subject_scores",
    "paired_subject_bootstrap",
    "holm_adjust",
    "bonferroni_equivalence_ci",
]

DEFAULT_BOOTSTRAP_SEED = 20261225
DEFAULT_BOOTSTRAP_REPLICATES = 10_000


def aggregate_subject_scores(
    seed_subject_scores: Sequence[Mapping[str, float]],
) -> Dict[str, float]:
    """Average per-subject metrics across readout seeds (or init seeds)."""
    buckets: Dict[str, List[float]] = {}
    for row in seed_subject_scores:
        for subj, val in row.items():
            fval = float(val)
            if math.isfinite(fval):
                buckets.setdefault(str(subj), []).append(fval)
    return {s: float(np.mean(vals)) for s, vals in sorted(buckets.items()) if vals}


def _exact_sign_flip_p(diffs: np.ndarray) -> float:
    n = int(diffs.size)
    obs = abs(float(diffs.mean()))
    if obs == 0.0:
        return 1.0
    total = 1 << n
    abs_d = np.abs(diffs)
    # Vectorize in chunks for n <= 21 (max 2,097,152 combos).
    obs_sum = abs(float(diffs.sum())) - 1e-15
    hits = 0
    chunk_bits = min(n, 16)
    chunk_size = 1 << chunk_bits
    low_idx = np.arange(chunk_size, dtype=np.uint32)[:, None]
    low_signs = np.where((low_idx >> np.arange(chunk_bits, dtype=np.uint32)) & 1, 1.0, -1.0)
    low_sums = low_signs @ diffs[:chunk_bits]
    high_n = n - chunk_bits
    if high_n == 0:
        return float(np.sum(np.abs(low_sums) >= obs_sum) / total)
    for high_mask in itertools.product((-1.0, 1.0), repeat=high_n):
        h_sum = float(np.dot(np.asarray(high_mask, dtype=np.float64), diffs[chunk_bits:]))
        hits += int(np.sum(np.abs(low_sums + h_sum) >= obs_sum))
    return float(hits / total)


def _permutation_sign_flip_p(diffs: np.ndarray, n_perm: int, seed: int) -> float:
    rng = np.random.default_rng(int(seed))
    obs = abs(float(diffs.mean()))
    n = int(diffs.size)
    hits = 0
    remaining = int(n_perm)
    batch = 2000
    while remaining > 0:
        cur = min(batch, remaining)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(cur, n))
        perm_means = (signs @ diffs) / float(n)
        hits += int(np.sum(np.abs(perm_means) >= obs - 1e-15))
        remaining -= cur
    return float((1 + hits) / (n_perm + 1))


def paired_subject_bootstrap(
    scores_a: Mapping[str, float],
    scores_b: Mapping[str, float],
    *,
    n_boot: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Compute paired ``A - B`` subject-level bootstrap CI and sign-flip p-value."""
    shared = sorted(
        s
        for s in (set(scores_a.keys()) & set(scores_b.keys()))
        if math.isfinite(float(scores_a[s])) and math.isfinite(float(scores_b[s]))
    )
    n = len(shared)
    if n == 0:
        return {
            "n_subjects": 0,
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "delta": float("nan"),
            "sd_diff": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "p_value": float("nan"),
            "test": "unavailable",
        }
    arr_a = np.asarray([float(scores_a[s]) for s in shared], dtype=np.float64)
    arr_b = np.asarray([float(scores_b[s]) for s in shared], dtype=np.float64)
    diffs = arr_a - arr_b
    delta = float(diffs.mean())
    sd = float(diffs.std(ddof=1)) if n > 1 else 0.0

    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(n_boot), dtype=np.float64)
    chunk = 2000
    for start in range(0, int(n_boot), chunk):
        end = min(int(n_boot), start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        boots[start:end] = diffs[idx].mean(axis=1)
    lo_q = 100.0 * (float(alpha) / 2.0)
    hi_q = 100.0 * (1.0 - float(alpha) / 2.0)
    ci_low = float(np.percentile(boots, lo_q))
    ci_high = float(np.percentile(boots, hi_q))

    if n <= 21:
        p_val = _exact_sign_flip_p(diffs)
        test_name = "exact_sign_flip"
    else:
        p_val = _permutation_sign_flip_p(diffs, int(n_boot), int(seed) + 1)
        test_name = "permutation_sign_flip"

    return {
        "n_subjects": n,
        "mean_a": float(arr_a.mean()),
        "mean_b": float(arr_b.mean()),
        "delta": delta,
        "sd_diff": sd,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_val,
        "test": test_name,
        "bootstrap_seed": int(seed),
        "bootstrap_replicates": int(n_boot),
        "alpha": float(alpha),
    }


def holm_adjust(p_values: Sequence[float]) -> List[float]:
    """Holm step-down family-wise error rate adjusted p-values."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(
        [(float(p) if math.isfinite(float(p)) else 1.0, i) for i, p in enumerate(p_values)],
        key=lambda x: x[0],
    )
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (p_val, orig_idx) in enumerate(indexed):
        mult = float(m - rank)
        val = min(1.0, max(running_max, p_val * mult))
        running_max = val
        adjusted[orig_idx] = val
    return adjusted


def bonferroni_equivalence_ci(
    diffs: Sequence[float],
    *,
    k: int = 1,
    delta: float = 0.01,
    n_boot: int = DEFAULT_BOOTSTRAP_REPLICATES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Bonferroni simultaneous bootstrap CI against equivalence band ``[-delta, +delta]``."""
    arr = np.asarray([float(x) for x in diffs if math.isfinite(float(x))], dtype=np.float64)
    n = int(arr.size)
    if n < 2 or k < 1:
        return {
            "n_subjects": n,
            "k": int(k),
            "delta": float(delta),
            "mean": float(arr.mean()) if n else float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "decision": "inconclusive",
        }
    tail = float(alpha) / (2.0 * float(k))
    rng = np.random.default_rng(int(seed))
    boots = np.empty(int(n_boot), dtype=np.float64)
    chunk = 2000
    for start in range(0, int(n_boot), chunk):
        end = min(int(n_boot), start + chunk)
        idx = rng.integers(0, n, size=(end - start, n))
        boots[start:end] = arr[idx].mean(axis=1)
    ci_low = float(np.percentile(boots, 100.0 * tail))
    ci_high = float(np.percentile(boots, 100.0 * (1.0 - tail)))
    d = abs(float(delta))
    if ci_low > d:
        decision = "superior"
    elif ci_high < -d:
        decision = "inferior"
    elif ci_low >= -d and ci_high <= d:
        decision = "equivalent"
    else:
        decision = "inconclusive"
    return {
        "n_subjects": n,
        "k": int(k),
        "alpha": float(alpha),
        "tail_prob": tail,
        "delta": d,
        "mean": float(arr.mean()),
        "ci_low": ci_low,
        "ci_high": ci_high,
        "decision": decision,
    }

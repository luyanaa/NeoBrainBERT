"""P0-1 MI frozen linear probe: C5 versus matched random initialisation.

This module owns only the readout/statistics stage of the P0-1 development
evaluation.  It never loads weights, downloads data, or drives a trainer.
Feature arrays are trial-aligned to ``rows``; for every arm/pooling/tap and
readout seed the same subject-grouped five-fold split is emitted to
``splits/p0_1_folds.json`` before any model is fitted.  Each fold fits a
train-only StandardScaler followed by L2 LogisticRegression(C=1.0,
max_iter=5000); ConvergenceWarning is escalated to an error.

Primary metric is subject-macro balanced accuracy: for each subject the
per-readout-seed value is averaged first, then subjects are weighted equally.
Random-init values are averaged over readout seeds within each init seed and
then over the three init seeds.  Bootstrap inference resamples subjects (not
folds or windows); folds are not independent replicates.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    f1_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Fixed protocol constants (v1.0 P0-1 development scope)
# ---------------------------------------------------------------------------
PROTOCOL_VERSION = "1.0"
RUN_ID = "p0_1_mi_random"
TIER = "E2"
PRIORITY = "P0-1"
SPLIT_NAME = "legacy_s1_dev"
STATUS = "measured_development"
MEASURED_STATUS = "measured"

PRETRAINED_ARM = "C5"
RANDOM_ARMS = ("R0_seed42", "R0_seed43", "R0_seed44")
ALL_ARMS = (PRETRAINED_ARM,) + RANDOM_ARMS
ARM_INIT_SEED = {
    PRETRAINED_ARM: None,
    "R0_seed42": 42,
    "R0_seed43": 43,
    "R0_seed44": 44,
}
RANDOM_INIT_SEEDS = (42, 43, 44)
READOUT_SEEDS = (42, 43, 44)

PRIMARY_POOLING = "valid_mean"
POOLINGS = ("valid_mean", "lateralized")
TAPS = ("mid", "last")
TAP_SPECS = {
    "mid": {"depth": 6, "normalization": "pre_final_norm"},
    "last": {"depth": 12, "normalization": "final_norm"},
}

PRIMARY_METRIC = "balanced_accuracy"
MAIN_METRICS = ("balanced_accuracy", "macro_f1", "cohen_kappa", "auroc")
SECONDARY_METRICS = ("macro_f1", "cohen_kappa", "auroc")
DEFINITION_IDS = {
    "balanced_accuracy": "subject_macro_balanced_accuracy",
    "macro_f1": "subject_macro_f1",
    "cohen_kappa": "subject_cohen_kappa",
    "auroc": "subject_auroc",
}
CLASS_ORDER = [0, 1]

N_FOLDS_REQUESTED = 5
REG_C = 1.0
MAX_ITER = 5000
PRETRAINING_RUNS = 1

BOOTSTRAP_SEED = 20261225
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_CHUNK_SIZE = 1000
CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05
EXACT_SIGN_FLIP_MAX_SUBJECTS = 21

FOLDS_FILENAME = "p0_1_folds.json"
OOF_FILENAME = "p0_1_mi_oof.csv"
PER_SUBJECT_FILENAME = "p0_1_per_subject.csv"
REPORT_FILENAME = "p0_1_mi_random.csv"
RESULTS_FILENAME = "p0_1_results.json"
MODELS_DIRNAME = "p0_1_models"

# Contract fields first, then branch/provenance fields, then row extras.
PREDICTION_COLUMNS = [
    "run_id",
    "checkpoint_id",
    "dataset_id",
    "canonical_subject_id",
    "recording_uid",
    "window_uid",
    "split",
    "label",
    "class_order",
    "probabilities",
    "prediction",
    "readout_seed",
    "intervention",
    "split_sha256",
    "arm",
    "arm_role",
    "init_seed",
    "pooling",
    "tap",
    "fold",
    "row_index",
    "row_uid",
    "subject",
    "prob_0",
    "prob_1",
    "correct",
    "fold_split_sha256",
    "feature_sha256",
    "run",
]

_RESERVED_EXTRA_COLUMNS = set(PREDICTION_COLUMNS) | {
    "row_subject",
}
# Row keys copied to dedicated columns; everything else scalar becomes an
# extra provenance column (e.g. start_sample, stop_sample, label_source).
_ROW_EXTRACTED_KEYS = {
    "row_uid",
    "window_uid",
    "dataset_id",
    "canonical_subject_id",
    "recording_uid",
    "subject",
    "split",
    "label",
    "run",
    "run_id",
    "row_index",
}

PER_SUBJECT_COLUMNS = [
    "arm",
    "arm_role",
    "init_seed",
    "pooling",
    "tap",
    "dataset_id",
    "split_name",
    "subject",
    "n_trials",
    "n0",
    "n1",
    "balanced_accuracy",
    "macro_f1",
    "cohen_kappa",
    "auroc",
    "balanced_accuracy_seed_sd",
    "macro_f1_seed_sd",
    "cohen_kappa_seed_sd",
    "auroc_seed_sd",
    "n_readout_seeds",
    "n_init_seeds",
    "aggregation",
    "seed_sd_scope",
    "missing_reason",
]

REPORT_COLUMNS = [
    "comparison",
    "status",
    "metric_record_status",
    "tier",
    "priority",
    "dataset_id",
    "split_name",
    "arm",
    "reference_arm",
    "pooling",
    "tap",
    "endpoint_family",
    "metric",
    "c5_estimate",
    "c5_ci95_low",
    "c5_ci95_high",
    "random_estimate",
    "random_ci95_low",
    "random_ci95_high",
    "delta",
    "delta_ci95_low",
    "delta_ci95_high",
    "paired_subject_n",
    "subject_n",
    "trials",
    "paired_trials",
    "n_recordings",
    "readout_seeds",
    "readout_seed_count",
    "random_init_seeds",
    "random_init_seed_count",
    "c5_model_seed_count",
    "random_model_seed_count",
    "pretraining_runs",
    "paired_test",
    "paired_test_p",
    "holm_family",
    "holm_p",
    "holm_significant_alpha_0_05",
    "inference_unit",
    "folds_not_independent",
    "bootstrap_seed",
    "bootstrap_replicates",
    "split_sha256",
    "inference_note",
]
for _metric_name in SECONDARY_METRICS:
    REPORT_COLUMNS.extend(
        [
            f"{_metric_name}_c5_estimate",
            f"{_metric_name}_c5_ci95_low",
            f"{_metric_name}_c5_ci95_high",
            f"{_metric_name}_random_estimate",
            f"{_metric_name}_random_ci95_low",
            f"{_metric_name}_random_ci95_high",
            f"{_metric_name}_delta",
            f"{_metric_name}_delta_ci95_low",
            f"{_metric_name}_delta_ci95_high",
        ]
    )


# ---------------------------------------------------------------------------
# JSON / CSV / hashing helpers
# ---------------------------------------------------------------------------
def _finite_number(value: Any) -> bool:
    if value is None or isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False
    return False


def _jsonable(obj: Any) -> Any:
    """Return a JSON-safe structure with non-finite floats mapped to None."""
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return [_jsonable(v) for v in obj.tolist()]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        val = float(obj)
        return val if math.isfinite(val) else None
    if isinstance(obj, str):
        return obj
    if isinstance(obj, (bytes, bytearray)):
        return bytes(obj).hex()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(obj: Any) -> str:
    text = json.dumps(
        _jsonable(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )
    return _sha256_bytes(text.encode("utf-8"))


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    payload = _jsonable(obj)
    text = json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"))


def _csv_cell(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        val = float(value)
        return val if math.isfinite(val) else ""
    if isinstance(value, np.ndarray):
        return _csv_cell(value.tolist())
    if isinstance(value, (list, tuple, Mapping)):
        return json.dumps(
            _jsonable(value),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    return str(value)


def _percentile_ci(boot: np.ndarray) -> list[float] | None:
    if boot.size == 0:
        return None
    lo_pct = 100.0 * (1.0 - CONFIDENCE_LEVEL) / 2.0
    hi_pct = 100.0 * (1.0 + CONFIDENCE_LEVEL) / 2.0
    lo, hi = np.percentile(boot, [lo_pct, hi_pct])
    return [float(lo), float(hi)]


def _boot_chunk(n_subjects: int) -> int:
    # Bound temporary index matrices (<= ~1M int64 elements) while keeping
    # the default chunk size for the actual 21-subject cohort.
    return max(1, min(BOOTSTRAP_CHUNK_SIZE, 1_000_000 // max(1, n_subjects)))


def _bootstrap_mean_ci(values: np.ndarray) -> list[float] | None:
    vals = np.asarray(values, dtype=np.float64)
    n = int(vals.size)
    if n == 0:
        return None
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    boot = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    chunk = _boot_chunk(n)
    for start in range(0, BOOTSTRAP_REPLICATES, chunk):
        m = min(chunk, BOOTSTRAP_REPLICATES - start)
        idx = rng.integers(0, n, size=(m, n))
        boot[start:start + m] = vals[idx].mean(axis=1)
    return _percentile_ci(boot)


def _bootstrap_paired(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    n = int(a.size)
    if n == 0 or b.size != n:
        return {
            "c5_estimate": None,
            "c5_ci95": None,
            "random_estimate": None,
            "random_ci95": None,
            "delta_estimate": None,
            "delta_ci95": None,
        }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    a_boot = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    b_boot = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    d_boot = np.empty(BOOTSTRAP_REPLICATES, dtype=np.float64)
    diff = a - b
    chunk = _boot_chunk(n)
    for start in range(0, BOOTSTRAP_REPLICATES, chunk):
        m = min(chunk, BOOTSTRAP_REPLICATES - start)
        idx = rng.integers(0, n, size=(m, n))
        a_boot[start:start + m] = a[idx].mean(axis=1)
        b_boot[start:start + m] = b[idx].mean(axis=1)
        d_boot[start:start + m] = diff[idx].mean(axis=1)
    return {
        "c5_estimate": float(a.mean()),
        "c5_ci95": _percentile_ci(a_boot),
        "random_estimate": float(b.mean()),
        "random_ci95": _percentile_ci(b_boot),
        "delta_estimate": float(diff.mean()),
        "delta_ci95": _percentile_ci(d_boot),
    }


def _holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    adjusted: list[float | None] = [None] * len(p_values)
    valid = [
        (idx, float(p))
        for idx, p in enumerate(p_values)
        if _finite_number(p)
    ]
    valid.sort(key=lambda pair: pair[1])
    m = len(valid)
    running = 0.0
    for rank, (idx, p) in enumerate(valid):
        candidate = (m - rank) * p
        running = max(running, candidate)
        adjusted[idx] = float(min(1.0, running))
    return adjusted


def _sign_flip_p_value(diffs: np.ndarray | None) -> dict[str, Any]:
    """Two-sided paired sign-flip test on subject-level differences."""
    base: dict[str, Any] = {
        "method": "not_defined",
        "alternative": "two_sided",
        "statistic": "mean_paired_difference",
        "n_subjects": 0,
        "observed_mean_difference": None,
        "p_value": None,
    }
    if diffs is None:
        base["undefined_reason"] = "no_paired_subjects"
        return base
    d = np.asarray(diffs, dtype=np.float64)
    n = int(d.size)
    base["n_subjects"] = n
    if n == 0:
        base["undefined_reason"] = "no_paired_subjects"
        return base
    observed_mean = float(d.mean())
    base["observed_mean_difference"] = observed_mean
    if n < 2:
        base["undefined_reason"] = "fewer_than_two_subjects"
        return base
    observed_abs_sum = abs(float(d.sum()))
    tol = 1e-12 * max(1.0, observed_abs_sum)
    if not np.any(d != 0.0):
        base["method"] = (
            "exact_sign_flip" if n <= EXACT_SIGN_FLIP_MAX_SUBJECTS
            else "monte_carlo_sign_flip"
        )
        base["p_value"] = 1.0
        if n <= EXACT_SIGN_FLIP_MAX_SUBJECTS:
            base["n_patterns"] = int(1 << n)
        else:
            base["n_resamples"] = int(BOOTSTRAP_REPLICATES)
            base["seed"] = BOOTSTRAP_SEED
        return base
    if n <= EXACT_SIGN_FLIP_MAX_SUBJECTS:
        total = 1 << n
        bit_positions = np.arange(n, dtype=np.uint64)
        chunk = 1 << 15
        count = 0
        for start in range(0, total, chunk):
            m = min(chunk, total - start)
            offsets = np.arange(start, start + m, dtype=np.uint64)
            bits = (offsets[:, None] >> bit_positions[None, :]) & np.uint64(1)
            signs = bits.astype(np.float64) * 2.0 - 1.0
            sums = signs @ d
            count += int(np.count_nonzero(np.abs(sums) >= observed_abs_sum - tol))
        base.update(
            {
                "method": "exact_sign_flip",
                "p_value": float(count / total),
                "n_patterns": int(total),
            }
        )
        return base
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    chunk = _boot_chunk(n)
    count = 0
    for start in range(0, BOOTSTRAP_REPLICATES, chunk):
        m = min(chunk, BOOTSTRAP_REPLICATES - start)
        signs = rng.integers(0, 2, size=(m, n)).astype(np.float64) * 2.0 - 1.0
        sums = signs @ d
        count += int(np.count_nonzero(np.abs(sums) >= observed_abs_sum - tol))
    base.update(
        {
            "method": "monte_carlo_sign_flip",
            "p_value": float((1 + count) / (BOOTSTRAP_REPLICATES + 1)),
            "n_resamples": int(BOOTSTRAP_REPLICATES),
            "seed": BOOTSTRAP_SEED,
        }
    )
    return base


# ---------------------------------------------------------------------------
# Validation and input preparation
# ---------------------------------------------------------------------------
def _validate_inputs(
    features: Mapping[str, Any],
    labels: Any,
    subjects: Any,
    rows: Any,
) -> tuple[
    dict[tuple[str, str, str], np.ndarray],
    np.ndarray,
    np.ndarray,
    list[Mapping[str, Any]],
    dict[str, Any],
]:
    raw_labels = np.asarray(labels)
    if raw_labels.ndim != 1:
        raise ValueError(f"labels must be 1-D; got shape {raw_labels.shape}")
    n = int(raw_labels.shape[0])
    if n == 0:
        raise ValueError("labels must not be empty")
    try:
        label_float = raw_labels.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("labels must be numeric 0/1") from exc
    if not np.all(np.isfinite(label_float)):
        raise ValueError("labels contain non-finite values")
    label_arr = label_float.astype(np.int64)
    if not np.array_equal(label_float, label_arr.astype(np.float64)):
        raise ValueError("labels must be integer 0/1")
    unique_labels = np.unique(label_arr)
    if not np.all(np.isin(unique_labels, [0, 1])):
        raise ValueError(f"labels must be 0/1; got {unique_labels.tolist()}")
    if len(unique_labels) != 2:
        raise ValueError("labels must contain both classes 0 and 1")
    if label_arr.min() < 0 or label_arr.max() > 1:
        raise ValueError("labels must be binary 0/1")

    raw_subjects = np.asarray(subjects)
    if raw_subjects.ndim != 1 or raw_subjects.shape[0] != n:
        raise ValueError(
            f"subjects must be 1-D with length {n}; got shape {raw_subjects.shape}"
        )
    try:
        subject_float = raw_subjects.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError("subjects must be integer-valued") from exc
    if not np.all(np.isfinite(subject_float)):
        raise ValueError("subjects contain non-finite values")
    subject_arr = subject_float.astype(np.int64)
    if not np.array_equal(subject_float, subject_arr.astype(np.float64)):
        raise ValueError("subjects must be integer-valued")
    if np.unique(subject_arr).size < 2:
        raise ValueError("at least two subjects are required for grouped CV")

    if isinstance(rows, (str, bytes)) or not isinstance(rows, Sequence):
        raise TypeError("rows must be a sequence of row mappings")
    if len(rows) != n:
        raise ValueError(f"rows length {len(rows)} does not match labels length {n}")
    for index, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise TypeError(f"rows[{index}] must be a mapping")

    if not isinstance(features, Mapping):
        raise TypeError("features must be a mapping arm -> pooling -> tap -> array")
    feature_arrays: dict[tuple[str, str, str], np.ndarray] = {}
    feature_shapes: dict[str, Any] = {}
    for arm in ALL_ARMS:
        if arm not in features:
            raise KeyError(f"features missing arm {arm!r}")
        if not isinstance(features[arm], Mapping):
            raise TypeError(f"features[{arm!r}] must be a mapping")
        feature_shapes[arm] = {}
        for pooling in POOLINGS:
            if pooling not in features[arm]:
                raise KeyError(f"features[{arm!r}] missing pooling {pooling!r}")
            if not isinstance(features[arm][pooling], Mapping):
                raise TypeError(
                    f"features[{arm!r}][{pooling!r}] must be a mapping"
                )
            feature_shapes[arm][pooling] = {}
            for tap in TAPS:
                if tap not in features[arm][pooling]:
                    raise KeyError(
                        f"features[{arm!r}][{pooling!r}] missing tap {tap!r}"
                    )
                arr = np.asarray(features[arm][pooling][tap])
                if arr.ndim != 2:
                    raise ValueError(
                        f"feature array {arm}/{pooling}/{tap} must be 2-D; got {arr.shape}"
                    )
                if arr.shape[0] != n or arr.shape[1] < 1:
                    raise ValueError(
                        f"feature array {arm}/{pooling}/{tap} shape {arr.shape} "
                        f"does not align with {n} rows"
                    )
                if not (
                    np.issubdtype(arr.dtype, np.floating)
                    or np.issubdtype(arr.dtype, np.integer)
                ):
                    raise TypeError(
                        f"feature array {arm}/{pooling}/{tap} must be numeric; got {arr.dtype}"
                    )
                feature_arrays[(arm, pooling, tap)] = arr
                feature_shapes[arm][pooling][tap] = [int(arr.shape[0]), int(arr.shape[1])]

    return feature_arrays, label_arr, subject_arr, rows, feature_shapes


def _prepare_row_metadata(
    rows: list[Mapping[str, Any]],
    subjects: np.ndarray,
    labels: np.ndarray,
    manifest_path: Path,
) -> tuple[list[dict[str, Any]], list[str], str, str]:
    """Extract stable row provenance and hash the immutable rows manifest."""
    n = len(rows)
    prepared: list[dict[str, Any]] = []
    extra_keys: list[str] = []
    seen_extra: set[str] = set()
    seen_uids: set[str] = set()
    for index, row in enumerate(rows):
        uid_raw = row.get("row_uid", row.get("window_uid"))
        if uid_raw is None:
            raise ValueError(f"rows[{index}] is missing row_uid/window_uid")
        uid = str(uid_raw)
        if uid in seen_uids:
            raise ValueError(f"duplicate row_uid: {uid!r}")
        seen_uids.add(uid)
        if "label" in row and row["label"] is not None:
            try:
                row_label = int(row["label"])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"rows[{index}] has non-integer label") from exc
            if row_label != int(labels[index]):
                raise ValueError(
                    f"rows[{index}]['label']={row_label} disagrees with labels[{index}]={int(labels[index])}"
                )
        if "subject" in row and row["subject"] is not None:
            subject_raw = row["subject"]
            if isinstance(subject_raw, (int, np.integer)) or (
                isinstance(subject_raw, str) and subject_raw.lstrip("+-").isdigit()
            ):
                if int(subject_raw) != int(subjects[index]):
                    raise ValueError(
                        f"rows[{index}]['subject']={subject_raw} disagrees with subjects[{index}]={int(subjects[index])}"
                    )
        run_raw = row.get("run")
        if run_raw is None:
            run_raw = row.get("run_id")
        if run_raw is None:
            run_raw = row.get("recording_uid", "")
        dataset_id = row.get("dataset_id", "")
        canonical_subject_id = row.get("canonical_subject_id", "")
        recording_uid = row.get("recording_uid", "")
        window_uid = row.get("window_uid", uid)
        split = row.get("split", "dev")
        extra: dict[str, Any] = {}
        for key, value in row.items():
            if key in _ROW_EXTRACTED_KEYS:
                continue
            col = key if key not in _RESERVED_EXTRA_COLUMNS else f"row_{key}"
            if col == "run" or col == "subject":
                col = f"row_{key}"
            extra[col] = _jsonable(value)
            if col not in seen_extra:
                seen_extra.add(col)
                extra_keys.append(col)
        prepared.append(
            {
                "row_uid": uid,
                "run": run_raw,
                "dataset_id": "" if dataset_id is None else str(dataset_id),
                "canonical_subject_id": (
                    "" if canonical_subject_id is None else str(canonical_subject_id)
                ),
                "recording_uid": "" if recording_uid is None else str(recording_uid),
                "window_uid": "" if window_uid is None else str(window_uid),
                "split": "" if split is None else str(split),
                "extra": extra,
            }
        )

    extra_keys.sort()
    rows_sha = _sha256_file(manifest_path)
    rows_sha_method = "file_sha256"
    return prepared, extra_keys, rows_sha, rows_sha_method


# ---------------------------------------------------------------------------
# Subject-grouped folds (emitted before fitting)
# ---------------------------------------------------------------------------
def _class_counts(y: np.ndarray) -> dict[str, int]:
    return {
        "0": int((y == 0).sum()),
        "1": int((y == 1).sum()),
    }


def _build_folds_document(
    subjects: np.ndarray,
    labels: np.ndarray,
    row_meta: list[dict[str, Any]],
    rows_sha: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    n = int(labels.shape[0])
    unique_subjects = sorted(int(s) for s in np.unique(subjects).tolist())
    n_folds = min(N_FOLDS_REQUESTED, len(unique_subjects))
    if n_folds < 2:
        raise ValueError("At least two subject folds are required")
    subject_sha = _sha256_json(unique_subjects)
    row_uids = [meta["row_uid"] for meta in row_meta]
    row_uids_sha = _sha256_json(row_uids)
    folds_by_seed: dict[str, Any] = {}
    summary_by_seed: dict[str, Any] = {}
    for seed in READOUT_SEEDS:
        seed_int = int(seed)
        rng = np.random.default_rng(seed_int)
        shuffled = rng.permutation(unique_subjects)
        fold_subject_arrays = np.array_split(shuffled, n_folds)
        fold_entries: list[dict[str, Any]] = []
        for fold_index, test_array in enumerate(fold_subject_arrays):
            test_subjects = sorted(int(s) for s in test_array.tolist())
            test_mask = np.isin(subjects, test_subjects)
            train_mask = ~test_mask
            test_indices = [int(i) for i in np.flatnonzero(test_mask).tolist()]
            train_indices = [int(i) for i in np.flatnonzero(train_mask).tolist()]
            if not test_indices or not train_indices:
                raise ValueError(
                    f"Empty train/test split for seed {seed_int} fold {fold_index}"
                )
            train_subjects = sorted(
                int(s) for s in np.unique(subjects[train_mask]).tolist()
            )
            train_counts = _class_counts(labels[train_mask])
            test_counts = _class_counts(labels[test_mask])
            if train_counts["0"] == 0 or train_counts["1"] == 0:
                raise ValueError(
                    f"Training split for seed {seed_int} fold {fold_index} "
                    f"lacks a class: {train_counts}"
                )
            fold_entries.append(
                {
                    "fold": int(fold_index),
                    "test_subjects": test_subjects,
                    "train_subjects": train_subjects,
                    "n_train_rows": int(len(train_indices)),
                    "n_test_rows": int(len(test_indices)),
                    "train_row_indices": train_indices,
                    "test_row_indices": test_indices,
                    "train_class_counts": train_counts,
                    "test_class_counts": test_counts,
                    "test_subjects_sha256": _sha256_json(test_subjects),
                    "train_subjects_sha256": _sha256_json(train_subjects),
                    "train_row_indices_sha256": _sha256_json(train_indices),
                    "test_row_indices_sha256": _sha256_json(test_indices),
                }
            )
        fold_assignment = [entry["test_subjects"] for entry in fold_entries]
        fold_split_sha = _sha256_json(
            {
                "seed": seed_int,
                "n_folds": int(n_folds),
                "n_subjects": len(unique_subjects),
                "fold_subjects": fold_assignment,
            }
        )
        seed_doc = {
            "seed": seed_int,
            "n_folds": int(n_folds),
            "n_subjects": len(unique_subjects),
            "n_rows": n,
            "subjects": unique_subjects,
            "subjects_sha256": subject_sha,
            "row_uids_sha256": row_uids_sha,
            "rows_manifest_sha256": rows_sha,
            "fold_assignment_sha256": fold_split_sha,
            "fold_split_sha256": fold_split_sha,
            "folds": fold_entries,
        }
        folds_by_seed[str(seed_int)] = seed_doc
        summary_by_seed[str(seed_int)] = {
            "seed": seed_int,
            "n_folds": int(n_folds),
            "subjects_sha256": subject_sha,
            "fold_assignment_sha256": fold_split_sha,
            "fold_split_sha256": fold_split_sha,
            "fold_subjects": fold_assignment,
        }
    doc = {
        "protocol": "p0_1_subject_grouped_5fold",
        "protocol_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "n_folds_requested": int(N_FOLDS_REQUESTED),
        "n_folds_used": int(n_folds),
        "n_subjects": len(unique_subjects),
        "n_rows": n,
        "sorted_subjects": unique_subjects,
        "subjects_sha256": subject_sha,
        "row_uids_sha256": row_uids_sha,
        "rows_manifest_sha256": rows_sha,
        "split_sha256": rows_sha,
        "readout_seeds": [int(s) for s in READOUT_SEEDS],
        "fold_method": (
            "numpy.random.default_rng(seed).permutation(sorted_subjects); "
            "numpy.array_split(..., n_folds)"
        ),
        "fold_hashes_note": (
            "fold_split_sha256 hashes the seed-specific subject-grouped fold "
            "assignment; rows_manifest_sha256 is the dev row manifest hash."
        ),
        "folds_by_readout_seed": folds_by_seed,
    }
    return doc, summary_by_seed


# ---------------------------------------------------------------------------
# Per-subject metrics and aggregation
# ---------------------------------------------------------------------------
def _subject_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.int64).reshape(-1)
    probs = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    n_trials = int(yt.size)
    n0 = int((yt == 0).sum())
    n1 = int((yt == 1).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tp = int(((yt == 1) & (yp == 1)).sum())
    recall0 = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    recall1 = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    out: dict[str, Any] = {
        "n_trials": n_trials,
        "n0": n0,
        "n1": n1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "recall_0": recall0,
        "recall_1": recall1,
        "balanced_accuracy": None,
        "macro_f1": None,
        "cohen_kappa": None,
        "auroc": None,
    }
    if n0 == 0 or n1 == 0:
        return out
    # Manual binary BA from per-class recalls; verified against sklearn in
    # verify_metric_parity().
    out["balanced_accuracy"] = float(0.5 * (recall0 + recall1))
    try:
        out["macro_f1"] = float(
            f1_score(yt, yp, labels=[0, 1], average="macro", zero_division=0)
        )
    except (ValueError, ZeroDivisionError):
        out["macro_f1"] = None
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kappa = float(cohen_kappa_score(yt, yp, labels=[0, 1]))
        if math.isfinite(kappa):
            out["cohen_kappa"] = kappa
    except (ValueError, ZeroDivisionError, FloatingPointError):
        out["cohen_kappa"] = None
    try:
        auc = float(roc_auc_score(yt, probs))
        if math.isfinite(auc):
            out["auroc"] = auc
    except (ValueError, ZeroDivisionError):
        out["auroc"] = None
    return out


def _mean_defined(values: Sequence[Any]) -> float | None:
    vals = [float(v) for v in values if _finite_number(v)]
    return float(np.mean(vals)) if vals else None


def _std_defined(values: Sequence[Any]) -> float | None:
    vals = [float(v) for v in values if _finite_number(v)]
    if len(vals) < 2:
        return None
    return float(np.std(vals, ddof=0))


def _point_summary(
    values_map: Mapping[int, Any],
    ordered_subjects: list[int],
) -> dict[str, Any]:
    defined: list[tuple[int, float]] = []
    excluded: list[int] = []
    for subject in ordered_subjects:
        value = values_map.get(subject)
        if _finite_number(value):
            defined.append((subject, float(value)))
        else:
            excluded.append(subject)
    values = [value for _, value in defined]
    return {
        "estimate": float(np.mean(values)) if values else None,
        "n_subjects_defined": len(defined),
        "n_subjects_total": len(ordered_subjects),
        "excluded_subjects": excluded,
    }


def _arm_summary(
    values_map: Mapping[int, Any],
    ordered_subjects: list[int],
    n_readout_seeds: int,
    n_init_seeds: int,
) -> dict[str, Any]:
    point = _point_summary(values_map, ordered_subjects)
    ci = None
    if point["estimate"] is not None:
        vals = np.asarray(
            [
                float(values_map[subject])
                for subject in ordered_subjects
                if _finite_number(values_map.get(subject))
            ],
            dtype=np.float64,
        )
        ci = _bootstrap_mean_ci(vals)
    out = dict(point)
    out["ci95"] = ci
    out["n_readout_seeds"] = int(n_readout_seeds)
    out["n_init_seeds"] = int(n_init_seeds)
    return out


def _compare_subject_maps(
    a_map: Mapping[int, Any],
    b_map: Mapping[int, Any],
    ordered_subjects: list[int],
    subject_counts: Mapping[int, Mapping[str, int]],
) -> tuple[dict[str, Any], np.ndarray | None]:
    common: list[int] = []
    missing: list[int] = []
    for subject in ordered_subjects:
        if _finite_number(a_map.get(subject)) and _finite_number(b_map.get(subject)):
            common.append(subject)
        else:
            missing.append(subject)
    paired_trials = int(
        sum(int(subject_counts[subject]["n_trials"]) for subject in common)
    )
    if common:
        a = np.asarray([float(a_map[subject]) for subject in common], dtype=np.float64)
        b = np.asarray([float(b_map[subject]) for subject in common], dtype=np.float64)
        boot = _bootstrap_paired(a, b)
        diffs = a - b
    else:
        boot = {
            "c5_estimate": None,
            "c5_ci95": None,
            "random_estimate": None,
            "random_ci95": None,
            "delta_estimate": None,
            "delta_ci95": None,
        }
        diffs = None
    summary = {
        "c5_estimate": boot["c5_estimate"],
        "c5_ci95": boot["c5_ci95"],
        "random_estimate": boot["random_estimate"],
        "random_ci95": boot["random_ci95"],
        "delta": boot["delta_estimate"],
        "delta_ci95": boot["delta_ci95"],
        "paired_subject_n": len(common),
        "subject_n": len(ordered_subjects),
        "paired_trials": paired_trials,
        "paired_subjects": common,
        "missing_subjects": missing,
        "paired_test": None,
        "holm": None,
    }
    return summary, diffs


# ---------------------------------------------------------------------------
# Main evaluation entry point
# ---------------------------------------------------------------------------
def evaluate(
    features: Mapping[str, Any],
    labels: np.ndarray,
    subjects: np.ndarray,
    rows: Sequence[Mapping[str, Any]],
    output_dir: Path | str,
    feature_hashes: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Fit the frozen grouped-CV linear probe readouts and write P0-1 outputs.

    Returns a JSON-serializable result dictionary (also written to
    ``reports/p0_1_results.json``; the orchestrator may augment and rewrite
    the final JSON).  Files are written beneath ``output_dir``:
    ``reports/p0_1_mi_random.csv``, ``predictions/p0_1_mi_oof.csv``,
    ``probes/p0_1_per_subject.csv``, ``probes/p0_1_models/...joblib`` and
    ``splits/p0_1_folds.json``.
    """
    out_dir = Path(output_dir)
    if not out_dir.exists():
        out_dir.mkdir(parents=True, exist_ok=True)
    hashes = {} if feature_hashes is None else feature_hashes
    if not isinstance(hashes, Mapping):
        raise TypeError("feature_hashes must be a mapping")
    hashes_payload = _jsonable(hashes)

    feature_arrays, label_arr, subject_arr, rows_list, feature_shapes = _validate_inputs(
        features, labels, subjects, rows
    )
    n_rows = int(label_arr.shape[0])
    row_meta, extra_keys, rows_manifest_sha, rows_sha_method = _prepare_row_metadata(
        list(rows_list), subject_arr, label_arr, out_dir / "splits/p0_1_rows.json"
    )

    unique_subjects = sorted(int(s) for s in np.unique(subject_arr).tolist())
    n_subjects = len(unique_subjects)
    subject_row_indices = {
        subject: np.flatnonzero(subject_arr == subject) for subject in unique_subjects
    }
    subject_counts = {
        subject: {
            "n_trials": int(indices.size),
            "n0": int((label_arr[indices] == 0).sum()),
            "n1": int((label_arr[indices] == 1).sum()),
        }
        for subject, indices in subject_row_indices.items()
    }
    dataset_ids = sorted(
        {meta["dataset_id"] for meta in row_meta if meta["dataset_id"]}
    )
    if len(dataset_ids) == 1:
        dataset_id = dataset_ids[0]
    elif dataset_ids:
        dataset_id = ";".join(dataset_ids)
    else:
        dataset_id = ""
    recording_ids = {meta["recording_uid"] for meta in row_meta if meta["recording_uid"]}
    if recording_ids:
        n_recordings = len(recording_ids)
    else:
        n_recordings = len(
            {
                (int(subject_arr[i]), str(row_meta[i]["run"]))
                for i in range(n_rows)
            }
        )

    # Required: emit the exact same splits to disk before any fitting.
    splits_doc, splits_summary_by_seed = _build_folds_document(
        subject_arr, label_arr, row_meta, rows_manifest_sha
    )
    splits_path = out_dir / "splits" / FOLDS_FILENAME
    _atomic_write_json(splits_path, splits_doc)
    if not splits_path.exists() or splits_path.stat().st_size == 0:
        raise RuntimeError(f"failed to emit splits before fitting: {splits_path}")
    splits_file_sha = _sha256_file(splits_path)
    folds_by_seed = splits_doc["folds_by_readout_seed"]
    n_folds_used = int(splits_doc["n_folds_used"])
    subjects_sha = splits_doc["subjects_sha256"]
    row_uids_sha = splits_doc["row_uids_sha256"]

    feature_sha_lookup = {
        str(key): str(value)
        for key, value in hashes.items()
        if isinstance(value, (str, int, float, bool))
    }
    class_order_json = json.dumps(CLASS_ORDER, separators=(",", ":"))
    predictions_path = out_dir / "predictions" / OOF_FILENAME
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_tmp = predictions_path.with_name(predictions_path.name + ".tmp")
    model_root = out_dir / "probes" / MODELS_DIRNAME

    subject_metrics: dict[str, dict[str, dict[str, dict[int, dict[int, dict[str, Any]]]]]] = {
        arm: {pooling: {tap: {} for tap in TAPS} for pooling in POOLINGS}
        for arm in ALL_ARMS
    }
    fit_records: list[dict[str, Any]] = []
    max_iter_observed = 0
    oof_row_count = 0

    oof_columns = PREDICTION_COLUMNS + extra_keys
    oof_handle = None
    try:
        oof_handle = predictions_tmp.open("w", newline="", encoding="utf-8")
        oof_writer = csv.writer(oof_handle, lineterminator="\n")
        oof_writer.writerow(oof_columns)
        for pooling in POOLINGS:
            for tap in TAPS:
                feature_for_branch = {
                    arm: feature_arrays[(arm, pooling, tap)] for arm in ALL_ARMS
                }
                for arm in ALL_ARMS:
                    feature = feature_for_branch[arm]
                    arm_role = "pretrained" if arm == PRETRAINED_ARM else "random"
                    init_seed = ARM_INIT_SEED[arm]
                    init_seed_cell = "" if init_seed is None else int(init_seed)
                    feature_sha = feature_sha_lookup.get(f"{arm}/{pooling}/{tap}", "")
                    for readout_seed in READOUT_SEEDS:
                        seed_int = int(readout_seed)
                        readout_run_id = f"{RUN_ID}/{arm}/{pooling}/{tap}/seed{seed_int}"
                        seed_doc = folds_by_seed[str(seed_int)]
                        fold_split_sha = seed_doc["fold_split_sha256"]
                        oof_prob0 = np.empty(n_rows, dtype=np.float64)
                        oof_prob1 = np.empty(n_rows, dtype=np.float64)
                        oof_pred = np.empty(n_rows, dtype=np.int64)
                        oof_fold = np.full(n_rows, -1, dtype=np.int64)
                        for fold_entry in seed_doc["folds"]:
                            fold_index = int(fold_entry["fold"])
                            train_idx = np.asarray(
                                fold_entry["train_row_indices"], dtype=np.int64
                            )
                            test_idx = np.asarray(
                                fold_entry["test_row_indices"], dtype=np.int64
                            )
                            X_train_raw = feature[train_idx]
                            X_test_raw = feature[test_idx]
                            y_train = label_arr[train_idx]
                            scaler = StandardScaler()
                            X_train_scaled = scaler.fit_transform(X_train_raw)
                            X_test_scaled = scaler.transform(X_test_raw)
                            clf = LogisticRegression(
                                C=REG_C,
                                penalty="l2",
                                solver="lbfgs",
                                max_iter=MAX_ITER,
                                random_state=seed_int,
                            )
                            with warnings.catch_warnings():
                                warnings.simplefilter("error", ConvergenceWarning)
                                clf.fit(X_train_scaled, y_train)
                            n_iter = int(np.max(np.asarray(clf.n_iter_)))
                            if n_iter >= MAX_ITER:
                                raise RuntimeError(
                                    f"LogisticRegression did not converge "
                                    f"({arm}/{pooling}/{tap}/seed{seed_int}/fold{fold_index}, "
                                    f"n_iter={n_iter}, max_iter={MAX_ITER})"
                                )
                            if n_iter > max_iter_observed:
                                max_iter_observed = n_iter
                            classes = [int(c) for c in clf.classes_.tolist()]
                            if classes != CLASS_ORDER:
                                raise RuntimeError(
                                    f"unexpected class order {classes} for "
                                    f"{arm}/{pooling}/{tap}/seed{seed_int}/fold{fold_index}"
                                )
                            proba = clf.predict_proba(X_test_scaled)
                            if proba.shape != (test_idx.size, 2):
                                raise RuntimeError(
                                    f"unexpected predict_proba shape {proba.shape}"
                                )
                            pred = np.asarray(clf.predict(X_test_scaled), dtype=np.int64)
                            p0 = np.asarray(proba[:, 0], dtype=np.float64)
                            p1 = np.asarray(proba[:, 1], dtype=np.float64)
                            if not (
                                np.all(np.isfinite(p0))
                                and np.all(np.isfinite(p1))
                                and np.all(p0 >= 0.0)
                                and np.all(p1 <= 1.0)
                            ):
                                raise RuntimeError(
                                    f"non-finite/invalid probabilities for "
                                    f"{arm}/{pooling}/{tap}/seed{seed_int}/fold{fold_index}"
                                )
                            oof_prob0[test_idx] = p0
                            oof_prob1[test_idx] = p1
                            oof_pred[test_idx] = pred
                            oof_fold[test_idx] = fold_index
                            fold_model_dir = (
                                model_root
                                / arm
                                / pooling
                                / tap
                                / f"seed{seed_int}"
                            )
                            fold_model_dir.mkdir(parents=True, exist_ok=True)
                            model_path = fold_model_dir / f"fold{fold_index}.joblib"
                            payload = {
                                "run_id": RUN_ID,
                                "protocol_version": PROTOCOL_VERSION,
                                "arm": arm,
                                "checkpoint_id": arm,
                                "component": "student" if arm == PRETRAINED_ARM else "random",
                                "init_seed": init_seed,
                                "readout_seed": seed_int,
                                "pooling": pooling,
                                "tap": tap,
                                "fold": fold_index,
                                "n_train_rows": int(train_idx.size),
                                "n_test_rows": int(test_idx.size),
                                "test_subjects": list(fold_entry["test_subjects"]),
                                "train_subjects": list(fold_entry["train_subjects"]),
                                "train_row_indices_sha256": fold_entry[
                                    "train_row_indices_sha256"
                                ],
                                "test_row_indices_sha256": fold_entry[
                                    "test_row_indices_sha256"
                                ],
                                "fold_split_sha256": fold_split_sha,
                                "rows_manifest_sha256": rows_manifest_sha,
                                "class_order": list(CLASS_ORDER),
                                "reg_c": REG_C,
                                "max_iter": MAX_ITER,
                                "n_iter": n_iter,
                                "converged": True,
                                "scaler": scaler,
                                "classifier": clf,
                            }
                            joblib.dump(payload, model_path, compress=0)
                            model_sha = _sha256_file(model_path)
                            fit_records.append(
                                {
                                    "arm": arm,
                                    "checkpoint_id": arm,
                                    "component": (
                                        "student" if arm == PRETRAINED_ARM else "random"
                                    ),
                                    "init_seed": init_seed,
                                    "pooling": pooling,
                                    "tap": tap,
                                    "readout_seed": seed_int,
                                    "fold": fold_index,
                                    "n_train_rows": int(train_idx.size),
                                    "n_test_rows": int(test_idx.size),
                                    "n_iter": n_iter,
                                    "max_iter": MAX_ITER,
                                    "converged": True,
                                    "model_path": model_path.relative_to(out_dir).as_posix(),
                                    "model_sha256": model_sha,
                                    "fold_split_sha256": fold_split_sha,
                                }
                            )
                        if np.any(oof_fold < 0) or not (
                            np.all(np.isfinite(oof_prob0)) and np.all(np.isfinite(oof_prob1))
                        ):
                            raise RuntimeError(
                                f"OOF predictions incomplete for "
                                f"{arm}/{pooling}/{tap}/seed{seed_int}"
                            )
                        if not (
                            np.all(oof_pred >= 0)
                            and np.all(oof_pred <= 1)
                            and np.all(np.isin(oof_pred, [0, 1]))
                        ):
                            raise RuntimeError("unexpected predicted labels")
                        # Per-subject OOF metrics for this exact model seed.
                        seed_subject_metrics: dict[int, dict[str, Any]] = {}
                        for subject in unique_subjects:
                            idx = subject_row_indices[subject]
                            seed_subject_metrics[subject] = _subject_binary_metrics(
                                label_arr[idx], oof_pred[idx], oof_prob1[idx]
                            )
                        subject_metrics[arm][pooling][tap][seed_int] = (
                            seed_subject_metrics
                        )
                        # Write one long-format row for every trial.
                        for i in range(n_rows):
                            meta = row_meta[i]
                            prob0 = float(oof_prob0[i])
                            prob1 = float(oof_prob1[i])
                            pred_i = int(oof_pred[i])
                            label_i = int(label_arr[i])
                            probabilities_json = json.dumps(
                                [prob0, prob1], separators=(",", ":")
                            )
                            row_values = [
                                readout_run_id,
                                arm,
                                meta["dataset_id"],
                                meta["canonical_subject_id"],
                                meta["recording_uid"],
                                meta["window_uid"],
                                meta["split"],
                                label_i,
                                class_order_json,
                                probabilities_json,
                                pred_i,
                                seed_int,
                                "none",
                                rows_manifest_sha,
                                arm,
                                arm_role,
                                init_seed_cell,
                                pooling,
                                tap,
                                int(oof_fold[i]),
                                i,
                                meta["row_uid"],
                                int(subject_arr[i]),
                                prob0,
                                prob1,
                                int(pred_i == label_i),
                                fold_split_sha,
                                feature_sha,
                                meta["run"],
                            ]
                            row_values.extend(
                                _csv_cell(meta["extra"].get(key))
                                for key in extra_keys
                            )
                            oof_writer.writerow(row_values)
                            oof_row_count += 1
        oof_handle.flush()
        oof_handle.close()
        oof_handle = None
        os.replace(predictions_tmp, predictions_path)
    except Exception:
        if oof_handle is not None:
            oof_handle.close()
        if predictions_tmp.exists():
            predictions_tmp.unlink()
        raise
    oof_sha = _sha256_file(predictions_path)
    expected_oof_rows = (
        len(ALL_ARMS) * len(POOLINGS) * len(TAPS) * len(READOUT_SEEDS) * n_rows
    )
    if oof_row_count != expected_oof_rows:
        raise RuntimeError(
            f"OOF row count {oof_row_count} != expected {expected_oof_rows}"
        )

    # ------------------------------------------------------------------
    # Combine subject metrics: readout seeds first, then random init seeds.
    # ------------------------------------------------------------------
    combined: dict[str, dict[str, dict[str, dict[int, dict[str, Any]]]]] = {
        arm_key: {pooling: {tap: {} for tap in TAPS} for pooling in POOLINGS}
        for arm_key in (*ALL_ARMS, "Random")
    }
    for pooling in POOLINGS:
        for tap in TAPS:
            for subject in unique_subjects:
                for arm in ALL_ARMS:
                    metrics_avg: dict[str, float | None] = {}
                    seed_sd: dict[str, float | None] = {}
                    seed_count: dict[str, int] = {}
                    for metric in MAIN_METRICS:
                        seed_values = [
                            subject_metrics[arm][pooling][tap][int(seed)][subject][metric]
                            for seed in READOUT_SEEDS
                        ]
                        metrics_avg[metric] = _mean_defined(seed_values)
                        seed_sd[metric] = _std_defined(seed_values)
                        seed_count[metric] = sum(
                            1 for v in seed_values if _finite_number(v)
                        )
                    combined[arm][pooling][tap][subject] = {
                        "metrics": metrics_avg,
                        "seed_sd": seed_sd,
                        "seed_count": seed_count,
                    }
                random_metrics: dict[str, float | None] = {}
                random_sd: dict[str, float | None] = {}
                random_count: dict[str, int] = {}
                for metric in MAIN_METRICS:
                    init_means: list[float] = []
                    all_values: list[float] = []
                    for arm in RANDOM_ARMS:
                        seed_values = [
                            subject_metrics[arm][pooling][tap][int(seed)][subject][metric]
                            for seed in READOUT_SEEDS
                        ]
                        finite_values = [
                            float(v) for v in seed_values if _finite_number(v)
                        ]
                        all_values.extend(finite_values)
                        if finite_values:
                            init_means.append(float(np.mean(finite_values)))
                    random_metrics[metric] = (
                        float(np.mean(init_means)) if init_means else None
                    )
                    random_sd[metric] = _std_defined(all_values)
                    random_count[metric] = len(all_values)
                combined["Random"][pooling][tap][subject] = {
                    "metrics": random_metrics,
                    "seed_sd": random_sd,
                    "seed_count": random_count,
                }

    # ------------------------------------------------------------------
    # Endpoint summaries, paired comparisons and sign-flip tests.
    # ------------------------------------------------------------------
    endpoint_results: dict[str, dict[str, Any]] = {}
    for pooling in POOLINGS:
        endpoint_results[pooling] = {}
        family = (
            "primary" if pooling == PRIMARY_POOLING else "secondary_lateralized"
        )
        for tap in TAPS:
            arm_metrics: dict[str, dict[str, dict[str, Any]]] = {}
            for arm_key in (*ALL_ARMS, "Random"):
                metric_summaries: dict[str, dict[str, Any]] = {}
                for metric in MAIN_METRICS:
                    values_map = {
                        subject: combined[arm_key][pooling][tap][subject]["metrics"][metric]
                        for subject in unique_subjects
                    }
                    metric_summaries[metric] = _arm_summary(
                        values_map,
                        unique_subjects,
                        n_readout_seeds=len(READOUT_SEEDS),
                        n_init_seeds=(
                            len(RANDOM_ARMS) if arm_key == "Random" else 1
                        ),
                    )
                arm_metrics[arm_key] = metric_summaries
            per_readout_seed: dict[str, Any] = {}
            for arm in ALL_ARMS:
                per_readout_seed[arm] = {}
                for seed in READOUT_SEEDS:
                    seed_key = str(int(seed))
                    metric_points: dict[str, Any] = {}
                    for metric in MAIN_METRICS:
                        values_map = {
                            subject: subject_metrics[arm][pooling][tap][int(seed)][subject][metric]
                            for subject in unique_subjects
                        }
                        metric_points[metric] = _point_summary(
                            values_map, unique_subjects
                        )
                    per_readout_seed[arm][seed_key] = metric_points
            comparison_metrics: dict[str, dict[str, Any]] = {}
            for metric in MAIN_METRICS:
                a_map = {
                    subject: combined[PRETRAINED_ARM][pooling][tap][subject]["metrics"][metric]
                    for subject in unique_subjects
                }
                b_map = {
                    subject: combined["Random"][pooling][tap][subject]["metrics"][metric]
                    for subject in unique_subjects
                }
                summary, diffs = _compare_subject_maps(
                    a_map, b_map, unique_subjects, subject_counts
                )
                if metric == PRIMARY_METRIC:
                    summary["paired_test"] = _sign_flip_p_value(diffs)
                comparison_metrics[metric] = summary
            ba_summary = comparison_metrics[PRIMARY_METRIC]
            comparison: dict[str, Any] = {
                "comparison": "C5_vs_Random",
                "run_id": RUN_ID,
                "tier": TIER,
                "priority": PRIORITY,
                "arm": PRETRAINED_ARM,
                "reference_arm": "Random",
                "checkpoint_id": PRETRAINED_ARM,
                "reference_checkpoint_id": "Random",
                "dataset_id": dataset_id,
                "split_name": SPLIT_NAME,
                "split_sha256": rows_manifest_sha,
                "pooling": pooling,
                "tap": tap,
                "endpoint_family": family,
                "primary_metric": PRIMARY_METRIC,
                "metrics": comparison_metrics,
                "paired_subject_n": ba_summary["paired_subject_n"],
                "subject_n": len(unique_subjects),
                "trials": n_rows,
                "n_trials": n_rows,
                "n_windows": n_rows,
                "n_subjects": len(unique_subjects),
                "n_recordings": n_recordings,
                "paired_trials": ba_summary["paired_trials"],
                "readout_seeds": [int(s) for s in READOUT_SEEDS],
                "readout_seed_count": len(READOUT_SEEDS),
                "random_init_seeds": [int(s) for s in RANDOM_INIT_SEEDS],
                "random_init_seed_count": len(RANDOM_ARMS),
                "c5_model_seed_count": len(READOUT_SEEDS),
                "random_model_seed_count": len(READOUT_SEEDS) * len(RANDOM_ARMS),
                "pretraining_runs": PRETRAINING_RUNS,
                "inference_unit": "subject",
                "folds_not_independent": True,
                "status": STATUS,
                "metric_record_status": MEASURED_STATUS,
                "bootstrap": {
                    "seed": BOOTSTRAP_SEED,
                    "replicates": BOOTSTRAP_REPLICATES,
                    "chunk_size": BOOTSTRAP_CHUNK_SIZE,
                    "confidence_level": CONFIDENCE_LEVEL,
                    "method": "percentile",
                    "unit": "subject",
                },
                "paired_test": ba_summary["paired_test"],
                "holm": None,
                "endpoint_pairing_note": (
                    "C5 and Random use paired common subject coverage; folds are "
                    "not independent replicates."
                ),
            }
            endpoint_results[pooling][tap] = {
                "pooling": pooling,
                "tap": tap,
                "endpoint_family": family,
                "arm_metrics": arm_metrics,
                "per_readout_seed": per_readout_seed,
                "comparison": comparison,
            }

    # Holm within pre-declared primary family (valid_mean mid/last) and
    # separately labelled secondary lateralized family.
    holm_families: dict[str, Any] = {}
    family_specs = [
        (
            "primary",
            PRIMARY_POOLING,
            "p0_1_primary_valid_mean_mid_last",
            "primary_predeclared_mid_last",
        ),
        (
            "secondary_lateralized",
            "lateralized",
            "p0_1_secondary_lateralized_mid_last",
            "secondary_legacy_pooling_reported_separately_no_favorable_selection",
        ),
    ]
    for family_key, pooling, family_name, label in family_specs:
        entries: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        raw_ps: list[float | None] = []
        for tap in TAPS:
            comp = endpoint_results[pooling][tap]["comparison"]
            ba = comp["metrics"][PRIMARY_METRIC]
            paired_test = ba.get("paired_test") or {}
            p_value = paired_test.get("p_value") if isinstance(paired_test, Mapping) else None
            entries.append((tap, comp, ba))
            raw_ps.append(p_value)
        adjusted_ps = _holm_adjust(raw_ps)
        tests: list[dict[str, Any]] = []
        for (tap, comp, ba), raw_p, holm_p in zip(entries, raw_ps, adjusted_ps):
            holm_obj = {
                "family": family_name,
                "family_key": family_key,
                "label": label,
                "raw_p": raw_p,
                "holm_p": holm_p,
                "alpha": ALPHA,
                "significant": bool(holm_p is not None and holm_p <= ALPHA),
                "method": "Holm step-down",
            }
            ba["holm"] = holm_obj
            comp["holm"] = holm_obj
            comp["paired_test"] = ba["paired_test"]
            tests.append(
                {
                    "pooling": pooling,
                    "tap": tap,
                    "metric": PRIMARY_METRIC,
                    "raw_p": raw_p,
                    "holm_p": holm_p,
                    "significant": bool(holm_p is not None and holm_p <= ALPHA),
                    "paired_subject_n": ba["paired_subject_n"],
                }
            )
        holm_families[family_key] = {
            "family": family_name,
            "label": label,
            "alpha": ALPHA,
            "method": "Holm step-down",
            "test": "two-sided paired sign-flip on subject-level BA differences",
            "pooling": pooling,
            "tests": tests,
        }

    comparisons: list[dict[str, Any]] = [
        endpoint_results[pooling][tap]["comparison"]
        for pooling in POOLINGS
        for tap in TAPS
    ]

    # ------------------------------------------------------------------
    # Random per-init JSON section
    # ------------------------------------------------------------------
    random_per_init: dict[str, Any] = {
        "readout_seeds": [int(s) for s in READOUT_SEEDS],
        "init_seeds": [int(s) for s in RANDOM_INIT_SEEDS],
        "note": (
            "Each random init is averaged over readout seeds per subject; the "
            "Random reference further averages per-init subject values over "
            "init seeds 42/43/44."
        ),
        "arms": {},
    }
    for arm in RANDOM_ARMS:
        arm_payload: dict[str, Any] = {
            "checkpoint_id": arm,
            "init_seed": ARM_INIT_SEED[arm],
            "component": "random",
            "pooling": {},
        }
        for pooling in POOLINGS:
            arm_payload["pooling"][pooling] = {}
            for tap in TAPS:
                metrics_payload: dict[str, Any] = {}
                for metric in MAIN_METRICS:
                    summary_m = dict(
                        endpoint_results[pooling][tap]["arm_metrics"][arm][metric]
                    )
                    summary_m["per_readout_seed"] = {
                        str(int(seed)): endpoint_results[pooling][tap][
                            "per_readout_seed"
                        ][arm][str(int(seed))][metric]
                        for seed in READOUT_SEEDS
                    }
                    metrics_payload[metric] = summary_m
                arm_payload["pooling"][pooling][tap] = metrics_payload
        random_per_init["arms"][arm] = arm_payload

    # ------------------------------------------------------------------
    # Schema-compatible metric records and comparison records
    # ------------------------------------------------------------------
    bootstrap_meta = {
        "seed": BOOTSTRAP_SEED,
        "replicates": BOOTSTRAP_REPLICATES,
        "chunk_size": BOOTSTRAP_CHUNK_SIZE,
        "confidence_level": CONFIDENCE_LEVEL,
        "method": "percentile",
        "unit": "subject",
    }
    metric_records: list[dict[str, Any]] = []
    for pooling in POOLINGS:
        family = (
            "primary" if pooling == PRIMARY_POOLING else "secondary_lateralized"
        )
        for tap in TAPS:
            tap_spec = TAP_SPECS[tap]
            for arm_key in (*ALL_ARMS, "Random"):
                if arm_key == "Random":
                    checkpoint_id = "Random"
                    component = "random"
                    seed_value: int | None = None
                    init_seed_count = len(RANDOM_ARMS)
                elif arm_key == PRETRAINED_ARM:
                    checkpoint_id = PRETRAINED_ARM
                    component = "student"
                    seed_value = None
                    init_seed_count = 1
                else:
                    checkpoint_id = arm_key
                    component = "random"
                    seed_value = ARM_INIT_SEED[arm_key]
                    init_seed_count = 1
                for metric in MAIN_METRICS:
                    summary_m = endpoint_results[pooling][tap]["arm_metrics"][arm_key][metric]
                    metric_records.append(
                        {
                            "run_id": RUN_ID,
                            "protocol_version": PROTOCOL_VERSION,
                            "tier": TIER,
                            "priority": PRIORITY,
                            "checkpoint_id": checkpoint_id,
                            "component": component,
                            "seed": seed_value,
                            "dataset_id": dataset_id,
                            "split_name": SPLIT_NAME,
                            "split_sha256": rows_manifest_sha,
                            "fold_split_sha256_by_readout_seed": {
                                str(int(s)): folds_by_seed[str(int(s))][
                                    "fold_split_sha256"
                                ]
                                for s in READOUT_SEEDS
                            },
                            "metric": metric,
                            "metric_definition_id": DEFINITION_IDS[metric],
                            "estimate": summary_m["estimate"],
                            "ci95": summary_m["ci95"],
                            "n_subjects": summary_m["n_subjects_defined"],
                            "n_subjects_total": summary_m["n_subjects_total"],
                            "excluded_subjects": summary_m["excluded_subjects"],
                            "n_recordings": n_recordings,
                            "n_windows": n_rows,
                            "n_trials": n_rows,
                            "pretraining_runs": PRETRAINING_RUNS,
                            "readout_seeds": [int(s) for s in READOUT_SEEDS],
                            "readout_seed_count": len(READOUT_SEEDS),
                            "random_init_seeds": [int(s) for s in RANDOM_INIT_SEEDS],
                            "random_init_seed_count": init_seed_count,
                            "inference_unit": "subject",
                            "status": MEASURED_STATUS,
                            "pooling": pooling,
                            "tap": tap,
                            "endpoint_family": family,
                            "depth": int(tap_spec["depth"]),
                            "normalization": tap_spec["normalization"],
                            "folds_not_independent": True,
                            "bootstrap": bootstrap_meta,
                            "note": (
                                "Five subject-grouped out-of-fold folds are not "
                                "independent replicates; inference unit is subject."
                            ),
                        }
                    )

    comparison_records: list[dict[str, Any]] = []
    for pooling in POOLINGS:
        for tap in TAPS:
            comp = endpoint_results[pooling][tap]["comparison"]
            tap_spec = TAP_SPECS[tap]
            for metric in MAIN_METRICS:
                m = comp["metrics"][metric]
                comparison_records.append(
                    {
                        "run_id": RUN_ID,
                        "protocol_version": PROTOCOL_VERSION,
                        "tier": TIER,
                        "priority": PRIORITY,
                        "comparison": "C5_vs_Random",
                        "checkpoint_id": PRETRAINED_ARM,
                        "reference_checkpoint_id": "Random",
                        "dataset_id": dataset_id,
                        "split_name": SPLIT_NAME,
                        "split_sha256": rows_manifest_sha,
                        "fold_split_sha256_by_readout_seed": {
                            str(int(s)): folds_by_seed[str(int(s))][
                                "fold_split_sha256"
                            ]
                            for s in READOUT_SEEDS
                        },
                        "pooling": pooling,
                        "tap": tap,
                        "endpoint_family": comp["endpoint_family"],
                        "metric": f"{metric}_delta",
                        "metric_definition_id": f"paired_{DEFINITION_IDS[metric]}_delta",
                        "estimate": m["delta"],
                        "ci95": m["delta_ci95"],
                        "c5_estimate": m["c5_estimate"],
                        "c5_ci95": m["c5_ci95"],
                        "random_estimate": m["random_estimate"],
                        "random_ci95": m["random_ci95"],
                        "delta": m["delta"],
                        "delta_ci95": m["delta_ci95"],
                        "paired_subject_n": m["paired_subject_n"],
                        "subject_n": m["subject_n"],
                        "n_subjects": m["paired_subject_n"],
                        "n_recordings": n_recordings,
                        "n_windows": n_rows,
                        "n_trials": n_rows,
                        "paired_trials": m["paired_trials"],
                        "pretraining_runs": PRETRAINING_RUNS,
                        "readout_seeds": [int(s) for s in READOUT_SEEDS],
                        "readout_seed_count": len(READOUT_SEEDS),
                        "random_init_seeds": [int(s) for s in RANDOM_INIT_SEEDS],
                        "random_init_seed_count": len(RANDOM_ARMS),
                        "inference_unit": "subject",
                        "status": MEASURED_STATUS,
                        "folds_not_independent": True,
                        "depth": int(tap_spec["depth"]),
                        "normalization": tap_spec["normalization"],
                        "paired_test": m.get("paired_test"),
                        "holm": m.get("holm"),
                        "bootstrap": bootstrap_meta,
                    }
                )

    # ------------------------------------------------------------------
    # Per-subject CSV
    # ------------------------------------------------------------------
    per_subject_rows: list[dict[str, Any]] = []
    arm_order = (*ALL_ARMS, "Random")
    for pooling in POOLINGS:
        for tap in TAPS:
            for subject in unique_subjects:
                counts = subject_counts[subject]
                for arm_key in arm_order:
                    if arm_key == PRETRAINED_ARM:
                        arm_role = "pretrained"
                        init_seed_value: Any = None
                        n_init_seeds = 1
                        aggregation = "readout_seed_mean"
                        sd_scope = "readout_seeds"
                    elif arm_key == "Random":
                        arm_role = "random_aggregated"
                        init_seed_value = "mean"
                        n_init_seeds = len(RANDOM_ARMS)
                        aggregation = "readout_seed_mean_then_init_seed_mean"
                        sd_scope = "readout_and_init_seeds"
                    else:
                        arm_role = "random_init"
                        init_seed_value = ARM_INIT_SEED[arm_key]
                        n_init_seeds = 1
                        aggregation = "readout_seed_mean"
                        sd_scope = "readout_seeds"
                    entry = combined[arm_key][pooling][tap][subject]
                    metrics = entry["metrics"]
                    seed_sd = entry["seed_sd"]
                    reasons: list[str] = []
                    if metrics["balanced_accuracy"] is None:
                        if counts["n0"] == 0 or counts["n1"] == 0:
                            reasons.append("balanced_accuracy:single_class_true_labels")
                        else:
                            reasons.append("balanced_accuracy:undefined")
                    for metric in SECONDARY_METRICS:
                        if metrics[metric] is None:
                            reasons.append(f"{metric}:undefined")
                    per_subject_rows.append(
                        {
                            "arm": arm_key,
                            "arm_role": arm_role,
                            "init_seed": init_seed_value,
                            "pooling": pooling,
                            "tap": tap,
                            "dataset_id": dataset_id,
                            "split_name": SPLIT_NAME,
                            "subject": subject,
                            "n_trials": counts["n_trials"],
                            "n0": counts["n0"],
                            "n1": counts["n1"],
                            "balanced_accuracy": metrics["balanced_accuracy"],
                            "macro_f1": metrics["macro_f1"],
                            "cohen_kappa": metrics["cohen_kappa"],
                            "auroc": metrics["auroc"],
                            "balanced_accuracy_seed_sd": seed_sd["balanced_accuracy"],
                            "macro_f1_seed_sd": seed_sd["macro_f1"],
                            "cohen_kappa_seed_sd": seed_sd["cohen_kappa"],
                            "auroc_seed_sd": seed_sd["auroc"],
                            "n_readout_seeds": len(READOUT_SEEDS),
                            "n_init_seeds": n_init_seeds,
                            "aggregation": aggregation,
                            "seed_sd_scope": sd_scope,
                            "missing_reason": ";".join(reasons),
                        }
                    )
    per_subject_path = out_dir / "probes" / PER_SUBJECT_FILENAME
    per_subject_path.parent.mkdir(parents=True, exist_ok=True)
    per_subject_tmp = per_subject_path.with_name(per_subject_path.name + ".tmp")
    with per_subject_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(PER_SUBJECT_COLUMNS)
        for row in per_subject_rows:
            writer.writerow([_csv_cell(row.get(col)) for col in PER_SUBJECT_COLUMNS])
    os.replace(per_subject_tmp, per_subject_path)
    per_subject_sha = _sha256_file(per_subject_path)

    # ------------------------------------------------------------------
    # Aggregate report CSV (C5 vs Random for both taps/poolings)
    # ------------------------------------------------------------------
    report_rows: list[dict[str, Any]] = []
    report_note = (
        "Folds are subject-grouped but not independent replicates; inference "
        "unit is subject. Primary BA uses paired common subject coverage, "
        "subject bootstrap CIs (seed 20261225, 10000 replicates) and two-sided "
        "paired sign-flip p-values with Holm within the predeclared primary "
        "valid_mean mid/last family. Lateralized pooling is legacy secondary, "
        "reported separately with its own labelled Holm family; no favorable "
        "selection across poolings or taps. pretraining_runs=1."
    )
    for pooling in POOLINGS:
        for tap in TAPS:
            comp = endpoint_results[pooling][tap]["comparison"]
            ba = comp["metrics"][PRIMARY_METRIC]
            holm = ba.get("holm") or {}
            paired_test = ba.get("paired_test") or {}
            c5_ci = ba["c5_ci95"] or [None, None]
            random_ci = ba["random_ci95"] or [None, None]
            delta_ci = ba["delta_ci95"] or [None, None]
            row: dict[str, Any] = {
                "comparison": "C5_vs_Random",
                "status": STATUS,
                "metric_record_status": MEASURED_STATUS,
                "tier": TIER,
                "priority": PRIORITY,
                "dataset_id": dataset_id,
                "split_name": SPLIT_NAME,
                "arm": PRETRAINED_ARM,
                "reference_arm": "Random",
                "pooling": pooling,
                "tap": tap,
                "endpoint_family": comp["endpoint_family"],
                "metric": PRIMARY_METRIC,
                "c5_estimate": ba["c5_estimate"],
                "c5_ci95_low": c5_ci[0],
                "c5_ci95_high": c5_ci[1],
                "random_estimate": ba["random_estimate"],
                "random_ci95_low": random_ci[0],
                "random_ci95_high": random_ci[1],
                "delta": ba["delta"],
                "delta_ci95_low": delta_ci[0],
                "delta_ci95_high": delta_ci[1],
                "paired_subject_n": ba["paired_subject_n"],
                "subject_n": len(unique_subjects),
                "trials": n_rows,
                "paired_trials": ba["paired_trials"],
                "n_recordings": n_recordings,
                "readout_seeds": ",".join(str(int(s)) for s in READOUT_SEEDS),
                "readout_seed_count": len(READOUT_SEEDS),
                "random_init_seeds": ",".join(str(int(s)) for s in RANDOM_INIT_SEEDS),
                "random_init_seed_count": len(RANDOM_ARMS),
                "c5_model_seed_count": len(READOUT_SEEDS),
                "random_model_seed_count": len(READOUT_SEEDS) * len(RANDOM_ARMS),
                "pretraining_runs": PRETRAINING_RUNS,
                "paired_test": paired_test.get("method"),
                "paired_test_p": paired_test.get("p_value"),
                "holm_family": holm.get("family"),
                "holm_p": holm.get("holm_p"),
                "holm_significant_alpha_0_05": holm.get("significant"),
                "inference_unit": "subject",
                "folds_not_independent": True,
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "split_sha256": rows_manifest_sha,
                "inference_note": report_note,
            }
            for metric in SECONDARY_METRICS:
                m = comp["metrics"][metric]
                m_c5_ci = m["c5_ci95"] or [None, None]
                m_random_ci = m["random_ci95"] or [None, None]
                m_delta_ci = m["delta_ci95"] or [None, None]
                row[f"{metric}_c5_estimate"] = m["c5_estimate"]
                row[f"{metric}_c5_ci95_low"] = m_c5_ci[0]
                row[f"{metric}_c5_ci95_high"] = m_c5_ci[1]
                row[f"{metric}_random_estimate"] = m["random_estimate"]
                row[f"{metric}_random_ci95_low"] = m_random_ci[0]
                row[f"{metric}_random_ci95_high"] = m_random_ci[1]
                row[f"{metric}_delta"] = m["delta"]
                row[f"{metric}_delta_ci95_low"] = m_delta_ci[0]
                row[f"{metric}_delta_ci95_high"] = m_delta_ci[1]
            report_rows.append(row)
    report_path = out_dir / "reports" / REPORT_FILENAME
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_tmp = report_path.with_name(report_path.name + ".tmp")
    with report_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(REPORT_COLUMNS)
        for row in report_rows:
            writer.writerow([_csv_cell(row.get(col)) for col in REPORT_COLUMNS])
    os.replace(report_tmp, report_path)
    report_sha = _sha256_file(report_path)

    # ------------------------------------------------------------------
    # Summary / result JSON
    # ------------------------------------------------------------------
    model_manifest = [
        {"path": record["model_path"], "sha256": record["model_sha256"]}
        for record in fit_records
    ]
    model_manifest_sha = _sha256_json(model_manifest)
    readout_outputs = {
        "oof_predictions": {
            "path": f"predictions/{OOF_FILENAME}",
            "sha256": oof_sha,
            "n_rows": oof_row_count,
        },
        "per_subject_csv": {
            "path": f"probes/{PER_SUBJECT_FILENAME}",
            "sha256": per_subject_sha,
            "n_rows": len(per_subject_rows),
        },
        "report_csv": {
            "path": f"reports/{REPORT_FILENAME}",
            "sha256": report_sha,
            "n_rows": len(report_rows),
        },
        "splits_json": {
            "path": f"splits/{FOLDS_FILENAME}",
            "sha256": splits_file_sha,
        },
        "models": {
            "directory": f"probes/{MODELS_DIRNAME}",
            "n_models": len(fit_records),
            "manifest_sha256": model_manifest_sha,
        },
    }

    endpoints_summary: dict[str, Any] = {}
    for pooling in POOLINGS:
        endpoints_summary[pooling] = {}
        for tap in TAPS:
            ep = endpoint_results[pooling][tap]
            comp = ep["comparison"]
            ba = comp["metrics"][PRIMARY_METRIC]
            endpoints_summary[pooling][tap] = {
                "endpoint_family": ep["endpoint_family"],
                "primary_metric": PRIMARY_METRIC,
                "balanced_accuracy": {
                    "c5_estimate": ba["c5_estimate"],
                    "c5_ci95": ba["c5_ci95"],
                    "random_estimate": ba["random_estimate"],
                    "random_ci95": ba["random_ci95"],
                    "delta": ba["delta"],
                    "delta_ci95": ba["delta_ci95"],
                    "paired_subject_n": ba["paired_subject_n"],
                    "subject_n": ba["subject_n"],
                    "paired_test": ba["paired_test"],
                    "holm": ba["holm"],
                    "status": MEASURED_STATUS,
                },
                "secondary_metrics": {
                    metric: {
                        "c5_estimate": ep["comparison"]["metrics"][metric][
                            "c5_estimate"
                        ],
                        "c5_ci95": ep["comparison"]["metrics"][metric]["c5_ci95"],
                        "random_estimate": ep["comparison"]["metrics"][metric][
                            "random_estimate"
                        ],
                        "random_ci95": ep["comparison"]["metrics"][metric][
                            "random_ci95"
                        ],
                        "delta": ep["comparison"]["metrics"][metric]["delta"],
                        "delta_ci95": ep["comparison"]["metrics"][metric][
                            "delta_ci95"
                        ],
                        "paired_subject_n": ep["comparison"]["metrics"][metric][
                            "paired_subject_n"
                        ],
                    }
                    for metric in SECONDARY_METRICS
                },
                "random_per_init_estimates": {
                    arm: {
                        metric: ep["arm_metrics"][arm][metric]["estimate"]
                        for metric in MAIN_METRICS
                    }
                    for arm in RANDOM_ARMS
                },
            }

    summary = {
        "run_id": RUN_ID,
        "protocol_version": PROTOCOL_VERSION,
        "priority": PRIORITY,
        "tier": TIER,
        "status": MEASURED_STATUS,
        "status_label": STATUS,
        "split_name": SPLIT_NAME,
        "split_sha256": rows_manifest_sha,
        "dataset_id": dataset_id,
        "primary_metric": PRIMARY_METRIC,
        "primary_pooling": PRIMARY_POOLING,
        "readout_seeds": [int(s) for s in READOUT_SEEDS],
        "random_init_seeds": [int(s) for s in RANDOM_INIT_SEEDS],
        "pretraining_runs": PRETRAINING_RUNS,
        "inference_unit": "subject",
        "folds_not_independent": True,
        "n_subjects": len(unique_subjects),
        "n_recordings": n_recordings,
        "n_windows": n_rows,
        "n_trials": n_rows,
        "alpha": ALPHA,
        "bootstrap": bootstrap_meta,
        "endpoints": endpoints_summary,
    }

    result: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "priority": PRIORITY,
        "tier": TIER,
        "task": "MI",
        "comparison": "C5 vs Random Init",
        "status": STATUS,
        "metric_record_status": MEASURED_STATUS,
        "schema_status": MEASURED_STATUS,
        "scope": "legacy_subject_grouped_development",
        "result_scope_note": (
            "Legacy grouped-CV development result; not the locked subject-disjoint test."
        ),
        "split_name": SPLIT_NAME,
        "split_sha256": rows_manifest_sha,
        "rows_manifest_sha256": rows_manifest_sha,
        "rows_manifest_sha_method": rows_sha_method,
        "dataset_id": dataset_id,
        "dataset_ids": dataset_ids,
        "arms": list(ALL_ARMS),
        "pretrained_arm": PRETRAINED_ARM,
        "random_arms": list(RANDOM_ARMS),
        "random_reference_arm": "Random",
        "readout_seeds": [int(s) for s in READOUT_SEEDS],
        "random_init_seeds": [int(s) for s in RANDOM_INIT_SEEDS],
        "poolings": list(POOLINGS),
        "primary_pooling": PRIMARY_POOLING,
        "secondary_poolings": ["lateralized"],
        "taps": list(TAPS),
        "primary_metric": PRIMARY_METRIC,
        "secondary_metrics": list(SECONDARY_METRICS),
        "class_order": list(CLASS_ORDER),
        "label_counts": _class_counts(label_arr),
        "n_rows": n_rows,
        "n_trials": n_rows,
        "n_windows": n_rows,
        "n_subjects": len(unique_subjects),
        "n_recordings": n_recordings,
        "subject_ids": unique_subjects,
        "pretraining_runs": PRETRAINING_RUNS,
        "inference_unit": "subject",
        "folds_not_independent": True,
        "folds_note": (
            "Five subject-grouped out-of-fold folds share training subjects and "
            "are not independent replicates; all inference treats subjects as "
            "the independent unit."
        ),
        "alpha": ALPHA,
        "bootstrap": bootstrap_meta,
        "aggregation": {
            "primary_metric": "subject_macro_balanced_accuracy",
            "subject_weighting": (
                "equal; per-subject metric averaged across readout seeds before "
                "equal-weight mean over subjects"
            ),
            "c5": (
                "per-subject mean over readout seeds 42/43/44, then equal-weight "
                "mean over subjects"
            ),
            "random": (
                "per-subject mean over readout seeds 42/43/44 for each R0 init "
                "seed, then mean over init seeds 42/43/44, then equal-weight "
                "mean over subjects"
            ),
            "per_subject_csv": (
                "per-subject averaged metrics for C5, each R0 init and Random; "
                "single-readout values are derivable from predictions/p0_1_mi_oof.csv"
            ),
        },
        "reg_c": REG_C,
        "max_iter": MAX_ITER,
        "n_folds_requested": N_FOLDS_REQUESTED,
        "n_folds_used": n_folds_used,
        "scaler": "StandardScaler fit on train rows only per fold",
        "classifier": (
            "LogisticRegression(penalty='l2', C=1.0, solver='lbfgs', "
            "max_iter=5000, random_state=readout_seed)"
        ),
        "feature_shapes": feature_shapes,
        "feature_hashes": hashes_payload,
        "feature_hashes_sha256": _sha256_json(hashes_payload),
        "subjects_sha256": subjects_sha,
        "row_uids_sha256": row_uids_sha,
        "splits": {
            "path": f"splits/{FOLDS_FILENAME}",
            "sha256": splits_file_sha,
            "emitted_before_fitting": True,
            "n_folds_requested": N_FOLDS_REQUESTED,
            "n_folds_used": n_folds_used,
            "subjects_sha256": subjects_sha,
            "row_uids_sha256": row_uids_sha,
            "rows_manifest_sha256": rows_manifest_sha,
            "by_readout_seed": splits_summary_by_seed,
        },
        "models": {
            "directory": f"probes/{MODELS_DIRNAME}",
            "format": "joblib",
            "n_files": len(fit_records),
            "manifest_sha256": model_manifest_sha,
        },
        "fitting": {
            "n_fits": len(fit_records),
            "expected_fits": (
                len(ALL_ARMS)
                * len(POOLINGS)
                * len(TAPS)
                * len(READOUT_SEEDS)
                * n_folds_used
            ),
            "all_converged": all(record["converged"] for record in fit_records),
            "max_iter": MAX_ITER,
            "max_iter_used": max_iter_observed,
            "convergence_warnings": "error",
            "solver": "lbfgs",
            "penalty": "l2",
            "reg_c": REG_C,
            "scaler": "StandardScaler fit on train rows only",
            "n_folds": n_folds_used,
        },
        "fitted_models": fit_records,
        "endpoint_results": endpoint_results,
        "endpoints_summary": endpoints_summary,
        "random_per_init": random_per_init,
        "comparisons": comparisons,
        "summary": summary,
        "holm": holm_families,
        "metric_records": metric_records,
        "comparison_records": comparison_records,
        "coverage": {
            "n_subjects": len(unique_subjects),
            "n_recordings": n_recordings,
            "n_windows": n_rows,
            "n_trials": n_rows,
            "subject_ids": unique_subjects,
            "subject_trial_counts": {
                str(subject): subject_counts[subject] for subject in unique_subjects
            },
            "readout_seeds": [int(s) for s in READOUT_SEEDS],
            "random_init_seeds": [int(s) for s in RANDOM_INIT_SEEDS],
            "metric_coverage": {
                pooling: {
                    tap: {
                        arm_key: {
                            metric: {
                                "n_subjects_defined": endpoint_results[pooling][tap][
                                    "arm_metrics"
                                ][arm_key][metric]["n_subjects_defined"],
                                "n_subjects_total": endpoint_results[pooling][tap][
                                    "arm_metrics"
                                ][arm_key][metric]["n_subjects_total"],
                                "excluded_subjects": endpoint_results[pooling][tap][
                                    "arm_metrics"
                                ][arm_key][metric]["excluded_subjects"],
                            }
                            for metric in MAIN_METRICS
                        }
                        for arm_key in (*ALL_ARMS, "Random")
                    }
                    for tap in TAPS
                }
                for pooling in POOLINGS
            },
        },
        "readout_outputs": readout_outputs,
        "outputs": {
            "report_csv": f"reports/{REPORT_FILENAME}",
            "oof_csv": f"predictions/{OOF_FILENAME}",
            "per_subject_csv": f"probes/{PER_SUBJECT_FILENAME}",
            "results_json": f"reports/{RESULTS_FILENAME}",
            "splits_json": f"splits/{FOLDS_FILENAME}",
            "models_dir": f"probes/{MODELS_DIRNAME}",
        },
        "limitations": [
            "Folds are subject-grouped but not independent replicates; inference uses subject-level bootstrap and paired sign-flip on common subjects.",
            "Legacy S1 development scope only; not the locked confirmatory subject-disjoint test.",
            "pretraining_runs=1; readout seeds 42/43/44 and random-init seeds 42/43/44 do not multiply independent pretraining runs.",
            "Lateralized pooling is legacy secondary and reported separately; no favorable selection across poolings or taps.",
            "Primary Holm correction covers valid_mean mid/last only; lateralized forms a separately labelled secondary family.",
            "Null metric values denote undefined evidence (e.g. single-class subject or undefined kappa/AUROC), never zero.",
        ],
    }

    results_path = out_dir / "reports" / RESULTS_FILENAME
    results_payload = _jsonable(result)
    _atomic_write_json(results_path, results_payload)
    return results_payload


# ---------------------------------------------------------------------------
# Small deterministic verification affordance (never runs an evaluation)
# ---------------------------------------------------------------------------
def verify_metric_parity() -> dict[str, Any]:
    """Compare manual subject BA against sklearn on deterministic small data."""
    y_true = np.array([0, 0, 1, 1, 1, 0, 0, 1, 0, 1, 1, 0], dtype=np.int64)
    y_pred = np.array([0, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0], dtype=np.int64)
    y_prob = np.array(
        [0.1, 0.4, 0.8, 0.9, 0.6, 0.2, 0.7, 0.8, 0.2, 0.45, 0.75, 0.3],
        dtype=np.float64,
    )
    ours = _subject_binary_metrics(y_true, y_pred, y_prob)
    ref_ba = float(balanced_accuracy_score(y_true, y_pred))
    if ours["balanced_accuracy"] is None or not math.isclose(
        float(ours["balanced_accuracy"]), ref_ba, rel_tol=0.0, abs_tol=1e-12
    ):
        raise AssertionError(
            f"balanced accuracy mismatch: ours={ours['balanced_accuracy']} sklearn={ref_ba}"
        )
    single = _subject_binary_metrics(
        np.zeros(4, dtype=np.int64), np.array([0, 0, 1, 1], dtype=np.int64), np.ones(4)
    )
    if single["balanced_accuracy"] is not None:
        raise AssertionError("single-class subject BA must be undefined (None)")
    return {
        "ok": True,
        "case": "deterministic_fixed_12_trial_binary_vectors",
        "n_trials": int(y_true.size),
        "balanced_accuracy": float(ours["balanced_accuracy"]),
        "sklearn_balanced_accuracy": ref_ba,
        "abs_tolerance": 1e-12,
        "single_class_ba_undefined": True,
        "macro_f1": ours["macro_f1"],
        "cohen_kappa": ours["cohen_kappa"],
        "auroc": ours["auroc"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify-metrics",
        action="store_true",
        help="Run the tiny deterministic BA-vs-sklearn affordance; never evaluates real data.",
    )
    cli_args = parser.parse_args()
    if cli_args.verify_metrics:
        print(json.dumps(verify_metric_parity(), indent=2, sort_keys=True))
    else:
        parser.error(
            "p0_1_probe is called by p0_1.py; pass --verify-metrics for the "
            "small synthetic parity affordance."
        )

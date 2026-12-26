"""P0-1 exploratory extension (p0_1x): multi-representation/readout nested-C probe.

Owns the readout/statistics stage for the P0-1x exploratory extension.
Reads ``features/p0_1x_manifest.json``, ``splits/p0_1_rows.json``, and
``splits/p0_1_folds.json``.  Never modifies existing P0-1 artifacts or
checkpoints.

Modes:
  - ``fixed_C1``: L2 LogisticRegression(C=1.0, solver='lbfgs', max_iter=5000, tol=1e-4)
  - ``nested_C``: 4-fold subject-grouped inner CV over C in
    [0.001, 0.01, 0.1, 1.0, 10.0, 100.0], selecting C by mean per-validation-subject
    balanced accuracy (ties broken toward smaller C).

Native ``fixed_C1`` branches for ``V0``/``V4`` at ``M-pre``/``L-post`` reuse
verified ``p0_1`` OOF predictions and models verbatim when feature/split hashes
match.  ``nested_C`` shares the final outer pipeline with ``fixed_C1`` whenever
``selected_C == 1.0``.
"""
from __future__ import annotations

import os
import sys

sys.dont_write_bytecode = True

for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_blas_var] = "1"

import argparse
import concurrent.futures
import csv
import hashlib
import importlib.metadata
import json
import math
import multiprocessing
import tempfile
import time
import warnings
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import p0_1_probe as base
from p0_1x_stats import exact_sign_flip

# ---------------------------------------------------------------------------
# Protocol & extension constants
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent

PROTOCOL_VERSION = base.PROTOCOL_VERSION
RUN_ID = "p0_1x_exploratory"
SPLIT_NAME = base.SPLIT_NAME
PRETRAINED_ARM = base.PRETRAINED_ARM
RANDOM_ARMS = base.RANDOM_ARMS
ALL_ARMS = base.ALL_ARMS
ARM_INIT_SEED = base.ARM_INIT_SEED
RANDOM_INIT_SEEDS = base.RANDOM_INIT_SEEDS
READOUT_SEEDS = base.READOUT_SEEDS

REPRESENTATIONS = ("M-pre", "M-post", "L-pre", "L-post")
READOUTS = ("V0", "V1", "V2", "V3", "V4", "V5", "V6")
MODES = ("fixed_C1", "nested_C")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
FIXED_C = 1.0
MAX_ITER = base.MAX_ITER  # 5000, matching p0_1_probe.py
TOL = 1e-4
PCA_TARGET_DIM = 448
INNER_FOLDS = 4
MAX_WORKERS = 2

MAIN_METRICS = base.MAIN_METRICS
SECONDARY_METRICS = base.SECONDARY_METRICS
PRIMARY_METRIC = base.PRIMARY_METRIC
CLASS_ORDER = base.CLASS_ORDER
ALPHA = base.ALPHA
BOOTSTRAP_SEED = base.BOOTSTRAP_SEED
BOOTSTRAP_REPLICATES = base.BOOTSTRAP_REPLICATES

NATIVE_REP_TO_TAP = {"M-pre": "mid", "L-post": "last"}
NATIVE_READOUT_TO_POOLING = {"V0": "valid_mean", "V4": "lateralized"}

MANIFEST_REL = "features/p0_1x_manifest.json"
ROWS_REL = "splits/p0_1_rows.json"
FOLDS_REL = "splits/p0_1_folds.json"
OLD_OOF_REL = "predictions/p0_1_mi_oof.csv"

NESTED_FOLDS_REL = "splits/p0_1x_nested_folds.json"
MODELS_DIR_REL = "probes/p0_1x_models"
OOF_REL = "predictions/p0_1x_oof.csv"
PER_SUBJECT_REL = "probes/p0_1x_per_subject.csv"
RESULTS_REL = "reports/p0_1x_results.json"
COMPARISONS_REL = "reports/p0_1x_comparisons.csv"

OOF_COLUMNS = [
    "row_index",
    "row_uid",
    "subject",
    "label",
    "prediction",
    "prob_0",
    "prob_1",
    "arm",
    "representation",
    "readout",
    "readout_seed",
    "outer_fold",
    "mode",
    "C",
    "model_path",
    "split_sha256",
    "fold_split_sha256",
    "nested_fold_split_sha256",
    "feature_sha256",
    "manifest_sha256",
    "model_sha256",
    "reused_from_p0_1",
    "shared_with_fixed_C1",
]

PER_SUBJECT_COLUMNS = [
    "mode",
    "representation",
    "readout",
    "arm",
    "arm_role",
    "init_seed",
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

COMPARISON_COLUMNS = [
    "mode",
    "representation",
    "readout",
    "comparison",
    "scope",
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
    "paired_test",
    "paired_test_p",
    "holm_family",
    "holm_p",
    "holm_significant_alpha_0_05",
    "macro_f1_c5_estimate",
    "macro_f1_random_estimate",
    "macro_f1_delta",
    "macro_f1_delta_ci95_low",
    "macro_f1_delta_ci95_high",
    "cohen_kappa_c5_estimate",
    "cohen_kappa_random_estimate",
    "cohen_kappa_delta",
    "cohen_kappa_delta_ci95_low",
    "cohen_kappa_delta_ci95_high",
    "auroc_c5_estimate",
    "auroc_random_estimate",
    "auroc_delta",
    "auroc_delta_ci95_low",
    "auroc_delta_ci95_high",
    "selected_C_mode",
    "selected_C_counts",
    "bootstrap_seed",
    "bootstrap_replicates",
    "manifest_sha256",
    "split_sha256",
]


def _now() -> str:
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def _array_sha256(arr: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(arr, dtype=np.float64)
    return hashlib.sha256(contiguous.tobytes()).hexdigest()


def _worker_init() -> None:
    sys.dont_write_bytecode = True
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[var] = "1"


# ---------------------------------------------------------------------------
# Transform & classifier helpers (no leakage, deterministic, audited)
# ---------------------------------------------------------------------------
def _fit_transform_pair(
    X_train_raw: np.ndarray,
    X_eval_raw: np.ndarray,
    use_pca: bool,
    pca_dim: int,
    readout_seed: int,
    train_idx: np.ndarray,
    eval_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any], dict[str, Any]]:
    """Fit train-only StandardScaler (and optional PCA+StandardScaler) and transform."""
    X_tr = np.asarray(X_train_raw, dtype=np.float64)
    X_ev = np.asarray(X_eval_raw, dtype=np.float64)
    if not (np.all(np.isfinite(X_tr)) and np.all(np.isfinite(X_ev))):
        raise ValueError("Non-finite values encountered in feature slice")

    bounds = {
        "n_train_samples": int(train_idx.size),
        "n_eval_samples": int(eval_idx.size),
        "min_train_row_idx": int(train_idx.min()),
        "max_train_row_idx": int(train_idx.max()),
        "min_eval_row_idx": int(eval_idx.min()),
        "max_eval_row_idx": int(eval_idx.max()),
        "train_row_indices_sha256": base._sha256_json(train_idx.tolist()),
        "eval_row_indices_sha256": base._sha256_json(eval_idx.tolist()),
    }

    if not use_pca:
        scaler = StandardScaler()
        X_tr_out = scaler.fit_transform(X_tr)
        X_ev_out = scaler.transform(X_ev)
        audit = {
            "transform_type": "train_only_standard_scaler",
            "scaler_n_samples_seen": int(scaler.n_samples_seen_),
            "scaler_mean_sha256": _array_sha256(scaler.mean_),
            "scaler_var_sha256": _array_sha256(scaler.var_),
            "output_dim": int(X_tr_out.shape[1]),
            "bounds": bounds,
        }
        artifacts = {"scaler": scaler, "pca": None, "post_scaler": None}
        return X_tr_out, X_ev_out, artifacts, audit

    raw_scaler = StandardScaler()
    X_tr_std = raw_scaler.fit_transform(X_tr)
    X_ev_std = raw_scaler.transform(X_ev)

    max_allowed = min(int(X_tr_std.shape[0]), int(X_tr_std.shape[1]))
    n_comp = int(pca_dim)
    if not 1 <= n_comp <= max_allowed:
        raise ValueError(f"PCA requires {n_comp} components but train shape is {X_tr_std.shape}")
    solver = "full"
    pca = PCA(
        n_components=n_comp,
        svd_solver=solver,
        random_state=int(readout_seed),
    )
    X_tr_pca = pca.fit_transform(X_tr_std)
    X_ev_pca = pca.transform(X_ev_std)

    post_scaler = StandardScaler()
    X_tr_out = post_scaler.fit_transform(X_tr_pca)
    X_ev_out = post_scaler.transform(X_ev_pca)

    audit = {
        "transform_type": "train_only_standard_scaler_then_PCA_then_standard_scaler",
        "raw_scaler_n_samples_seen": int(raw_scaler.n_samples_seen_),
        "raw_scaler_mean_sha256": _array_sha256(raw_scaler.mean_),
        "raw_scaler_var_sha256": _array_sha256(raw_scaler.var_),
        "pca_n_components_requested": int(pca_dim),
        "pca_n_components_actual": int(n_comp),
        "pca_n_samples": int(pca.n_samples_),
        "pca_svd_solver": solver,
        "pca_mean_sha256": _array_sha256(pca.mean_),
        "pca_components_sha256": _array_sha256(pca.components_),
        "pca_explained_variance_sha256": _array_sha256(pca.explained_variance_),
        "post_scaler_n_samples_seen": int(post_scaler.n_samples_seen_),
        "post_scaler_mean_sha256": _array_sha256(post_scaler.mean_),
        "post_scaler_var_sha256": _array_sha256(post_scaler.var_),
        "output_dim": int(X_tr_out.shape[1]),
        "bounds": bounds,
    }
    artifacts = {"scaler": raw_scaler, "pca": pca, "post_scaler": post_scaler}
    return X_tr_out, X_ev_out, artifacts, audit


def _apply_transform_artifacts(
    X_raw: np.ndarray,
    artifacts: Mapping[str, Any],
) -> np.ndarray:
    """Replay fitted scaler (+ optional PCA + post_scaler) on raw features."""
    X = np.asarray(X_raw, dtype=np.float64)
    X_t = artifacts["scaler"].transform(X)
    if artifacts.get("pca") is not None:
        X_t = artifacts["pca"].transform(X_t)
        X_t = artifacts["post_scaler"].transform(X_t)
    return X_t


def _fit_logreg_strict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    c_val: float,
    readout_seed: int,
    max_iter: int,
    context: str,
) -> tuple[LogisticRegression, int, list[str]]:
    """Fit L2 LogisticRegression; record warnings and fail on non-convergence."""
    clf = LogisticRegression(
        C=float(c_val),
        penalty="l2",
        solver="lbfgs",
        max_iter=int(max_iter),
        tol=TOL,
        class_weight=None,
        random_state=int(readout_seed),
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        clf.fit(X_train, y_train)
    warning_msgs = [f"{w.category.__name__}: {w.message}" for w in caught]
    conv_warnings = [w for w in caught if issubclass(w.category, ConvergenceWarning)]
    n_iter = int(np.max(np.asarray(clf.n_iter_)))
    if conv_warnings or n_iter >= int(max_iter):
        raise RuntimeError(
            f"LogisticRegression failed to converge ({context}, C={c_val}, "
            f"n_iter={n_iter}, max_iter={max_iter}, warnings={warning_msgs})"
        )
    classes = [int(c) for c in clf.classes_.tolist()]
    if classes != CLASS_ORDER:
        raise RuntimeError(f"Unexpected class order {classes} ({context})")
    return clf, n_iter, warning_msgs


def _predict_binary(
    clf: LogisticRegression,
    X_eval: np.ndarray,
    context: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    proba = clf.predict_proba(X_eval)
    if proba.shape != (X_eval.shape[0], 2):
        raise RuntimeError(f"Unexpected predict_proba shape {proba.shape} ({context})")
    p0 = np.asarray(proba[:, 0], dtype=np.float64)
    p1 = np.asarray(proba[:, 1], dtype=np.float64)
    if not (
        np.all(np.isfinite(p0))
        and np.all(np.isfinite(p1))
        and np.all(p0 >= 0.0)
        and np.all(p1 <= 1.0)
    ):
        raise RuntimeError(f"Non-finite or out-of-range probabilities ({context})")
    pred = np.asarray(clf.predict(X_eval), dtype=np.int64)
    return pred, p0, p1


# ---------------------------------------------------------------------------
# Nested inner-fold construction (emitted before any fitting)
# ---------------------------------------------------------------------------
def build_nested_folds_document(
    outer_folds_doc: Mapping[str, Any],
    subjects: np.ndarray,
    labels: np.ndarray,
    readout_seeds: Sequence[int],
    n_inner_folds: int = INNER_FOLDS,
) -> dict[str, Any]:
    """Build deterministic four-fold subject-grouped inner splits for every outer fold."""
    outer_by_seed = outer_folds_doc["folds_by_readout_seed"]
    nested_by_seed: dict[str, Any] = {}

    for seed in readout_seeds:
        seed_int = int(seed)
        seed_doc = outer_by_seed[str(seed_int)]
        outer_entries: dict[str, Any] = {}
        for fold_entry in seed_doc["folds"]:
            outer_fold = int(fold_entry["fold"])
            outer_train_subjects = sorted(int(s) for s in fold_entry["train_subjects"])
            outer_test_subjects = sorted(int(s) for s in fold_entry["test_subjects"])
            if set(outer_train_subjects) & set(outer_test_subjects):
                raise ValueError(
                    f"Outer train/test subjects overlap at seed={seed_int} fold={outer_fold}"
                )
            inner_seed = seed_int + 1000 * (outer_fold + 1)
            rng = np.random.default_rng(inner_seed)
            shuffled = rng.permutation(outer_train_subjects)
            n_splits = min(int(n_inner_folds), len(outer_train_subjects))
            if n_splits < 2:
                raise ValueError(
                    f"Need >=2 outer train subjects for inner CV; got {len(outer_train_subjects)}"
                )
            inner_arrays = np.array_split(shuffled, n_splits)

            outer_train_idx_set = set(int(i) for i in fold_entry["train_row_indices"])
            outer_test_idx_set = set(int(i) for i in fold_entry["test_row_indices"])

            inner_entries: list[dict[str, Any]] = []
            all_val_subjects: list[int] = []
            for inner_idx, val_arr in enumerate(inner_arrays):
                val_subjects = sorted(int(s) for s in val_arr.tolist())
                train_subjects = sorted(
                    s for s in outer_train_subjects if s not in set(val_subjects)
                )
                if not val_subjects or not train_subjects:
                    raise ValueError(
                        f"Empty inner split at seed={seed_int} outer={outer_fold} inner={inner_idx}"
                    )
                if set(val_subjects) & set(train_subjects):
                    raise ValueError("Inner train/val subjects overlap")
                if set(val_subjects) & set(outer_test_subjects):
                    raise ValueError("Inner val and outer test subjects overlap")

                val_mask = np.isin(subjects, val_subjects)
                train_mask = np.isin(subjects, train_subjects)
                val_row_indices = [int(i) for i in np.flatnonzero(val_mask).tolist()]
                train_row_indices = [int(i) for i in np.flatnonzero(train_mask).tolist()]

                if set(val_row_indices) & outer_test_idx_set:
                    raise ValueError("Inner val rows overlap outer test rows")
                if set(train_row_indices) & outer_test_idx_set:
                    raise ValueError("Inner train rows overlap outer test rows")
                if not set(val_row_indices).issubset(outer_train_idx_set):
                    raise ValueError("Inner val rows not subset of outer train rows")
                if not set(train_row_indices).issubset(outer_train_idx_set):
                    raise ValueError("Inner train rows not subset of outer train rows")

                train_counts = base._class_counts(labels[train_row_indices])
                val_counts = base._class_counts(labels[val_row_indices])
                if train_counts["0"] == 0 or train_counts["1"] == 0:
                    raise ValueError(
                        f"Inner train split lacks a class at seed={seed_int} "
                        f"outer={outer_fold} inner={inner_idx}: {train_counts}"
                    )

                all_val_subjects.extend(val_subjects)
                inner_entries.append(
                    {
                        "inner_fold": int(inner_idx),
                        "val_subjects": val_subjects,
                        "train_subjects": train_subjects,
                        "n_train_rows": int(len(train_row_indices)),
                        "n_val_rows": int(len(val_row_indices)),
                        "train_row_indices": train_row_indices,
                        "val_row_indices": val_row_indices,
                        "train_class_counts": train_counts,
                        "val_class_counts": val_counts,
                        "train_row_indices_sha256": base._sha256_json(train_row_indices),
                        "val_row_indices_sha256": base._sha256_json(val_row_indices),
                    }
                )

            if sorted(all_val_subjects) != outer_train_subjects:
                raise ValueError("Inner validation subjects do not partition outer train subjects")

            nested_split_sha = base._sha256_json(
                {
                    "readout_seed": seed_int,
                    "outer_fold": outer_fold,
                    "inner_seed": inner_seed,
                    "val_subjects": [e["val_subjects"] for e in inner_entries],
                }
            )
            outer_entries[str(outer_fold)] = {
                "outer_fold": outer_fold,
                "inner_seed": inner_seed,
                "n_inner_folds": int(n_splits),
                "outer_train_subjects": outer_train_subjects,
                "outer_test_subjects": outer_test_subjects,
                "nested_fold_split_sha256": nested_split_sha,
                "inner_folds": inner_entries,
            }
        nested_by_seed[str(seed_int)] = outer_entries
    return {
        "protocol": "p0_1x_nested_4fold_inner",
        "protocol_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "n_inner_folds": int(n_inner_folds),
        "inner_seed_formula": "readout_seed + 1000 * (outer_fold + 1)",
        "inner_split_method": (
            "numpy.random.default_rng(inner_seed).permutation(sorted_outer_train_subjects); "
            "numpy.array_split(..., n_inner_folds)"
        ),
        "outer_folds_sha256": base._sha256_json(outer_folds_doc),
        "nested_by_readout_seed": nested_by_seed,
    }


# ---------------------------------------------------------------------------
# Old P0-1 OOF lookup for verbatim native fixed_C1 reuse
# ---------------------------------------------------------------------------
def _load_old_oof_lookup(
    out_dir: Path,
    n_rows: int,
    rows_manifest_sha: str,
) -> dict[tuple[str, str, str, int], dict[str, Any]]:
    """Index existing p0_1_mi_oof.csv for verbatim native fixed_C1 reuse."""
    old_oof_path = out_dir / OLD_OOF_REL
    if not old_oof_path.is_file():
        return {}
    lookup: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    with old_oof_path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if row.get("split_sha256") != rows_manifest_sha:
                continue
            key = (
                str(row["arm"]),
                str(row["pooling"]),
                str(row["tap"]),
                int(row["readout_seed"]),
            )
            bucket = lookup.get(key)
            if bucket is None:
                bucket = {
                    "pred": np.empty(n_rows, dtype=np.int64),
                    "prob0": np.empty(n_rows, dtype=np.float64),
                    "prob1": np.empty(n_rows, dtype=np.float64),
                    "fold": np.full(n_rows, -1, dtype=np.int64),
                    "feature_sha256": str(row["feature_sha256"]),
                    "fold_split_sha256": str(row["fold_split_sha256"]),
                    "count": 0,
                }
                lookup[key] = bucket
            idx = int(row["row_index"])
            bucket["pred"][idx] = int(row["prediction"])
            bucket["prob0"][idx] = float(row["prob_0"])
            bucket["prob1"][idx] = float(row["prob_1"])
            bucket["fold"][idx] = int(row["fold"])
            bucket["count"] += 1

    valid: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    for key, bucket in lookup.items():
        if bucket["count"] == n_rows and np.all(bucket["fold"] >= 0):
            valid[key] = bucket
    return valid


# ---------------------------------------------------------------------------
# Single-branch execution (both fixed_C1 and nested_C)
# ---------------------------------------------------------------------------
def _select_inner_c(
    X_full: np.ndarray,
    labels: np.ndarray,
    subjects: np.ndarray,
    nested_outer_entry: Mapping[str, Any],
    use_pca: bool,
    pca_dim: int,
    c_grid: Sequence[float],
    readout_seed: int,
    max_iter: int,
    branch_tag: str,
) -> tuple[float, dict[str, Any]]:
    """Run inner group CV with per-inner-fold transform caching across the C grid."""
    outer_train_subjects = [int(s) for s in nested_outer_entry["outer_train_subjects"]]
    inner_folds = nested_outer_entry["inner_folds"]

    # Cache transforms per inner fold across all Cs.
    cached_inner: list[dict[str, Any]] = []
    inner_audits: list[dict[str, Any]] = []
    for inner_entry in inner_folds:
        inner_idx = int(inner_entry["inner_fold"])
        tr_idx = np.asarray(inner_entry["train_row_indices"], dtype=np.int64)
        va_idx = np.asarray(inner_entry["val_row_indices"], dtype=np.int64)
        X_tr_t, X_va_t, _, t_audit = _fit_transform_pair(
            X_full[tr_idx],
            X_full[va_idx],
            use_pca=use_pca,
            pca_dim=pca_dim,
            readout_seed=readout_seed,
            train_idx=tr_idx,
            eval_idx=va_idx,
        )
        cached_inner.append(
            {
                "inner_fold": inner_idx,
                "train_idx": tr_idx,
                "val_idx": va_idx,
                "X_tr": X_tr_t,
                "y_tr": labels[tr_idx],
                "X_va": X_va_t,
            }
        )
        inner_audits.append(
            {
                "inner_fold": inner_idx,
                "train_subjects": list(inner_entry["train_subjects"]),
                "val_subjects": list(inner_entry["val_subjects"]),
                "train_row_indices_sha256": inner_entry["train_row_indices_sha256"],
                "val_row_indices_sha256": inner_entry["val_row_indices_sha256"],
                "transform_audit": t_audit,
            }
        )

    # Collect all outer-train indices from union of inner val_idx (exact partition).
    all_val_idx = np.concatenate([c["val_idx"] for c in cached_inner])
    outer_train_subj_rows = {
        s: np.intersect1d(np.flatnonzero(subjects == s), all_val_idx)
        for s in outer_train_subjects
    }

    c_scores: dict[str, float | None] = {}
    c_per_subject_ba: dict[str, dict[str, float | None]] = {}
    c_warnings: dict[str, list[str]] = {}
    best_c: float | None = None
    best_score = -math.inf

    # Iterate ascending C so exact ties retain the smaller C.
    for c_val in sorted(float(c) for c in c_grid):
        inner_oof_pred = np.full(labels.shape[0], -1, dtype=np.int64)
        inner_oof_prob1 = np.full(labels.shape[0], np.nan, dtype=np.float64)
        warnings_for_c: list[str] = []

        for item in cached_inner:
            clf, _, w_msgs = _fit_logreg_strict(
                item["X_tr"],
                item["y_tr"],
                c_val=c_val,
                readout_seed=readout_seed,
                max_iter=max_iter,
                context=f"{branch_tag}/inner{item['inner_fold']}",
            )
            warnings_for_c.extend(w_msgs)
            pred, _, p1 = _predict_binary(
                clf,
                item["X_va"],
                context=f"{branch_tag}/inner{item['inner_fold']}/C={c_val}",
            )
            inner_oof_pred[item["val_idx"]] = pred
            inner_oof_prob1[item["val_idx"]] = p1

        subj_bas: dict[str, float | None] = {}
        finite_bas: list[float] = []
        for s in outer_train_subjects:
            s_idx = outer_train_subj_rows[s]
            m = base._subject_binary_metrics(
                labels[s_idx], inner_oof_pred[s_idx], inner_oof_prob1[s_idx]
            )
            ba = m["balanced_accuracy"]
            subj_bas[str(s)] = ba
            if base._finite_number(ba):
                finite_bas.append(float(ba))
        if len(finite_bas) != len(outer_train_subjects):
            raise RuntimeError(f"Undefined inner subject BA for {branch_tag}")
        score = float(np.mean(finite_bas))
        c_key = repr(c_val)
        c_scores[c_key] = score
        c_per_subject_ba[c_key] = subj_bas
        if warnings_for_c:
            c_warnings[c_key] = warnings_for_c

        if score is not None and score > best_score:
            best_score = score
            best_c = c_val

    if best_c is None:
        raise RuntimeError(f"No valid inner CV score for {branch_tag}")

    inner_summary = {
        "inner_seed": int(nested_outer_entry["inner_seed"]),
        "nested_fold_split_sha256": nested_outer_entry["nested_fold_split_sha256"],
        "c_grid": [float(c) for c in c_grid],
        "c_scores": c_scores,
        "c_per_subject_ba": c_per_subject_ba,
        "selected_C": float(best_c),
        "selected_score": float(best_score),
        "inner_folds": inner_audits,
        "warnings": c_warnings,
    }
    return float(best_c), inner_summary


def _run_branch_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Execute or resume one (arm, representation, readout) branch."""
    out_dir = Path(task["out_dir"])
    arm = str(task["arm"])
    rep = str(task["representation"])
    readout = str(task["readout"])
    entry = task["manifest_entry"]
    feature_path = out_dir / entry["path"]
    feature_sha = str(entry["feature_sha256"])
    use_pca = readout == "V5"
    pca_dim = int(task["pca_dim"])
    readout_seeds = [int(s) for s in task["readout_seeds"]]
    c_grid = [float(c) for c in task["c_grid"]]
    max_iter = int(task["max_iter"])
    manifest_sha = str(task["manifest_sha256"])
    rows_manifest_sha = str(task["rows_manifest_sha256"])

    branch_dir = out_dir / MODELS_DIR_REL / arm / rep / readout
    branch_result_path = branch_dir / "branch_result.json"

    branch_config = {
        "arm": arm,
        "representation": rep,
        "readout": readout,
        "feature_sha256": feature_sha,
        "weights_sha256": entry.get("weights_sha256", ""),
        "transform": entry.get("transform", ""),
        "manifest_sha256": manifest_sha,
        "rows_manifest_sha256": rows_manifest_sha,
        "outer_folds_sha256": task["outer_folds_sha256"],
        "nested_folds_sha256": task["nested_folds_sha256"],
        "readout_seeds": readout_seeds,
        "c_grid": c_grid,
        "fixed_c": FIXED_C,
        "max_iter": max_iter,
        "tol": TOL,
        "pca_dim": pca_dim,
        "implementation_sha256": base._sha256_file(Path(__file__)),
    }
    branch_config_sha = base._sha256_json(branch_config)

    # Check validated resume for this branch.
    if task.get("resume", True) and branch_result_path.is_file():
        try:
            cached = json.loads(branch_result_path.read_text(encoding="utf-8"))
            if (
                cached.get("status") == "complete"
                and cached.get("branch_config_sha256") == branch_config_sha
            ):
                models_ok = True
                for rec in cached.get("model_records", []):
                    m_path = out_dir / rec["model_path"]
                    if not m_path.is_file() or base._sha256_file(m_path) != rec["model_sha256"]:
                        models_ok = False
                        break
                if models_ok:
                    return cached
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    labels = np.asarray(task["labels"], dtype=np.int64)
    subjects = np.asarray(task["subjects"], dtype=np.int64)
    unique_subjects = sorted(int(s) for s in np.unique(subjects).tolist())
    n_rows = int(labels.shape[0])
    outer_by_seed = task["outer_folds_by_seed"]
    nested_by_seed = task["nested_by_seed"]
    old_oof_for_branch = task.get("old_oof_for_branch", {})

    X_full = np.load(feature_path, mmap_mode="r")

    branch_dir.mkdir(parents=True, exist_ok=True)
    model_records: list[dict[str, Any]] = []
    # mode -> seed -> {pred, prob0, prob1, fold, model_path, model_sha, C, reused, shared}
    mode_seed_oof: dict[str, dict[int, dict[str, Any]]] = {m: {} for m in MODES}
    # mode -> seed -> subject -> metrics
    subject_metrics: dict[str, dict[int, dict[int, dict[str, Any]]]] = {
        m: {} for m in MODES
    }
    selected_c_list: list[float] = []
    all_warnings: list[str] = []
    max_iter_observed = 0

    for seed_int in readout_seeds:
        seed_doc = outer_by_seed[str(seed_int)]
        fold_split_sha = str(seed_doc["fold_split_sha256"])
        nested_seed_doc = nested_by_seed[str(seed_int)]

        # Check if native fixed_C1 can be reused verbatim from p0_1.
        reused_native = False
        old_bucket = old_oof_for_branch.get(seed_int)
        if (
            old_bucket is not None
            and rep in NATIVE_REP_TO_TAP
            and readout in NATIVE_READOUT_TO_POOLING
            and old_bucket["feature_sha256"] == feature_sha
            and old_bucket["fold_split_sha256"] == fold_split_sha
        ):
            pooling = NATIVE_READOUT_TO_POOLING[readout]
            tap = NATIVE_REP_TO_TAP[rep]
            old_models_ok = True
            old_model_paths: dict[int, str] = {}
            old_model_shas: dict[int, str] = {}
            for fold_entry in seed_doc["folds"]:
                f_idx = int(fold_entry["fold"])
                rel_p = f"probes/p0_1_models/{arm}/{pooling}/{tap}/seed{seed_int}/fold{f_idx}.joblib"
                abs_p = out_dir / rel_p
                if not abs_p.is_file():
                    old_models_ok = False
                    break
                old_model_paths[f_idx] = rel_p
                old_model_shas[f_idx] = base._sha256_file(abs_p)
            if old_models_ok:
                reused_native = True
                fixed_pred = old_bucket["pred"]
                fixed_prob0 = old_bucket["prob0"]
                fixed_prob1 = old_bucket["prob1"]
                fixed_fold = old_bucket["fold"]
                fixed_mpaths = [old_model_paths[int(fixed_fold[i])] for i in range(n_rows)]
                fixed_mshas = [old_model_shas[int(fixed_fold[i])] for i in range(n_rows)]
                for f_idx, rel_p in old_model_paths.items():
                    model_records.append(
                        {
                            "mode": "fixed_C1",
                            "readout_seed": seed_int,
                            "outer_fold": f_idx,
                            "C": FIXED_C,
                            "model_path": rel_p,
                            "model_sha256": old_model_shas[f_idx],
                            "reused_from_p0_1": True,
                            "shared_with_fixed_C1": False,
                            "n_iter": None,
                        }
                    )

        # Store outer transforms/predictions per outer_fold so nested_C can share C=1.0.
        fixed_outer_cache: dict[int, dict[str, Any]] = {}
        if not reused_native:
            fixed_pred = np.empty(n_rows, dtype=np.int64)
            fixed_prob0 = np.empty(n_rows, dtype=np.float64)
            fixed_prob1 = np.empty(n_rows, dtype=np.float64)
            fixed_fold = np.full(n_rows, -1, dtype=np.int64)
            fixed_mpaths = [""] * n_rows
            fixed_mshas = [""] * n_rows

            for fold_entry in seed_doc["folds"]:
                f_idx = int(fold_entry["fold"])
                tr_idx = np.asarray(fold_entry["train_row_indices"], dtype=np.int64)
                te_idx = np.asarray(fold_entry["test_row_indices"], dtype=np.int64)
                X_tr_t, X_te_t, artifacts, t_audit = _fit_transform_pair(
                    X_full[tr_idx],
                    X_full[te_idx],
                    use_pca=use_pca,
                    pca_dim=pca_dim,
                    readout_seed=seed_int,
                    train_idx=tr_idx,
                    eval_idx=te_idx,
                )
                ctx = f"fixed_C1/{arm}/{rep}/{readout}/seed{seed_int}/fold{f_idx}"
                clf, n_iter, w_msgs = _fit_logreg_strict(
                    X_tr_t,
                    labels[tr_idx],
                    c_val=FIXED_C,
                    readout_seed=seed_int,
                    max_iter=max_iter,
                    context=ctx,
                )
                all_warnings.extend(w_msgs)
                max_iter_observed = max(max_iter_observed, n_iter)
                pred, p0, p1 = _predict_binary(clf, X_te_t, context=ctx)

                m_dir = branch_dir / "fixed_C1" / f"seed{seed_int}"
                m_dir.mkdir(parents=True, exist_ok=True)
                m_path = m_dir / f"fold{f_idx}.joblib"
                payload = {
                    "run_id": RUN_ID,
                    "protocol_version": PROTOCOL_VERSION,
                    "mode": "fixed_C1",
                    "arm": arm,
                    "representation": rep,
                    "readout": readout,
                    "readout_seed": seed_int,
                    "outer_fold": f_idx,
                    "reg_c": FIXED_C,
                    "max_iter": max_iter,
                    "tol": TOL,
                    "n_iter": n_iter,
                    "converged": True,
                    "class_order": list(CLASS_ORDER),
                    "fold_split_sha256": fold_split_sha,
                    "rows_manifest_sha256": rows_manifest_sha,
                    "manifest_sha256": manifest_sha,
                    "feature_sha256": feature_sha,
                    "train_row_indices_sha256": fold_entry["train_row_indices_sha256"],
                    "test_row_indices_sha256": fold_entry["test_row_indices_sha256"],
                    "transform_audit": t_audit,
                    "scaler": artifacts["scaler"],
                    "pca": artifacts["pca"],
                    "post_scaler": artifacts["post_scaler"],
                    "classifier": clf,
                }
                joblib.dump(payload, m_path, compress=0)
                rel_p = m_path.relative_to(out_dir).as_posix()
                m_sha = base._sha256_file(m_path)

                fixed_pred[te_idx] = pred
                fixed_prob0[te_idx] = p0
                fixed_prob1[te_idx] = p1
                fixed_fold[te_idx] = f_idx
                for i in te_idx.tolist():
                    fixed_mpaths[i] = rel_p
                    fixed_mshas[i] = m_sha

                fixed_outer_cache[f_idx] = {
                    "X_tr_t": X_tr_t,
                    "X_te_t": X_te_t,
                    "artifacts": artifacts,
                    "t_audit": t_audit,
                    "clf": clf,
                    "n_iter": n_iter,
                    "pred": pred,
                    "p0": p0,
                    "p1": p1,
                    "model_path": rel_p,
                    "model_sha256": m_sha,
                }
                model_records.append(
                    {
                        "mode": "fixed_C1",
                        "readout_seed": seed_int,
                        "outer_fold": f_idx,
                        "C": FIXED_C,
                        "model_path": rel_p,
                        "model_sha256": m_sha,
                        "reused_from_p0_1": False,
                        "shared_with_fixed_C1": False,
                        "n_iter": n_iter,
                    }
                )

        mode_seed_oof["fixed_C1"][seed_int] = {
            "pred": fixed_pred.tolist(),
            "prob0": fixed_prob0.tolist(),
            "prob1": fixed_prob1.tolist(),
            "fold": fixed_fold.tolist(),
            "C": [FIXED_C] * n_rows,
            "model_path": fixed_mpaths,
            "model_sha256": fixed_mshas,
            "reused_from_p0_1": [reused_native] * n_rows,
            "shared_with_fixed_C1": [False] * n_rows,
            "nested_fold_split_sha256": [""] * n_rows,
        }
        subject_metrics["fixed_C1"][seed_int] = {
            subj: base._subject_binary_metrics(
                labels[subjects == subj],
                fixed_pred[subjects == subj],
                fixed_prob1[subjects == subj],
            )
            for subj in unique_subjects
        }

        # Now nested_C for the same seed_int.
        nested_pred = np.empty(n_rows, dtype=np.int64)
        nested_prob0 = np.empty(n_rows, dtype=np.float64)
        nested_prob1 = np.empty(n_rows, dtype=np.float64)
        nested_fold = np.full(n_rows, -1, dtype=np.int64)
        nested_c_arr = np.empty(n_rows, dtype=np.float64)
        nested_mpaths = [""] * n_rows
        nested_mshas = [""] * n_rows
        nested_shared = [False] * n_rows
        nested_reused = [False] * n_rows
        nested_split_shas = [""] * n_rows

        for fold_entry in seed_doc["folds"]:
            f_idx = int(fold_entry["fold"])
            tr_idx = np.asarray(fold_entry["train_row_indices"], dtype=np.int64)
            te_idx = np.asarray(fold_entry["test_row_indices"], dtype=np.int64)
            nested_outer_entry = nested_seed_doc[str(f_idx)]
            n_split_sha = str(nested_outer_entry["nested_fold_split_sha256"])

            selected_c, inner_audit = _select_inner_c(
                X_full,
                labels=labels,
                subjects=subjects,
                nested_outer_entry=nested_outer_entry,
                use_pca=use_pca,
                pca_dim=pca_dim,
                c_grid=c_grid,
                readout_seed=seed_int,
                max_iter=max_iter,
                branch_tag=f"nested_C/{arm}/{rep}/{readout}/seed{seed_int}/fold{f_idx}",
            )
            selected_c_list.append(selected_c)

            shared_flag = math.isclose(selected_c, FIXED_C, rel_tol=0.0, abs_tol=1e-12)
            if shared_flag and reused_native:
                # Share verbatim prediction with reused p0_1 fixed_C1 model.
                old_rel_p = fixed_mpaths[int(te_idx[0])]
                old_payload = joblib.load(out_dir / old_rel_p)
                artifacts = {
                    "scaler": old_payload["scaler"],
                    "pca": None,
                    "post_scaler": None,
                }
                t_audit = {
                    "transform_type": "reused_p0_1_standard_scaler",
                    "reused_model_path": old_rel_p,
                }
                clf = old_payload["classifier"]
                n_iter = int(old_payload["n_iter"])
                pred = fixed_pred[te_idx]
                p0 = fixed_prob0[te_idx]
                p1 = fixed_prob1[te_idx]
            elif shared_flag and f_idx in fixed_outer_cache:
                cached_f = fixed_outer_cache[f_idx]
                artifacts = cached_f["artifacts"]
                t_audit = cached_f["t_audit"]
                clf = cached_f["clf"]
                n_iter = int(cached_f["n_iter"])
                pred = cached_f["pred"]
                p0 = cached_f["p0"]
                p1 = cached_f["p1"]
            else:
                X_tr_t, X_te_t, artifacts, t_audit = _fit_transform_pair(
                    X_full[tr_idx],
                    X_full[te_idx],
                    use_pca=use_pca,
                    pca_dim=pca_dim,
                    readout_seed=seed_int,
                    train_idx=tr_idx,
                    eval_idx=te_idx,
                )
                ctx = f"nested_C/{arm}/{rep}/{readout}/seed{seed_int}/fold{f_idx}"
                clf, n_iter, w_msgs = _fit_logreg_strict(
                    X_tr_t,
                    labels[tr_idx],
                    c_val=selected_c,
                    readout_seed=seed_int,
                    max_iter=max_iter,
                    context=ctx,
                )
                all_warnings.extend(w_msgs)
                max_iter_observed = max(max_iter_observed, n_iter)
                pred, p0, p1 = _predict_binary(clf, X_te_t, context=ctx)

            m_dir = branch_dir / "nested_C" / f"seed{seed_int}"
            m_dir.mkdir(parents=True, exist_ok=True)
            m_path = m_dir / f"fold{f_idx}.joblib"
            payload = {
                "run_id": RUN_ID,
                "protocol_version": PROTOCOL_VERSION,
                "mode": "nested_C",
                "arm": arm,
                "representation": rep,
                "readout": readout,
                "readout_seed": seed_int,
                "outer_fold": f_idx,
                "reg_c": selected_c,
                "shared_with_fixed_C1": shared_flag,
                "reused_from_p0_1": bool(shared_flag and reused_native),
                "max_iter": max_iter,
                "tol": TOL,
                "n_iter": n_iter,
                "converged": True,
                "class_order": list(CLASS_ORDER),
                "fold_split_sha256": fold_split_sha,
                "nested_fold_split_sha256": n_split_sha,
                "rows_manifest_sha256": rows_manifest_sha,
                "manifest_sha256": manifest_sha,
                "feature_sha256": feature_sha,
                "train_row_indices_sha256": fold_entry["train_row_indices_sha256"],
                "test_row_indices_sha256": fold_entry["test_row_indices_sha256"],
                "transform_audit": t_audit,
                "inner_audit": inner_audit,
                "scaler": artifacts["scaler"],
                "pca": artifacts["pca"],
                "post_scaler": artifacts["post_scaler"],
                "classifier": clf,
            }
            joblib.dump(payload, m_path, compress=0)
            rel_p = m_path.relative_to(out_dir).as_posix()
            m_sha = base._sha256_file(m_path)

            nested_pred[te_idx] = pred
            nested_prob0[te_idx] = p0
            nested_prob1[te_idx] = p1
            nested_fold[te_idx] = f_idx
            nested_c_arr[te_idx] = selected_c
            for i in te_idx.tolist():
                nested_mpaths[i] = rel_p
                nested_mshas[i] = m_sha
                nested_shared[i] = shared_flag
                nested_reused[i] = bool(shared_flag and reused_native)
                nested_split_shas[i] = n_split_sha

            model_records.append(
                {
                    "mode": "nested_C",
                    "readout_seed": seed_int,
                    "outer_fold": f_idx,
                    "C": selected_c,
                    "model_path": rel_p,
                    "model_sha256": m_sha,
                    "reused_from_p0_1": bool(shared_flag and reused_native),
                    "shared_with_fixed_C1": shared_flag,
                    "n_iter": n_iter,
                }
            )

        mode_seed_oof["nested_C"][seed_int] = {
            "pred": nested_pred.tolist(),
            "prob0": nested_prob0.tolist(),
            "prob1": nested_prob1.tolist(),
            "fold": nested_fold.tolist(),
            "C": nested_c_arr.tolist(),
            "model_path": nested_mpaths,
            "model_sha256": nested_mshas,
            "reused_from_p0_1": nested_reused,
            "shared_with_fixed_C1": nested_shared,
            "nested_fold_split_sha256": nested_split_shas,
        }
        subject_metrics["nested_C"][seed_int] = {
            subj: base._subject_binary_metrics(
                labels[subjects == subj],
                nested_pred[subjects == subj],
                nested_prob1[subjects == subj],
            )
            for subj in unique_subjects
        }

    result = {
        "status": "complete",
        "arm": arm,
        "representation": rep,
        "readout": readout,
        "feature_sha256": feature_sha,
        "branch_config_sha256": branch_config_sha,
        "model_records": model_records,
        "mode_seed_oof": mode_seed_oof,
        "subject_metrics": subject_metrics,
        "selected_C_list": selected_c_list,
        "warnings": all_warnings,
        "max_iter_observed": max_iter_observed,
    }
    base._atomic_write_json(branch_result_path, result)
    return result


# ---------------------------------------------------------------------------
# Aggregation, exploratory contrasts, and report emission
# ---------------------------------------------------------------------------
def _aggregate_subject_maps(
    branch_results: Mapping[tuple[str, str, str], Mapping[str, Any]],
    mode: str,
    rep: str,
    readout: str,
    unique_subjects: list[int],
    readout_seeds: Sequence[int],
) -> dict[str, dict[int, dict[str, Any]]]:
    """Aggregate per-subject metrics: readout seeds first, then Random over init seeds."""
    combined: dict[str, dict[int, dict[str, Any]]] = {
        arm_key: {} for arm_key in (*ALL_ARMS, "Random")
    }
    for subject in unique_subjects:
        for arm in ALL_ARMS:
            sm = branch_results[(arm, rep, readout)]["subject_metrics"][mode]
            metrics_avg: dict[str, float | None] = {}
            seed_sd: dict[str, float | None] = {}
            for metric in MAIN_METRICS:
                vals = [sm[str(int(s))][str(subject)][metric] for s in readout_seeds]
                metrics_avg[metric] = base._mean_defined(vals)
                seed_sd[metric] = base._std_defined(vals)
            combined[arm][subject] = {"metrics": metrics_avg, "seed_sd": seed_sd}

        random_metrics: dict[str, float | None] = {}
        random_sd: dict[str, float | None] = {}
        for metric in MAIN_METRICS:
            init_means: list[float] = []
            all_vals: list[float] = []
            for arm in RANDOM_ARMS:
                sm = branch_results[(arm, rep, readout)]["subject_metrics"][mode]
                vals = [
                    float(sm[str(int(s))][str(subject)][metric])
                    for s in readout_seeds
                    if base._finite_number(sm[str(int(s))][str(subject)][metric])
                ]
                all_vals.extend(vals)
                if vals:
                    init_means.append(float(np.mean(vals)))
            random_metrics[metric] = float(np.mean(init_means)) if init_means else None
            random_sd[metric] = base._std_defined(all_vals)
        combined["Random"][subject] = {"metrics": random_metrics, "seed_sd": random_sd}
    return combined


def _paired_contrast(
    a_map: Mapping[int, float | None],
    b_map: Mapping[int, float | None],
    unique_subjects: list[int],
    subject_counts: Mapping[int, Mapping[str, int]],
) -> dict[str, Any]:
    summary, diffs = base._compare_subject_maps(
        a_map, b_map, unique_subjects, subject_counts
    )
    summary["paired_test"] = exact_sign_flip(diffs) if diffs is not None and len(diffs) >= 2 else base._sign_flip_p_value(diffs)
    return summary


def evaluate_p0_1x(
    out_dir: Path,
    manifest_path: Path,
    rows_path: Path,
    folds_path: Path,
    workers: int = MAX_WORKERS,
    resume: bool = True,
    representations: Sequence[str] = REPRESENTATIONS,
    readouts: Sequence[str] = READOUTS,
    readout_seeds: Sequence[int] = READOUT_SEEDS,
    c_grid: Sequence[float] = C_GRID,
    pca_dim: int = PCA_TARGET_DIM,
    max_iter: int = MAX_ITER,
    is_smoke: bool = False,
) -> dict[str, Any]:
    """Run full P0-1x evaluation (or reduced synthetic smoke) and write all outputs."""
    if workers < 1 or workers > MAX_WORKERS:
        raise ValueError(f"--workers must be between 1 and {MAX_WORKERS}; got {workers}")

    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    rows_manifest_sha = base._sha256_file(rows_path)
    outer_folds_doc = json.loads(folds_path.read_text(encoding="utf-8"))
    outer_folds_sha = base._sha256_json(outer_folds_doc)
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_sha = base._sha256_file(manifest_path)

    labels = np.asarray([int(r["label"]) for r in rows], dtype=np.int64)
    subjects = np.asarray([int(r["subject"]) for r in rows], dtype=np.int64)
    n_rows = int(labels.shape[0])
    unique_subjects = sorted(int(s) for s in np.unique(subjects).tolist())
    subject_counts = {
        s: {
            "n_trials": int((subjects == s).sum()),
            "n0": int(((subjects == s) & (labels == 0)).sum()),
            "n1": int(((subjects == s) & (labels == 1)).sum()),
        }
        for s in unique_subjects
    }

    # Index and verify manifest entries.
    entry_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    verified_paths: dict[str, str] = {}
    for entry in manifest_doc["entries"]:
        key = (str(entry["arm"]), str(entry["representation"]), str(entry["readout"]))
        if key in entry_map:
            raise ValueError(f"Duplicate manifest entry: {key}")
        rel_path = str(entry["path"])
        abs_path = out_dir / rel_path
        if not abs_path.is_file():
            raise FileNotFoundError(f"Missing feature file: {abs_path}")
        if rel_path not in verified_paths:
            actual_sha = base._sha256_file(abs_path)
            arr = np.load(abs_path, mmap_mode="r")
            if arr.ndim != 2 or arr.shape[0] != n_rows:
                raise ValueError(f"Feature shape mismatch for {rel_path}: {arr.shape}")
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite values in {rel_path}")
            verified_paths[rel_path] = actual_sha
        if verified_paths[rel_path] != str(entry["feature_sha256"]):
            raise ValueError(f"Feature sha256 mismatch for {rel_path}")
        entry_map[key] = entry

    for arm in ALL_ARMS:
        for rep in representations:
            for ro in readouts:
                if (arm, rep, ro) not in entry_map:
                    raise KeyError(f"Manifest missing ({arm}, {rep}, {ro})")

    # Emit nested inner folds BEFORE any fitting.
    nested_doc = build_nested_folds_document(
        outer_folds_doc, subjects=subjects, labels=labels, readout_seeds=readout_seeds
    )
    nested_folds_path = out_dir / NESTED_FOLDS_REL
    base._atomic_write_json(nested_folds_path, nested_doc)
    nested_folds_sha = base._sha256_file(nested_folds_path)
    nested_folds_doc_sha = base._sha256_json(nested_doc)

    old_oof_lookup = _load_old_oof_lookup(out_dir, n_rows, rows_manifest_sha)

    tasks: list[dict[str, Any]] = []
    for rep in representations:
        for ro in readouts:
            for arm in ALL_ARMS:
                old_for_branch: dict[int, dict[str, Any]] = {}
                if rep in NATIVE_REP_TO_TAP and ro in NATIVE_READOUT_TO_POOLING:
                    pooling = NATIVE_READOUT_TO_POOLING[ro]
                    tap = NATIVE_REP_TO_TAP[rep]
                    for s in readout_seeds:
                        k = (arm, pooling, tap, int(s))
                        if k in old_oof_lookup:
                            old_for_branch[int(s)] = old_oof_lookup[k]
                tasks.append(
                    {
                        "out_dir": str(out_dir),
                        "arm": arm,
                        "representation": rep,
                        "readout": ro,
                        "manifest_entry": entry_map[(arm, rep, ro)],
                        "manifest_sha256": manifest_sha,
                        "rows_manifest_sha256": rows_manifest_sha,
                        "outer_folds_sha256": outer_folds_sha,
                        "nested_folds_sha256": nested_folds_doc_sha,
                        "outer_folds_by_seed": outer_folds_doc["folds_by_readout_seed"],
                        "nested_by_seed": nested_doc["nested_by_readout_seed"],
                        "old_oof_for_branch": old_for_branch,
                        "labels": labels.tolist(),
                        "subjects": subjects.tolist(),
                        "readout_seeds": [int(s) for s in readout_seeds],
                        "c_grid": [float(c) for c in c_grid],
                        "pca_dim": int(pca_dim),
                        "max_iter": int(max_iter),
                        "resume": bool(resume),
                    }
                )

    branch_results: dict[tuple[str, str, str], dict[str, Any]] = {}
    if workers == 1:
        for t in tasks:
            res = _run_branch_task(t)
            branch_results[(res["arm"], res["representation"], res["readout"])] = res
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=workers,
            mp_context=ctx,
            initializer=_worker_init,
        ) as pool:
            for res in pool.map(_run_branch_task, tasks):
                branch_results[(res["arm"], res["representation"], res["readout"])] = res

    # Normalize JSON-loaded integer keys in subject_metrics/mode_seed_oof to str consistently.
    for res in branch_results.values():
        for mode in MODES:
            res["mode_seed_oof"][mode] = {
                str(k): v for k, v in res["mode_seed_oof"][mode].items()
            }
            res["subject_metrics"][mode] = {
                str(sk): {str(subk): sv for subk, sv in sdict.items()}
                for sk, sdict in res["subject_metrics"][mode].items()
            }

    # Stream OOF predictions CSV atomically.
    oof_path = out_dir / OOF_REL
    oof_path.parent.mkdir(parents=True, exist_ok=True)
    oof_tmp = oof_path.with_name(oof_path.name + ".tmp")
    oof_row_count = 0
    row_uids = [str(r.get("row_uid", r.get("window_uid"))) for r in rows]
    fold_split_sha_by_seed = {
        str(int(s)): str(outer_folds_doc["folds_by_readout_seed"][str(int(s))]["fold_split_sha256"])
        for s in readout_seeds
    }

    try:
        with oof_tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(OOF_COLUMNS)
            for mode in MODES:
                for rep in representations:
                    for ro in readouts:
                        for arm in ALL_ARMS:
                            res = branch_results[(arm, rep, ro)]
                            f_sha = res["feature_sha256"]
                            for s in readout_seeds:
                                s_key = str(int(s))
                                f_split_sha = fold_split_sha_by_seed[s_key]
                                oof_d = res["mode_seed_oof"][mode][s_key]
                                preds = oof_d["pred"]
                                p0s = oof_d["prob0"]
                                p1s = oof_d["prob1"]
                                folds_i = oof_d["fold"]
                                cs = oof_d["C"]
                                mpaths = oof_d["model_path"]
                                mshas = oof_d["model_sha256"]
                                reuseds = oof_d["reused_from_p0_1"]
                                shareds = oof_d["shared_with_fixed_C1"]
                                n_shas = oof_d["nested_fold_split_sha256"]
                                for i in range(n_rows):
                                    writer.writerow(
                                        [
                                            i,
                                            row_uids[i],
                                            int(subjects[i]),
                                            int(labels[i]),
                                            int(preds[i]),
                                            float(p0s[i]),
                                            float(p1s[i]),
                                            arm,
                                            rep,
                                            ro,
                                            int(s),
                                            int(folds_i[i]),
                                            mode,
                                            float(cs[i]),
                                            mpaths[i],
                                            rows_manifest_sha,
                                            f_split_sha,
                                            n_shas[i],
                                            f_sha,
                                            manifest_sha,
                                            mshas[i],
                                            "true" if reuseds[i] else "false",
                                            "true" if shareds[i] else "false",
                                        ]
                                    )
                                    oof_row_count += 1
        os.replace(oof_tmp, oof_path)
    except Exception:
        if oof_tmp.exists():
            oof_tmp.unlink()
        raise
    oof_sha = base._sha256_file(oof_path)

    # Aggregate subject metrics & write per-subject CSV.
    combined_all: dict[tuple[str, str, str], dict[str, dict[int, dict[str, Any]]]] = {}
    per_subject_rows: list[dict[str, Any]] = []
    for mode in MODES:
        for rep in representations:
            for ro in readouts:
                comb = _aggregate_subject_maps(
                    branch_results, mode, rep, ro, unique_subjects, readout_seeds
                )
                combined_all[(mode, rep, ro)] = comb
                for subj in unique_subjects:
                    counts = subject_counts[subj]
                    for arm_key in (*ALL_ARMS, "Random"):
                        if arm_key == PRETRAINED_ARM:
                            arm_role = "pretrained"
                            init_seed_val: Any = None
                            n_init = 1
                            agg = "readout_seed_mean"
                            sd_scope = "readout_seeds"
                        elif arm_key == "Random":
                            arm_role = "random_aggregated"
                            init_seed_val = "mean"
                            n_init = len(RANDOM_ARMS)
                            agg = "readout_seed_mean_then_init_seed_mean"
                            sd_scope = "readout_and_init_seeds"
                        else:
                            arm_role = "random_init"
                            init_seed_val = ARM_INIT_SEED[arm_key]
                            n_init = 1
                            agg = "readout_seed_mean"
                            sd_scope = "readout_seeds"
                        m = comb[arm_key][subj]["metrics"]
                        sd = comb[arm_key][subj]["seed_sd"]
                        reasons: list[str] = []
                        if m["balanced_accuracy"] is None:
                            reasons.append("balanced_accuracy:undefined")
                        for sec in SECONDARY_METRICS:
                            if m[sec] is None:
                                reasons.append(f"{sec}:undefined")
                        per_subject_rows.append(
                            {
                                "mode": mode,
                                "representation": rep,
                                "readout": ro,
                                "arm": arm_key,
                                "arm_role": arm_role,
                                "init_seed": init_seed_val,
                                "subject": subj,
                                "n_trials": counts["n_trials"],
                                "n0": counts["n0"],
                                "n1": counts["n1"],
                                "balanced_accuracy": m["balanced_accuracy"],
                                "macro_f1": m["macro_f1"],
                                "cohen_kappa": m["cohen_kappa"],
                                "auroc": m["auroc"],
                                "balanced_accuracy_seed_sd": sd["balanced_accuracy"],
                                "macro_f1_seed_sd": sd["macro_f1"],
                                "cohen_kappa_seed_sd": sd["cohen_kappa"],
                                "auroc_seed_sd": sd["auroc"],
                                "n_readout_seeds": len(readout_seeds),
                                "n_init_seeds": n_init,
                                "aggregation": agg,
                                "seed_sd_scope": sd_scope,
                                "missing_reason": ";".join(reasons),
                            }
                        )

    per_subject_path = out_dir / PER_SUBJECT_REL
    per_subject_path.parent.mkdir(parents=True, exist_ok=True)
    per_subject_tmp = per_subject_path.with_name(per_subject_path.name + ".tmp")
    with per_subject_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(PER_SUBJECT_COLUMNS)
        for row in per_subject_rows:
            writer.writerow([base._csv_cell(row.get(c)) for c in PER_SUBJECT_COLUMNS])
    os.replace(per_subject_tmp, per_subject_path)
    per_subject_sha = base._sha256_file(per_subject_path)

    # Endpoint summaries + Holm within each mode family (exploratory, never pooled with p0_1b).
    arm_summaries: dict[str, Any] = {}
    comparisons_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    selected_c_summary: dict[str, Any] = {}
    comparison_rows: list[dict[str, Any]] = []

    for mode in MODES:
        arm_summaries[mode] = {}
        selected_c_summary[mode] = {}
        mode_entries: list[tuple[str, str, dict[str, Any]]] = []
        raw_ps: list[float | None] = []
        holm_family = f"p0_1x_exploratory_{mode}_{len(representations) * len(readouts)}"

        for rep in representations:
            arm_summaries[mode][rep] = {}
            selected_c_summary[mode][rep] = {}
            for ro in readouts:
                comb = combined_all[(mode, rep, ro)]
                arm_summaries[mode][rep][ro] = {
                    arm_key: {
                        metric: base._arm_summary(
                            {s: comb[arm_key][s]["metrics"][metric] for s in unique_subjects},
                            unique_subjects,
                            n_readout_seeds=len(readout_seeds),
                            n_init_seeds=len(RANDOM_ARMS) if arm_key == "Random" else 1,
                        )
                        for metric in MAIN_METRICS
                    }
                    for arm_key in (*ALL_ARMS, "Random")
                }

                metric_comps: dict[str, Any] = {}
                for metric in MAIN_METRICS:
                    a_map = {s: comb[PRETRAINED_ARM][s]["metrics"][metric] for s in unique_subjects}
                    b_map = {s: comb["Random"][s]["metrics"][metric] for s in unique_subjects}
                    metric_comps[metric] = _paired_contrast(
                        a_map, b_map, unique_subjects, subject_counts
                    )

                c_counts: dict[str, int] = {}
                c_mode_val: float | None = None
                if mode == "nested_C":
                    all_cs: list[float] = []
                    for arm in ALL_ARMS:
                        all_cs.extend(branch_results[(arm, rep, ro)]["selected_C_list"])
                    cnt = Counter(all_cs)
                    c_counts = {str(k): int(v) for k, v in sorted(cnt.items())}
                    if cnt:
                        c_mode_val = float(max(cnt.items(), key=lambda kv: (kv[1], -kv[0]))[0])
                selected_c_summary[mode][rep][ro] = {
                    "selected_C_mode": c_mode_val,
                    "selected_C_counts": c_counts,
                }

                comp_obj = {
                    "mode": mode,
                    "representation": rep,
                    "readout": ro,
                    "comparison": "C5_vs_Random",
                    "scope": "exploratory_never_pooled_with_p0_1b",
                    "metrics": metric_comps,
                    "selected_C_mode": c_mode_val,
                    "selected_C_counts": c_counts,
                    "holm": None,
                }
                comparisons_by_key[(mode, rep, ro)] = comp_obj
                mode_entries.append((rep, ro, comp_obj))
                raw_ps.append(metric_comps[PRIMARY_METRIC]["paired_test"]["p_value"])

        adj_ps = base._holm_adjust(raw_ps)
        for (rep, ro, comp_obj), raw_p, holm_p in zip(mode_entries, raw_ps, adj_ps):
            holm_obj = {
                "family": holm_family,
                "raw_p": raw_p,
                "holm_p": holm_p,
                "alpha": ALPHA,
                "significant": bool(holm_p is not None and holm_p <= ALPHA),
                "method": "Holm step-down",
            }
            comp_obj["holm"] = holm_obj
            ba = comp_obj["metrics"][PRIMARY_METRIC]
            c5_ci = ba["c5_ci95"] or [None, None]
            rnd_ci = ba["random_ci95"] or [None, None]
            d_ci = ba["delta_ci95"] or [None, None]
            row_d: dict[str, Any] = {
                "mode": mode,
                "representation": rep,
                "readout": ro,
                "comparison": "C5_vs_Random",
                "scope": "exploratory_never_pooled_with_p0_1b",
                "metric": PRIMARY_METRIC,
                "c5_estimate": ba["c5_estimate"],
                "c5_ci95_low": c5_ci[0],
                "c5_ci95_high": c5_ci[1],
                "random_estimate": ba["random_estimate"],
                "random_ci95_low": rnd_ci[0],
                "random_ci95_high": rnd_ci[1],
                "delta": ba["delta"],
                "delta_ci95_low": d_ci[0],
                "delta_ci95_high": d_ci[1],
                "paired_subject_n": ba["paired_subject_n"],
                "subject_n": ba["subject_n"],
                "trials": n_rows,
                "paired_trials": ba["paired_trials"],
                "paired_test": ba["paired_test"]["method"],
                "paired_test_p": raw_p,
                "holm_family": holm_family,
                "holm_p": holm_p,
                "holm_significant_alpha_0_05": holm_obj["significant"],
                "selected_C_mode": comp_obj["selected_C_mode"],
                "selected_C_counts": comp_obj["selected_C_counts"],
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "manifest_sha256": manifest_sha,
                "split_sha256": rows_manifest_sha,
            }
            for sec in SECONDARY_METRICS:
                sm = comp_obj["metrics"][sec]
                sm_ci = sm["delta_ci95"] or [None, None]
                row_d[f"{sec}_c5_estimate"] = sm["c5_estimate"]
                row_d[f"{sec}_random_estimate"] = sm["random_estimate"]
                row_d[f"{sec}_delta"] = sm["delta"]
                row_d[f"{sec}_delta_ci95_low"] = sm_ci[0]
                row_d[f"{sec}_delta_ci95_high"] = sm_ci[1]
            comparison_rows.append(row_d)

    comparisons_path = out_dir / COMPARISONS_REL
    comparisons_path.parent.mkdir(parents=True, exist_ok=True)
    comparisons_tmp = comparisons_path.with_name(comparisons_path.name + ".tmp")
    with comparisons_tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(COMPARISON_COLUMNS)
        for row in comparison_rows:
            writer.writerow([base._csv_cell(row.get(c)) for c in COMPARISON_COLUMNS])
    os.replace(comparisons_tmp, comparisons_path)
    comparisons_sha = base._sha256_file(comparisons_path)

    # Exploratory contrasts: readout pairs, representation pairs, and nested_C vs fixed_C1.
    exploratory_contrasts: dict[str, Any] = {
        "readout_contrasts": {},
        "representation_contrasts": {},
        "mode_contrasts": {},
    }
    ro_set = set(readouts)
    readout_pairs = [
        (a, b)
        for a, b in (
            ("V4", "V0"),
            ("V1", "V0"),
            ("V2", "V0"),
            ("V3", "V0"),
            ("V5", "V4"),
            ("V4", "V6"),
        )
        if a in ro_set and b in ro_set
    ]
    for mode in MODES:
        exploratory_contrasts["readout_contrasts"][mode] = {}
        for rep in representations:
            exploratory_contrasts["readout_contrasts"][mode][rep] = {}
            for ro_a, ro_b in readout_pairs:
                c_a = combined_all[(mode, rep, ro_a)]
                c_b = combined_all[(mode, rep, ro_b)]
                exploratory_contrasts["readout_contrasts"][mode][rep][f"{ro_a}_minus_{ro_b}"] = {
                    "C5": _paired_contrast(
                        {s: c_a[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                        {s: c_b[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                        unique_subjects,
                        subject_counts,
                    ),
                    "Random": _paired_contrast(
                        {s: c_a["Random"][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                        {s: c_b["Random"][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                        unique_subjects,
                        subject_counts,
                    ),
                    "C5_minus_Random": _paired_contrast(
                        {
                            s: (
                                c_a[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC]
                                - c_a["Random"][s]["metrics"][PRIMARY_METRIC]
                            )
                            if (
                                base._finite_number(c_a[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC])
                                and base._finite_number(c_a["Random"][s]["metrics"][PRIMARY_METRIC])
                            )
                            else None
                            for s in unique_subjects
                        },
                        {
                            s: (
                                c_b[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC]
                                - c_b["Random"][s]["metrics"][PRIMARY_METRIC]
                            )
                            if (
                                base._finite_number(c_b[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC])
                                and base._finite_number(c_b["Random"][s]["metrics"][PRIMARY_METRIC])
                            )
                            else None
                            for s in unique_subjects
                        },
                        unique_subjects,
                        subject_counts,
                    ),
                }

    rep_set = set(representations)
    rep_pairs = [
        (a, b)
        for a, b in (
            ("M-post", "M-pre"),
            ("L-post", "L-pre"),
            ("L-pre", "M-pre"),
            ("L-post", "M-pre"),
        )
        if a in rep_set and b in rep_set
    ]
    for mode in MODES:
        exploratory_contrasts["representation_contrasts"][mode] = {}
        for ro in readouts:
            exploratory_contrasts["representation_contrasts"][mode][ro] = {}
            for rep_a, rep_b in rep_pairs:
                c_a = combined_all[(mode, rep_a, ro)]
                c_b = combined_all[(mode, rep_b, ro)]
                exploratory_contrasts["representation_contrasts"][mode][ro][f"{rep_a}_minus_{rep_b}"] = {
                    "C5": _paired_contrast(
                        {s: c_a[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                        {s: c_b[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                        unique_subjects,
                        subject_counts,
                    ),
                    "Random": _paired_contrast(
                        {s: c_a["Random"][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                        {s: c_b["Random"][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                        unique_subjects,
                        subject_counts,
                    ),
                }

    for rep in representations:
        exploratory_contrasts["mode_contrasts"][rep] = {}
        for ro in readouts:
            c_n = combined_all[("nested_C", rep, ro)]
            c_f = combined_all[("fixed_C1", rep, ro)]
            exploratory_contrasts["mode_contrasts"][rep][ro] = {
                "nested_C_minus_fixed_C1_C5": _paired_contrast(
                    {s: c_n[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                    {s: c_f[PRETRAINED_ARM][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                    unique_subjects,
                    subject_counts,
                ),
                "nested_C_minus_fixed_C1_Random": _paired_contrast(
                    {s: c_n["Random"][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                    {s: c_f["Random"][s]["metrics"][PRIMARY_METRIC] for s in unique_subjects},
                    unique_subjects,
                    subject_counts,
                ),
            }

    all_model_records = [
        rec
        for res in branch_results.values()
        for rec in res["model_records"]
    ]
    all_warnings = [
        w for res in branch_results.values() for w in res["warnings"]
    ]
    results_payload = {
        "protocol_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "scope": "exploratory_p0_1x_never_pooled_with_p0_1b",
        "is_smoke": bool(is_smoke),
        "completed_at": _now(),
        "split_name": SPLIT_NAME,
        "locked_test_evaluated": False,
        "overlap_status": "unresolved",
        "pretraining_runs": 1,
        "inner_folds": INNER_FOLDS,
        "limitations": [
            "Exploratory post-P0-1; original results remain immutable.",
            "Intervals and sign-flip tests condition on frozen cross-fitted OOF predictions, not independent training runs.",
            "Sign-flip requires joint subject sign-exchangeability; overlapping training folds induce dependence.",
            "One fixed random electrode partition, not a null distribution over partitions.",
        ],
        "versions": {
            pkg: importlib.metadata.version(pkg)
            for pkg in ("numpy", "scikit-learn", "joblib")
        },
        "manifest_sha256": manifest_sha,
        "split_sha256": rows_manifest_sha,
        "outer_folds_sha256": outer_folds_sha,
        "nested_folds_sha256": nested_folds_sha,
        "n_rows": n_rows,
        "n_subjects": len(unique_subjects),
        "arms": list(ALL_ARMS),
        "representations": list(representations),
        "readouts": list(readouts),
        "modes": list(MODES),
        "readout_seeds": [int(s) for s in readout_seeds],
        "c_grid": [float(c) for c in c_grid],
        "max_iter": int(max_iter),
        "tol": TOL,
        "pca_target_dim": int(pca_dim),
        "fitting_summary": {
            "n_branches": len(branch_results),
            "n_model_records": len(all_model_records),
            "n_reused_from_p0_1": sum(
                1 for r in all_model_records if r.get("reused_from_p0_1")
            ),
            "n_shared_with_fixed_C1": sum(
                1 for r in all_model_records if r.get("shared_with_fixed_C1")
            ),
            "max_iter_observed": max(
                (int(res["max_iter_observed"]) for res in branch_results.values()),
                default=0,
            ),
            "warnings_count": len(all_warnings),
            "warnings": all_warnings,
        },
        "arm_summaries": arm_summaries,
        "comparisons": [
            comparisons_by_key[(m, rep, ro)]
            for m in MODES
            for rep in representations
            for ro in readouts
        ],
        "selected_c_summary": selected_c_summary,
        "exploratory_contrasts": exploratory_contrasts,
        "outputs": {
            "nested_folds_json": {"path": NESTED_FOLDS_REL, "sha256": nested_folds_sha},
            "oof_csv": {"path": OOF_REL, "sha256": oof_sha, "n_rows": oof_row_count},
            "per_subject_csv": {
                "path": PER_SUBJECT_REL,
                "sha256": per_subject_sha,
                "n_rows": len(per_subject_rows),
            },
            "comparisons_csv": {
                "path": COMPARISONS_REL,
                "sha256": comparisons_sha,
                "n_rows": len(comparison_rows),
            },
            "models_dir": {"path": MODELS_DIR_REL},
        },
    }
    results_path = out_dir / RESULTS_REL
    base._atomic_write_json(results_path, results_payload)
    return results_payload


# ---------------------------------------------------------------------------
# Synthetic --smoke verification suite (isolated temp directory)
# ---------------------------------------------------------------------------
def _make_synthetic_dataset(
    tmp_dir: Path,
    n_subjects: int = 9,
    trials_per_subject: int = 4,
    dim_v0: int = 8,
    dim_v4: int = 16,
    seed: int = 20261225,
) -> tuple[Path, Path, Path, np.ndarray, np.ndarray]:
    """Generate small synthetic rows, outer folds, features, and manifest."""
    rng = np.random.default_rng(seed)
    subjects_list = [100 + i for i in range(n_subjects)]
    rows: list[dict[str, Any]] = []
    labels_list: list[int] = []
    subj_arr_list: list[int] = []
    for s in subjects_list:
        for t in range(trials_per_subject):
            lbl = t % 2
            uid = f"synth/S{s:03d}:t{t}"
            rows.append(
                {
                    "row_uid": uid,
                    "row_index": len(rows),
                    "subject": s,
                    "run": 4,
                    "dataset_id": "synth",
                    "canonical_subject_id": f"synth:S{s:03d}",
                    "recording_uid": f"synth/S{s:03d}R04",
                    "window_uid": uid,
                    "split": "dev",
                    "label": lbl,
                }
            )
            labels_list.append(lbl)
            subj_arr_list.append(s)
    labels = np.asarray(labels_list, dtype=np.int64)
    subj_arr = np.asarray(subj_arr_list, dtype=np.int64)

    rows_path = tmp_dir / ROWS_REL
    base._atomic_write_json(rows_path, rows)
    rows_sha = base._sha256_file(rows_path)

    # Build 3-fold outer CV on 9 subjects (so 6 outer train subjects -> 2 per inner fold).
    folds_by_seed: dict[str, Any] = {}
    smoke_seeds = (42, 43)
    for rs in smoke_seeds:
        rs_rng = np.random.default_rng(rs)
        perm = rs_rng.permutation(subjects_list)
        splits = np.array_split(perm, 3)
        fold_entries = []
        for f_idx, te_arr in enumerate(splits):
            te_s = sorted(int(x) for x in te_arr.tolist())
            te_mask = np.isin(subj_arr, te_s)
            tr_mask = ~te_mask
            tr_idx = [int(i) for i in np.flatnonzero(tr_mask).tolist()]
            te_idx = [int(i) for i in np.flatnonzero(te_mask).tolist()]
            tr_s = sorted(int(x) for x in np.unique(subj_arr[tr_mask]).tolist())
            fold_entries.append(
                {
                    "fold": f_idx,
                    "test_subjects": te_s,
                    "train_subjects": tr_s,
                    "n_train_rows": len(tr_idx),
                    "n_test_rows": len(te_idx),
                    "train_row_indices": tr_idx,
                    "test_row_indices": te_idx,
                    "train_class_counts": base._class_counts(labels[tr_idx]),
                    "test_class_counts": base._class_counts(labels[te_idx]),
                    "train_row_indices_sha256": base._sha256_json(tr_idx),
                    "test_row_indices_sha256": base._sha256_json(te_idx),
                }
            )
        f_sha = base._sha256_json({"seed": rs, "folds": [e["test_subjects"] for e in fold_entries]})
        folds_by_seed[str(rs)] = {
            "seed": rs,
            "n_folds": 3,
            "fold_split_sha256": f_sha,
            "folds": fold_entries,
        }
    folds_path = tmp_dir / FOLDS_REL
    base._atomic_write_json(folds_path, {"folds_by_readout_seed": folds_by_seed})

    n_rows = len(rows)
    signal = (labels[:, None] * 2.0 - 1.0) * 0.7
    entries = []
    smoke_reps = ("M-pre", "L-post")
    smoke_readouts = ("V0", "V4", "V5")
    feat_dir = tmp_dir / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    for arm in ALL_ARMS:
        arm_scale = 1.2 if arm == PRETRAINED_ARM else 0.4
        for rep in smoke_reps:
            v4_arr = (rng.normal(0.0, 1.0, size=(n_rows, dim_v4)) + arm_scale * signal).astype(np.float32)
            v4_path = feat_dir / f"{arm}_{rep}_V4.npy"
            np.save(v4_path, v4_arr)
            v4_sha = base._sha256_file(v4_path)

            v0_arr = (rng.normal(0.0, 1.0, size=(n_rows, dim_v0)) + arm_scale * signal).astype(np.float32)
            v0_path = feat_dir / f"{arm}_{rep}_V0.npy"
            np.save(v0_path, v0_arr)
            v0_sha = base._sha256_file(v0_path)

            for ro in smoke_readouts:
                p = v0_path if ro == "V0" else v4_path
                sha = v0_sha if ro == "V0" else v4_sha
                sh = [n_rows, dim_v0] if ro == "V0" else [n_rows, dim_v4]
                tf = (
                    "train_only_standard_scaler_then_PCA448_then_standard_scaler"
                    if ro == "V5"
                    else "train_only_standard_scaler"
                )
                entries.append(
                    {
                        "arm": arm,
                        "representation": rep,
                        "readout": ro,
                        "path": p.relative_to(tmp_dir).as_posix(),
                        "shape": sh,
                        "feature_sha256": sha,
                        "weights_sha256": "synth",
                        "depth": 6 if rep == "M-pre" else 12,
                        "normalization": "pre_final_norm" if rep == "M-pre" else "final_norm",
                        "intervention": "none",
                        "transform": tf,
                        "split_sha256": rows_sha,
                        "preprocess_sha256": "synth",
                    }
                )
    manifest_path = tmp_dir / MANIFEST_REL
    base._atomic_write_json(manifest_path, {"entries": entries})
    return manifest_path, rows_path, folds_path, labels, subj_arr


def run_smoke() -> dict[str, Any]:
    """Run fast synthetic smoke checks in an isolated temporary directory."""
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="p0_1x_smoke_") as tmp:
        tmp_dir = Path(tmp)
        manifest_path, rows_path, folds_path, labels, subj_arr = _make_synthetic_dataset(tmp_dir)
        smoke_reps = ("M-pre", "L-post")
        smoke_readouts = ("V0", "V4", "V5")
        smoke_seeds = (42, 43)
        smoke_cs = (0.01, 1.0, 100.0)
        smoke_pca_dim = 8

        res = evaluate_p0_1x(
            out_dir=tmp_dir,
            manifest_path=manifest_path,
            rows_path=rows_path,
            folds_path=folds_path,
            workers=1,
            resume=False,
            representations=smoke_reps,
            readouts=smoke_readouts,
            readout_seeds=smoke_seeds,
            c_grid=smoke_cs,
            pca_dim=smoke_pca_dim,
            max_iter=MAX_ITER,
            is_smoke=True,
        )

        # 1. Disjoint inner/outer splits & small trainPCA bounds.
        nested_doc = json.loads((tmp_dir / NESTED_FOLDS_REL).read_text(encoding="utf-8"))
        for rs_str, outer_map in nested_doc["nested_by_readout_seed"].items():
            for of_str, o_entry in outer_map.items():
                outer_test_s = set(o_entry["outer_test_subjects"])
                outer_train_s = set(o_entry["outer_train_subjects"])
                assert not (outer_test_s & outer_train_s)
                seen_val: list[int] = []
                for inf in o_entry["inner_folds"]:
                    tr_s = set(inf["train_subjects"])
                    va_s = set(inf["val_subjects"])
                    assert not (tr_s & va_s)
                    assert not (va_s & outer_test_s)
                    assert not (tr_s & outer_test_s)
                    seen_val.extend(inf["val_subjects"])
                assert sorted(seen_val) == sorted(outer_train_s)

        # 2. Outer-holdout perturbation invariance for inner C, scores, and transforms.
        outer_folds = json.loads(folds_path.read_text(encoding="utf-8"))["folds_by_readout_seed"]["42"]
        f0 = outer_folds["folds"][0]
        te_idx = np.asarray(f0["test_row_indices"], dtype=np.int64)
        nested_f0 = nested_doc["nested_by_readout_seed"]["42"]["0"]
        v5_path = tmp_dir / "features/C5_M-pre_V4.npy"
        X_orig = np.load(v5_path).astype(np.float64)
        X_pert = X_orig.copy()
        X_pert[te_idx] += 999.0
        labels_pert = labels.copy()
        labels_pert[te_idx] = 1 - labels_pert[te_idx]

        c_orig, audit_orig = _select_inner_c(
            X_orig, labels, subj_arr, nested_f0, True, smoke_pca_dim, smoke_cs, 42, MAX_ITER, "inv_orig"
        )
        c_pert, audit_pert = _select_inner_c(
            X_pert, labels_pert, subj_arr, nested_f0, True, smoke_pca_dim, smoke_cs, 42, MAX_ITER, "inv_pert"
        )
        assert c_orig == c_pert
        assert audit_orig["c_scores"] == audit_pert["c_scores"]
        assert audit_orig["inner_folds"] == audit_pert["inner_folds"]

        for inf_a in audit_orig["inner_folds"]:
            ta = inf_a["transform_audit"]
            assert ta["pca_n_components_actual"] == smoke_pca_dim
        try:
            _fit_transform_pair(X_orig[:4], X_orig[4:8], True, 8, 42, np.arange(4), np.arange(4, 8))
        except ValueError:
            pass
        else:
            raise AssertionError("PCA must reject infeasible requested dimensions rather than silently shrinking")

        # Equal inner scores select the smaller C.
        X_const = np.zeros_like(X_orig)
        c_tie, tie_audit = _select_inner_c(
            X_const, labels, subj_arr, nested_f0, False, smoke_pca_dim, smoke_cs, 42, MAX_ITER, "tie_test"
        )
        assert c_tie == min(smoke_cs), f"Expected smallest C {min(smoke_cs)} on tie; got {c_tie}"

        # 4. Saved model OOF probability replay.
        replayed = 0
        with (tmp_dir / OOF_REL).open("r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            oof_rows = list(reader)
        by_model: dict[str, list[dict[str, str]]] = {}
        for r in oof_rows:
            by_model.setdefault(r["model_path"], []).append(r)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        feat_lookup = {
            (e["arm"], e["representation"], e["readout"]): tmp_dir / e["path"]
            for e in manifest["entries"]
        }
        for m_rel, m_rows in list(by_model.items())[:12]:
            payload = joblib.load(tmp_dir / m_rel)
            X_arr = np.load(feat_lookup[(payload["arm"], payload["representation"], payload["readout"])])
            idx = np.asarray([int(r["row_index"]) for r in m_rows], dtype=np.int64)
            X_t = _apply_transform_artifacts(X_arr[idx], payload)
            pred, p0, p1 = _predict_binary(payload["classifier"], X_t, context="replay")
            exp_p0 = np.asarray([float(r["prob_0"]) for r in m_rows], dtype=np.float64)
            exp_p1 = np.asarray([float(r["prob_1"]) for r in m_rows], dtype=np.float64)
            exp_pr = np.asarray([int(r["prediction"]) for r in m_rows], dtype=np.int64)
            assert np.allclose(p0, exp_p0, atol=1e-12, rtol=0.0)
            assert np.allclose(p1, exp_p1, atol=1e-12, rtol=0.0)
            assert np.array_equal(pred, exp_pr)
            replayed += 1

        # 5. Resume idempotency check.
        res_resume = evaluate_p0_1x(
            out_dir=tmp_dir,
            manifest_path=manifest_path,
            rows_path=rows_path,
            folds_path=folds_path,
            workers=1,
            resume=True,
            representations=smoke_reps,
            readouts=smoke_readouts,
            readout_seeds=smoke_seeds,
            c_grid=smoke_cs,
            pca_dim=smoke_pca_dim,
            max_iter=MAX_ITER,
            is_smoke=True,
        )
        assert res_resume["outputs"]["oof_csv"]["sha256"] == res["outputs"]["oof_csv"]["sha256"]

    return {
        "ok": True,
        "smoke": True,
        "elapsed_seconds": round(time.perf_counter() - t0, 3),
        "checks": {
            "disjoint_inner_outer_splits": True,
            "outer_holdout_perturbation_invariance": True,
            "small_train_pca_bounds": True,
            "c_tie_selects_smaller_c": True,
            "saved_model_probability_replay_models": replayed,
            "resume_idempotency": True,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--workers",
        type=int,
        default=MAX_WORKERS,
        help=f"Number of process workers (1..{MAX_WORKERS}; default {MAX_WORKERS}).",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Run fast isolated synthetic verification suite instead of real evaluation.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Recompute all branches instead of resuming validated branch results.",
    )
    args = parser.parse_args()

    if args.smoke:
        summary = run_smoke()
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    res = evaluate_p0_1x(
        out_dir=ROOT,
        manifest_path=ROOT / MANIFEST_REL,
        rows_path=ROOT / ROWS_REL,
        folds_path=ROOT / FOLDS_REL,
        workers=args.workers,
        resume=not args.no_resume,
        is_smoke=False,
    )
    print(
        json.dumps(
            {
                "ok": True,
                "run_id": res["run_id"],
                "completed_at": res["completed_at"],
                "fitting_summary": res["fitting_summary"],
                "outputs": res["outputs"],
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()

"""P0-1b exploratory normalization x depth interaction decomposition.

Reads the immutable P0-1 OOF predictions (45120 rows = 48 branches x 940
trials), validates complete trial/subject/branch coverage against the frozen
splits, derives per-subject balanced accuracy (BA) for every arm/pooling/tap/
readout-seed, and aggregates without ever pooling probabilities:

    C5_subject      = mean readout BA (42/43/44)
    Random_subject  = mean over init seeds 42/43/44 of mean readout BA
    G_subject       = C5_subject - Random_subject

Three pre-specified contrasts are defined on subject-level G:
    mean_depth        = G_valid_mean_last  - G_valid_mean_mid
    lateralized_depth = G_lateralized_last - G_lateralized_mid
    three_factor      = lateralized_depth - mean_depth

Inference treats the 21 subjects as the independent unit:
    * joint paired subject bootstrap (10000 draws, seed 20261225) across all
      C5/Random/G cell components and the three contrasts; 95% percentile
      intervals are unadjusted;
    * two-sided exact paired sign-flip permutation p-values (2**21 patterns)
      with Holm adjustment across the three contrasts;
    * descriptive leave-one-subject-out (21 deletions x 3 contrasts) point
      estimates, bootstrap CIs, exact sign-flip p-values (2**20 patterns), and
      Holm3 p-values within each deletion, with no subject-removal choice and
      no additional multiplicity inference across deletions.

The explicit ``--verify`` mode is synthetic-only (reads no real OOF data and
writes no real outputs).  The normal CLI runs the full analysis, independent
reconstruction verification from the raw OOF/splits, and writes the outputs
plus ``diagnostics/p0_1b_validation.json``.  This script never touches GPU
code, checkpoints, features, or protected P0-1 artifacts.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import os
import sys
from collections.abc import Mapping, Sequence
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from sklearn.metrics import balanced_accuracy_score

import p0_1_probe as _probe
import p0_1x_stats as _xstats

# ---------------------------------------------------------------------------
# Frozen protocol constants and file locations
# ---------------------------------------------------------------------------
PROTOCOL_VERSION = "1.0"
RUN_ID = "p0_1b_interactions"
PRIORITY = "P0-1b"
TIER = "E2"
SPLIT_NAME = "legacy_s1_dev"
DATASET_ID = "eegmmidb/1.0.0"

PRETRAINED_ARM = "C5"
RANDOM_ARMS = ("R0_seed42", "R0_seed43", "R0_seed44")
ALL_ARMS = (PRETRAINED_ARM,) + RANDOM_ARMS
ARM_ROLE = {
    PRETRAINED_ARM: "pretrained",
    "R0_seed42": "random",
    "R0_seed43": "random",
    "R0_seed44": "random",
}
ARM_INIT_SEED = {
    PRETRAINED_ARM: "",
    "R0_seed42": "42",
    "R0_seed43": "43",
    "R0_seed44": "44",
}
READOUT_SEEDS = (42, 43, 44)
RANDOM_INIT_SEEDS = (42, 43, 44)
POOLINGS = ("valid_mean", "lateralized")
TAPS = ("mid", "last")
CELL_ORDER = (
    ("valid_mean", "mid"),
    ("valid_mean", "last"),
    ("lateralized", "mid"),
    ("lateralized", "last"),
)
CELL_NAMES = {(pool, tap): f"{pool}_{tap}" for pool, tap in CELL_ORDER}

CONTRAST_ORDER = ("mean_depth", "lateralized_depth", "three_factor")
CONTRAST_DEFINITIONS = {
    "mean_depth": {
        "label": "mean_depth (valid_mean last - mid)",
        "formula": "G_valid_mean_last - G_valid_mean_mid",
        "expanded_formula": "G_valid_mean_last - G_valid_mean_mid",
        "components": ["G_valid_mean_last", "G_valid_mean_mid"],
    },
    "lateralized_depth": {
        "label": "lateralized_depth (lateralized last - mid)",
        "formula": "G_lateralized_last - G_lateralized_mid",
        "expanded_formula": "G_lateralized_last - G_lateralized_mid",
        "components": ["G_lateralized_last", "G_lateralized_mid"],
    },
    "three_factor": {
        "label": "three_factor (lateralized_depth - mean_depth)",
        "formula": "lateralized_depth - mean_depth",
        "expanded_formula": (
            "G_lateralized_last - G_lateralized_mid - "
            "G_valid_mean_last + G_valid_mean_mid"
        ),
        "components": [
            "G_lateralized_last",
            "G_lateralized_mid",
            "G_valid_mean_last",
            "G_valid_mean_mid",
        ],
    },
}

BOOTSTRAP_SEED = 20261225
BOOTSTRAP_REPLICATES = 10000
BOOTSTRAP_CHUNK_SIZE = 1000
CONFIDENCE_LEVEL = 0.95
ALPHA = 0.05
EXACT_SIGN_FLIP_MAX_SUBJECTS = 21
N_FOLDS = 5
N_TRIALS = 940
N_SUBJECTS = 21
N_RECORDINGS = 63
N_OOF_ROWS = 45120
N_BRANCHES = 48
PRETRAINING_RUNS = 1

HOLM_FAMILY = "p0_1b_three_factor_contrasts"
LOO_HOLM_FAMILY = "p0_1b_loo_three_factor_contrasts"

SPLIT_ROWS_REL = "splits/p0_1_rows.json"
SPLIT_FOLDS_REL = "splits/p0_1_folds.json"
SPLIT_COVERAGE_REL = "splits/p0_1_coverage.json"
PREDICTIONS_REL = "predictions/p0_1_mi_oof.csv"
RESULTS_REL = "reports/p0_1b_results.json"
INTERACTIONS_CSV_REL = "reports/p0_1b_interactions.csv"
SUBJECT_INTERACTIONS_CSV_REL = "probes/p0_1b_subject_interactions.csv"
LOO_CSV_REL = "probes/p0_1b_loo.csv"
VALIDATION_REL = "diagnostics/p0_1b_validation.json"

INFERENCE_NOTE = (
    "Two-sided exact paired sign-flip tests treat subjects as exchangeable under "
    "the null and assume symmetry of subject-level paired differences. OOF "
    "predictions come from cross-fitted subject-grouped folds whose training "
    "sets overlap, so folds are not independent replicates. Bootstrap 95% "
    "percentile intervals are unadjusted; Holm3 p-values adjust only the three "
    "pre-specified full-sample contrasts. LOO deletions are descriptive "
    "sensitivity summaries with no additional multiplicity inference. The "
    "legacy development split has unresolved recording overlap and one "
    "pretraining run; inference is conditional on that single run and does not "
    "support causal claims."
)

REQUIRED_OOF_COLUMNS = {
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
    "split_name",
    "overlap_status",
}


# ---------------------------------------------------------------------------
# Small utilities (hash/write semantics mirror existing P0-1 conventions)
# ---------------------------------------------------------------------------
def sha(path: Path | str) -> str:
    """SHA-256 of a file, matching p0_1.sha semantics without importing GPU code."""
    return _probe._sha256_file(Path(path))


def json_sha(obj: Any) -> str:
    """Canonical JSON SHA-256, matching p0_1.json_sha semantics."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def now() -> str:
    """UTC+8 timestamp with second precision, matching p0_1.now."""
    return datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds")


def load_json_strict(path: Path | str) -> Any:
    path = Path(path)

    def reject(value: str) -> None:
        raise ValueError(f"Non-finite JSON constant {value!r} in {path}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def assert_finite_tree(obj: Any, path: str = "root") -> None:
    """Reject None/non-finite/unsupported values before writing artifacts."""
    if obj is None:
        raise AssertionError(f"None value at {path}")
    if isinstance(obj, (bool, str)):
        return
    if isinstance(obj, (int, np.integer)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise AssertionError(f"Non-finite number {obj!r} at {path}")
        return
    if isinstance(obj, Mapping):
        for key, value in obj.items():
            assert_finite_tree(value, f"{path}.{key}")
        return
    if isinstance(obj, (list, tuple)):
        for index, value in enumerate(obj):
            assert_finite_tree(value, f"{path}[{index}]")
        return
    raise AssertionError(f"Unsupported output type {type(obj)!r} at {path}")


def write_csv_atomic(
    path: Path | str,
    fieldnames: Sequence[str],
    rows: Sequence[Mapping[str, Any]],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(fieldnames),
            extrasaction="raise",
            lineterminator="\n",
        )
        writer.writeheader()
        for index, row in enumerate(rows):
            missing = [name for name in fieldnames if name not in row]
            if missing:
                raise AssertionError(f"Missing columns {missing} in {path.name}[{index}]")
            assert_finite_tree(
                {name: row[name] for name in fieldnames},
                path=f"{path.name}[{index}]",
            )
            writer.writerow({name: _probe._csv_cell(row[name]) for name in fieldnames})
    os.replace(tmp, path)


def write_json_atomic(path: Path | str, obj: Any) -> None:
    assert_finite_tree(obj)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(
        _probe._jsonable(obj),
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    ) + "\n"
    _probe._atomic_write_bytes(path, payload.encode("utf-8"))


def sign_label(value: float) -> str:
    if value > 0.0:
        return "positive"
    if value < 0.0:
        return "negative"
    return "zero"


def sign_int(value: float) -> int:
    if value > 0.0:
        return 1
    if value < 0.0:
        return -1
    return 0


# ---------------------------------------------------------------------------
# Metrics and aggregation
# ---------------------------------------------------------------------------
def balanced_accuracy_counts(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
) -> dict[str, Any]:
    """Binary balanced accuracy from integer labels/predictions, unrounded."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.ndim != 1 or yp.ndim != 1 or yt.size != yp.size:
        raise ValueError("y_true and y_pred must be 1-D arrays of equal length")
    if yt.size == 0:
        raise ValueError("empty metric input")
    if not np.isin(yt, (0, 1)).all() or not np.isin(yp, (0, 1)).all():
        raise ValueError("binary labels/predictions must be in {0,1}")
    n0 = int((yt == 0).sum())
    n1 = int((yt == 1).sum())
    tn = int(((yt == 0) & (yp == 0)).sum())
    fp = int(((yt == 0) & (yp == 1)).sum())
    fn = int(((yt == 1) & (yp == 0)).sum())
    tp = int(((yt == 1) & (yp == 1)).sum())
    recall0 = float(tn / (tn + fp)) if (tn + fp) > 0 else None
    recall1 = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    ba = None
    if recall0 is not None and recall1 is not None:
        ba = float(0.5 * (recall0 + recall1))
    return {
        "n_trials": int(yt.size),
        "n0": n0,
        "n1": n1,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "recall_0": recall0,
        "recall_1": recall1,
        "balanced_accuracy": ba,
    }


def aggregate_subject_tables(
    per_seed_ba: Mapping[tuple[str, str, str, int, int], float],
    subjects: Sequence[int],
    readout_seeds: Sequence[int] = READOUT_SEEDS,
    random_arms: Sequence[str] = RANDOM_ARMS,
) -> dict[str, Any]:
    """Aggregate subject BA without pooling probabilities.

    Order is fixed: mean over readout seeds within each arm, then mean over
    random init arms; G = C5 - Random; contrasts are linear combinations of G.
    """
    subject_list = [int(s) for s in subjects]
    c5: dict[str, np.ndarray] = {}
    random: dict[str, np.ndarray] = {}
    g: dict[str, np.ndarray] = {}
    for pool in POOLINGS:
        for tap in TAPS:
            cell = CELL_NAMES[(pool, tap)]
            c5_vals: list[float] = []
            random_vals: list[float] = []
            for subject in subject_list:
                c5_mean = float(
                    np.mean(
                        [
                            per_seed_ba[(PRETRAINED_ARM, pool, tap, seed, subject)]
                            for seed in readout_seeds
                        ]
                    )
                )
                init_means = [
                    float(
                        np.mean(
                            [
                                per_seed_ba[(arm, pool, tap, seed, subject)]
                                for seed in readout_seeds
                            ]
                        )
                    )
                    for arm in random_arms
                ]
                random_mean = float(np.mean(init_means))
                c5_vals.append(c5_mean)
                random_vals.append(random_mean)
            c5_arr = np.asarray(c5_vals, dtype=np.float64)
            random_arr = np.asarray(random_vals, dtype=np.float64)
            c5[cell] = c5_arr
            random[cell] = random_arr
            g[cell] = c5_arr - random_arr
    mean_depth = g["valid_mean_last"] - g["valid_mean_mid"]
    lateralized_depth = g["lateralized_last"] - g["lateralized_mid"]
    three_factor = lateralized_depth - mean_depth
    contrasts = {
        "mean_depth": mean_depth,
        "lateralized_depth": lateralized_depth,
        "three_factor": three_factor,
    }
    return {
        "subjects": subject_list,
        "c5": c5,
        "random": random,
        "g": g,
        "contrasts": contrasts,
    }


def build_component_arrays(tables: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """All joint-bootstrap components in deterministic order (15 arrays)."""
    components: dict[str, np.ndarray] = {}
    for cell in CELL_NAMES.values():
        components[f"c5_{cell}"] = np.asarray(tables["c5"][cell], dtype=np.float64)
    for cell in CELL_NAMES.values():
        components[f"random_{cell}"] = np.asarray(tables["random"][cell], dtype=np.float64)
    for cell in CELL_NAMES.values():
        components[f"g_{cell}"] = np.asarray(tables["g"][cell], dtype=np.float64)
    for contrast in CONTRAST_ORDER:
        components[contrast] = np.asarray(
            tables["contrasts"][contrast], dtype=np.float64
        )
    return components


# ---------------------------------------------------------------------------
# Bootstrap, exact sign-flip, Holm
# ---------------------------------------------------------------------------
def percentile_ci(boot: np.ndarray, confidence: float = CONFIDENCE_LEVEL) -> list[float] | None:
    arr = np.asarray(boot, dtype=np.float64)
    if arr.size == 0:
        return None
    lo_pct = 100.0 * (1.0 - confidence) / 2.0
    hi_pct = 100.0 * (1.0 + confidence) / 2.0
    lo, hi = np.percentile(arr, [lo_pct, hi_pct])
    return [float(lo), float(hi)]


def joint_paired_bootstrap(
    components: Mapping[str, Sequence[float] | np.ndarray],
    seed: int = BOOTSTRAP_SEED,
    replicates: int = BOOTSTRAP_REPLICATES,
    chunk_size: int = BOOTSTRAP_CHUNK_SIZE,
) -> dict[str, np.ndarray]:
    """Paired subject bootstrap using one shared subject-index draw per replicate.

    Chunking mirrors p0_1_probe._bootstrap_paired; all supplied components use
    the exact same subject draw, preserving linear contrast identities jointly.
    """
    if not components:
        raise ValueError("joint_paired_bootstrap requires at least one component")
    if replicates < 1:
        raise ValueError("replicates must be >= 1")
    names = list(components)
    arrays: dict[str, np.ndarray] = {}
    n: int | None = None
    for name in names:
        arr = np.asarray(components[name], dtype=np.float64)
        if arr.ndim != 1:
            raise ValueError(f"component {name!r} must be 1-D")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"component {name!r} contains non-finite values")
        if n is None:
            n = int(arr.size)
        elif int(arr.size) != n:
            raise ValueError("all bootstrap components must have equal length")
        arrays[name] = arr
    if n is None or n < 1:
        raise ValueError("bootstrap requires at least one subject")
    boot = {name: np.empty(replicates, dtype=np.float64) for name in names}
    rng = np.random.default_rng(seed)
    chunk = max(1, min(chunk_size, 1_000_000 // max(1, n)))
    for start in range(0, replicates, chunk):
        count = min(chunk, replicates - start)
        idx = rng.integers(0, n, size=(count, n))
        for name in names:
            boot[name][start : start + count] = arrays[name][idx].mean(axis=1)
    return boot


def _half_sign_sums(values: np.ndarray) -> np.ndarray:
    sums = np.zeros(1, dtype=np.float64)
    for value in np.asarray(values, dtype=np.float64):
        sums = np.concatenate((sums - value, sums + value))
    return sums


def exact_sign_flip_two_sided(
    diffs: Sequence[float] | np.ndarray,
) -> dict[str, Any]:
    """Exact two-sided paired sign-flip p-value on subject-level differences.

    Enumerates all 2**n sign patterns exactly via meet-in-the-middle half sums
    (no Monte Carlo).  The test statistic is |sum of signed differences| (monotone
    in |mean|), matching p0_1_probe._sign_flip_p_value including its tolerance
    and small-n/all-zero semantics.
    """
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(d.size)
    base: dict[str, Any] = {
        "method": "not_defined",
        "alternative": "two_sided",
        "statistic": "mean_paired_difference",
        "n_subjects": n,
        "observed_mean_difference": None,
        "p_value": None,
    }
    if n == 0:
        base["undefined_reason"] = "no_paired_subjects"
        return base
    if not np.all(np.isfinite(d)):
        raise ValueError("sign-flip differences must be finite")
    observed_mean = float(d.mean())
    base["observed_mean_difference"] = observed_mean
    if n < 2:
        base["undefined_reason"] = "fewer_than_two_subjects"
        return base
    # Shared frozen meet-in-the-middle exact enumeration helper (n <= 21).
    helper = _xstats.exact_sign_flip(d)
    p_value = float(helper["p_value"])
    total = int(helper["n_patterns"])
    base.update(
        {
            "method": helper["method"],
            "alternative": helper["alternative"],
            "statistic": helper["statistic"],
            "p_value": p_value,
            "n_patterns": total,
            "extreme_count": int(round(p_value * total)),
            "algorithm": helper.get("algorithm", "meet_in_the_middle_exact_enumeration"),
        }
    )
    return base


def independent_exact_sign_flip(diffs: Sequence[float] | np.ndarray) -> dict[str, Any]:
    """Independent exact sign-flip check using an even/odd meet-in-the-middle split.

    This verification implementation deliberately uses a different half
    partition from p0_1x_stats.exact_sign_flip and is itself checked against
    naive full enumeration for small n by --verify.
    """
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(d.size)
    out: dict[str, Any] = {
        "method": "not_defined",
        "n_subjects": n,
        "observed_mean_difference": float(d.mean()) if n > 0 else None,
        "p_value": None,
    }
    if n == 0:
        out["undefined_reason"] = "no_paired_subjects"
        return out
    if n < 2:
        out["undefined_reason"] = "fewer_than_two_subjects"
        return out
    if not np.all(np.isfinite(d)):
        raise ValueError("sign-flip differences must be finite")
    observed_abs_sum = abs(float(d.sum()))
    tolerance = 1e-12 * max(1.0, observed_abs_sum)
    threshold = observed_abs_sum - tolerance
    total = 1 << n
    if threshold <= 0.0:
        count = total
    else:
        even = _half_sign_sums(d[0::2])
        odd = np.sort(_half_sign_sums(d[1::2]))
        below = np.searchsorted(odd, -threshold - even, side="right")
        above = odd.size - np.searchsorted(odd, threshold - even, side="left")
        count = int(below.sum() + above.sum())
    out.update(
        {
            "method": "exact_sign_flip",
            "p_value": float(count / total),
            "n_patterns": int(total),
            "extreme_count": int(count),
            "algorithm": "even_odd_meet_in_the_middle_exact_enumeration",
        }
    )
    return out


def naive_sign_flip_enumeration(diffs: Sequence[float] | np.ndarray) -> float | None:
    """Literal itertools enumeration for small-n verification."""
    d = np.asarray(diffs, dtype=np.float64).reshape(-1)
    n = int(d.size)
    if n < 2:
        return None
    observed_abs_sum = abs(float(d.sum()))
    tolerance = 1e-12 * max(1.0, observed_abs_sum)
    threshold = observed_abs_sum - tolerance
    total = 1 << n
    if threshold <= 0.0:
        return 1.0
    count = 0
    for signs in itertools.product((-1.0, 1.0), repeat=n):
        value = float(sum(sign * diff for sign, diff in zip(signs, d)))
        if abs(value) >= threshold:
            count += 1
    return float(count / total)


def independent_holm(p_values: Sequence[float | None]) -> list[float | None]:
    """Straightforward independent Holm step-down implementation."""
    adjusted: list[float | None] = [None] * len(p_values)
    valid: list[tuple[int, float]] = []
    for index, p in enumerate(p_values):
        if p is None:
            continue
        value = float(p)
        if math.isfinite(value):
            valid.append((index, value))
    valid.sort(key=lambda pair: pair[1])
    m = len(valid)
    running = 0.0
    for rank, (index, p) in enumerate(valid):
        candidate = (m - rank) * p
        running = max(running, candidate)
        adjusted[index] = float(min(1.0, running))
    return adjusted


# ---------------------------------------------------------------------------
# Frozen split / OOF loading and validation
# ---------------------------------------------------------------------------
def load_split_context() -> dict[str, Any]:
    rows_path = ROOT / SPLIT_ROWS_REL
    folds_path = ROOT / SPLIT_FOLDS_REL
    coverage_path = ROOT / SPLIT_COVERAGE_REL
    split_sha = sha(rows_path)
    folds_sha = sha(folds_path)
    coverage_sha = sha(coverage_path)
    rows = load_json_strict(rows_path)
    folds = load_json_strict(folds_path)
    coverage = load_json_strict(coverage_path)

    if not isinstance(rows, list) or len(rows) != N_TRIALS:
        raise AssertionError(f"expected {N_TRIALS} split rows")
    if coverage.get("n_trials") != N_TRIALS:
        raise AssertionError("coverage n_trials mismatch")
    if coverage.get("n_subjects") != N_SUBJECTS:
        raise AssertionError("coverage n_subjects mismatch")
    if coverage.get("n_recordings") != N_RECORDINGS:
        raise AssertionError("coverage n_recordings mismatch")
    if coverage.get("split_name") != SPLIT_NAME:
        raise AssertionError("coverage split_name mismatch")
    if coverage.get("locked_test_evaluated") is not False:
        raise AssertionError("locked test must not be evaluated")
    if coverage.get("overlap_status") not in (None, "unresolved"):
        raise AssertionError("unexpected overlap status")

    row_by_uid: dict[str, dict[str, Any]] = {}
    row_by_window: dict[str, dict[str, Any]] = {}
    subjects_set: set[int] = set()
    recordings: set[str] = set()
    dataset_ids: set[str] = set()
    canonical_by_subject: dict[int, str] = {}
    subject_trial_counts: dict[int, int] = {}
    subject_label_counts: dict[int, dict[str, int]] = {}
    label_counts = {"0": 0, "1": 0}
    for index, row in enumerate(rows):
        if row.get("row_index") != index:
            raise AssertionError(f"split row_index mismatch at {index}")
        if row.get("split") != "dev" or row.get("split_name") != SPLIT_NAME:
            raise AssertionError("split scope mismatch")
        if row.get("overlap_status") != "unresolved":
            raise AssertionError("split overlap status must be unresolved")
        if int(row["stop_sample"]) - int(row["start_sample"]) != 1024:
            raise AssertionError("split window width mismatch")
        if int(row["label"]) not in (0, 1):
            raise AssertionError("split label must be binary")
        uid = str(row["row_uid"])
        window = str(row["window_uid"])
        if uid in row_by_uid or window in row_by_window:
            raise AssertionError("duplicate split row identifiers")
        row_by_uid[uid] = row
        row_by_window[window] = row
        subject = int(row["subject"])
        subjects_set.add(subject)
        recordings.add(str(row["recording_uid"]))
        dataset_ids.add(str(row["dataset_id"]))
        cid = str(row["canonical_subject_id"])
        if subject in canonical_by_subject and canonical_by_subject[subject] != cid:
            raise AssertionError("canonical_subject_id inconsistent within subject")
        canonical_by_subject[subject] = cid
        subject_trial_counts[subject] = subject_trial_counts.get(subject, 0) + 1
        counts = subject_label_counts.setdefault(subject, {"n_trials": 0, "n0": 0, "n1": 0})
        counts["n_trials"] += 1
        label = int(row["label"])
        counts["n0" if label == 0 else "n1"] += 1
        label_counts[str(label)] += 1
    if len(row_by_uid) != N_TRIALS or len(row_by_window) != N_TRIALS:
        raise AssertionError("split row coverage mismatch")
    if len(subjects_set) != N_SUBJECTS:
        raise AssertionError("split subject count mismatch")
    if len(recordings) != N_RECORDINGS:
        raise AssertionError("split recording count mismatch")
    subjects = sorted(subjects_set)
    if sum(subject_trial_counts.values()) != N_TRIALS:
        raise AssertionError("subject trial counts do not sum to 940")

    if folds.get("split_sha256") != split_sha:
        raise AssertionError("folds split_sha256 mismatch")
    if folds.get("rows_manifest_sha256") != split_sha:
        raise AssertionError("folds rows_manifest_sha256 mismatch")
    if folds.get("n_rows") != N_TRIALS or folds.get("n_subjects") != N_SUBJECTS:
        raise AssertionError("folds coverage counts mismatch")
    if folds.get("sorted_subjects") != subjects:
        raise AssertionError("folds sorted_subjects mismatch")
    if folds.get("n_folds_used") != N_FOLDS:
        raise AssertionError("folds n_folds_used mismatch")
    if folds.get("readout_seeds") != list(READOUT_SEEDS):
        raise AssertionError("folds readout_seeds mismatch")
    if set(folds.get("folds_by_readout_seed", {})) != {str(s) for s in READOUT_SEEDS}:
        raise AssertionError("folds_by_readout_seed keys mismatch")
    for seed in READOUT_SEEDS:
        doc = folds["folds_by_readout_seed"][str(seed)]
        if doc.get("seed") != seed or doc.get("subjects") != subjects:
            raise AssertionError("fold seed metadata mismatch")
        if doc.get("n_rows") != N_TRIALS or doc.get("n_subjects") != N_SUBJECTS:
            raise AssertionError("fold seed coverage mismatch")
        fold_list = doc.get("folds", [])
        if len(fold_list) != N_FOLDS:
            raise AssertionError("expected five folds per readout seed")
        heldout_indices: list[int] = []
        for fold_index, fold in enumerate(fold_list):
            if fold.get("fold") != fold_index:
                raise AssertionError("fold numbering mismatch")
            train_idx = set(int(i) for i in fold["train_row_indices"])
            test_idx = set(int(i) for i in fold["test_row_indices"])
            if train_idx & test_idx or train_idx | test_idx != set(range(N_TRIALS)):
                raise AssertionError("fold rows are not a disjoint full partition")
            train_subjects = set(int(s) for s in fold["train_subjects"])
            test_subjects = set(int(s) for s in fold["test_subjects"])
            if train_subjects & test_subjects:
                raise AssertionError("fold train/test subjects overlap")
            if {int(rows[i]["subject"]) for i in train_idx} != train_subjects:
                raise AssertionError("fold train subjects do not match rows")
            if {int(rows[i]["subject"]) for i in test_idx} != test_subjects:
                raise AssertionError("fold test subjects do not match rows")
            heldout_indices.extend(sorted(test_idx))
        if sorted(heldout_indices) != list(range(N_TRIALS)):
            raise AssertionError("fold heldout coverage mismatch")

    return {
        "rows": rows,
        "row_by_uid": row_by_uid,
        "row_by_window": row_by_window,
        "subjects": subjects,
        "subject_trial_counts": subject_trial_counts,
        "subject_label_counts": subject_label_counts,
        "canonical_by_subject": canonical_by_subject,
        "recordings": sorted(recordings),
        "dataset_ids": sorted(dataset_ids),
        "label_counts": label_counts,
        "folds": folds,
        "coverage": coverage,
        "split_sha256": split_sha,
        "folds_sha256": folds_sha,
        "coverage_sha256": coverage_sha,
    }


def load_oof(split_ctx: Mapping[str, Any]) -> dict[str, Any]:
    predictions_path = ROOT / PREDICTIONS_REL
    predictions_sha = sha(predictions_path)
    row_by_uid = split_ctx["row_by_uid"]
    row_by_window = split_ctx["row_by_window"]
    subjects = split_ctx["subjects"]
    folds = split_ctx["folds"]
    split_sha = split_ctx["split_sha256"]
    expected_branches = {
        (arm, pool, tap, seed)
        for arm in ALL_ARMS
        for pool in POOLINGS
        for tap in TAPS
        for seed in READOUT_SEEDS
    }
    expected_branch_uids = set(row_by_uid)
    groups: dict[tuple[str, str, str, int, int], dict[str, list[int]]] = {}
    branch_uids: dict[tuple[str, str, str, int], set[str]] = {}
    branch_indices: dict[tuple[str, str, str, int], set[int]] = {}
    seen_branch_row: set[tuple[tuple[str, str, str, int], int]] = set()
    n_records = 0
    with predictions_path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fieldnames = set(reader.fieldnames or [])
        missing_columns = REQUIRED_OOF_COLUMNS - fieldnames
        if missing_columns:
            raise AssertionError(f"predictions CSV missing columns: {sorted(missing_columns)}")
        for raw in reader:
            n_records += 1
            arm = raw["arm"]
            pool = raw["pooling"]
            tap = raw["tap"]
            seed = int(raw["readout_seed"])
            subject = int(raw["subject"])
            label = int(raw["label"])
            prediction = int(raw["prediction"])
            row_index = int(raw["row_index"])
            fold = int(raw["fold"])
            row_uid = raw["row_uid"]
            window_uid = raw["window_uid"]
            if arm not in ALL_ARMS or pool not in POOLINGS or tap not in TAPS:
                raise AssertionError("unexpected OOF branch value")
            if seed not in READOUT_SEEDS:
                raise AssertionError("unexpected OOF readout seed")
            if raw["arm_role"] != ARM_ROLE[arm] or raw["init_seed"] != ARM_INIT_SEED[arm]:
                raise AssertionError("arm role/init_seed mismatch")
            if raw["run_id"] != f"p0_1_mi_random/{arm}/{pool}/{tap}/seed{seed}":
                raise AssertionError("run_id mismatch")
            if row_uid not in row_by_uid or window_uid not in row_by_window:
                raise AssertionError("OOF row not present in split rows")
            split_row = row_by_uid[row_uid]
            if split_row["window_uid"] != window_uid:
                raise AssertionError("OOF row_uid/window_uid mismatch")
            if row_index != int(split_row["row_index"]):
                raise AssertionError("OOF row_index mismatch")
            if subject != int(split_row["subject"]) or label != int(split_row["label"]):
                raise AssertionError("OOF subject/label mismatch against splits")
            if raw["dataset_id"] != split_row["dataset_id"]:
                raise AssertionError("OOF dataset_id mismatch")
            if raw["canonical_subject_id"] != split_row["canonical_subject_id"]:
                raise AssertionError("OOF canonical_subject_id mismatch")
            if raw["recording_uid"] != split_row["recording_uid"]:
                raise AssertionError("OOF recording_uid mismatch")
            if raw["split"] != "dev" or raw["split_name"] != SPLIT_NAME:
                raise AssertionError("OOF split scope mismatch")
            if raw["overlap_status"] != "unresolved":
                raise AssertionError("OOF overlap status mismatch")
            if raw["split_sha256"] != split_sha:
                raise AssertionError("OOF split_sha256 mismatch")
            if raw["intervention"] != "none":
                raise AssertionError("unexpected intervention")
            if json.loads(raw["class_order"]) != [0, 1]:
                raise AssertionError("class_order mismatch")
            probs = json.loads(raw["probabilities"])
            prob_0 = float(raw["prob_0"])
            prob_1 = float(raw["prob_1"])
            if (
                not isinstance(probs, list)
                or len(probs) != 2
                or not all(math.isfinite(float(p)) for p in probs)
            ):
                raise AssertionError("invalid OOF probabilities")
            if not (math.isfinite(prob_0) and math.isfinite(prob_1)):
                raise AssertionError("non-finite scalar probability")
            if abs(float(probs[0]) - prob_0) > 1e-12 or abs(float(probs[1]) - prob_1) > 1e-12:
                raise AssertionError("scalar/vector probability mismatch")
            if abs(float(probs[0]) + float(probs[1]) - 1.0) > 1e-10:
                raise AssertionError("probabilities do not sum to one")
            if prediction not in (0, 1) or prediction != int(np.argmax(probs)):
                raise AssertionError("prediction/probability argmax mismatch")
            if int(raw["correct"]) != int(prediction == label):
                raise AssertionError("correct flag mismatch")
            seed_doc = folds["folds_by_readout_seed"][str(seed)]
            if fold < 0 or fold >= len(seed_doc["folds"]):
                raise AssertionError("fold index out of range")
            if raw["fold_split_sha256"] != seed_doc["fold_split_sha256"]:
                raise AssertionError("fold_split_sha256 mismatch")
            fold_doc = seed_doc["folds"][fold]
            if subject not in fold_doc["test_subjects"]:
                raise AssertionError("subject is not in heldout test fold")
            if subject not in subjects:
                raise AssertionError("unexpected subject")
            branch = (arm, pool, tap, seed)
            if (branch, row_index) in seen_branch_row:
                raise AssertionError("duplicate trial within OOF branch")
            seen_branch_row.add((branch, row_index))
            branch_uids.setdefault(branch, set()).add(row_uid)
            branch_indices.setdefault(branch, set()).add(row_index)
            group_key = (arm, pool, tap, seed, subject)
            payload = groups.setdefault(group_key, {"y_true": [], "y_pred": []})
            payload["y_true"].append(label)
            payload["y_pred"].append(prediction)
    if n_records != N_OOF_ROWS:
        raise AssertionError(f"expected {N_OOF_ROWS} OOF rows, found {n_records}")
    if set(branch_uids) != expected_branches:
        raise AssertionError("OOF branch coverage mismatch")
    for branch in expected_branches:
        if branch_indices.get(branch) != set(range(N_TRIALS)):
            raise AssertionError("OOF branch does not cover all 940 row indices")
        if branch_uids.get(branch) != expected_branch_uids:
            raise AssertionError("OOF branch does not cover all 940 row uids")
    expected_group_keys = {
        (arm, pool, tap, seed, subject)
        for arm in ALL_ARMS
        for pool in POOLINGS
        for tap in TAPS
        for seed in READOUT_SEEDS
        for subject in subjects
    }
    if set(groups) != expected_group_keys:
        raise AssertionError("OOF subject coverage mismatch across branches")
    per_seed_ba: dict[tuple[str, str, str, int, int], float] = {}
    per_seed_metrics: dict[tuple[str, str, str, int, int], dict[str, Any]] = {}
    for key, payload in groups.items():
        metrics = balanced_accuracy_counts(payload["y_true"], payload["y_pred"])
        if metrics["balanced_accuracy"] is None or not math.isfinite(
            float(metrics["balanced_accuracy"])
        ):
            raise AssertionError(f"undefined balanced accuracy for {key}")
        arm, pool, tap, seed, subject = key
        expected_counts = split_ctx["subject_label_counts"][subject]
        if (
            metrics["n_trials"] != expected_counts["n_trials"]
            or metrics["n0"] != expected_counts["n0"]
            or metrics["n1"] != expected_counts["n1"]
        ):
            raise AssertionError("per-branch subject class counts mismatch splits")
        per_seed_ba[key] = float(metrics["balanced_accuracy"])
        per_seed_metrics[key] = metrics
    return {
        "per_seed_ba": per_seed_ba,
        "per_seed_metrics": per_seed_metrics,
        "n_oof_rows": n_records,
        "n_branches": len(branch_uids),
        "predictions_sha256": predictions_sha,
    }


# ---------------------------------------------------------------------------
# Full-sample inference and LOO
# ---------------------------------------------------------------------------
def build_full_contrast_records(
    subjects: Sequence[int],
    components: Mapping[str, np.ndarray],
    full_boot: Mapping[str, np.ndarray],
    n_trials: int,
) -> dict[str, Any]:
    raw_p_values: list[float | None] = []
    sign_flip_records: dict[str, dict[str, Any]] = {}
    points: dict[str, float] = {}
    cis: dict[str, list[float] | None] = {}
    for contrast in CONTRAST_ORDER:
        arr = np.asarray(components[contrast], dtype=np.float64)
        points[contrast] = float(arr.mean())
        cis[contrast] = percentile_ci(full_boot[contrast])
        sf = exact_sign_flip_two_sided(arr)
        sign_flip_records[contrast] = sf
        raw_p_values.append(sf["p_value"])
    holm_values = _probe._holm_adjust(raw_p_values)
    order = sorted(
        range(len(CONTRAST_ORDER)),
        key=lambda i: (float(raw_p_values[i]), i),
    )
    rank_by_index = {index: rank + 1 for rank, index in enumerate(order)}
    records: dict[str, Any] = {}
    for index, contrast in enumerate(CONTRAST_ORDER):
        point = points[contrast]
        ci = cis[contrast]
        holm_p = holm_values[index]
        records[contrast] = {
            "name": contrast,
            "label": CONTRAST_DEFINITIONS[contrast]["label"],
            "formula": CONTRAST_DEFINITIONS[contrast]["formula"],
            "expanded_formula": CONTRAST_DEFINITIONS[contrast]["expanded_formula"],
            "n_subjects": len(subjects),
            "n_trials": int(n_trials),
            "estimate_fraction": point,
            "ci95_fraction": ci,
            "estimate_pp": point * 100.0,
            "ci95_pp": [ci[0] * 100.0, ci[1] * 100.0] if ci is not None else None,
            "sign": sign_label(point),
            "sign_flip": sign_flip_records[contrast],
            "holm": {
                "family": HOLM_FAMILY,
                "m": len(CONTRAST_ORDER),
                "rank": int(rank_by_index[index]),
                "holm_p": holm_p,
                "significant_alpha_0_05": bool(
                    holm_p is not None and float(holm_p) <= ALPHA
                ),
            },
            "bootstrap_unadjusted": True,
            "inference_note": INFERENCE_NOTE,
        }
    return {
        "contrasts": records,
        "raw_p_values": raw_p_values,
        "holm_values": holm_values,
        "points": points,
        "cis": cis,
    }


def build_component_records(
    subjects: Sequence[int],
    components: Mapping[str, np.ndarray],
    full_boot: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    records: dict[str, Any] = {}

    def _record(name: str) -> dict[str, Any]:
        arr = np.asarray(components[name], dtype=np.float64)
        point = float(arr.mean())
        ci = percentile_ci(full_boot[name])
        return {
            "estimate_fraction": point,
            "ci95_fraction": ci,
            "estimate_pp": point * 100.0,
            "ci95_pp": [ci[0] * 100.0, ci[1] * 100.0] if ci is not None else None,
            "n_subjects": len(subjects),
            "bootstrap_unadjusted": True,
        }

    for prefix, key in (("c5", "c5"), ("random", "random"), ("g", "g")):
        records[prefix] = {
            CELL_NAMES[cell]: _record(f"{key}_{CELL_NAMES[cell]}")
            for cell in CELL_ORDER
        }
    return records


def compute_loo_rows(
    components: Mapping[str, np.ndarray],
    subjects: Sequence[int],
    subject_trial_counts: Mapping[int, int],
    full_points: Mapping[str, float],
    split_sha: str,
) -> list[dict[str, Any]]:
    subject_list = [int(s) for s in subjects]
    n_subjects = len(subject_list)
    n_retained = n_subjects - 1
    n_trials_total = int(sum(int(subject_trial_counts[s]) for s in subject_list))
    raw_rows: list[dict[str, Any]] = []
    for deleted_subject in subject_list:
        keep_indices = [
            index
            for index, subject in enumerate(subject_list)
            if subject != deleted_subject
        ]
        loo_arrays = {
            contrast: np.asarray(components[contrast], dtype=np.float64)[keep_indices]
            for contrast in CONTRAST_ORDER
        }
        boot = joint_paired_bootstrap(
            loo_arrays,
            seed=BOOTSTRAP_SEED,
            replicates=BOOTSTRAP_REPLICATES,
        )
        points = {
            contrast: float(loo_arrays[contrast].mean()) for contrast in CONTRAST_ORDER
        }
        cis = {contrast: percentile_ci(boot[contrast]) for contrast in CONTRAST_ORDER}
        sign_flips = {}
        raw_ps: list[float | None] = []
        for contrast in CONTRAST_ORDER:
            sf = exact_sign_flip_two_sided(loo_arrays[contrast])
            sign_flips[contrast] = sf
            raw_ps.append(sf["p_value"])
        holm_ps = _probe._holm_adjust(raw_ps)
        deleted_trials = int(subject_trial_counts[deleted_subject])
        for contrast, holm_p in zip(CONTRAST_ORDER, holm_ps):
            full_point = float(full_points[contrast])
            loo_point = float(points[contrast])
            shift = loo_point - full_point
            ci = cis[contrast]
            raw_rows.append(
                {
                    "contrast": contrast,
                    "deleted_subject": int(deleted_subject),
                    "deleted_subject_trials": deleted_trials,
                    "n_subjects_retained": int(n_retained),
                    "n_trials_retained": int(n_trials_total - deleted_trials),
                    "full_point_estimate": full_point,
                    "loo_point_estimate": loo_point,
                    "point_shift_vs_full": shift,
                    "abs_point_shift_vs_full": abs(shift),
                    "full_point_estimate_pp": full_point * 100.0,
                    "loo_point_estimate_pp": loo_point * 100.0,
                    "point_shift_vs_full_pp": shift * 100.0,
                    "abs_point_shift_vs_full_pp": abs(shift) * 100.0,
                    "ci95_low": ci[0],
                    "ci95_high": ci[1],
                    "ci95_low_pp": ci[0] * 100.0,
                    "ci95_high_pp": ci[1] * 100.0,
                    "sign_flip_method": sign_flips[contrast]["method"],
                    "sign_flip_p": sign_flips[contrast]["p_value"],
                    "n_sign_flip_patterns": sign_flips[contrast]["n_patterns"],
                    "holm_family": LOO_HOLM_FAMILY,
                    "holm_p": holm_p,
                    "holm_significant_alpha_0_05": bool(
                        holm_p is not None and float(holm_p) <= ALPHA
                    ),
                    "bootstrap_seed": BOOTSTRAP_SEED,
                    "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                    "bootstrap_unadjusted": True,
                    "inference_unit": "subject",
                    "descriptive_loo": True,
                    "split_sha256": split_sha,
                }
            )
    contrast_pos = {name: index for index, name in enumerate(CONTRAST_ORDER)}
    subject_pos = {subject: index for index, subject in enumerate(subject_list)}
    raw_rows.sort(
        key=lambda row: (
            contrast_pos[row["contrast"]],
            subject_pos[int(row["deleted_subject"])],
        )
    )
    return raw_rows


def summarize_loo(
    loo_rows: Sequence[Mapping[str, Any]],
    subjects: Sequence[int],
    full_points: Mapping[str, float],
) -> dict[str, Any]:
    subject_list = [int(s) for s in subjects]
    n_subjects = len(subject_list)
    per_contrast: dict[str, Any] = {}
    max_overall: dict[str, Any] | None = None
    for contrast in CONTRAST_ORDER:
        rows = [row for row in loo_rows if row["contrast"] == contrast]
        if len(rows) != n_subjects:
            raise AssertionError(f"LOO deletion count mismatch for {contrast}")
        if {int(row["deleted_subject"]) for row in rows} != set(subject_list):
            raise AssertionError(f"LOO deleted subject coverage mismatch for {contrast}")
        min_point = min(
            rows, key=lambda r: (float(r["loo_point_estimate"]), int(r["deleted_subject"]))
        )
        max_point = max(
            rows, key=lambda r: (float(r["loo_point_estimate"]), -int(r["deleted_subject"]))
        )
        min_p = min(
            rows, key=lambda r: (float(r["sign_flip_p"]), int(r["deleted_subject"]))
        )
        max_p = max(
            rows, key=lambda r: (float(r["sign_flip_p"]), -int(r["deleted_subject"]))
        )
        min_holm = min(rows, key=lambda r: (float(r["holm_p"]), int(r["deleted_subject"])))
        max_holm = max(rows, key=lambda r: (float(r["holm_p"]), -int(r["deleted_subject"])))
        max_shift = max(float(row["abs_point_shift_vs_full"]) for row in rows)
        max_rows = [
            row
            for row in rows
            if float(row["abs_point_shift_vs_full"]) == max_shift
        ]
        max_rows.sort(key=lambda r: int(r["deleted_subject"]))
        max_row = max_rows[0]
        full_point = float(full_points[contrast])
        full_sign = sign_int(full_point)
        loo_signs = [sign_int(float(row["loo_point_estimate"])) for row in rows]
        counts = {
            "positive": sum(1 for s in loo_signs if s > 0),
            "negative": sum(1 for s in loo_signs if s < 0),
            "zero": sum(1 for s in loo_signs if s == 0),
        }
        all_same_sign = len({sign_label(float(row["loo_point_estimate"])) for row in rows}) == 1
        all_match_full = all(s == full_sign for s in loo_signs)
        n_match_full = int(sum(1 for s in loo_signs if s == full_sign))
        influence_record = {
            "deleted_subject": int(max_row["deleted_subject"]),
            "tied_deleted_subjects": [int(r["deleted_subject"]) for r in max_rows],
            "abs_point_shift_fraction": max_shift,
            "abs_point_shift_pp": max_shift * 100.0,
            "signed_point_shift_fraction": float(max_row["point_shift_vs_full"]),
            "signed_point_shift_pp": float(max_row["point_shift_vs_full_pp"]),
            "loo_point_estimate_fraction": float(max_row["loo_point_estimate"]),
            "loo_point_estimate_pp": float(max_row["loo_point_estimate_pp"]),
            "loo_sign_flip_p": float(max_row["sign_flip_p"]),
            "loo_holm_p": float(max_row["holm_p"]),
        }
        per_contrast[contrast] = {
            "contrast": contrast,
            "n_deletions": n_subjects,
            "subjects_retained_per_deletion": n_subjects - 1,
            "full_point_estimate_fraction": full_point,
            "full_point_estimate_pp": full_point * 100.0,
            "min_loo_point_estimate": {
                "value_fraction": float(min_point["loo_point_estimate"]),
                "value_pp": float(min_point["loo_point_estimate_pp"]),
                "deleted_subject": int(min_point["deleted_subject"]),
            },
            "max_loo_point_estimate": {
                "value_fraction": float(max_point["loo_point_estimate"]),
                "value_pp": float(max_point["loo_point_estimate_pp"]),
                "deleted_subject": int(max_point["deleted_subject"]),
            },
            "min_sign_flip_p": {
                "value": float(min_p["sign_flip_p"]),
                "deleted_subject": int(min_p["deleted_subject"]),
            },
            "max_sign_flip_p": {
                "value": float(max_p["sign_flip_p"]),
                "deleted_subject": int(max_p["deleted_subject"]),
            },
            "min_holm_p": {
                "value": float(min_holm["holm_p"]),
                "deleted_subject": int(min_holm["deleted_subject"]),
            },
            "max_holm_p": {
                "value": float(max_holm["holm_p"]),
                "deleted_subject": int(max_holm["deleted_subject"]),
            },
            "sign_stability": {
                "full_sign": sign_label(full_point),
                "loo_sign_counts": counts,
                "all_loo_same_sign": bool(all_same_sign),
                "all_loo_match_full_sign": bool(all_match_full),
                "n_loo_match_full_sign": n_match_full,
                "sign_stable": bool(all_match_full),
            },
            "max_influence": influence_record,
            "descriptive_only": True,
            "bootstrap_unadjusted": True,
            "holm_m_within_deletion": len(CONTRAST_ORDER),
            "n_sign_flip_patterns_per_deletion": 1 << (n_subjects - 1),
        }
        if max_overall is None or max_shift > float(
            max_overall["abs_point_shift_fraction"]
        ):
            max_overall = {
                "contrast": contrast,
                "deleted_subject": int(max_row["deleted_subject"]),
                "tied_deleted_subjects": [int(r["deleted_subject"]) for r in max_rows],
                "abs_point_shift_fraction": max_shift,
                "abs_point_shift_pp": max_shift * 100.0,
                "signed_point_shift_fraction": float(max_row["point_shift_vs_full"]),
                "signed_point_shift_pp": float(max_row["point_shift_vs_full_pp"]),
            }
    return {
        "method": "leave_one_subject_out_descriptive",
        "n_subjects": n_subjects,
        "n_deletions": n_subjects,
        "subjects_retained_per_deletion": n_subjects - 1,
        "n_contrast_deletion_rows": int(len(loo_rows)),
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "confidence_level": CONFIDENCE_LEVEL,
            "method": "percentile",
            "unit": "subject",
            "joint_across_contrasts_within_deletion": True,
            "unadjusted": True,
        },
        "sign_flip": {
            "method": "exact_sign_flip",
            "alternative": "two_sided",
            "statistic": "mean_paired_difference",
            "n_subjects_per_deletion": n_subjects - 1,
            "n_patterns": int(1 << (n_subjects - 1)),
            "n_tests": int(len(loo_rows)),
        },
        "holm": {
            "family": LOO_HOLM_FAMILY,
            "m": len(CONTRAST_ORDER),
            "applied_within_each_deletion": True,
        },
        "descriptive_only": True,
        "inference_note": (
            "LOO rows retain 20 of 21 subjects for every deletion (no subject "
            "removal choice). Each deletion reports a point estimate, unadjusted "
            "95% subject-bootstrap CI, two-sided exact sign-flip raw p-value "
            "(2**20 patterns), and Holm3 p across the three contrasts within that "
            "deletion. These LOO p/Holm values are descriptive sensitivity "
            "summaries only; no additional multiplicity inference is applied "
            "across the 21 deletions."
        ),
        "per_contrast": per_contrast,
        "max_influence_subject_per_contrast": {
            contrast: per_contrast[contrast]["max_influence"]["deleted_subject"]
            for contrast in CONTRAST_ORDER
        },
        "max_abs_influence_across_contrasts": max_overall,
        "all_contrasts_sign_stable": bool(
            all(per_contrast[c]["sign_stability"]["sign_stable"] for c in CONTRAST_ORDER)
        ),
        "rows_csv_path": LOO_CSV_REL,
    }


# ---------------------------------------------------------------------------
# Output row builders
# ---------------------------------------------------------------------------
INTERACTION_COLUMNS = [
    "contrast",
    "contrast_label",
    "formula",
    "n_subjects",
    "n_trials",
    "readout_seeds",
    "random_init_seeds",
    "point_estimate",
    "ci95_low",
    "ci95_high",
    "point_estimate_pp",
    "ci95_low_pp",
    "ci95_high_pp",
    "sign_of_point_estimate",
    "sign_flip_method",
    "sign_flip_p",
    "n_sign_flip_patterns",
    "holm_family",
    "holm_p",
    "holm_significant_alpha_0_05",
    "g_valid_mean_mid",
    "g_valid_mean_last",
    "g_lateralized_mid",
    "g_lateralized_last",
    "bootstrap_seed",
    "bootstrap_replicates",
    "confidence_level",
    "bootstrap_unadjusted",
    "inference_unit",
    "folds_not_independent",
    "split_sha256",
    "inference_note",
]

SUBJECT_COLUMNS = ["subject", "canonical_subject_id", "n_trials", "n0", "n1"]
for _cell_name in (CELL_NAMES[cell] for cell in CELL_ORDER):
    SUBJECT_COLUMNS.append(f"c5_{_cell_name}")
for _cell_name in (CELL_NAMES[cell] for cell in CELL_ORDER):
    SUBJECT_COLUMNS.append(f"random_{_cell_name}")
for _cell_name in (CELL_NAMES[cell] for cell in CELL_ORDER):
    SUBJECT_COLUMNS.append(f"g_{_cell_name}")
SUBJECT_COLUMNS.extend(CONTRAST_ORDER)
for _arm in ALL_ARMS:
    for _pool in POOLINGS:
        for _tap in TAPS:
            for _seed in READOUT_SEEDS:
                SUBJECT_COLUMNS.append(
                    f"ba_{_arm.lower()}_{_pool}_{_tap}_seed{_seed}"
                )

LOO_COLUMNS = [
    "contrast",
    "deleted_subject",
    "deleted_subject_trials",
    "n_subjects_retained",
    "n_trials_retained",
    "full_point_estimate",
    "loo_point_estimate",
    "point_shift_vs_full",
    "abs_point_shift_vs_full",
    "full_point_estimate_pp",
    "loo_point_estimate_pp",
    "point_shift_vs_full_pp",
    "abs_point_shift_vs_full_pp",
    "ci95_low",
    "ci95_high",
    "ci95_low_pp",
    "ci95_high_pp",
    "sign_flip_method",
    "sign_flip_p",
    "n_sign_flip_patterns",
    "holm_family",
    "holm_p",
    "holm_significant_alpha_0_05",
    "bootstrap_seed",
    "bootstrap_replicates",
    "bootstrap_unadjusted",
    "inference_unit",
    "descriptive_loo",
    "split_sha256",
]


def build_interaction_rows(
    full_contrast_records: Mapping[str, Any],
    components: Mapping[str, np.ndarray],
    split_sha: str,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for contrast in CONTRAST_ORDER:
        record = full_contrast_records[contrast]
        ci = record["ci95_fraction"]
        rows.append(
            {
                "contrast": contrast,
                "contrast_label": record["label"],
                "formula": record["expanded_formula"],
                "n_subjects": int(record["n_subjects"]),
                "n_trials": int(record["n_trials"]),
                "readout_seeds": ",".join(str(s) for s in READOUT_SEEDS),
                "random_init_seeds": ",".join(str(s) for s in RANDOM_INIT_SEEDS),
                "point_estimate": float(record["estimate_fraction"]),
                "ci95_low": float(ci[0]),
                "ci95_high": float(ci[1]),
                "point_estimate_pp": float(record["estimate_pp"]),
                "ci95_low_pp": float(record["ci95_pp"][0]),
                "ci95_high_pp": float(record["ci95_pp"][1]),
                "sign_of_point_estimate": record["sign"],
                "sign_flip_method": record["sign_flip"]["method"],
                "sign_flip_p": float(record["sign_flip"]["p_value"]),
                "n_sign_flip_patterns": int(record["sign_flip"]["n_patterns"]),
                "holm_family": record["holm"]["family"],
                "holm_p": float(record["holm"]["holm_p"]),
                "holm_significant_alpha_0_05": bool(
                    record["holm"]["significant_alpha_0_05"]
                ),
                "g_valid_mean_mid": float(components["g_valid_mean_mid"].mean()),
                "g_valid_mean_last": float(components["g_valid_mean_last"].mean()),
                "g_lateralized_mid": float(components["g_lateralized_mid"].mean()),
                "g_lateralized_last": float(components["g_lateralized_last"].mean()),
                "bootstrap_seed": BOOTSTRAP_SEED,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES,
                "confidence_level": CONFIDENCE_LEVEL,
                "bootstrap_unadjusted": True,
                "inference_unit": "subject",
                "folds_not_independent": True,
                "split_sha256": split_sha,
                "inference_note": INFERENCE_NOTE,
            }
        )
    return rows


def build_subject_rows(
    split_ctx: Mapping[str, Any],
    per_seed_ba: Mapping[tuple[str, str, str, int, int], float],
    tables: Mapping[str, Any],
) -> list[dict[str, Any]]:
    subjects = [int(s) for s in split_ctx["subjects"]]
    rows: list[dict[str, Any]] = []
    for index, subject in enumerate(subjects):
        counts = split_ctx["subject_label_counts"][subject]
        row: dict[str, Any] = {
            "subject": subject,
            "canonical_subject_id": split_ctx["canonical_by_subject"][subject],
            "n_trials": int(counts["n_trials"]),
            "n0": int(counts["n0"]),
            "n1": int(counts["n1"]),
        }
        for cell in CELL_ORDER:
            cell_name = CELL_NAMES[cell]
            row[f"c5_{cell_name}"] = float(tables["c5"][cell_name][index])
        for cell in CELL_ORDER:
            cell_name = CELL_NAMES[cell]
            row[f"random_{cell_name}"] = float(tables["random"][cell_name][index])
        for cell in CELL_ORDER:
            cell_name = CELL_NAMES[cell]
            row[f"g_{cell_name}"] = float(tables["g"][cell_name][index])
        for contrast in CONTRAST_ORDER:
            row[contrast] = float(tables["contrasts"][contrast][index])
        for arm in ALL_ARMS:
            arm_slug = arm.lower()
            for pool in POOLINGS:
                for tap in TAPS:
                    for seed in READOUT_SEEDS:
                        row[f"ba_{arm_slug}_{pool}_{tap}_seed{seed}"] = float(
                            per_seed_ba[(arm, pool, tap, seed, subject)]
                        )
        rows.append(row)
    return rows


# ---------------------------------------------------------------------------
# Synthetic-only verification (--verify and normal-run sanity suite)
# ---------------------------------------------------------------------------
def _build_synthetic_per_seed(
    subjects: Sequence[int],
    seed: int,
) -> dict[tuple[str, str, str, int, int], float]:
    rng = np.random.default_rng(seed)
    out: dict[tuple[str, str, str, int, int], float] = {}
    for arm in ALL_ARMS:
        for pool in POOLINGS:
            for tap in TAPS:
                for readout_seed in READOUT_SEEDS:
                    for subject in subjects:
                        out[(arm, pool, tap, readout_seed, subject)] = float(
                            rng.uniform(0.15, 0.85)
                        )
    return out


def _verify_metrics_independent() -> dict[str, Any]:
    cases = [
        ([0, 0, 0, 1, 1], [0, 0, 1, 1, 1]),
        ([0, 1, 0, 1, 0, 1], [0, 1, 0, 1, 0, 1]),
        ([0, 1, 0, 1, 0, 1], [1, 0, 1, 0, 1, 0]),
        ([0, 0, 1, 1, 1], [1, 1, 1, 0, 0]),
    ]
    diffs: list[float] = []
    for y_true, y_pred in cases:
        ours = balanced_accuracy_counts(y_true, y_pred)
        ref = float(balanced_accuracy_score(y_true, y_pred))
        if ours["balanced_accuracy"] is None or not math.isclose(
            float(ours["balanced_accuracy"]), ref, rel_tol=0.0, abs_tol=1e-12
        ):
            raise AssertionError("manual BA disagrees with sklearn")
        probe_metric = _probe._subject_binary_metrics(
            np.asarray(y_true, dtype=np.int64),
            np.asarray(y_pred, dtype=np.int64),
            np.linspace(0.1, 0.9, len(y_true)),
        )
        if not math.isclose(
            float(probe_metric["balanced_accuracy"]), ref, rel_tol=0.0, abs_tol=1e-12
        ):
            raise AssertionError("reused probe BA disagrees with sklearn")
        diffs.append(abs(float(ours["balanced_accuracy"]) - ref))
    single = balanced_accuracy_counts([0, 0, 0], [0, 1, 0])
    if single["balanced_accuracy"] is not None:
        raise AssertionError("single-class BA must be undefined")
    return {
        "name": "metrics_independent_parity",
        "passed": True,
        "cases_checked": len(cases),
        "metric": "balanced_accuracy",
        "independent_reference": "sklearn.metrics.balanced_accuracy_score",
        "max_abs_diff": max(diffs),
        "single_class_undefined": True,
        "reused_probe_metric_parity": True,
    }


def _verify_aggregation_order() -> dict[str, Any]:
    subjects = [1, 2]
    per_seed: dict[tuple[str, str, str, int, int], float] = {}
    for arm in ALL_ARMS:
        for pool in POOLINGS:
            for tap in TAPS:
                for readout_seed in READOUT_SEEDS:
                    for subject in subjects:
                        offset = 0.01 * (subject - 1)
                        value = 0.3 + offset
                        if arm == PRETRAINED_ARM:
                            value = {42: 0.4, 43: 0.5, 44: 0.6}[readout_seed] + offset
                        elif arm == "R0_seed42":
                            value = {42: 0.1, 43: 0.2, 44: 0.3}[readout_seed] + offset
                        elif arm == "R0_seed43":
                            value = 0.1 + offset
                        elif arm == "R0_seed44":
                            value = 0.0 + offset
                        per_seed[(arm, pool, tap, readout_seed, subject)] = float(value)
    tables = aggregate_subject_tables(per_seed, subjects)
    # Subject 1: C5 mean=0.5, R0 means=(0.2,0.1,0.0) -> Random=0.1, G=0.4.
    if not math.isclose(float(tables["c5"]["valid_mean_mid"][0]), 0.5, abs_tol=1e-12):
        raise AssertionError("C5 readout mean mismatch")
    if not math.isclose(float(tables["random"]["valid_mean_mid"][0]), 0.1, abs_tol=1e-12):
        raise AssertionError("random init/readout mean mismatch")
    if not math.isclose(float(tables["g"]["valid_mean_mid"][0]), 0.4, abs_tol=1e-12):
        raise AssertionError("G = C5 - Random mismatch")
    # Subject 2 adds 0.01 uniformly -> Random 0.11, C5 0.51, G 0.40.
    if not math.isclose(float(tables["random"]["valid_mean_mid"][1]), 0.11, abs_tol=1e-12):
        raise AssertionError("subject 2 random aggregation mismatch")
    if not math.isclose(float(tables["g"]["valid_mean_mid"][1]), 0.4, abs_tol=1e-12):
        raise AssertionError("subject 2 G aggregation mismatch")
    # Per-seed BA averaging differs from pooling probabilities across seeds:
    # seeds A/C are perfect, seed B is the complement -> mean BA = 2/3, while
    # averaging the per-trial probabilities yields perfect pooled predictions.
    y_true = [0, 0, 1, 1]
    seed_preds = [
        [0, 0, 1, 1],  # BA 1.0
        [1, 1, 0, 0],  # BA 0.0
        [0, 0, 1, 1],  # BA 1.0
    ]
    seed_probs = [
        [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]],
        [[0.1, 0.9], [0.1, 0.9], [0.9, 0.1], [0.9, 0.1]],
        [[0.9, 0.1], [0.9, 0.1], [0.1, 0.9], [0.1, 0.9]],
    ]
    mean_ba = float(
        np.mean(
            [
                balanced_accuracy_counts(y_true, pred)["balanced_accuracy"]
                for pred in seed_preds
            ]
        )
    )
    pooled_probs = np.mean(np.asarray(seed_probs, dtype=np.float64), axis=0)
    pooled_pred = [int(np.argmax(row)) for row in pooled_probs]
    pooled_ba = float(balanced_accuracy_counts(y_true, pooled_pred)["balanced_accuracy"])
    if not math.isclose(mean_ba, 2.0 / 3.0, abs_tol=1e-12):
        raise AssertionError("per-seed BA averaging mismatch")
    if not math.isclose(pooled_ba, 1.0, abs_tol=1e-12) or math.isclose(
        mean_ba, pooled_ba, abs_tol=1e-3
    ):
        raise AssertionError("per-seed BA averaging vs probability pooling check failed")
    return {
        "name": "aggregation_order_and_probability_no_pooling",
        "passed": True,
        "c5_readout_mean_subject1": 0.5,
        "random_mean_subject1": 0.1,
        "g_subject1": 0.4,
        "per_seed_ba_mean_example": mean_ba,
        "pooled_probability_ba_example": pooled_ba,
        "probabilities_never_pooled": True,
    }


def _verify_signflip_zero_nsmall() -> dict[str, Any]:
    zero = exact_sign_flip_two_sided([0.0, 0.0, 0.0])
    if zero["method"] != "exact_sign_flip" or zero["p_value"] != 1.0:
        raise AssertionError("zero-effect sign flip must have exact p=1")
    if zero["n_patterns"] != 8 or zero["observed_mean_difference"] != 0.0:
        raise AssertionError("zero-effect sign flip metadata mismatch")
    zero_boot = joint_paired_bootstrap(
        {"a": [0.0, 0.0, 0.0], "b": [0.0, 0.0, 0.0]},
        replicates=200,
    )
    if percentile_ci(zero_boot["a"]) != [0.0, 0.0]:
        raise AssertionError("zero-effect bootstrap CI must be [0,0]")
    empty = exact_sign_flip_two_sided([])
    if empty["method"] != "not_defined" or empty["p_value"] is not None:
        raise AssertionError("empty sign flip must be undefined")
    if empty.get("undefined_reason") != "no_paired_subjects":
        raise AssertionError("empty sign flip reason mismatch")
    one = exact_sign_flip_two_sided([0.25])
    if one["p_value"] is not None or one.get("undefined_reason") != "fewer_than_two_subjects":
        raise AssertionError("n=1 sign flip must be undefined")
    expected = {
        (0.2, 0.3): 0.5,  # all positive n=2 -> 2/4
        (-0.2, -0.3): 0.5,  # all negative n=2 -> 2/4
        (0.2, -0.1): 1.0,  # mixed n=2 -> 4/4
        (0.1, 0.2, 0.3): 0.25,  # all positive n=3 -> 2/8
        (-0.1, -0.2, -0.3): 0.25,  # all negative n=3 -> 2/8
        (1.0, 0.0): 1.0,  # zero entry multiplicity
        (1.0, -1.0): 1.0,  # zero observed sum
    }
    observed: list[dict[str, Any]] = []
    for diffs, expected_p in expected.items():
        result = exact_sign_flip_two_sided(list(diffs))
        if result["method"] != "exact_sign_flip":
            raise AssertionError("small-n sign flip must be exact")
        if not math.isclose(float(result["p_value"]), expected_p, abs_tol=1e-15):
            raise AssertionError(
                f"small-n sign flip mismatch for {diffs}: {result['p_value']} vs {expected_p}"
            )
        reference = naive_sign_flip_enumeration(list(diffs))
        if reference is None or not math.isclose(float(result["p_value"]), reference, abs_tol=1e-15):
            raise AssertionError("small-n sign flip disagrees with naive enumeration")
        observed.append({"diffs": list(diffs), "p_value": float(result["p_value"])})
    return {
        "name": "sign_flip_zero_effects_nsmall_mixed_allpositive",
        "passed": True,
        "zero_effect_p": 1.0,
        "zero_effect_bootstrap_ci": [0.0, 0.0],
        "empty_and_single_subject_undefined": True,
        "small_n_cases": observed,
    }


def _verify_exact_small_n_enumeration() -> dict[str, Any]:
    checked = 0
    max_abs_diff = 0.0
    for n in range(2, 11):
        cases = [
            np.asarray([0.05 + 0.03 * i for i in range(n)], dtype=np.float64),
            -np.asarray([0.05 + 0.03 * i for i in range(n)], dtype=np.float64),
            np.asarray([((-1.0) ** i) * (0.07 + 0.02 * i) for i in range(n)], dtype=np.float64),
            np.asarray([0.2] * n, dtype=np.float64),
            np.zeros(n, dtype=np.float64),
        ]
        for diffs in cases:
            production = exact_sign_flip_two_sided(diffs)
            full_enum = independent_exact_sign_flip(diffs)
            naive = naive_sign_flip_enumeration(diffs)
            probe_result = _probe._sign_flip_p_value(diffs)
            values = [
                production["p_value"],
                full_enum["p_value"],
                naive,
                probe_result["p_value"],
            ]
            if any(value is None for value in values):
                raise AssertionError("unexpected undefined small-n sign flip")
            ref = float(values[0])
            for value in values[1:]:
                diff = abs(float(value) - ref)
                max_abs_diff = max(max_abs_diff, diff)
                if not math.isclose(ref, float(value), rel_tol=0.0, abs_tol=1e-15):
                    raise AssertionError(
                        f"exact sign-flip small-n mismatch n={n}: {values}"
                    )
            if not math.isclose(
                float(production["observed_mean_difference"]),
                float(np.mean(diffs)),
                rel_tol=0.0,
                abs_tol=1e-15,
            ):
                raise AssertionError("observed mean difference mismatch")
            checked += 1
    return {
        "name": "exact_small_n_sign_enumeration",
        "passed": True,
        "n_range": [2, 10],
        "cases_checked": checked,
        "max_abs_diff_vs_naive_and_probe": max_abs_diff,
        "methods": ["half_split_exact", "full_enumeration_exact", "itertools_naive", "p0_1_probe"],
    }


def _verify_linear_contrast_identities() -> dict[str, Any]:
    subjects = [1, 3, 5, 7, 9, 11, 13]
    per_seed = _build_synthetic_per_seed(subjects, seed=31415)
    tables = aggregate_subject_tables(per_seed, subjects)
    c5 = tables["c5"]
    random = tables["random"]
    g = tables["g"]
    for cell in CELL_NAMES.values():
        np.testing.assert_allclose(g[cell], c5[cell] - random[cell], rtol=0, atol=1e-12)
        pool, tap = cell.rsplit("_", 1)
        for index, subject in enumerate(subjects):
            init_means = [
                float(
                    np.mean(
                        [
                            per_seed[(arm, pool, tap, seed, subject)]
                            for seed in READOUT_SEEDS
                        ]
                    )
                )
                for arm in RANDOM_ARMS
            ]
            expected_random = float(np.mean(init_means))
            expected_c5 = float(
                np.mean(
                    [
                        per_seed[(PRETRAINED_ARM, pool, tap, seed, subject)]
                        for seed in READOUT_SEEDS
                    ]
                )
            )
            np.testing.assert_allclose(c5[cell][index], expected_c5, rtol=0, atol=1e-12)
            np.testing.assert_allclose(
                random[cell][index], expected_random, rtol=0, atol=1e-12
            )
    mean_depth = g["valid_mean_last"] - g["valid_mean_mid"]
    lateralized_depth = g["lateralized_last"] - g["lateralized_mid"]
    three_factor = lateralized_depth - mean_depth
    np.testing.assert_allclose(tables["contrasts"]["mean_depth"], mean_depth, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        tables["contrasts"]["lateralized_depth"], lateralized_depth, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        tables["contrasts"]["three_factor"], three_factor, rtol=0, atol=1e-12
    )
    expanded = (
        g["lateralized_last"]
        - g["lateralized_mid"]
        - g["valid_mean_last"]
        + g["valid_mean_mid"]
    )
    np.testing.assert_allclose(tables["contrasts"]["three_factor"], expanded, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        float(np.mean(three_factor)),
        float(np.mean(lateralized_depth)) - float(np.mean(mean_depth)),
        rtol=0,
        atol=1e-12,
    )
    return {
        "name": "linear_contrast_identities",
        "passed": True,
        "n_subjects": len(subjects),
        "mean_depth_identity": True,
        "lateralized_depth_identity": True,
        "three_factor_difference_identity": True,
        "three_factor_expanded_identity": True,
        "random_readout_then_init_mean_verified": True,
    }


def _verify_bootstrap_joint_pairs() -> dict[str, Any]:
    rng = np.random.default_rng(2718)
    n = 8
    a = rng.normal(size=n)
    b = rng.normal(size=n)
    components = {
        "a": a,
        "b": b,
        "a_minus_b": a - b,
        "a_plus_b": a + b,
    }
    reps = BOOTSTRAP_REPLICATES
    seed = BOOTSTRAP_SEED
    boot = joint_paired_bootstrap(components, seed=seed, replicates=reps)
    if set(boot) != set(components):
        raise AssertionError("bootstrap component keys mismatch")
    for name, values in boot.items():
        if values.shape != (reps,) or not np.all(np.isfinite(values)):
            raise AssertionError(f"invalid bootstrap draws for {name}")
    np.testing.assert_allclose(
        boot["a_minus_b"], boot["a"] - boot["b"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        boot["a_plus_b"], boot["a"] + boot["b"], rtol=0, atol=1e-12
    )
    idx = np.random.default_rng(seed).integers(0, n, size=(reps, n))
    for name, values in components.items():
        explicit = np.asarray(values, dtype=np.float64)[idx].mean(axis=1)
        np.testing.assert_allclose(boot[name], explicit, rtol=0, atol=1e-12)
    paired = _probe._bootstrap_paired(a, b)
    np.testing.assert_allclose(
        percentile_ci(boot["a"]), paired["c5_ci95"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        percentile_ci(boot["b"]), paired["random_ci95"], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        percentile_ci(boot["a_minus_b"]), paired["delta_ci95"], rtol=0, atol=1e-12
    )
    repeat = joint_paired_bootstrap(components, seed=seed, replicates=reps)
    for name in components:
        np.testing.assert_array_equal(boot[name], repeat[name])
    other_seed = joint_paired_bootstrap(components, seed=seed + 1, replicates=reps)
    if np.array_equal(boot["a"], other_seed["a"]):
        raise AssertionError("bootstrap seed did not affect draws")
    return {
        "name": "bootstrap_joint_pairs",
        "passed": True,
        "n_subjects": n,
        "replicates": reps,
        "seed": seed,
        "joint_linear_identities_verified": True,
        "explicit_single_draw_match": True,
        "p0_1_probe_bootstrap_pair_match": True,
        "deterministic_repeat": True,
    }


def _verify_holm() -> dict[str, Any]:
    cases = [
        ([0.01, 0.04, 0.03], [0.03, 0.06, 0.06]),
        ([0.02, 0.02, 0.02], [0.06, 0.06, 0.06]),
        ([0.5, 0.5, 0.5], [1.0, 1.0, 1.0]),
        ([0.0, 0.2, 0.9], [0.0, 0.4, 0.9]),
        ([0.001, 0.01, 0.02], [0.003, 0.02, 0.02]),
    ]
    checked = 0
    for p_values, expected in cases:
        production = _probe._holm_adjust(p_values)
        independent = independent_holm(p_values)
        if any(v is None for v in production + independent):
            raise AssertionError("unexpected undefined Holm value")
        np.testing.assert_allclose(production, expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(independent, expected, rtol=0, atol=1e-15)
        np.testing.assert_allclose(production, independent, rtol=0, atol=1e-15)
        checked += 1
    with_none = _probe._holm_adjust([None, 0.02, 0.03])
    ind_none = independent_holm([None, 0.02, 0.03])
    if with_none[0] is not None or ind_none[0] is not None:
        raise AssertionError("None Holm slot must stay None")
    np.testing.assert_allclose(with_none[1:], [0.04, 0.04], rtol=0, atol=1e-15)
    np.testing.assert_allclose(ind_none[1:], [0.04, 0.04], rtol=0, atol=1e-15)
    rng = np.random.default_rng(1618)
    for _ in range(20):
        ps = [float(x) for x in rng.uniform(0.0, 1.0, size=3)]
        prod = _probe._holm_adjust(ps)
        ind = independent_holm(ps)
        np.testing.assert_allclose(prod, ind, rtol=0, atol=1e-15)
        order = np.argsort(ps)
        adjusted = np.asarray(prod, dtype=np.float64)
        if np.any(adjusted < np.asarray(ps) - 1e-15) or np.any(adjusted > 1.0):
            raise AssertionError("Holm bounds violated")
        if np.any(np.diff(adjusted[order]) < -1e-15):
            raise AssertionError("Holm monotonicity violated")
    return {
        "name": "holm_adjustment",
        "passed": True,
        "fixed_cases": checked,
        "none_slot_handling": True,
        "random_monotonicity_cases": 20,
        "production_vs_independent_match": True,
    }


def _verify_loo_synthetic() -> dict[str, Any]:
    subjects = [1, 3, 5, 7]
    rng = np.random.default_rng(4242)
    tables_inputs = {
        "c5": {},
        "random": {},
        "g": {},
    }
    for cell in CELL_NAMES.values():
        c5 = rng.uniform(0.5, 0.7, size=len(subjects))
        random_values = rng.uniform(0.45, 0.55, size=len(subjects))
        tables_inputs["c5"][cell] = c5
        tables_inputs["random"][cell] = random_values
        tables_inputs["g"][cell] = c5 - random_values
    components: dict[str, np.ndarray] = {}
    for cell in CELL_NAMES.values():
        components[f"c5_{cell}"] = tables_inputs["c5"][cell]
        components[f"random_{cell}"] = tables_inputs["random"][cell]
        components[f"g_{cell}"] = tables_inputs["g"][cell]
    mean_depth = components["g_valid_mean_last"] - components["g_valid_mean_mid"]
    lateralized_depth = components["g_lateralized_last"] - components["g_lateralized_mid"]
    components["mean_depth"] = mean_depth
    components["lateralized_depth"] = lateralized_depth
    components["three_factor"] = lateralized_depth - mean_depth
    full_points = {c: float(components[c].mean()) for c in CONTRAST_ORDER}
    trial_counts = {1: 10, 3: 12, 5: 11, 7: 13}
    rows = compute_loo_rows(
        components,
        subjects,
        trial_counts,
        full_points,
        split_sha="0" * 64,
    )
    if len(rows) != len(subjects) * len(CONTRAST_ORDER):
        raise AssertionError("synthetic LOO row count mismatch")
    if {(r["contrast"], int(r["deleted_subject"])) for r in rows} != {
        (c, s) for c in CONTRAST_ORDER for s in subjects
    }:
        raise AssertionError("synthetic LOO deletion grid mismatch")
    rows_by_deleted: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        deleted = int(row["deleted_subject"])
        keep = [i for i, s in enumerate(subjects) if s != deleted]
        expected_point = float(components[row["contrast"]][keep].mean())
        if not math.isclose(
            float(row["loo_point_estimate"]), expected_point, rel_tol=0.0, abs_tol=1e-12
        ):
            raise AssertionError("synthetic LOO point mismatch")
        if int(row["n_subjects_retained"]) != len(subjects) - 1:
            raise AssertionError("synthetic LOO retained count mismatch")
        if int(row["n_trials_retained"]) != sum(trial_counts.values()) - trial_counts[deleted]:
            raise AssertionError("synthetic LOO retained trials mismatch")
        if int(row["n_sign_flip_patterns"]) != 1 << (len(subjects) - 1):
            raise AssertionError("synthetic LOO signflip pattern count mismatch")
        expected_p = naive_sign_flip_enumeration(components[row["contrast"]][keep])
        if expected_p is None or not math.isclose(
            float(row["sign_flip_p"]), expected_p, rel_tol=0.0, abs_tol=1e-15
        ):
            raise AssertionError("synthetic LOO raw p mismatch")
        rows_by_deleted.setdefault(deleted, []).append(row)
    for deleted, deletion_rows in rows_by_deleted.items():
        if {r["contrast"] for r in deletion_rows} != set(CONTRAST_ORDER):
            raise AssertionError("synthetic LOO missing contrast in deletion")
        raw_ps = [float(r["sign_flip_p"]) for r in deletion_rows]
        independent_adjusted = independent_holm(raw_ps)
        for row, expected_holm in zip(deletion_rows, independent_adjusted):
            if expected_holm is None or not math.isclose(
                float(row["holm_p"]), float(expected_holm), rel_tol=0.0, abs_tol=1e-15
            ):
                raise AssertionError("synthetic LOO Holm mismatch")
    summary = summarize_loo(rows, subjects, full_points)
    for contrast in CONTRAST_ORDER:
        crows = [r for r in rows if r["contrast"] == contrast]
        min_row = min(crows, key=lambda r: float(r["loo_point_estimate"]))
        max_row = max(crows, key=lambda r: float(r["loo_point_estimate"]))
        info = summary["per_contrast"][contrast]
        if int(info["min_loo_point_estimate"]["deleted_subject"]) != int(
            min_row["deleted_subject"]
        ):
            raise AssertionError("synthetic LOO min point summary mismatch")
        if int(info["max_loo_point_estimate"]["deleted_subject"]) != int(
            max_row["deleted_subject"]
        ):
            raise AssertionError("synthetic LOO max point summary mismatch")
        max_abs_shift = max(
            abs(float(r["loo_point_estimate"]) - full_points[contrast]) for r in crows
        )
        if not math.isclose(
            float(info["max_influence"]["abs_point_shift_fraction"]),
            max_abs_shift,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise AssertionError("synthetic LOO max influence mismatch")
    # Zero-effect synthetic LOO check.
    zero_components = {name: np.zeros(len(subjects)) for name in components}
    zero_points = {c: 0.0 for c in CONTRAST_ORDER}
    zero_rows = compute_loo_rows(
        zero_components, subjects, trial_counts, zero_points, split_sha="0" * 64
    )
    for row in zero_rows:
        if row["loo_point_estimate"] != 0.0 or row["sign_flip_p"] != 1.0 or row["holm_p"] != 1.0:
            raise AssertionError("zero-effect LOO inference mismatch")
        if row["ci95_low"] != 0.0 or row["ci95_high"] != 0.0:
            raise AssertionError("zero-effect LOO CI mismatch")
    zero_summary = summarize_loo(zero_rows, subjects, zero_points)
    for contrast in CONTRAST_ORDER:
        if not zero_summary["per_contrast"][contrast]["sign_stability"]["sign_stable"]:
            raise AssertionError("zero-effect LOO sign stability mismatch")
    return {
        "name": "loo_synthetic_all_deletions",
        "passed": True,
        "n_subjects": len(subjects),
        "n_deletions": len(subjects),
        "n_rows": len(rows),
        "zero_effect_loo_checked": True,
        "multinomial_no_removal_choice": True,
    }


def run_synthetic_verify() -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []
    suite = [
        _verify_metrics_independent,
        _verify_aggregation_order,
        _verify_signflip_zero_nsmall,
        _verify_exact_small_n_enumeration,
        _verify_linear_contrast_identities,
        _verify_bootstrap_joint_pairs,
        _verify_holm,
        _verify_loo_synthetic,
    ]
    for check_fn in suite:
        try:
            checks.append(check_fn())
        except Exception as exc:  # noqa: BLE001 - report every synthetic failure
            failures.append(
                {
                    "name": getattr(check_fn, "__name__", str(check_fn)),
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
    status = "passed" if not failures else "failed"
    report = {
        "status": status,
        "mode": "synthetic_only_no_real_data",
        "n_checks": len(checks) + len(failures),
        "n_passed": len(checks),
        "n_failed": len(failures),
        "checks": checks,
        "failures": failures,
    }
    if failures:
        raise AssertionError("synthetic verification failed: " + json.dumps(failures))
    return report


# ---------------------------------------------------------------------------
# Independent real-data reconstruction and readback verification
# ---------------------------------------------------------------------------
def _independent_oof_subject_seed_ba(
    split_ctx: Mapping[str, Any],
) -> dict[tuple[str, str, str, int, int], float]:
    rows = split_ctx["rows"]
    row_by_uid = {str(row["row_uid"]): row for row in rows}
    subjects = set(int(s) for s in split_ctx["subjects"])
    expected_branches = {
        (arm, pool, tap, seed)
        for arm in ALL_ARMS
        for pool in POOLINGS
        for tap in TAPS
        for seed in READOUT_SEEDS
    }
    groups: dict[tuple[str, str, str, int, int], tuple[list[int], list[int]]] = {}
    branch_uids: dict[tuple[str, str, str, int], set[str]] = {}
    n_rows = 0
    with (ROOT / PREDICTIONS_REL).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            n_rows += 1
            arm = raw["arm"]
            pool = raw["pooling"]
            tap = raw["tap"]
            seed = int(raw["readout_seed"])
            subject = int(raw["subject"])
            row_uid = raw["row_uid"]
            label = int(raw["label"])
            prediction = int(raw["prediction"])
            if row_uid not in row_by_uid:
                raise AssertionError("independent check: unknown row_uid")
            split_row = row_by_uid[row_uid]
            if label != int(split_row["label"]) or subject != int(split_row["subject"]):
                raise AssertionError("independent check: split label/subject mismatch")
            if prediction not in (0, 1):
                raise AssertionError("independent check: invalid prediction")
            branch = (arm, pool, tap, seed)
            if branch not in expected_branches:
                raise AssertionError("independent check: unexpected branch")
            branch_uids.setdefault(branch, set()).add(row_uid)
            key = (arm, pool, tap, seed, subject)
            y_true, y_pred = groups.setdefault(key, ([], []))
            y_true.append(label)
            y_pred.append(prediction)
    if n_rows != N_OOF_ROWS:
        raise AssertionError("independent check: OOF row count mismatch")
    if set(branch_uids) != expected_branches:
        raise AssertionError("independent check: branch set mismatch")
    expected_uids = set(row_by_uid)
    for branch, uids in branch_uids.items():
        if len(uids) != N_TRIALS or uids != expected_uids:
            raise AssertionError("independent check: branch does not cover 940 trials")
    expected_keys = {
        (arm, pool, tap, seed, subject)
        for arm in ALL_ARMS
        for pool in POOLINGS
        for tap in TAPS
        for seed in READOUT_SEEDS
        for subject in subjects
    }
    if set(groups) != expected_keys:
        raise AssertionError("independent check: subject/branch group mismatch")
    result: dict[tuple[str, str, str, int, int], float] = {}
    for key, (y_true, y_pred) in groups.items():
        value = float(balanced_accuracy_score(y_true, y_pred))
        if not math.isfinite(value):
            raise AssertionError("independent check: non-finite balanced accuracy")
        result[key] = value
    return result


def _independent_aggregate_tables(
    per_seed_ba: Mapping[tuple[str, str, str, int, int], float],
    subjects: Sequence[int],
) -> dict[str, Any]:
    subject_list = [int(s) for s in subjects]
    c5: dict[str, np.ndarray] = {}
    random: dict[str, np.ndarray] = {}
    g: dict[str, np.ndarray] = {}
    for pool in POOLINGS:
        for tap in TAPS:
            cell = CELL_NAMES[(pool, tap)]
            c5_vals = []
            random_vals = []
            for subject in subject_list:
                c5_mean = sum(
                    per_seed_ba[(PRETRAINED_ARM, pool, tap, seed, subject)]
                    for seed in READOUT_SEEDS
                ) / len(READOUT_SEEDS)
                init_means = [
                    sum(
                        per_seed_ba[(arm, pool, tap, seed, subject)]
                        for seed in READOUT_SEEDS
                    )
                    / len(READOUT_SEEDS)
                    for arm in RANDOM_ARMS
                ]
                random_mean = sum(init_means) / len(init_means)
                c5_vals.append(c5_mean)
                random_vals.append(random_mean)
            c5_arr = np.asarray(c5_vals, dtype=np.float64)
            random_arr = np.asarray(random_vals, dtype=np.float64)
            c5[cell] = c5_arr
            random[cell] = random_arr
            g[cell] = c5_arr - random_arr
    mean_depth = g["valid_mean_last"] - g["valid_mean_mid"]
    lateralized_depth = g["lateralized_last"] - g["lateralized_mid"]
    return {
        "subjects": subject_list,
        "c5": c5,
        "random": random,
        "g": g,
        "contrasts": {
            "mean_depth": mean_depth,
            "lateralized_depth": lateralized_depth,
            "three_factor": lateralized_depth - mean_depth,
        },
    }


def _independent_bootstrap_ci(
    arrays: Mapping[str, np.ndarray],
    seed: int,
    replicates: int,
) -> dict[str, tuple[list[float], np.ndarray]]:
    names = list(arrays)
    lengths = {int(np.asarray(arrays[name]).size) for name in names}
    if len(lengths) != 1:
        raise AssertionError("independent bootstrap length mismatch")
    n = lengths.pop()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(replicates, n))
    result: dict[str, tuple[list[float], np.ndarray]] = {}
    for name in names:
        arr = np.asarray(arrays[name], dtype=np.float64)
        draws = arr[idx].mean(axis=1)
        lo, hi = np.percentile(draws, [100.0 * (1.0 - CONFIDENCE_LEVEL) / 2.0, 100.0 * (1.0 + CONFIDENCE_LEVEL) / 2.0])
        result[name] = ([float(lo), float(hi)], draws)
    return result


def _close(a: Any, b: Any, atol: float = 1e-12) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=atol)


def verify_computed_analysis(
    split_ctx: Mapping[str, Any],
    parsed: Mapping[str, Any],
    tables: Mapping[str, Any],
    components: Mapping[str, np.ndarray],
    component_records: Mapping[str, Any],
    full_contrast_records: Mapping[str, Any],
    loo_rows: Sequence[Mapping[str, Any]],
    loo_summary: Mapping[str, Any],
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    subjects = [int(s) for s in split_ctx["subjects"]]

    independent_ba = _independent_oof_subject_seed_ba(split_ctx)
    if set(independent_ba) != set(parsed["per_seed_ba"]):
        raise AssertionError("independent subject/seed metric key mismatch")
    max_ba_diff = 0.0
    for key, value in independent_ba.items():
        diff = abs(value - float(parsed["per_seed_ba"][key]))
        max_ba_diff = max(max_ba_diff, diff)
        if not math.isclose(value, float(parsed["per_seed_ba"][key]), rel_tol=0.0, abs_tol=1e-12):
            raise AssertionError(f"independent subject BA mismatch for {key}")
    checks.append(
        {
            "name": "independent_subject_seed_balanced_accuracy",
            "passed": True,
            "n_metrics": len(independent_ba),
            "max_abs_diff": max_ba_diff,
            "independent_metric": "sklearn.metrics.balanced_accuracy_score",
        }
    )

    independent_tables = _independent_aggregate_tables(independent_ba, subjects)
    max_table_diff = 0.0
    for group in ("c5", "random", "g"):
        for cell in CELL_NAMES.values():
            a = np.asarray(tables[group][cell], dtype=np.float64)
            b = np.asarray(independent_tables[group][cell], dtype=np.float64)
            max_table_diff = max(max_table_diff, float(np.max(np.abs(a - b))))
            np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    for contrast in CONTRAST_ORDER:
        a = np.asarray(tables["contrasts"][contrast], dtype=np.float64)
        b = np.asarray(independent_tables["contrasts"][contrast], dtype=np.float64)
        max_table_diff = max(max_table_diff, float(np.max(np.abs(a - b))))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
    checks.append(
        {
            "name": "independent_subject_aggregation_and_contrasts",
            "passed": True,
            "max_abs_diff": max_table_diff,
            "aggregation": "readout_mean_then_random_init_mean_then_G_C5_minus_Random",
        }
    )

    full_components_for_boot = {
        "c5_valid_mean_mid": independent_tables["c5"]["valid_mean_mid"],
        "c5_valid_mean_last": independent_tables["c5"]["valid_mean_last"],
        "c5_lateralized_mid": independent_tables["c5"]["lateralized_mid"],
        "c5_lateralized_last": independent_tables["c5"]["lateralized_last"],
        "random_valid_mean_mid": independent_tables["random"]["valid_mean_mid"],
        "random_valid_mean_last": independent_tables["random"]["valid_mean_last"],
        "random_lateralized_mid": independent_tables["random"]["lateralized_mid"],
        "random_lateralized_last": independent_tables["random"]["lateralized_last"],
        "g_valid_mean_mid": independent_tables["g"]["valid_mean_mid"],
        "g_valid_mean_last": independent_tables["g"]["valid_mean_last"],
        "g_lateralized_mid": independent_tables["g"]["lateralized_mid"],
        "g_lateralized_last": independent_tables["g"]["lateralized_last"],
        "mean_depth": independent_tables["contrasts"]["mean_depth"],
        "lateralized_depth": independent_tables["contrasts"]["lateralized_depth"],
        "three_factor": independent_tables["contrasts"]["three_factor"],
    }
    ind_boot = _independent_bootstrap_ci(
        full_components_for_boot, BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES
    )
    # Joint-pair replicate identities for the independent bootstrap.
    np.testing.assert_allclose(
        ind_boot["three_factor"][1],
        ind_boot["lateralized_depth"][1] - ind_boot["mean_depth"][1],
        rtol=0,
        atol=1e-12,
    )
    for cell_name in CELL_NAMES.values():
        np.testing.assert_allclose(
            ind_boot[f"g_{cell_name}"][1],
            ind_boot[f"c5_{cell_name}"][1] - ind_boot[f"random_{cell_name}"][1],
            rtol=0,
            atol=1e-12,
        )
    max_ci_diff = 0.0
    component_checks = 0
    for prefix in ("c5", "random", "g"):
        for cell in CELL_NAMES.values():
            record = component_records[prefix][cell]
            arr = np.asarray(independent_tables[prefix][cell], dtype=np.float64)
            point = float(arr.mean())
            if not _close(point, record["estimate_fraction"]):
                raise AssertionError(f"component point mismatch for {prefix}/{cell}")
            ind_ci = ind_boot[f"{prefix}_{cell}"][0]
            for idx in (0, 1):
                diff = abs(ind_ci[idx] - float(record["ci95_fraction"][idx]))
                max_ci_diff = max(max_ci_diff, diff)
                if not _close(ind_ci[idx], record["ci95_fraction"][idx]):
                    raise AssertionError(f"component bootstrap CI mismatch for {prefix}/{cell}")
            component_checks += 1
    for contrast in CONTRAST_ORDER:
        record = full_contrast_records[contrast]
        point = float(independent_tables["contrasts"][contrast].mean())
        if not _close(point, record["estimate_fraction"]):
            raise AssertionError(f"full point mismatch for {contrast}")
        ind_ci = ind_boot[contrast][0]
        for idx in (0, 1):
            diff = abs(ind_ci[idx] - float(record["ci95_fraction"][idx]))
            max_ci_diff = max(max_ci_diff, diff)
            if not _close(ind_ci[idx], record["ci95_fraction"][idx]):
                raise AssertionError(f"full bootstrap CI mismatch for {contrast}")
    checks.append(
        {
            "name": "independent_joint_bootstrap_and_contrast_identities",
            "passed": True,
            "replicates": BOOTSTRAP_REPLICATES,
            "seed": BOOTSTRAP_SEED,
            "max_abs_ci_diff": max_ci_diff,
            "components_checked": component_checks,
            "joint_replicate_identities_verified": True,
            "unadjusted_confidence_level": CONFIDENCE_LEVEL,
        }
    )

    independent_sf = {
        contrast: independent_exact_sign_flip(independent_tables["contrasts"][contrast])
        for contrast in CONTRAST_ORDER
    }
    independent_holm_full = independent_holm(
        [independent_sf[c]["p_value"] for c in CONTRAST_ORDER]
    )
    max_p_diff = 0.0
    for index, contrast in enumerate(CONTRAST_ORDER):
        record = full_contrast_records[contrast]
        p_ind = independent_sf[contrast]["p_value"]
        p_prod = record["sign_flip"]["p_value"]
        diff = abs(float(p_ind) - float(p_prod))
        max_p_diff = max(max_p_diff, diff)
        if not _close(p_ind, p_prod):
            raise AssertionError(f"full exact sign-flip p mismatch for {contrast}")
        if record["sign_flip"]["n_patterns"] != (1 << len(subjects)):
            raise AssertionError("full sign-flip pattern count mismatch")
        if not _close(independent_holm_full[index], record["holm"]["holm_p"]):
            raise AssertionError(f"full Holm p mismatch for {contrast}")
        if not math.isclose(
            float(record["estimate_pp"]),
            float(record["estimate_fraction"]) * 100.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise AssertionError("pp reporting mismatch")
    checks.append(
        {
            "name": "independent_exact_sign_flip_and_holm_full",
            "passed": True,
            "n_patterns": 1 << len(subjects),
            "max_abs_p_diff": max_p_diff,
            "holm_m": len(CONTRAST_ORDER),
        }
    )

    rows_by_key = {
        (row["contrast"], int(row["deleted_subject"])): row for row in loo_rows
    }
    if len(rows_by_key) != len(loo_rows) or len(loo_rows) != len(CONTRAST_ORDER) * len(subjects):
        raise AssertionError("LOO row grid mismatch")
    loo_max_point_diff = 0.0
    loo_max_ci_diff = 0.0
    loo_max_p_diff = 0.0
    n_trials_total = int(sum(split_ctx["subject_trial_counts"].values()))
    for deleted in subjects:
        keep = [i for i, s in enumerate(subjects) if s != deleted]
        loo_arrays = {
            contrast: np.asarray(independent_tables["contrasts"][contrast], dtype=np.float64)[keep]
            for contrast in CONTRAST_ORDER
        }
        loo_boot = _independent_bootstrap_ci(loo_arrays, BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES)
        loo_sf = {
            contrast: independent_exact_sign_flip(loo_arrays[contrast])
            for contrast in CONTRAST_ORDER
        }
        loo_holm = independent_holm([loo_sf[c]["p_value"] for c in CONTRAST_ORDER])
        for index, contrast in enumerate(CONTRAST_ORDER):
            row = rows_by_key[(contrast, deleted)]
            point_ind = float(loo_arrays[contrast].mean())
            diff = abs(point_ind - float(row["loo_point_estimate"]))
            loo_max_point_diff = max(loo_max_point_diff, diff)
            if diff > 1e-12:
                raise AssertionError("LOO point estimate mismatch")
            ci_ind = loo_boot[contrast][0]
            for ci_idx in (0, 1):
                ci_diff = abs(ci_ind[ci_idx] - float(row[f"ci95_{'low' if ci_idx == 0 else 'high'}"]))
                loo_max_ci_diff = max(loo_max_ci_diff, ci_diff)
                if ci_diff > 1e-12:
                    raise AssertionError("LOO bootstrap CI mismatch")
            p_diff = abs(float(loo_sf[contrast]["p_value"]) - float(row["sign_flip_p"]))
            loo_max_p_diff = max(loo_max_p_diff, p_diff)
            if p_diff > 1e-12:
                raise AssertionError("LOO exact sign-flip p mismatch")
            if not _close(loo_holm[index], row["holm_p"]):
                raise AssertionError("LOO Holm p mismatch")
            if int(row["deleted_subject_trials"]) != int(split_ctx["subject_trial_counts"][deleted]):
                raise AssertionError("LOO deleted trials mismatch")
            if int(row["n_trials_retained"]) != n_trials_total - int(split_ctx["subject_trial_counts"][deleted]):
                raise AssertionError("LOO retained trials mismatch")
            if int(row["n_subjects_retained"]) != len(subjects) - 1:
                raise AssertionError("LOO retained subject count mismatch")
            if int(row["n_sign_flip_patterns"]) != (1 << (len(subjects) - 1)):
                raise AssertionError("LOO sign-flip pattern count mismatch")
            if not _close(row["loo_point_estimate_pp"], float(row["loo_point_estimate"]) * 100.0):
                raise AssertionError("LOO pp mismatch")
            if not _close(row["full_point_estimate"], full_contrast_records[contrast]["estimate_fraction"]):
                raise AssertionError("LOO full point mismatch")
    checks.append(
        {
            "name": "independent_loo_all_21_deletions",
            "passed": True,
            "n_rows": len(loo_rows),
            "n_deletions": len(subjects),
            "n_patterns_per_test": 1 << (len(subjects) - 1),
            "max_abs_point_diff": loo_max_point_diff,
            "max_abs_ci_diff": loo_max_ci_diff,
            "max_abs_sign_flip_p_diff": loo_max_p_diff,
            "descriptive_only": True,
        }
    )

    # Recompute LOO summary ranges independently from deleted rows.
    summary_checks = 0
    for contrast in CONTRAST_ORDER:
        crows = [r for r in loo_rows if r["contrast"] == contrast]
        info = loo_summary["per_contrast"][contrast]
        min_point = min(float(r["loo_point_estimate"]) for r in crows)
        max_point = max(float(r["loo_point_estimate"]) for r in crows)
        min_p = min(float(r["sign_flip_p"]) for r in crows)
        max_p = max(float(r["sign_flip_p"]) for r in crows)
        min_holm = min(float(r["holm_p"]) for r in crows)
        max_holm = max(float(r["holm_p"]) for r in crows)
        for actual, expected in (
            (info["min_loo_point_estimate"]["value_fraction"], min_point),
            (info["max_loo_point_estimate"]["value_fraction"], max_point),
            (info["min_sign_flip_p"]["value"], min_p),
            (info["max_sign_flip_p"]["value"], max_p),
            (info["min_holm_p"]["value"], min_holm),
            (info["max_holm_p"]["value"], max_holm),
        ):
            if not _close(actual, expected):
                raise AssertionError("LOO summary min/max mismatch")
            summary_checks += 1
        max_shift = max(float(r["abs_point_shift_vs_full"]) for r in crows)
        if not _close(info["max_influence"]["abs_point_shift_fraction"], max_shift):
            raise AssertionError("LOO max influence summary mismatch")
        if info["max_influence"]["deleted_subject"] not in {
            int(r["deleted_subject"]) for r in crows
        }:
            raise AssertionError("LOO max influence subject missing")
        full_point = float(full_contrast_records[contrast]["estimate_fraction"])
        full_sign = sign_label(full_point)
        loo_labels = [sign_label(float(r["loo_point_estimate"])) for r in crows]
        counts = {
            "positive": sum(1 for label in loo_labels if label == "positive"),
            "negative": sum(1 for label in loo_labels if label == "negative"),
            "zero": sum(1 for label in loo_labels if label == "zero"),
        }
        stability = info["sign_stability"]
        if stability["full_sign"] != full_sign or stability["loo_sign_counts"] != counts:
            raise AssertionError("LOO sign stability counts mismatch")
        if bool(stability["all_loo_same_sign"]) != (len(set(loo_labels)) == 1):
            raise AssertionError("LOO all_loo_same_sign mismatch")
        if bool(stability["all_loo_match_full_sign"]) != all(
            label == full_sign for label in loo_labels
        ):
            raise AssertionError("LOO all_loo_match_full_sign mismatch")
        if int(stability["n_loo_match_full_sign"]) != sum(
            1 for label in loo_labels if label == full_sign
        ):
            raise AssertionError("LOO n_loo_match_full_sign mismatch")
        for row in crows:
            expected_shift = float(row["loo_point_estimate"]) - float(
                row["full_point_estimate"]
            )
            if not _close(row["point_shift_vs_full"], expected_shift):
                raise AssertionError("LOO point shift mismatch")
            if not _close(
                row["abs_point_shift_vs_full"], abs(expected_shift)
            ):
                raise AssertionError("LOO absolute point shift mismatch")
            if bool(row["holm_significant_alpha_0_05"]) != (
                float(row["holm_p"]) <= ALPHA
            ):
                raise AssertionError("LOO Holm significance flag mismatch")
            if row["sign_flip_method"] != "exact_sign_flip" or not bool(
                row["descriptive_loo"]
            ):
                raise AssertionError("LOO method/descriptive flag mismatch")
    checks.append(
        {
            "name": "loo_summary_ranges_and_sign_stability",
            "passed": True,
            "checks": summary_checks,
            "includes_min_max_points_raw_p_holm": True,
            "descriptive_loo_no_extra_multiplicity": True,
        }
    )
    return {"status": "passed", "checks": checks}


def verify_readback(
    results: Mapping[str, Any],
    interaction_rows: Sequence[Mapping[str, Any]],
    subject_rows: Sequence[Mapping[str, Any]],
    loo_rows: Sequence[Mapping[str, Any]],
    output_hashes: Mapping[str, str],
    results_sha: str,
) -> dict[str, Any]:
    # Strict JSON reload: rejects NaN/Infinity.
    loaded_results = load_json_strict(ROOT / RESULTS_REL)
    if loaded_results != _probe._jsonable(results):
        raise AssertionError("results JSON round-trip mismatch")
    for rel_path, expected_sha in output_hashes.items():
        actual_sha = sha(ROOT / rel_path)
        if actual_sha != expected_sha:
            raise AssertionError(f"output hash mismatch for {rel_path}")
        if loaded_results["provenance"]["outputs"].get(
            {
                INTERACTIONS_CSV_REL: "interactions_csv",
                SUBJECT_INTERACTIONS_CSV_REL: "subject_interactions_csv",
                LOO_CSV_REL: "loo_csv",
            }.get(rel_path, "")
        ) is not None:
            recorded = loaded_results["provenance"]["outputs"][
                {
                    INTERACTIONS_CSV_REL: "interactions_csv",
                    SUBJECT_INTERACTIONS_CSV_REL: "subject_interactions_csv",
                    LOO_CSV_REL: "loo_csv",
                }[rel_path]
            ]
            if recorded["sha256"] != expected_sha or recorded["path"] != rel_path:
                raise AssertionError("results provenance output hash mismatch")
    # CSV readback: exact serialized string equality and finite numeric checks.
    csv_specs = [
        (INTERACTIONS_CSV_REL, INTERACTION_COLUMNS, interaction_rows, 3),
        (SUBJECT_INTERACTIONS_CSV_REL, SUBJECT_COLUMNS, subject_rows, N_SUBJECTS),
        (LOO_CSV_REL, LOO_COLUMNS, loo_rows, len(CONTRAST_ORDER) * N_SUBJECTS),
    ]
    csv_row_checks = 0
    for rel_path, columns, expected_rows, expected_count in csv_specs:
        with (ROOT / rel_path).open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames != list(columns):
                raise AssertionError(f"CSV header mismatch for {rel_path}")
            written_rows = list(reader)
        if len(written_rows) != expected_count or len(expected_rows) != expected_count:
            raise AssertionError(f"CSV row count mismatch for {rel_path}")
        for written, expected in zip(written_rows, expected_rows):
            for column in columns:
                expected_cell = _probe._csv_cell(expected[column])
                if written[column] != str(expected_cell):
                    raise AssertionError(
                        f"CSV cell mismatch for {rel_path} column {column}: "
                        f"{written[column]!r} vs {expected_cell!r}"
                    )
            csv_row_checks += 1
    # Verify results JSON LOO summary agrees with written LOO rows and CSV hashes.
    if loaded_results["provenance"]["inputs"]["split_sha256"] != sha(ROOT / SPLIT_ROWS_REL):
        raise AssertionError("results split hash mismatch")
    if loaded_results["provenance"]["inputs"]["predictions_sha256"] != sha(ROOT / PREDICTIONS_REL):
        raise AssertionError("results predictions hash mismatch")
    with (ROOT / LOO_CSV_REL).open(newline="", encoding="utf-8") as handle:
        saved_loo = list(csv.DictReader(handle))
    subject_ids = [int(s) for s in loaded_results["coverage"]["subject_ids"]]
    if len(saved_loo) != len(subject_ids) * len(CONTRAST_ORDER):
        raise AssertionError("saved LOO grid row count mismatch")
    if {
        (row["contrast"], int(row["deleted_subject"])) for row in saved_loo
    } != {
        (contrast, subject) for contrast in CONTRAST_ORDER for subject in subject_ids
    }:
        raise AssertionError("saved LOO grid does not cover all 21x3 deletions")
    for contrast in CONTRAST_ORDER:
        crows = [row for row in saved_loo if row["contrast"] == contrast]
        if len(crows) != len(subject_ids):
            raise AssertionError("saved LOO contrast row count mismatch")
        saved_points = [float(row["loo_point_estimate"]) for row in crows]
        saved_raw_p = [float(row["sign_flip_p"]) for row in crows]
        saved_holm = [float(row["holm_p"]) for row in crows]
        saved_abs_shift = [float(row["abs_point_shift_vs_full"]) for row in crows]
        info = loaded_results["loo"]["per_contrast"][contrast]
        for actual, expected in (
            (float(info["min_loo_point_estimate"]["value_fraction"]), min(saved_points)),
            (float(info["max_loo_point_estimate"]["value_fraction"]), max(saved_points)),
            (float(info["min_sign_flip_p"]["value"]), min(saved_raw_p)),
            (float(info["max_sign_flip_p"]["value"]), max(saved_raw_p)),
            (float(info["min_holm_p"]["value"]), min(saved_holm)),
            (float(info["max_holm_p"]["value"]), max(saved_holm)),
            (float(info["max_influence"]["abs_point_shift_fraction"]), max(saved_abs_shift)),
        ):
            if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=1e-12):
                raise AssertionError("saved LOO summary mismatch against results JSON")
        for row in crows:
            if int(row["n_subjects_retained"]) != len(subject_ids) - 1:
                raise AssertionError("saved LOO retained subject count mismatch")
            if int(row["n_sign_flip_patterns"]) != 1 << (len(subject_ids) - 1):
                raise AssertionError("saved LOO sign-flip pattern count mismatch")
            if row["sign_flip_method"] != "exact_sign_flip":
                raise AssertionError("saved LOO sign-flip method mismatch")
            if not math.isfinite(float(row["ci95_low"])) or not math.isfinite(
                float(row["ci95_high"])
            ):
                raise AssertionError("saved LOO CI is not finite")
            if float(row["ci95_low"]) > float(row["ci95_high"]):
                raise AssertionError("saved LOO CI ordering mismatch")
    return {
        "status": "passed",
        "name": "outputs_readback_and_provenance",
        "passed": True,
        "csv_rows_checked": csv_row_checks,
        "results_sha256": results_sha,
        "output_sha256": dict(output_hashes),
        "results_json_strict_reload": True,
    }


# ---------------------------------------------------------------------------
# Full analysis orchestration
# ---------------------------------------------------------------------------
def run_full_analysis() -> dict[str, Any]:
    split_ctx = load_split_context()
    parsed = load_oof(split_ctx)
    subjects = [int(s) for s in split_ctx["subjects"]]
    tables = aggregate_subject_tables(parsed["per_seed_ba"], subjects)
    components = build_component_arrays(tables)
    full_boot = joint_paired_bootstrap(
        components,
        seed=BOOTSTRAP_SEED,
        replicates=BOOTSTRAP_REPLICATES,
    )
    full_info = build_full_contrast_records(
        subjects, components, full_boot, n_trials=len(split_ctx["rows"])
    )
    full_points = full_info["points"]
    loo_rows = compute_loo_rows(
        components,
        subjects,
        split_ctx["subject_trial_counts"],
        full_points,
        split_ctx["split_sha256"],
    )
    loo_summary = summarize_loo(loo_rows, subjects, full_points)
    component_records = build_component_records(subjects, components, full_boot)
    interaction_rows = build_interaction_rows(
        full_info["contrasts"], components, split_ctx["split_sha256"]
    )
    subject_rows = build_subject_rows(
        split_ctx, parsed["per_seed_ba"], tables
    )

    synthetic_report = run_synthetic_verify()
    computed_verification = verify_computed_analysis(
        split_ctx,
        parsed,
        tables,
        components,
        component_records,
        full_info["contrasts"],
        loo_rows,
        loo_summary,
    )

    generated_at = now()
    results: dict[str, Any] = {
        "protocol_version": PROTOCOL_VERSION,
        "run_id": RUN_ID,
        "priority": PRIORITY,
        "tier": TIER,
        "task": "p0_1b_normalization_depth_interactions",
        "comparison": "G_contrasts_2x2_normalization_depth",
        "status": "measured_development_exploratory",
        "metric_record_status": "measured",
        "schema_status": "exploratory_extension",
        "scope": "legacy_subject_grouped_development_exploratory",
        "result_scope_note": (
            "Exploratory normalization x depth decomposition on legacy grouped-CV "
            "development OOF predictions; not the locked subject-disjoint test; "
            "no causal claims."
        ),
        "split_name": SPLIT_NAME,
        "split_sha256": split_ctx["split_sha256"],
        "rows_manifest_sha256": split_ctx["split_sha256"],
        "rows_manifest_sha_method": "file_sha256",
        "dataset_id": DATASET_ID,
        "dataset_ids": split_ctx["dataset_ids"],
        "arms": list(ALL_ARMS),
        "pretrained_arm": PRETRAINED_ARM,
        "random_arms": list(RANDOM_ARMS),
        "readout_seeds": list(READOUT_SEEDS),
        "random_init_seeds": list(RANDOM_INIT_SEEDS),
        "poolings": list(POOLINGS),
        "taps": list(TAPS),
        "primary_metric": "subject_macro_balanced_accuracy",
        "contrast_order": list(CONTRAST_ORDER),
        "pretraining_runs": PRETRAINING_RUNS,
        "inference_unit": "subject",
        "folds_not_independent": True,
        "folds_note": (
            "Five subject-grouped out-of-fold folds share training subjects and "
            "are not independent replicates; all inference treats subjects as the "
            "independent unit."
        ),
        "locked_test_evaluated": False,
        "overlap_status": "unresolved",
        "alpha": ALPHA,
        "bootstrap": {
            "seed": BOOTSTRAP_SEED,
            "replicates": BOOTSTRAP_REPLICATES,
            "chunk_size": BOOTSTRAP_CHUNK_SIZE,
            "confidence_level": CONFIDENCE_LEVEL,
            "method": "percentile",
            "unit": "subject",
            "joint_paired_across_all_components": True,
            "intervals_unadjusted": True,
        },
        "sign_flip": {
            "method": "exact_sign_flip",
            "alternative": "two_sided",
            "statistic": "mean_paired_difference",
            "n_subjects": len(subjects),
            "n_patterns": int(1 << len(subjects)),
            "subject_exchangeability_assumption": (
                "Exact paired sign-flip assumes subject-level differences are "
                "exchangeable and sign-symmetric under the null."
            ),
        },
        "holm": {
            "family": HOLM_FAMILY,
            "m": len(CONTRAST_ORDER),
            "applicable_contrasts": list(CONTRAST_ORDER),
        },
        "aggregation": {
            "per_subject_metric": "balanced_accuracy",
            "per_seed": (
                "per-subject BA computed from recorded label/prediction trial rows "
                "for each arm/pooling/tap/readout seed; probabilities are never "
                "pooled before BA"
            ),
            "c5": (
                "per-subject mean over readout seeds 42/43/44, then equal-weight "
                "mean over subjects"
            ),
            "random": (
                "per-subject mean over readout seeds 42/43/44 within each R0 init "
                "seed, then mean over init seeds 42/43/44, then equal-weight mean "
                "over subjects"
            ),
            "G": "per-subject C5 BA minus per-subject Random BA; equal-weight across subjects",
            "subject_weighting": "equal; subject is the inference unit",
            "contrasts": {
                contrast: CONTRAST_DEFINITIONS[contrast]["expanded_formula"]
                for contrast in CONTRAST_ORDER
            },
        },
        "coverage": {
            "n_oof_rows": int(parsed["n_oof_rows"]),
            "n_branches": int(parsed["n_branches"]),
            "n_trials": len(split_ctx["rows"]),
            "n_unique_row_uids": len(split_ctx["row_by_uid"]),
            "n_subjects": len(subjects),
            "n_recordings": len(split_ctx["recordings"]),
            "n_folds": N_FOLDS,
            "subject_ids": subjects,
            "subject_trial_counts": {
                str(subject): int(count)
                for subject, count in split_ctx["subject_trial_counts"].items()
            },
            "subject_label_counts": {
                str(subject): dict(counts)
                for subject, counts in split_ctx["subject_label_counts"].items()
            },
            "label_counts": dict(split_ctx["label_counts"]),
            "every_branch_covers_all_940_trials": True,
            "prerequisite_checks": [
                "45120 OOF rows = 48 branches x 940 trials",
                "each branch covers 940 unique row_uid/row_index once",
                "labels/subjects/hashes agree with splits/p0_1_rows.json",
                "all 21 subjects have defined per-branch BA",
            ],
        },
        "components": component_records,
        "contrasts": full_info["contrasts"],
        "loo": loo_summary,
        "provenance": {
            "inputs": {
                "splits_rows_path": SPLIT_ROWS_REL,
                "splits_rows_sha256": split_ctx["split_sha256"],
                "splits_folds_path": SPLIT_FOLDS_REL,
                "splits_folds_sha256": split_ctx["folds_sha256"],
                "splits_coverage_path": SPLIT_COVERAGE_REL,
                "splits_coverage_sha256": split_ctx["coverage_sha256"],
                "predictions_path": PREDICTIONS_REL,
                "predictions_sha256": parsed["predictions_sha256"],
                "split_sha256": split_ctx["split_sha256"],
                "rows_manifest_sha256": split_ctx["split_sha256"],
                "rows_manifest_sha_method": "file_sha256",
            },
            "outputs": {},
            "generated_at": generated_at,
            "script": Path(__file__).name,
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
        },
        "verification": {
            "status": "pending_readback",
            "diagnostics_path": VALIDATION_REL,
            "synthetic_verification": {
                "status": synthetic_report["status"],
                "n_checks": synthetic_report["n_checks"],
                "n_passed": synthetic_report["n_passed"],
            },
            "independent_real_reconstruction": {
                "status": computed_verification["status"],
                "n_checks": len(computed_verification["checks"]),
            },
        },
        "inference_note": INFERENCE_NOTE,
        "caveats": [
            "subject exchangeability/sign symmetry assumed by sign-flip p-values",
            "cross-fitted OOF predictions share training subjects; folds are not independent",
            "legacy development split has unresolved recording overlap",
            "inference is conditional on one pretraining run and no causal claims",
            "bootstrap 95% CIs are unadjusted; Holm3 corrects only the three contrasts",
            "LOO p/Holm values are descriptive sensitivity summaries with no extra multiplicity inference",
        ],
    }

    # Write CSVs, hash them, then attach provenance and write results JSON.
    write_csv_atomic(ROOT / INTERACTIONS_CSV_REL, INTERACTION_COLUMNS, interaction_rows)
    write_csv_atomic(
        ROOT / SUBJECT_INTERACTIONS_CSV_REL, SUBJECT_COLUMNS, subject_rows
    )
    write_csv_atomic(ROOT / LOO_CSV_REL, LOO_COLUMNS, loo_rows)
    output_hashes = {
        INTERACTIONS_CSV_REL: sha(ROOT / INTERACTIONS_CSV_REL),
        SUBJECT_INTERACTIONS_CSV_REL: sha(ROOT / SUBJECT_INTERACTIONS_CSV_REL),
        LOO_CSV_REL: sha(ROOT / LOO_CSV_REL),
    }
    results["provenance"]["outputs"] = {
        "interactions_csv": {
            "path": INTERACTIONS_CSV_REL,
            "sha256": output_hashes[INTERACTIONS_CSV_REL],
        },
        "subject_interactions_csv": {
            "path": SUBJECT_INTERACTIONS_CSV_REL,
            "sha256": output_hashes[SUBJECT_INTERACTIONS_CSV_REL],
        },
        "loo_csv": {
            "path": LOO_CSV_REL,
            "sha256": output_hashes[LOO_CSV_REL],
        },
    }
    write_json_atomic(ROOT / RESULTS_REL, results)
    provisional_results_sha = sha(ROOT / RESULTS_REL)
    readback_provisional = verify_readback(
        results,
        interaction_rows,
        subject_rows,
        loo_rows,
        output_hashes,
        provisional_results_sha,
    )
    results["verification"]["status"] = "passed"
    results["verification"]["readback"] = {
        "status": readback_provisional["status"],
        "csv_rows_checked": readback_provisional["csv_rows_checked"],
    }
    # Persist the final verification status; final results sha is recorded in
    # diagnostics/p0_1b_validation.json (not self-referentially).
    write_json_atomic(ROOT / RESULTS_REL, results)
    results_sha = sha(ROOT / RESULTS_REL)
    readback_verification = verify_readback(
        results,
        interaction_rows,
        subject_rows,
        loo_rows,
        output_hashes,
        results_sha,
    )

    validation_report: dict[str, Any] = {
        "status": "passed",
        "run_id": RUN_ID,
        "generated_at": now(),
        "mode": "full_analysis_and_independent_reconstruction",
        "split_name": SPLIT_NAME,
        "split_sha256": split_ctx["split_sha256"],
        "coverage": {
            "n_oof_rows": int(parsed["n_oof_rows"]),
            "n_branches": int(parsed["n_branches"]),
            "n_trials": len(split_ctx["rows"]),
            "n_subjects": len(subjects),
            "n_recordings": len(split_ctx["recordings"]),
            "n_contrasts": len(CONTRAST_ORDER),
            "n_loo_rows": len(loo_rows),
        },
        "input_sha256": {
            "splits_rows": split_ctx["split_sha256"],
            "splits_folds": split_ctx["folds_sha256"],
            "splits_coverage": split_ctx["coverage_sha256"],
            "predictions": parsed["predictions_sha256"],
        },
        "synthetic_verify": synthetic_report,
        "independent_real_reconstruction": computed_verification,
        "readback_verification": readback_verification,
        "output_sha256": {
            INTERACTIONS_CSV_REL: output_hashes[INTERACTIONS_CSV_REL],
            SUBJECT_INTERACTIONS_CSV_REL: output_hashes[SUBJECT_INTERACTIONS_CSV_REL],
            LOO_CSV_REL: output_hashes[LOO_CSV_REL],
            RESULTS_REL: results_sha,
        },
        "numeric_outputs_finite": True,
        "json_written_with_allow_nan_false": True,
        "inference_note": INFERENCE_NOTE,
    }
    write_json_atomic(ROOT / VALIDATION_REL, validation_report)
    return {
        "status": "passed",
        "outputs": {
            "results": RESULTS_REL,
            "interactions_csv": INTERACTIONS_CSV_REL,
            "subject_interactions_csv": SUBJECT_INTERACTIONS_CSV_REL,
            "loo_csv": LOO_CSV_REL,
            "validation": VALIDATION_REL,
        },
        "results_sha256": results_sha,
        "n_checks": len(computed_verification["checks"]) + len(synthetic_report["checks"]),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify",
        action="store_true",
        help=(
            "Run the synthetic-only verification suite (zero/small-n effects, "
            "linear contrast identities, joint bootstrap, independent metrics, "
            "exact small-n sign enumeration, Holm); reads no real OOF and writes "
            "no real outputs."
        ),
    )
    args = parser.parse_args(argv)
    if args.verify:
        try:
            report = run_synthetic_verify()
        except AssertionError as exc:
            print(
                json.dumps(
                    {"status": "failed", "error": str(exc)},
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
            )
            raise SystemExit(1) from exc
        print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
        return
    summary = run_full_analysis()
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

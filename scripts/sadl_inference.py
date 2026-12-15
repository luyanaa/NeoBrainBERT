#!/usr/bin/env python3
"""Subject-paired inference for SADL capacity / frozen-probe associations.

``analyze`` consumes the per-subject payload written by
``scripts/sadl_s1_cap_probe.py`` and returns a strictly JSON-serializable
dictionary (no NaN/Infinity; unavailable statistics are ``None``).

Primary hypotheses (two-sided Spearman, one Holm family per arm and one for
the paired A7-A11 deltas):

1. MI mid ``cap_exc_last`` vs MI mid probe balanced accuracy.
2. MI mid ``cap_energy_temporal`` vs MI mid probe balanced accuracy.
3. MI mid ``cap_energy_spatial`` vs MI mid probe balanced accuracy.
4. EC/EO (``rest``) last ``cap_exc_temporal`` vs EC/EO last probe BA.
5. MI ``transmission_mid_to_last`` vs MI (last - mid) probe BA.

Every other capacity/probe pairing (including depth transmission against each
readout and against the probe delta) is reported as exploratory; its p-values
are unadjusted and carry no inferential claim.  The overlapping-OOF caveat
below is part of the output contract.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

READOUTS = ("mid", "last")
DATASETS = ("mi", "rest")
CAPACITY_METRICS = (
    "cap_exc_last",
    "cap_energy_temporal",
    "cap_energy_spatial",
    "cap_exc_temporal",
    "cap_exc_spatial",
    "cap_exc_temporal_relative",
    "cap_pooled",
    "cap_lateralized",
    "cap_lr_difference",
    "cap_pool_transmission",
)
TRANSMISSION_METRIC = "transmission_mid_to_last"
ALPHA = 0.05

PRIMARY_HYPOTHESES = (
    {
        "id": "mi_mid_cap_exc_last",
        "dataset": "mi",
        "metric": "cap_exc_last",
        "metric_source": "mid",
        "probe_source": "mid",
        "description": "MI mid excitation (global) vs MI mid out-of-fold probe BA.",
    },
    {
        "id": "mi_mid_cap_energy_temporal",
        "dataset": "mi",
        "metric": "cap_energy_temporal",
        "metric_source": "mid",
        "probe_source": "mid",
        "description": "MI mid temporal energy fraction vs MI mid probe BA.",
    },
    {
        "id": "mi_mid_cap_energy_spatial",
        "dataset": "mi",
        "metric": "cap_energy_spatial",
        "metric_source": "mid",
        "probe_source": "mid",
        "description": "MI mid spatial energy fraction vs MI mid probe BA.",
    },
    {
        "id": "rest_last_cap_exc_temporal",
        "dataset": "rest",
        "metric": "cap_exc_temporal",
        "metric_source": "last",
        "probe_source": "last",
        "description": "EC/EO last temporal excitation vs EC/EO last probe BA.",
    },
    {
        "id": "mi_transmission_mid_to_last",
        "dataset": "mi",
        "metric": TRANSMISSION_METRIC,
        "metric_source": "mid_to_last",
        "probe_source": "last_minus_mid",
        "description": (
            "MI mid->last transmission vs the MI gain from mid to last probe BA."
        ),
    },
)

OVERLAPPING_OOF_CAVEAT = (
    "Overlapping OOF estimates: the out-of-fold, subject-grouped probe "
    "estimates overlap because the same probe epochs and folds are reused "
    "across readouts and arms, and capacity is measured on those same probe "
    "epochs. Subject bootstrap confidence intervals, permutation p-values and "
    "leave-one-out ranges therefore describe associations among reused OOF "
    "estimates; they are not confirmatory and do not account for fold/epoch "
    "sharing."
)

EXPLORATORY_CAVEAT = (
    "Exploratory correlations are reported without multiplicity correction "
    "and without significance flags. Their p-values are descriptive only."
)


# ---------------------------------------------------------------------------
# Small parsing helpers
# ---------------------------------------------------------------------------


def _finite(value: Any) -> float | None:
    """A finite float, or ``None`` for missing / non-finite / non-numeric."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        out = float(value)
        if math.isfinite(out):
            return out
    return None


def _subject_id(key: Any, context: str) -> int:
    if isinstance(key, bool):
        raise ValueError(f"{context}: boolean subject keys are not valid")
    if isinstance(key, (int, np.integer)):
        return int(key)
    if isinstance(key, str):
        try:
            return int(key.strip())
        except ValueError:
            pass
    raise ValueError(f"{context}: subject keys must be integers, got {key!r}")


def _count(value: Any, context: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{context}: trial counts must be integers, got {value!r}")
    out = int(value)
    if out < 0:
        raise ValueError(f"{context}: trial counts must be non-negative")
    return out


def _trial_counts(row: Mapping[str, Any], context: str) -> tuple[int, int] | None:
    raw = row.get("trial_counts")
    if raw is None:
        return None
    if isinstance(raw, Mapping) and not raw:
        return None
    if not isinstance(raw, Mapping) or "n0" not in raw or "n1" not in raw:
        raise ValueError(f"{context}: trial_counts must contain n0 and n1")
    return _count(raw["n0"], context), _count(raw["n1"], context)


def _records(
    dataset_payload: Mapping[str, Any] | None,
    arm: str,
    dataset: str,
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Normalize one arm/dataset's per-subject rows and record count checks."""
    issues: dict[str, Any] = {
        "single_class_subjects": [],
        "empty_trial_subjects": [],
        "probe_present_single_class": [],
        "probe_missing_two_class": [],
        "missing_trial_counts": [],
    }
    records: dict[int, dict[str, Any]] = {}
    if dataset_payload is None:
        return records, issues
    if not isinstance(dataset_payload, Mapping):
        raise ValueError(f"{arm}/{dataset}: dataset payload must be a mapping")
    rows = dataset_payload.get("per_subject")
    if rows is None:
        rows = {}
    if not isinstance(rows, Mapping):
        raise ValueError(f"{arm}/{dataset}: per_subject must be a mapping")

    for key, row in rows.items():
        subject = _subject_id(key, f"{arm}/{dataset}")
        if subject in records:
            raise ValueError(f"{arm}/{dataset}: duplicate subject {subject}")
        if not isinstance(row, Mapping):
            raise ValueError(f"{arm}/{dataset}/{subject}: row must be a mapping")
        counts = _trial_counts(row, f"{arm}/{dataset}/{subject}")

        probe_raw = row.get("probe_ba")
        if probe_raw is None:
            probe_raw = {}
        if not isinstance(probe_raw, Mapping):
            raise ValueError(f"{arm}/{dataset}/{subject}: probe_ba must be a mapping")
        probe = {readout: _finite(probe_raw.get(readout)) for readout in READOUTS}
        for readout, value in probe.items():
            if value is not None and not 0.0 <= value <= 1.0:
                raise ValueError(
                    f"{arm}/{dataset}/{subject}: probe_ba[{readout!r}] "
                    f"outside [0, 1]: {value}"
                )

        if counts is None:
            issues["missing_trial_counts"].append(subject)
        else:
            n0, n1 = counts
            if n0 == 0 or n1 == 0:
                issues["single_class_subjects"].append(subject)
                if n0 + n1 == 0:
                    issues["empty_trial_subjects"].append(subject)
                for readout, value in probe.items():
                    if value is not None:
                        issues["probe_present_single_class"].append(subject)
                        probe[readout] = None
            else:
                for readout, value in probe.items():
                    if value is None:
                        issues["probe_missing_two_class"].append(subject)

        capacity_raw = row.get("capacity")
        if capacity_raw is None:
            capacity_raw = {}
        if not isinstance(capacity_raw, Mapping):
            raise ValueError(f"{arm}/{dataset}/{subject}: capacity must be a mapping")
        capacity: dict[str, dict[str, float | None]] = {r: {} for r in READOUTS}
        for readout in READOUTS:
            metrics = capacity_raw.get(readout)
            if metrics is None:
                metrics = {}
            if not isinstance(metrics, Mapping):
                raise ValueError(
                    f"{arm}/{dataset}/{subject}: capacity[{readout!r}] "
                    "must be a mapping"
                )
            for metric in CAPACITY_METRICS:
                capacity[readout][metric] = _finite(metrics.get(metric))

        records[subject] = {
            "probe": probe,
            "capacity": capacity,
            "transmission": _finite(capacity_raw.get(TRANSMISSION_METRIC)),
            "counts": counts,
        }

    for name, values in issues.items():
        if isinstance(values, list):
            issues[name] = sorted(set(values))
    return records, issues


def _metric_value(record: Mapping[str, Any], metric: str, source: str) -> float | None:
    if source == "mid_to_last":
        if metric != TRANSMISSION_METRIC:
            raise ValueError(f"unknown depth metric {metric!r}")
        return record["transmission"]
    if source not in READOUTS:
        raise ValueError(f"unknown metric source {source!r}")
    return record["capacity"][source].get(metric)


def _probe_value(record: Mapping[str, Any], source: str) -> float | None:
    if source == "last_minus_mid":
        mid = record["probe"]["mid"]
        last = record["probe"]["last"]
        if mid is None or last is None:
            return None
        return last - mid
    if source not in READOUTS:
        raise ValueError(f"unknown probe source {source!r}")
    return record["probe"][source]


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------


def _rng(seed: int, *parts: str) -> np.random.Generator:
    """Deterministic, order-independent RNG for one test."""
    text = "|".join((str(int(seed)),) + tuple(parts))
    digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return np.random.default_rng([int(seed), int.from_bytes(digest, "big")])


def _rank_rows(values: np.ndarray) -> np.ndarray:
    """Average ranks along axis 1 (the tie convention of Spearman)."""
    from scipy.stats import rankdata

    return rankdata(values, method="average", axis=1)


def _rank_correlation(ranks_x: np.ndarray, ranks_y: np.ndarray) -> np.ndarray:
    """Pearson correlation of rank rows, rowwise; NaN when degenerate."""
    x = np.asarray(ranks_x, dtype=float)
    y = np.asarray(ranks_y, dtype=float)
    x = x - x.mean(axis=1, keepdims=True)
    y = y - y.mean(axis=1, keepdims=True)
    denominator = np.sqrt((x * x).sum(axis=1) * (y * y).sum(axis=1))
    out = np.full(x.shape[0], np.nan)
    good = denominator > 0.0
    out[good] = (x[good] * y[good]).sum(axis=1) / denominator[good]
    out[good] = np.clip(out[good], -1.0, 1.0)
    return out


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    ranks = _rank_rows(np.vstack([np.asarray(x, float), np.asarray(y, float)]))
    value = float(_rank_correlation(ranks[:1], ranks[1:])[0])
    return value


def _bootstrap_ci(
    x: np.ndarray,
    y: np.ndarray,
    *,
    seed: int,
    resamples: int,
    tag: str,
) -> list[float] | None:
    n = int(x.size)
    rng = _rng(seed, tag, "bootstrap")
    indices = rng.integers(0, n, size=(resamples, n))
    values = _rank_correlation(_rank_rows(x[indices]), _rank_rows(y[indices]))
    values = values[np.isfinite(values)]
    if values.size < 2:
        return None
    low, high = np.percentile(values, [2.5, 97.5])
    return [float(low), float(high)]


def _permutation_p(
    ranks_x: np.ndarray,
    ranks_y: np.ndarray,
    observed: float,
    *,
    seed: int,
    resamples: int,
    tag: str,
) -> float:
    """Two-sided subject permutation p for a Spearman coefficient."""
    n = int(ranks_x.size)
    rng = _rng(seed, tag, "permutation")
    permutations = rng.permuted(
        np.broadcast_to(np.arange(n), (resamples, n)), axis=1
    )
    permuted = _rank_correlation(
        ranks_x[permutations], np.broadcast_to(ranks_y, (resamples, n))
    )
    permuted = permuted[np.isfinite(permuted)]
    exceed = int(np.count_nonzero(np.abs(permuted) >= abs(observed)))
    return float((1 + exceed) / (resamples + 1))


def _leave_one_out(
    subjects: Sequence[int],
    x: np.ndarray,
    y: np.ndarray,
    observed: float,
) -> dict[str, Any] | None:
    n = int(x.size)
    if n < 4:
        return None
    values: list[tuple[int, float]] = []
    undefined = 0
    for index in range(n):
        mask = np.ones(n, dtype=bool)
        mask[index] = False
        x_sub = x[mask]
        y_sub = y[mask]
        if np.unique(x_sub).size < 2 or np.unique(y_sub).size < 2:
            undefined += 1
            continue
        values.append((int(subjects[index]), _spearman(x_sub, y_sub)))
    if not values:
        return None
    rhos = np.asarray([value for _, value in values], dtype=float)
    deltas = np.abs(rhos - observed)
    worst = int(np.argmax(deltas))
    sign_stable: bool | None
    if undefined or observed == 0.0:
        sign_stable = None
    else:
        sign_stable = bool(np.all(np.sign(rhos) == math.copysign(1.0, observed)))
    return {
        "n_evaluated": len(values),
        "n_undefined": undefined,
        "complete": undefined == 0,
        "rho_min": float(rhos.min()),
        "rho_max": float(rhos.max()),
        "rho_span": float(rhos.max() - rhos.min()),
        "sign_stable": sign_stable,
        "worst_subject": values[worst][0],
        "worst_rho": float(values[worst][1]),
        "max_abs_change": float(deltas[worst]),
    }


def _correlation(
    subjects: Sequence[int],
    x: Sequence[float | None],
    y: Sequence[float | None],
    *,
    seed: int,
    resamples: int,
    tag: str,
) -> dict[str, Any]:
    """Spearman + subject bootstrap + permutation + LOOCV with null guards."""
    x_arr = np.asarray(
        [np.nan if value is None else float(value) for value in x], dtype=float
    )
    y_arr = np.asarray(
        [np.nan if value is None else float(value) for value in y], dtype=float
    )
    finite_x = np.isfinite(x_arr)
    finite_y = np.isfinite(y_arr)
    keep = finite_x & finite_y
    n_metric = int(finite_x.sum())
    n_probe = int(finite_y.sum())
    n = int(keep.sum())
    out: dict[str, Any] = {
        "status": "ok",
        "n_metric": n_metric,
        "n_probe": n_probe,
        "n": n,
        "n_dropped": int(x_arr.size - n),
        "rho": None,
        "p_perm": None,
        "ci95": None,
        "ci95_method": "subject_bootstrap_percentile",
        "loo": None,
    }
    if n_metric == 0 or n_probe == 0:
        out["status"] = "unavailable"
        return out
    if n < 3:
        out["status"] = "insufficient_n"
        return out
    x_keep = x_arr[keep]
    y_keep = y_arr[keep]
    constant = []
    if np.unique(x_keep).size < 2:
        constant.append("metric")
    if np.unique(y_keep).size < 2:
        constant.append("probe")
    if constant:
        out["status"] = "constant"
        out["constant"] = constant
        return out

    ranks = _rank_rows(np.vstack([x_keep, y_keep]))
    ranks_x, ranks_y = ranks[0], ranks[1]
    observed = float(_rank_correlation(ranks_x[None, :], ranks_y[None, :])[0])
    out["rho"] = observed
    out["p_perm"] = _permutation_p(
        ranks_x, ranks_y, observed, seed=seed, resamples=resamples, tag=tag
    )
    out["ci95"] = _bootstrap_ci(
        x_keep, y_keep, seed=seed, resamples=resamples, tag=tag
    )
    kept_subjects = [int(subject) for subject, flag in zip(subjects, keep) if flag]
    out["loo"] = _leave_one_out(kept_subjects, x_keep, y_keep, observed)
    return out


def _holm_adjust(p_values: Sequence[float | None]) -> list[float | None]:
    """Keep the predeclared family size even when a metric is untestable."""
    finite = [
        (index, float(value))
        for index, value in enumerate(p_values)
        if value is not None and math.isfinite(float(value))
    ]
    adjusted: list[float | None] = [None] * len(p_values)
    if not finite:
        return adjusted
    finite.sort(key=lambda item: item[1])
    family = len(p_values)
    running = 0.0
    for position, (index, value) in enumerate(finite):
        candidate = min(1.0, (family - position) * value)
        running = max(running, candidate)
        adjusted[index] = float(running)
    return adjusted


def _apply_holm(results: list[dict[str, Any]], *, scope: str) -> dict[str, Any]:
    adjusted = _holm_adjust([result.get("p_perm") for result in results])
    for result, value in zip(results, adjusted):
        result["p_holm"] = value
        result["significant_holm"] = bool(value is not None and value <= ALPHA)
    return {
        "method": "holm-bonferroni",
        "scope": scope,
        "alpha": ALPHA,
        "n_hypotheses": len(results),
        "n_testable": sum(value is not None for value in adjusted),
    }


def _describe_deltas(
    values: Sequence[float],
    *,
    seed: int,
    resamples: int,
    tag: str,
) -> dict[str, Any]:
    """Descriptive paired delta mean with bootstrap CI and sign-flip p."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = int(arr.size)
    out: dict[str, Any] = {
        "status": "ok",
        "n": n,
        "mean": None,
        "ci95": None,
        "ci95_method": "subject_bootstrap_percentile",
        "p_signflip": None,
        "test": "sign_flip_mean",
        "alternative": "two_sided",
        "inference": "descriptive_only",
    }
    if n < 3:
        out["status"] = "insufficient_n"
        return out
    mean = float(arr.mean())
    out["mean"] = mean
    if np.unique(arr).size < 2:
        out["status"] = "constant"
        return out

    rng = _rng(seed, tag, "delta_bootstrap")
    indices = rng.integers(0, n, size=(resamples, n))
    means = arr[indices].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    out["ci95"] = [float(low), float(high)]

    rng = _rng(seed, tag, "delta_signflip")
    signs = rng.integers(0, 2, size=(resamples, n)) * 2.0 - 1.0
    permuted = (signs * arr).mean(axis=1)
    exceed = int(np.count_nonzero(np.abs(permuted) >= abs(mean)))
    out["p_signflip"] = float((1 + exceed) / (resamples + 1))
    return out


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------


def _same_config(left: Mapping[str, str], right: Mapping[str, str]) -> bool:
    return (
        left["metric"] == right["metric"]
        and left["metric_source"] == right["metric_source"]
        and left["probe_source"] == right["probe_source"]
    )


def _exploratory_configs(dataset: str) -> list[dict[str, str]]:
    configs: list[dict[str, str]] = []
    for readout in READOUTS:
        for metric in CAPACITY_METRICS:
            configs.append(
                {
                    "dataset": dataset,
                    "metric": metric,
                    "metric_source": readout,
                    "probe_source": readout,
                    "matching": "same_readout",
                }
            )
        configs.append(
            {
                "dataset": dataset,
                "metric": TRANSMISSION_METRIC,
                "metric_source": "mid_to_last",
                "probe_source": readout,
                "matching": "depth_vs_readout",
            }
        )
    configs.append(
        {
            "dataset": dataset,
            "metric": TRANSMISSION_METRIC,
            "metric_source": "mid_to_last",
            "probe_source": "last_minus_mid",
            "matching": "depth_vs_probe_delta",
        }
    )
    primaries = [h for h in PRIMARY_HYPOTHESES if h["dataset"] == dataset]
    return [
        config
        for config in configs
        if not any(_same_config(config, primary) for primary in primaries)
    ]


def _dataset_summary(
    records: Mapping[int, Mapping[str, Any]],
    issues: Mapping[str, Any],
    *,
    arm: str,
    dataset: str,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    subjects = sorted(records)
    probe_valid = {
        readout: sum(
            record["probe"][readout] is not None for record in records.values()
        )
        for readout in READOUTS
    }
    probe_valid["last_minus_mid"] = sum(
        _probe_value(record, "last_minus_mid") is not None
        for record in records.values()
    )
    capacity_available: dict[str, Any] = {readout: {} for readout in READOUTS}
    for readout in READOUTS:
        for metric in CAPACITY_METRICS:
            capacity_available[readout][metric] = sum(
                record["capacity"][readout][metric] is not None
                for record in records.values()
            )
    capacity_available["mid_to_last"] = sum(
        record["transmission"] is not None for record in records.values()
    )

    exploratory = []
    for config in _exploratory_configs(dataset):
        tag = (
            f"{arm}|{dataset}|{config['metric']}|{config['metric_source']}|"
            f"{config['probe_source']}|exploratory"
        )
        metric_values = [
            _metric_value(records[s], config["metric"], config["metric_source"])
            for s in subjects
        ]
        probe_values = [
            _probe_value(records[s], config["probe_source"]) for s in subjects
        ]
        result = _correlation(
            subjects,
            metric_values,
            probe_values,
            seed=seed,
            resamples=resamples,
            tag=tag,
        )
        result.update(
            {
                "role": "exploratory",
                "inference": "none",
                "dataset": dataset,
                "metric": config["metric"],
                "metric_source": config["metric_source"],
                "probe_source": config["probe_source"],
                "matching": config["matching"],
                "test": "spearman",
                "alternative": "two_sided",
            }
        )
        exploratory.append(result)

    return {
        "n_subjects": len(records),
        "counts": {
            "with_trial_counts": len(records) - len(issues["missing_trial_counts"]),
            "single_class_subjects": list(issues["single_class_subjects"]),
            "empty_trial_subjects": list(issues["empty_trial_subjects"]),
            "probe_valid": probe_valid,
            "probe_missing_despite_both_classes": list(
                issues["probe_missing_two_class"]
            ),
            "probe_present_without_both_classes": list(
                issues["probe_present_single_class"]
            ),
            "missing_trial_counts_subjects": list(issues["missing_trial_counts"]),
        },
        "capacity_available": capacity_available,
        "exploratory_correlations": exploratory,
    }


def _arm_analysis(
    arm_payload: Mapping[str, Any],
    *,
    arm: str,
    seed: int,
    resamples: int,
) -> tuple[dict[str, Any], dict[str, dict[int, dict[str, Any]]]]:
    if not isinstance(arm_payload, Mapping):
        raise ValueError(f"arm {arm!r} must be a mapping")
    datasets = arm_payload.get("datasets")
    if datasets is None:
        datasets = {}
    if not isinstance(datasets, Mapping):
        raise ValueError(f"arm {arm!r}: datasets must be a mapping")

    parsed: dict[str, dict[int, dict[str, Any]]] = {}
    out: dict[str, Any] = {"datasets": {}, "primary_hypotheses": []}
    for dataset in DATASETS:
        records, issues = _records(datasets.get(dataset), arm, dataset)
        parsed[dataset] = records
        out["datasets"][dataset] = _dataset_summary(
            records,
            issues,
            arm=arm,
            dataset=dataset,
            seed=seed,
            resamples=resamples,
        )

    for hypothesis in PRIMARY_HYPOTHESES:
        records = parsed[hypothesis["dataset"]]
        subjects = sorted(records)
        tag = (
            f"{arm}|{hypothesis['dataset']}|{hypothesis['metric']}|"
            f"{hypothesis['metric_source']}|{hypothesis['probe_source']}|primary"
        )
        result = _correlation(
            subjects,
            [
                _metric_value(
                    records[s], hypothesis["metric"], hypothesis["metric_source"]
                )
                for s in subjects
            ],
            [_probe_value(records[s], hypothesis["probe_source"]) for s in subjects],
            seed=seed,
            resamples=resamples,
            tag=tag,
        )
        result.update(
            {
                "id": hypothesis["id"],
                "role": "primary",
                "inference": "holm",
                "dataset": hypothesis["dataset"],
                "metric": hypothesis["metric"],
                "metric_source": hypothesis["metric_source"],
                "probe_source": hypothesis["probe_source"],
                "test": "spearman",
                "alternative": "two_sided",
            }
        )
        out["primary_hypotheses"].append(result)

    out["primary_family"] = _apply_holm(
        out["primary_hypotheses"], scope=f"arm:{arm}"
    )
    return out, parsed


def _paired_analysis(
    parsed: Mapping[str, Mapping[int, Mapping[str, Any]]],
    *,
    seed: int,
    resamples: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "arms": ["A7", "A11"],
        "delta": "A7 - A11",
        "datasets": {},
        "primary_hypotheses": [],
    }
    for dataset in DATASETS:
        subjects_a7 = set(parsed["A7"].get(dataset, {}))
        subjects_a11 = set(parsed["A11"].get(dataset, {}))
        common = sorted(subjects_a7 & subjects_a11)
        mismatches = []
        missing_counts = []
        counts_checked = 0
        for subject in common:
            counts_a7 = _row_counts(parsed["A7"][dataset][subject])
            counts_a11 = _row_counts(parsed["A11"][dataset][subject])
            if counts_a7 is None or counts_a11 is None:
                missing_counts.append(subject)
                continue
            counts_checked += 1
            if counts_a7 != counts_a11:
                mismatches.append(subject)
        out["datasets"][dataset] = {
            "n_subjects_A7": len(subjects_a7),
            "n_subjects_A11": len(subjects_a11),
            "n_paired_subjects": len(common),
            "only_A7": sorted(subjects_a7 - subjects_a11),
            "only_A11": sorted(subjects_a11 - subjects_a7),
            "trial_count_mismatches": mismatches,
            "trial_counts_missing_subjects": missing_counts,
            "trial_counts_checked": counts_checked,
            "trial_counts_verified": (not mismatches and not missing_counts)
            if common
            else None,
        }

    for hypothesis in PRIMARY_HYPOTHESES:
        dataset = hypothesis["dataset"]
        records_a7 = parsed["A7"].get(dataset, {})
        records_a11 = parsed["A11"].get(dataset, {})
        common = sorted(set(records_a7) & set(records_a11))
        delta_capacity: list[float] = []
        delta_probe: list[float] = []
        used_subjects: list[int] = []
        n_valid_a7 = 0
        n_valid_a11 = 0
        for subject in common:
            cap_a7 = _metric_value(
                records_a7[subject], hypothesis["metric"], hypothesis["metric_source"]
            )
            probe_a7 = _probe_value(records_a7[subject], hypothesis["probe_source"])
            cap_a11 = _metric_value(
                records_a11[subject], hypothesis["metric"], hypothesis["metric_source"]
            )
            probe_a11 = _probe_value(records_a11[subject], hypothesis["probe_source"])
            valid_a7 = cap_a7 is not None and probe_a7 is not None
            valid_a11 = cap_a11 is not None and probe_a11 is not None
            n_valid_a7 += int(valid_a7)
            n_valid_a11 += int(valid_a11)
            counts = _row_counts(records_a7[subject])
            if not (valid_a7 and valid_a11 and counts is not None
                    and counts == _row_counts(records_a11[subject])):
                continue
            used_subjects.append(subject)
            delta_capacity.append(cap_a7 - cap_a11)
            delta_probe.append(probe_a7 - probe_a11)

        tag = (
            f"A7-A11|{dataset}|{hypothesis['metric']}|"
            f"{hypothesis['metric_source']}|{hypothesis['probe_source']}|paired"
        )
        result = _correlation(
            used_subjects,
            delta_capacity,
            delta_probe,
            seed=seed,
            resamples=resamples,
            tag=tag,
        )
        result.update(
            {
                "id": hypothesis["id"],
                "role": "primary",
                "inference": "holm",
                "dataset": dataset,
                "metric": hypothesis["metric"],
                "metric_source": hypothesis["metric_source"],
                "probe_source": hypothesis["probe_source"],
                "test": "spearman_of_subject_deltas",
                "alternative": "two_sided",
                "delta": "A7 - A11",
                "per_subject": {
                    subject: {"delta_capacity": dc, "delta_probe": db}
                    for subject, dc, db in zip(used_subjects, delta_capacity, delta_probe)
                },
                "alignment": {
                    "n_common_subjects": len(common),
                    "n_valid_A7": n_valid_a7,
                    "n_valid_A11": n_valid_a11,
                    "n_valid_pairs": len(used_subjects),
                    "n_dropped_pairs": len(common) - len(used_subjects),
                    "n_dropped_A7": len(common) - n_valid_a7,
                    "n_dropped_A11": len(common) - n_valid_a11,
                },
                "delta_capacity": _describe_deltas(
                    delta_capacity,
                    seed=seed,
                    resamples=resamples,
                    tag=f"{tag}|capacity",
                ),
                "delta_probe": _describe_deltas(
                    delta_probe,
                    seed=seed,
                    resamples=resamples,
                    tag=f"{tag}|probe",
                ),
            }
        )
        out["primary_hypotheses"].append(result)

    out["primary_family"] = _apply_holm(
        out["primary_hypotheses"], scope="paired:A7-A11"
    )
    return out


def _row_counts(record: Mapping[str, Any]) -> tuple[int, int] | None:
    counts = record.get("counts")
    if counts is None:
        return None
    return int(counts[0]), int(counts[1])


def analyze(
    arms: Mapping[str, Any],
    *,
    seed: int = 42,
    resamples: int = 5000,
) -> dict[str, Any]:
    """Analyze SADL capacity/probe associations with paired statistics.

    ``arms`` is keyed by arm name; each value has
    ``datasets[dataset]['per_subject'][subject]`` rows as produced by
    ``scripts/sadl_s1_cap_probe.py``.  Any number of arms is accepted, but
    paired A7-A11 deltas are only produced when both names are present.

    Returns a strict-JSON dictionary.  Untestable correlations (fewer than
    three aligned subjects, or a constant metric/probe) carry ``None`` for
    rho, p, CI, LOO and Holm values and are never marked significant.
    """
    if not isinstance(arms, Mapping):
        raise TypeError("arms must be a mapping keyed by arm name")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    if int(seed) < 0:
        raise ValueError("seed must be non-negative")
    if isinstance(resamples, bool) or not isinstance(resamples, (int, np.integer)):
        raise TypeError("resamples must be an integer")
    if int(resamples) < 1:
        raise ValueError("resamples must be >= 1")
    for arm in arms:
        if not isinstance(arm, str):
            raise TypeError(f"arm names must be strings, got {arm!r}")

    payload: dict[str, Any] = {
        "schema_version": 1,
        "analysis": "sadl_inference",
        "seed": int(seed),
        "resamples": int(resamples),
        "alpha": ALPHA,
        "alternative": "two_sided",
        "metrics": list(CAPACITY_METRICS),
        "depth_metric": TRANSMISSION_METRIC,
        "caveats": {
            "overlapping_oof": OVERLAPPING_OOF_CAVEAT,
            "exploratory": EXPLORATORY_CAVEAT,
        },
        "primary_hypotheses": [dict(hypothesis) for hypothesis in PRIMARY_HYPOTHESES],
        "arms": {},
        "paired": None,
    }

    parsed_arms: dict[str, dict[str, dict[int, dict[str, Any]]]] = {}
    for arm, arm_payload in arms.items():
        arm_out, parsed = _arm_analysis(
            arm_payload, arm=str(arm), seed=int(seed), resamples=int(resamples)
        )
        payload["arms"][arm] = arm_out
        parsed_arms[arm] = parsed

    if "A7" in parsed_arms and "A11" in parsed_arms:
        payload["paired"] = _paired_analysis(
            parsed_arms, seed=int(seed), resamples=int(resamples)
        )

    return payload

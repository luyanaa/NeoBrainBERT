"""Coverage-aware offline loader for S1 frozen-probe evaluation.

``load_datasets`` delegates decoding to the ablation module and returns
the same ``(patches, coords, valid, labels, subjects)`` tuples S1
normally receives (or ``None`` when a task has no decoded epochs), plus a
JSON-serializable coverage manifest.  The manifest records requested and
missing files, per-run decode failures, actual per-subject/per-run/per-class
trial counts extracted from decoded epochs, successfully decoded runs, both
class coverage, and the expected-vs-loaded subject-set check.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple


def _dataset_summary(
    data: Optional[Tuple[Any, Any, Any, Any, Any]],
) -> Dict[str, Any]:
    if data is None:
        return {
            "available": False,
            "num_trials": 0,
            "num_subjects": 0,
            "loaded_subjects": [],
        }
    labels = data[3]
    subjects = sorted({int(value) for value in data[4].tolist()})
    return {
        "available": True,
        "num_trials": int(len(labels)),
        "num_subjects": len(subjects),
        "loaded_subjects": subjects,
    }


def load_datasets(
    module: Any,
    subjects: Sequence[int],
    raw_dir: Path,
    mi_runs: Sequence[int],
    rest_runs: Sequence[int],
    *,
    offline: bool,
) -> Tuple[
    Optional[Tuple[Any, Any, Any, Any, Any]],
    Optional[Tuple[Any, Any, Any, Any, Any]],
    Dict[str, Any],
]:
    """Load MI and rest probe datasets with a strict coverage report.

    ``offline=True`` never downloads: only exact local ``.edf`` files are
    decoded and absent files are reported in ``missing_files``.  A task dataset
    is ``None`` when no epochs could be decoded for it.
    """
    expected_subjects = sorted({int(value) for value in subjects})
    runs = {"mi": list(map(int, mi_runs)), "rest": list(map(int, rest_runs))}
    datasets, summaries, files, check = {}, {}, {}, {"expected": expected_subjects}
    missing, failures = [], []
    by_subject = {str(s): {} for s in expected_subjects}
    for task, requested in runs.items():
        data, report = module._load_probe_report(
            task, probe_subjects=expected_subjects, raw_dir=Path(raw_dir),
            runs=requested, offline=offline,
        )
        datasets[task] = data
        summaries[task] = _dataset_summary(data)
        loaded = summaries[task]["loaded_subjects"]
        check[f"{task}_loaded"] = loaded
        check[f"{task}_missing"] = sorted(set(expected_subjects) - set(loaded))
        check[f"{task}_unexpected"] = sorted(set(loaded) - set(expected_subjects))
        for key, record in report["subjects"].items():
            by_subject[key][task] = record
        files[task] = report["requested_files"]
        missing.extend(report["missing_files"])
        failures.extend(report["failures"])
    check["ok"] = all(check[f"{task}_loaded"] == expected_subjects for task in runs)
    coverage = {
        "complete": bool(expected_subjects) and check["ok"] and not missing and not failures
                    and all(row[task]["complete"] for row in by_subject.values() for task in runs),
        "offline": offline, "expected_subjects": expected_subjects, "runs": runs,
        "requested_files": files["mi"] + files["rest"], "requested_files_by_task": files,
        "missing_files": missing, "failures": failures, "subject_set_check": check,
        "datasets": summaries, "subjects": by_subject,
    }
    return datasets["mi"], datasets["rest"], coverage

#!/usr/bin/env python3
"""CPU post-processing Seizure Calibration Audit (C0-C5) for CHB-MIT / Siena pilots.

Consumes per-window logits saved by ``audit_seizure_ap_and_readouts.py``:
  - outer-fold test logits (OOF predictions for every patient/window)
  - inner patient-grouped OOF logits on each outer training fold
  - cohort window arrays (subject/recording/start/end/label) + event metadata

Threshold-selection policy (leak-free w.r.t. the test patient):
  C0  fixed probability 0.5 (logit 0.0)                              [original result]
  C1  outer-train inner-OOF threshold maximizing event F1
  C2  outer-train inner-OOF threshold achieving target event sensitivity
  C3  outer-train inner-OOF threshold achieving FA/24h budget
  C4  outer-train inner-OOF Platt calibration, applied at 0.5
  C5  descriptive full test-fold threshold sweep (NOT for selection)

All threshold choices for C1-C4 use only the outer training fold's inner OOF logits.
C5 is explicitly tagged ``descriptive_test_threshold_sweep=True``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from neobert.eeg.benchmark import _merge_intervals, _score_events

DEFAULT_LOGITS_DIR = REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "seizure_ap_logits"
DEFAULT_OUT_PREFIX = REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "seizure_calibration_audit"
DEFAULT_AUDIT_JSON = REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "seizure_ap_audit.json"

COLLAR_SEC = 30.0
MERGE_GAP_SEC = 90.0
MIN_DURATION_SEC = 10.0
MAX_FA_PER_HOUR = 10.0
DEFAULT_NUM_THRESHOLDS = 100
DEFAULT_TARGET_SENSITIVITY = 0.80
DEFAULT_FA_BUDGETS = (1.0, 5.0, 10.0)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, path)


def _sf(x: Any) -> Optional[float]:
    if x is None:
        return None
    v = float(x)
    if not math.isfinite(v):
        return None
    return v


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)))


def _threshold_grid(scores: np.ndarray, num_thresholds: int = DEFAULT_NUM_THRESHOLDS) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64).reshape(-1)
    if s.size == 0:
        return np.array([0.0], dtype=np.float64)
    qs = np.quantile(s, np.linspace(0.0, 1.0, max(2, int(num_thresholds))))
    thr = np.unique(np.concatenate([qs, np.array([float(s.max()) + 1.0])]))[::-1]
    return thr.astype(np.float64)


def load_cohort(logits_dir: Path, cid: str) -> Optional[Dict[str, Any]]:
    arr_path = logits_dir / f"cohort_{cid}.npz"
    meta_path = logits_dir / f"cohort_{cid}_meta.json"
    if not arr_path.is_file() or not meta_path.is_file():
        return None
    arr = np.load(str(arr_path), allow_pickle=False)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    rec = np.asarray([str(x) for x in arr["recording_ids"].tolist()])
    subj = np.asarray([str(x) for x in arr["subject_ids"].tolist()])
    ev_map = {
        str(k): [(float(a), float(b)) for a, b in v]
        for k, v in (meta.get("events_by_recording") or {}).items()
    }
    dur_map = {str(k): float(v) for k, v in (meta.get("duration_hours_by_recording") or {}).items()}
    rec_to_subj: Dict[str, str] = {}
    for r, s in zip(rec.tolist(), subj.tolist()):
        rec_to_subj[str(r)] = str(s)
    return {
        "meta": meta,
        "labels": np.asarray(arr["labels"], dtype=np.int64),
        "subject_ids": subj,
        "recording_ids": rec,
        "starts_sec": np.asarray(arr["starts_sec"], dtype=np.float64),
        "ends_sec": np.asarray(arr["ends_sec"], dtype=np.float64),
        "fold_ids": np.asarray(arr["fold_ids"], dtype=np.int64),
        "events_by_recording": ev_map,
        "duration_hours_by_recording": dur_map,
        "rec_to_subj": rec_to_subj,
    }


def evaluate_event_threshold(
    scores: np.ndarray,
    indices: np.ndarray,
    cohort: Dict[str, Any],
    threshold: float,
    *,
    compute_latency: bool = False,
) -> Dict[str, Any]:
    """Pooled stop-and-stare event metrics for arbitrary window scores and threshold."""
    sc = np.asarray(scores, dtype=np.float64)
    idx = np.asarray(indices, dtype=np.int64)
    if idx.size == 0:
        return {"n_windows": 0}
    rec_sub = cohort["recording_ids"][idx]
    starts_all = cohort["starts_sec"]
    ends_all = cohort["ends_sec"]
    ev_map = cohort["events_by_recording"]
    dur_map = cohort["duration_hours_by_recording"]
    rec_to_subj = cohort["rec_to_subj"]

    tp_t_total = 0
    tp_p_total = 0
    fa_total = 0
    n_true_total = 0
    n_pred_total = 0
    dur_total = 0.0
    rec_rows: Dict[str, Dict[str, float]] = {}
    pat_acc: Dict[str, Dict[str, float]] = {}
    latencies: List[float] = []

    for r in sorted(set(str(x) for x in rec_sub.tolist())):
        m = np.asarray([str(x) == r for x in rec_sub.tolist()], dtype=bool)
        if not m.any():
            continue
        idx_r = idx[m]
        sc_r = sc[m]
        dur = float(dur_map.get(r, 0.0))
        evs = list(ev_map.get(r, []))
        if dur <= 0.0:
            continue
        pos = sc_r >= float(threshold)
        if pos.any():
            pred_ev = _merge_intervals(
                starts_all[idx_r][pos], ends_all[idx_r][pos], MERGE_GAP_SEC, MIN_DURATION_SEC
            )
        else:
            pred_ev = []
        tp_t, tp_p, fa_p = _score_events(pred_ev, evs, COLLAR_SEC)
        n_pred = int(tp_p + fa_p)
        if compute_latency:
            for ev_s, ev_e in evs:
                matched = [
                    (ps, pe)
                    for ps, pe in pred_ev
                    if (ps < ev_e + COLLAR_SEC) and (pe > ev_s - COLLAR_SEC)
                ]
                if matched:
                    first_start = min(float(ps) for ps, _ in matched)
                    latencies.append(max(0.0, first_start - float(ev_s)))
        n_true_r = int(len(evs))
        if n_true_r > 0:
            sens_r = float(tp_t / n_true_r)
            prec_r = float(tp_p / n_pred) if n_pred > 0 else 0.0
            f1_r = (
                2.0 * sens_r * prec_r / (sens_r + prec_r)
                if sens_r + prec_r > 0.0
                else 0.0
            )
        else:
            sens_r = float("nan")
            prec_r = 0.0 if n_pred > 0 else float("nan")
            f1_r = float("nan")
        row = {
            "true_events": n_true_r,
            "tp_true": int(tp_t),
            "tp_pred": int(tp_p),
            "fa_count": int(fa_p),
            "n_pred_events": int(n_pred),
            "duration_hours": float(dur),
            "fa_per_24h": float(fa_p / dur * 24.0),
            "event_sensitivity": sens_r,
            "event_precision": prec_r,
            "event_f1": f1_r,
        }
        rec_rows[r] = row
        tp_t_total += int(tp_t)
        tp_p_total += int(tp_p)
        fa_total += int(fa_p)
        n_true_total += int(len(evs))
        n_pred_total += int(n_pred)
        dur_total += float(dur)

        sid = rec_to_subj.get(r)
        if sid is not None:
            acc = pat_acc.setdefault(
                sid,
                {"true_events": 0, "tp_true": 0, "tp_pred": 0, "fa_count": 0,
                 "n_pred_events": 0, "duration_hours": 0.0},
            )
            acc["true_events"] += int(len(evs))
            acc["tp_true"] += int(tp_t)
            acc["tp_pred"] += int(tp_p)
            acc["fa_count"] += int(fa_p)
            acc["n_pred_events"] += int(n_pred)
            acc["duration_hours"] += float(dur)

    sens_micro = float(tp_t_total / n_true_total) if n_true_total > 0 else float("nan")
    prec_micro = float(tp_p_total / n_pred_total) if n_pred_total > 0 else 0.0
    f1_micro = (
        2.0 * sens_micro * prec_micro / (sens_micro + prec_micro)
        if (math.isfinite(sens_micro) and sens_micro + prec_micro > 0.0)
        else 0.0
    )
    fa_micro = float(fa_total / dur_total * 24.0) if dur_total > 0.0 else float("nan")
    def _nanmean_vals(vals: Sequence[float]) -> float:
        arr = [float(v) for v in vals if math.isfinite(float(v))]
        return float(np.mean(arr)) if arr else float("nan")

    fa_macro_rec = _nanmean_vals([v["fa_per_24h"] for v in rec_rows.values()]) if rec_rows else float("nan")
    sens_macro_rec = _nanmean_vals([v["event_sensitivity"] for v in rec_rows.values()]) if rec_rows else float("nan")
    prec_macro_rec = _nanmean_vals([v["event_precision"] for v in rec_rows.values()]) if rec_rows else float("nan")
    f1_macro_rec = _nanmean_vals([v["event_f1"] for v in rec_rows.values()]) if rec_rows else float("nan")

    per_patient: Dict[str, Any] = {}
    pat_sens_vals: List[float] = []
    pat_f1_vals: List[float] = []
    pat_fa_vals: List[float] = []
    for sid, acc in sorted(pat_acc.items()):
        s_p = float(acc["tp_true"] / acc["true_events"]) if acc["true_events"] > 0 else float("nan")
        p_p = float(acc["tp_pred"] / acc["n_pred_events"]) if acc["n_pred_events"] > 0 else 0.0
        f1_p = 2.0 * s_p * p_p / (s_p + p_p) if (math.isfinite(s_p) and s_p + p_p > 0.0) else 0.0
        fa_p = float(acc["fa_count"] / acc["duration_hours"] * 24.0) if acc["duration_hours"] > 0 else float("nan")
        per_patient[sid] = {
            "true_events": int(acc["true_events"]),
            "n_pred_events": int(acc["n_pred_events"]),
            "fa_count": int(acc["fa_count"]),
            "duration_hours": _sf(acc["duration_hours"]),
            "event_sensitivity": _sf(s_p),
            "event_precision": _sf(p_p),
            "event_f1": _sf(f1_p),
            "fa_per_24h": _sf(fa_p),
        }
        if math.isfinite(s_p):
            pat_sens_vals.append(s_p)
        if acc["true_events"] > 0 and math.isfinite(f1_p):
            pat_f1_vals.append(f1_p)
        if math.isfinite(fa_p):
            pat_fa_vals.append(fa_p)

    latency_summary: Optional[Dict[str, Any]] = None
    if compute_latency:
        lat = np.asarray(latencies, dtype=np.float64)
        latency_summary = {
            "n_detected_events": int(lat.size),
            "n_true_events": int(n_true_total),
            "mean_sec": _sf(float(np.mean(lat))) if lat.size else None,
            "median_sec": _sf(float(np.median(lat))) if lat.size else None,
            "p90_sec": _sf(float(np.quantile(lat, 0.90))) if lat.size else None,
            "definition": "earliest merged alarm start - true event start, clamped >= 0, within +/-30s collar",
        }

    return {
        "n_windows": int(idx.size),
        "threshold": _sf(threshold),
        "n_true_events_total": int(n_true_total),
        "n_pred_events_total": int(n_pred_total),
        "n_recordings": int(len(rec_rows)),
        "fa_count_total": int(fa_total),
        "duration_hours_total": _sf(dur_total),
        "event_sensitivity_micro": _sf(sens_micro),
        "event_precision_micro": _sf(prec_micro),
        "event_f1_micro": _sf(f1_micro),
        "fa_per_24h_micro": _sf(fa_micro),
        "fa_per_24h_recording_macro": _sf(fa_macro_rec),
        "event_sensitivity_recording_macro": _sf(sens_macro_rec),
        "event_precision_recording_macro": _sf(prec_macro_rec),
        "event_f1_recording_macro": _sf(f1_macro_rec),
        "fa_per_24h_patient_macro": _sf(float(np.mean(pat_fa_vals))) if pat_fa_vals else None,
        "event_sensitivity_patient_macro": _sf(float(np.mean(pat_sens_vals))) if pat_sens_vals else None,
        "event_f1_patient_macro": _sf(float(np.mean(pat_f1_vals))) if pat_f1_vals else None,
        "detection_latency": latency_summary,
        "per_patient": per_patient,
    }


def sweep_event_thresholds(
    scores: np.ndarray,
    indices: np.ndarray,
    cohort: Dict[str, Any],
    thresholds: np.ndarray,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for thr in thresholds:
        m = evaluate_event_threshold(scores, indices, cohort, float(thr), compute_latency=False)
        rows.append(
            {
                "threshold": float(thr),
                "event_sensitivity_micro": m.get("event_sensitivity_micro"),
                "event_precision_micro": m.get("event_precision_micro"),
                "event_f1_micro": m.get("event_f1_micro"),
                "event_sensitivity_recording_macro": m.get("event_sensitivity_recording_macro"),
                "event_precision_recording_macro": m.get("event_precision_recording_macro"),
                "event_f1_recording_macro": m.get("event_f1_recording_macro"),
                "fa_per_24h_micro": m.get("fa_per_24h_micro"),
                "fa_per_24h_recording_macro": m.get("fa_per_24h_recording_macro"),
                "fa_count_total": m.get("fa_count_total"),
                "n_pred_events_total": m.get("n_pred_events_total"),
            }
        )
    return rows


def _finite_or(v: Any, default: float = -1e9) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _pick_finite(r: Dict[str, Any], keys: Sequence[str], default: float = -1e9) -> float:
    for k in keys:
        v = r.get(k)
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            return f
    return default


def _primary_sens(r: Dict[str, Any]) -> float:
    return _pick_finite(
        r, ("event_sensitivity_recording_macro", "event_sensitivity_micro"), -1.0
    )


def _primary_f1(r: Dict[str, Any]) -> float:
    return _pick_finite(r, ("event_f1_recording_macro", "event_f1_micro"), -1.0)


def select_threshold_max_f1(rows: Sequence[Dict[str, Any]]) -> Optional[float]:
    if not rows:
        return None
    best = max(
        rows,
        key=lambda r: (
            _primary_f1(r),
            -_finite_or(r.get("fa_per_24h_micro"), 1e9),
            _finite_or(r.get("threshold"), -1e9),
        ),
    )
    return float(best["threshold"])


def select_threshold_target_sensitivity(
    rows: Sequence[Dict[str, Any]], target: float
) -> Optional[float]:
    if not rows:
        return None
    passing = [
        r for r in rows
        if _primary_sens(r) >= float(target) - 1e-12
    ]
    if not passing:
        return None
    # highest threshold satisfying sensitivity -> lowest FA
    best = max(passing, key=lambda r: _finite_or(r.get("threshold"), -1e9))
    return float(best["threshold"])


def select_threshold_fa_budget(
    rows: Sequence[Dict[str, Any]], budget_24h: float
) -> Optional[float]:
    if not rows:
        return None
    passing = [
        r for r in rows
        if _finite_or(r.get("fa_per_24h_micro"), 1e9) <= float(budget_24h) + 1e-9
    ]
    if not passing:
        return None
    # lowest threshold satisfying FA budget -> highest sensitivity
    best = min(passing, key=lambda r: _finite_or(r.get("threshold"), 1e9))
    return float(best["threshold"])


def _apply_fold_thresholds(
    test_logits: np.ndarray,
    fold_ids: np.ndarray,
    thresholds: Sequence[Optional[float]],
    cohort: Dict[str, Any],
    *,
    compute_latency: bool = True,
) -> Tuple[Dict[str, Any], List[int]]:
    scores = np.asarray(test_logits, dtype=np.float64).copy()
    unavailable: List[int] = []
    for fi, thr in enumerate(thresholds):
        mask = fold_ids == fi
        if not mask.any():
            continue
        if thr is None:
            unavailable.append(int(fi))
            thr = 0.0  # fallback prob 0.5; flagged as selection-unavailable
        scores[mask] = scores[mask] - float(thr)
    idx = np.arange(scores.size, dtype=np.int64)
    metrics = evaluate_event_threshold(
        scores, idx, cohort, 0.0, compute_latency=compute_latency
    )
    return metrics, unavailable


def _all_positive_for_fold_thresholds(
    test_logits: np.ndarray,
    fold_ids: np.ndarray,
    thresholds: Sequence[Optional[float]],
) -> bool:
    lg = np.asarray(test_logits, dtype=np.float64)
    fids = np.asarray(fold_ids, dtype=np.int64)
    checked = False
    max_fold = int(np.max(fids)) if fids.size else -1
    for fi in range(max_fold + 1):
        mask = fids == fi
        if not mask.any():
            continue
        checked = True
        thr = thresholds[fi] if fi < len(thresholds) else None
        eff = 0.0 if thr is None else float(thr)
        if bool(np.any(lg[mask] < eff)):
            return False
    return bool(checked)


def _fit_platt(logits: np.ndarray, y: np.ndarray) -> Optional[Tuple[float, float]]:
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    yy = np.asarray(y, dtype=np.int64).reshape(-1)
    ok = np.isfinite(lg)
    lg = lg[ok]
    yy = yy[ok]
    if lg.size < 4 or np.unique(yy).size < 2:
        return None
    clf = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000, random_state=42)
    clf.fit(lg[:, None], yy)
    return float(clf.coef_[0, 0]), float(clf.intercept_[0])


def _ranking_metrics(logits: np.ndarray, y: np.ndarray, subjs: np.ndarray) -> Dict[str, Any]:
    lg = np.asarray(logits, dtype=np.float64)
    yy = np.asarray(y, dtype=np.int64)
    ss = np.asarray([str(x) for x in subjs])
    p = _sigmoid(lg)
    pooled_ap = float(average_precision_score(yy, p)) if np.unique(yy).size >= 2 else float("nan")
    pooled_auc = float(roc_auc_score(yy, p)) if np.unique(yy).size >= 2 else float("nan")
    per_patient: Dict[str, Any] = {}
    pat_aps: List[float] = []
    pat_aucs: List[float] = []
    for sid in sorted(set(ss.tolist())):
        m = ss == sid
        ys = yy[m]
        if np.unique(ys).size < 2:
            per_patient[sid] = {"ap": None, "auroc": None, "n": int(m.sum())}
            continue
        ap = float(average_precision_score(ys, p[m]))
        auc = float(roc_auc_score(ys, p[m]))
        per_patient[sid] = {"ap": ap, "auroc": auc, "n": int(m.sum())}
        pat_aps.append(ap)
        pat_aucs.append(auc)
    return {
        "pooled_ap": _sf(pooled_ap),
        "pooled_auroc": _sf(pooled_auc),
        "patient_macro_ap": _sf(float(np.mean(pat_aps))) if pat_aps else None,
        "patient_macro_auroc": _sf(float(np.mean(pat_aucs))) if pat_aucs else None,
        "per_patient": per_patient,
    }


def _readout_has_inner(npz: Any, readout: str, n_folds: int) -> bool:
    for fi in range(int(n_folds)):
        if f"{readout}__fold{fi}__train_idx" not in npz.files:
            return False
    return True


def _inner_rows_for_fold(
    npz: Any,
    readout: str,
    fi: int,
    cohort: Dict[str, Any],
    num_thresholds: int,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[List[Dict[str, Any]]]]:
    key_prefix = f"{readout}__fold{fi}"
    if f"{key_prefix}__train_idx" not in npz.files:
        return None, None, None
    train_idx = np.asarray(npz[f"{key_prefix}__train_idx"], dtype=np.int64)
    inner_logits = np.asarray(npz[f"{key_prefix}__inner_logits"], dtype=np.float64)
    inner_valid = np.asarray(npz[f"{key_prefix}__inner_valid"], dtype=bool)
    if inner_valid.size != train_idx.size or inner_logits.size != train_idx.size:
        return None, None, None
    valid = inner_valid & np.isfinite(inner_logits)
    if not valid.any():
        return None, None, None
    idx_valid = train_idx[valid]
    scores_valid = inner_logits[valid]
    thr = _threshold_grid(scores_valid, num_thresholds)
    rows = sweep_event_thresholds(scores_valid, idx_valid, cohort, thr)
    min_score = float(scores_valid.min()) if scores_valid.size else float("inf")
    for row in rows:
        row["all_positive_train"] = bool(float(row["threshold"]) <= min_score)
    return idx_valid, scores_valid, rows


def calibrate_readout(
    npz: Any,
    readout: str,
    cohort: Dict[str, Any],
    *,
    target_sensitivity: float,
    fa_budgets: Sequence[float],
    num_thresholds: int,
    n_folds_hint: int,
) -> Dict[str, Any]:
    test_logits = np.asarray(npz[f"{readout}__test_logits"], dtype=np.float64)
    labels = cohort["labels"]
    fold_ids = cohort["fold_ids"]
    n = int(labels.size)
    all_idx = np.arange(n, dtype=np.int64)
    n_folds = max(
        int(n_folds_hint),
        int(np.max(fold_ids)) + 1 if np.any(fold_ids >= 0) else 1,
    )

    ranking = _ranking_metrics(test_logits, labels, cohort["subject_ids"])

    conditions: Dict[str, Any] = {}
    # C0 fixed probability 0.5 == logit 0.0
    c0_metrics = evaluate_event_threshold(
        test_logits, all_idx, cohort, 0.0, compute_latency=True
    )
    conditions["C0_fixed_prob_0p5"] = {
        "threshold": 0.0,
        "threshold_space": "logit",
        "all_positive_collapse": bool(np.all(test_logits >= 0.0)),
        "metrics": c0_metrics,
    }

    has_inner = _readout_has_inner(npz, readout, n_folds)
    thresholds_max_f1: List[Optional[float]] = []
    thresholds_target_sens: List[Optional[float]] = []
    thresholds_fa_by_budget: Dict[str, List[Optional[float]]] = {
        f"{b:g}": [] for b in fa_budgets
    }
    thresholds_max_f1_ns: List[Optional[float]] = []
    thresholds_target_sens_ns: List[Optional[float]] = []
    thresholds_fa_by_budget_ns: Dict[str, List[Optional[float]]] = {
        f"{b:g}": [] for b in fa_budgets
    }
    c_bests = np.asarray(npz[f"{readout}__c_bests"], dtype=np.float64).tolist() if f"{readout}__c_bests" in npz.files else []

    if has_inner:
        for fi in range(n_folds):
            _iv, _sv, rows = _inner_rows_for_fold(npz, readout, fi, cohort, num_thresholds)
            if rows is None:
                thresholds_max_f1.append(None)
                thresholds_target_sens.append(None)
                thresholds_max_f1_ns.append(None)
                thresholds_target_sens_ns.append(None)
                for b in fa_budgets:
                    thresholds_fa_by_budget[f"{b:g}"].append(None)
                    thresholds_fa_by_budget_ns[f"{b:g}"].append(None)
                continue
            thresholds_max_f1.append(select_threshold_max_f1(rows))
            thresholds_target_sens.append(
                select_threshold_target_sensitivity(rows, target_sensitivity)
            )
            for b in fa_budgets:
                thresholds_fa_by_budget[f"{b:g}"].append(
                    select_threshold_fa_budget(rows, float(b))
                )
            rows_ns = [r for r in rows if not r.get("all_positive_train", False)]
            thresholds_max_f1_ns.append(
                select_threshold_max_f1(rows_ns) if rows_ns else None
            )
            thresholds_target_sens_ns.append(
                select_threshold_target_sensitivity(rows_ns, target_sensitivity)
                if rows_ns else None
            )
            for b in fa_budgets:
                thresholds_fa_by_budget_ns[f"{b:g}"].append(
                    select_threshold_fa_budget(rows_ns, float(b)) if rows_ns else None
                )

        m1, unavail1 = _apply_fold_thresholds(
            test_logits, fold_ids, thresholds_max_f1, cohort
        )
        conditions["C1_train_oof_max_event_f1"] = {
            "thresholds_per_outer_fold": [_sf(x) for x in thresholds_max_f1],
            "selection_split": "outer_train_inner_oof",
            "unavailable_folds": unavail1,
            "all_positive_collapse": _all_positive_for_fold_thresholds(
                test_logits, fold_ids, thresholds_max_f1
            ),
            "metrics": m1,
        }

        m2, unavail2 = _apply_fold_thresholds(
            test_logits, fold_ids, thresholds_target_sens, cohort
        )
        conditions[f"C2_train_oof_fixed_sens_{target_sensitivity:g}"] = {
            "target_event_sensitivity": float(target_sensitivity),
            "thresholds_per_outer_fold": [_sf(x) for x in thresholds_target_sens],
            "selection_split": "outer_train_inner_oof",
            "unavailable_folds": unavail2,
            "all_positive_collapse": _all_positive_for_fold_thresholds(
                test_logits, fold_ids, thresholds_target_sens
            ),
            "metrics": m2,
        }

        for b in fa_budgets:
            key = f"{b:g}"
            thr_list = thresholds_fa_by_budget[key]
            mb, unavailb = _apply_fold_thresholds(
                test_logits, fold_ids, thr_list, cohort
            )
            conditions[f"C3_train_oof_fixed_fa_{key}"] = {
                "target_fa_per_24h": float(b),
                "thresholds_per_outer_fold": [_sf(x) for x in thr_list],
                "selection_split": "outer_train_inner_oof",
                "unavailable_folds": unavailb,
                "all_positive_collapse": _all_positive_for_fold_thresholds(
                    test_logits, fold_ids, thr_list
                ),
                "metrics": mb,
            }

            thr_list_ns = thresholds_fa_by_budget_ns[key]
            if any(x is not None for x in thr_list_ns):
                mb_ns, unavailb_ns = _apply_fold_thresholds(
                    test_logits, fold_ids, thr_list_ns, cohort
                )
                conditions[f"C3_train_oof_fixed_fa_{key}_nonsaturated"] = {
                    "target_fa_per_24h": float(b),
                    "thresholds_per_outer_fold": [_sf(x) for x in thr_list_ns],
                    "selection_split": "outer_train_inner_oof_nonsaturated",
                    "unavailable_folds": unavailb_ns,
                    "all_positive_collapse": _all_positive_for_fold_thresholds(
                        test_logits, fold_ids, thr_list_ns
                    ),
                    "metrics": mb_ns,
                }

        if any(x is not None for x in thresholds_max_f1_ns):
            m1_ns, unavail1_ns = _apply_fold_thresholds(
                test_logits, fold_ids, thresholds_max_f1_ns, cohort
            )
            conditions["C1_train_oof_max_event_f1_nonsaturated"] = {
                "thresholds_per_outer_fold": [_sf(x) for x in thresholds_max_f1_ns],
                "selection_split": "outer_train_inner_oof_nonsaturated",
                "unavailable_folds": unavail1_ns,
                "all_positive_collapse": _all_positive_for_fold_thresholds(
                    test_logits, fold_ids, thresholds_max_f1_ns
                ),
                "metrics": m1_ns,
            }
        if any(x is not None for x in thresholds_target_sens_ns):
            m2_ns, unavail2_ns = _apply_fold_thresholds(
                test_logits, fold_ids, thresholds_target_sens_ns, cohort
            )
            conditions[f"C2_train_oof_fixed_sens_{target_sensitivity:g}_nonsaturated"] = {
                "target_event_sensitivity": float(target_sensitivity),
                "thresholds_per_outer_fold": [_sf(x) for x in thresholds_target_sens_ns],
                "selection_split": "outer_train_inner_oof_nonsaturated",
                "unavailable_folds": unavail2_ns,
                "all_positive_collapse": _all_positive_for_fold_thresholds(
                    test_logits, fold_ids, thresholds_target_sens_ns
                ),
                "metrics": m2_ns,
            }

        # C4 Platt calibration fit on inner-train OOF logits per fold, applied at 0.5
        platt_coeffs: List[Optional[Dict[str, float]]] = []
        cal_probs = _sigmoid(test_logits)
        for fi in range(n_folds):
            key_prefix = f"{readout}__fold{fi}"
            coeff = None
            if f"{key_prefix}__train_idx" in npz.files:
                train_idx = np.asarray(npz[f"{key_prefix}__train_idx"], dtype=np.int64)
                inner_logits = np.asarray(npz[f"{key_prefix}__inner_logits"], dtype=np.float64)
                inner_valid = np.asarray(npz[f"{key_prefix}__inner_valid"], dtype=bool)
                valid = inner_valid & np.isfinite(inner_logits)
                if valid.any():
                    fit = _fit_platt(inner_logits[valid], labels[train_idx[valid]])
                    if fit is not None:
                        a, b = fit
                        coeff = {"a": a, "b": b}
                        mask = fold_ids == fi
                        if mask.any():
                            cal_probs[mask] = _sigmoid(a * test_logits[mask] + b)
            platt_coeffs.append(coeff)
        m4 = evaluate_event_threshold(
            cal_probs, all_idx, cohort, 0.5, compute_latency=True
        )
        conditions["C4_platt_calibration"] = {
            "platt_coeffs_per_outer_fold": platt_coeffs,
            "threshold": 0.5,
            "threshold_space": "calibrated_probability",
            "selection_split": "outer_train_inner_oof",
            "all_positive_collapse": bool(np.all(cal_probs >= 0.5)),
            "metrics": m4,
        }
    else:
        conditions["C1_train_oof_max_event_f1"] = {
            "available": False,
            "reason": "inner-OOF logits not saved for this readout",
        }

    # C5 descriptive sweep over pooled test-fold logits (NOT for threshold selection)
    test_thr = _threshold_grid(test_logits, num_thresholds)
    sweep_rows = sweep_event_thresholds(test_logits, all_idx, cohort, test_thr)
    curve = {
        "thresholds": [float(r["threshold"]) for r in sweep_rows],
        "event_sensitivity_micro": [r["event_sensitivity_micro"] for r in sweep_rows],
        "event_precision_micro": [r["event_precision_micro"] for r in sweep_rows],
        "event_f1_micro": [r["event_f1_micro"] for r in sweep_rows],
        "event_sensitivity_recording_macro": [r["event_sensitivity_recording_macro"] for r in sweep_rows],
        "event_precision_recording_macro": [r["event_precision_recording_macro"] for r in sweep_rows],
        "event_f1_recording_macro": [r["event_f1_recording_macro"] for r in sweep_rows],
        "fa_per_24h_micro": [r["fa_per_24h_micro"] for r in sweep_rows],
        "fa_per_24h_recording_macro": [r["fa_per_24h_recording_macro"] for r in sweep_rows],
        "fa_count_total": [r["fa_count_total"] for r in sweep_rows],
    }

    min_test_logit = float(np.min(test_logits)) if test_logits.size else float("nan")

    def _row_metric_fields(row: Dict[str, Any]) -> Dict[str, Any]:
        thr = _finite_or(row.get("threshold"), float("nan"))
        return {
            "event_sensitivity_micro": row.get("event_sensitivity_micro"),
            "event_sensitivity_recording_macro": row.get("event_sensitivity_recording_macro"),
            "event_precision_micro": row.get("event_precision_micro"),
            "event_precision_recording_macro": row.get("event_precision_recording_macro"),
            "event_f1_micro": row.get("event_f1_micro"),
            "event_f1_recording_macro": row.get("event_f1_recording_macro"),
            "fa_per_24h_micro": row.get("fa_per_24h_micro"),
            "fa_per_24h_recording_macro": row.get("fa_per_24h_recording_macro"),
            "threshold": row.get("threshold"),
            "all_positive_collapse": bool(math.isfinite(thr) and thr <= min_test_logit),
        }

    def _sensitivity_at_fa(budget: float) -> Optional[Dict[str, Any]]:
        passing = [
            r for r in sweep_rows
            if _finite_or(r.get("fa_per_24h_micro"), 1e9) <= float(budget) + 1e-9
        ]
        if not passing:
            return None
        best = max(
            passing,
            key=lambda r: (
                _primary_sens(r),
                -_finite_or(r.get("fa_per_24h_micro"), 1e9),
            ),
        )
        return _row_metric_fields(best)

    def _fa_at_sensitivity(target: float) -> Optional[Dict[str, Any]]:
        passing = [
            r for r in sweep_rows
            if _primary_sens(r) >= float(target) - 1e-12
        ]
        if not passing:
            return None
        best = min(
            passing,
            key=lambda r: (
                _finite_or(r.get("fa_per_24h_micro"), 1e9),
                -_primary_sens(r),
            ),
        )
        return _row_metric_fields(best)

    best_f1_row = None
    if sweep_rows:
        best_f1_row = max(
            sweep_rows,
            key=lambda r: (
                _primary_f1(r),
                -_finite_or(r.get("fa_per_24h_micro"), 1e9),
                _finite_or(r.get("threshold"), -1e9),
            ),
        )

    c5: Dict[str, Any] = {
        "descriptive_test_threshold_sweep": True,
        "not_for_threshold_selection": True,
        "transductive_scale_diagnostic_only": True,
        "sensitivity_at_fa_per_24h_micro": {
            f"{b:g}": _sensitivity_at_fa(b) for b in fa_budgets
        },
        "fa_per_24h_at_sensitivity": {
            f"{target_sensitivity:g}": _fa_at_sensitivity(target_sensitivity)
        },
        "best_event_f1": None,
        "curve": curve,
    }
    if best_f1_row is not None:
        best_f1_metrics = evaluate_event_threshold(
            test_logits, all_idx, cohort, float(best_f1_row["threshold"]), compute_latency=True
        )
        c5["best_event_f1"] = {
            **_row_metric_fields(best_f1_row),
            "detection_latency": best_f1_metrics.get("detection_latency"),
        }

    return {
        "ranking": ranking,
        "c_bests_per_outer_fold": [_sf(x) for x in c_bests] if c_bests else None,
        "conditions": conditions,
        "C5_descriptive_sweep": c5,
    }


def _load_model_bundles(
    logits_dir: Path,
    cid: str,
    *,
    model_filter: Optional[Sequence[str]] = None,
    readout_filter: Optional[Sequence[str]] = None,
) -> Tuple[Dict[str, str], Dict[str, Any]]:
    """Return {model_name: npz_path} plus {'signal_baselines': path} for one cohort."""
    out: Dict[str, str] = {}
    suffix = f"_{cid}.npz"
    for path in sorted(logits_dir.glob(f"*{suffix}")):
        name = path.name[: -len(suffix)]
        if name in ("cohort",):
            continue
        if name == "signal_baselines":
            out["signal_baselines"] = str(path)
            continue
        if model_filter is not None and name not in model_filter:
            continue
        out[name] = str(path)
    if readout_filter:
        ro_filter = set(readout_filter)
        # readout filtering is applied by caller while iterating npz keys; keep paths
        _ = ro_filter
    return out, {}


def _compare_models(
    cohort_results: Dict[str, Any],
    pairs: Sequence[Tuple[str, str]],
    readouts: Sequence[str],
    condition_keys: Sequence[str],
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for a, b in pairs:
        if a not in cohort_results or b not in cohort_results:
            continue
        pair_key = f"{a} -> {b}"
        out[pair_key] = {}
        for rname in readouts:
            ra = cohort_results[a].get("readouts", {}).get(rname)
            rb = cohort_results[b].get("readouts", {}).get(rname)
            if not ra or not rb:
                continue
            rec: Dict[str, Any] = {
                "ranking_a": ra.get("ranking"),
                "ranking_b": rb.get("ranking"),
                "ranking_delta": {
                    k: (
                        None if ra["ranking"].get(k) is None or rb["ranking"].get(k) is None
                        else float(rb["ranking"][k] - ra["ranking"][k])
                    )
                    for k in ("pooled_ap", "pooled_auroc", "patient_macro_ap", "patient_macro_auroc")
                },
                "conditions": {},
            }
            for ck in condition_keys:
                ca = ra.get("conditions", {}).get(ck)
                cb = rb.get("conditions", {}).get(ck)
                if not ca or not cb or "metrics" not in ca or "metrics" not in cb:
                    continue
                ma = ca["metrics"]
                mb = cb["metrics"]
                cmp_keys = (
                    "event_sensitivity_recording_macro",
                    "event_f1_recording_macro",
                    "event_sensitivity_micro",
                    "event_f1_micro",
                    "fa_per_24h_micro",
                    "fa_per_24h_recording_macro",
                    "fa_per_24h_patient_macro",
                )
                rec["conditions"][ck] = {
                    "a": {k: ma.get(k) for k in cmp_keys},
                    "b": {k: mb.get(k) for k in cmp_keys},
                    "delta": {
                        k: (
                            None if ma.get(k) is None or mb.get(k) is None
                            else float(mb[k] - ma[k])
                        )
                        for k in cmp_keys
                    },
                }
            out[pair_key][rname] = rec
    return out


def _fmt(v: Any, digits: int = 2, pct: bool = False) -> str:
    if v is None:
        return "—"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return "—"
    if not math.isfinite(f):
        return "—"
    return f"{f*100:.{digits}f}%" if pct else f"{f:.{digits}f}"


def _fmt_pair(a: Any, b: Any, digits: int = 2) -> str:
    return f"{_fmt(a, digits)} / {_fmt(b, digits)}"


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Seizure Calibration Audit (`CHB-MIT` / `Siena` Confirmation Pilots)",
        "",
        "> **Governance Banner**",
        f"> - `benchmark_role = {payload.get('benchmark_role')}`; `overlap_status = {payload.get('overlap_status')}`.",
        f"> - `background_subsampled = {payload.get('background_subsampled')}` (when `True`, `FA/24h` is a subsampled-background estimate, not a true continuous-record rate).",
        "> - **C1–C4 threshold / Platt selection uses ONLY outer-training-fold inner-OOF logits.**",
        "> - **C5 full test-fold threshold sweep is descriptive only** (`descriptive_test_threshold_sweep=True`, `transductive_scale_diagnostic_only=True`).",
        "> - `fa_per_24h_micro` = total false-alarm events / total monitoring duration * 24; `fa_per_24h_patient_macro` = mean over patients; `fa_per_24h_recording_macro` matches the original per-recording macro average.",
        "> - Event sensitivity / F1 tables use the **recording-macro** aggregation matching the original audit; micro event metrics are retained in JSON. FA/24h shows `micro / recording-macro`.",
        "> - **All-positive collapse warning**: `all_positive_collapse` flags thresholds that mark every test window positive. Because SzCORE merges positive windows (90 s gap), a constant alarm can collapse into one event per recording—especially on Siena where every pilot recording contains a seizure—yielding S=1 / FA=0 artifacts. Do not interpret flagged C3/C5 operating points as detection capability.",
        "> - Conditions suffixed `_nonsaturated` exclude all-positive training thresholds from C1–C3 selection as a supplementary check.",
        "",
    ]

    cohort_keys = ("chb_mit", "siena")
    for cid in cohort_keys:
        cd = payload.get("cohorts", {}).get(cid)
        if not cd:
            continue
        lines += [
            f"## Cohort `{cid}` (`n={cd.get('n_samples')}`, `pos={cd.get('n_positive')}`, `folds={cd.get('n_outer_folds')}`)",
            "",
            "### Model / Readout Calibration Summary",
            "",
            "| Model | Readout | Pooled AP | Pat-AP | Pat-AUC | C0 Sens | C0 F1 | C0 FA24 (micro/macro) | C1 Sens | C1 F1 | C1 FA24 (micro/macro) | C4 Sens | C4 F1 | C4 FA24 (micro/macro) | Latency C0 (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for mname, mres in sorted(cd.get("models", {}).items()):
            for rname, rres in sorted(mres.get("readouts", {}).items()):
                rk = rres.get("ranking", {})
                c0 = rres.get("conditions", {}).get("C0_fixed_prob_0p5", {}).get("metrics", {})
                c1 = rres.get("conditions", {}).get("C1_train_oof_max_event_f1", {}).get("metrics", {})
                c4 = rres.get("conditions", {}).get("C4_platt_calibration", {}).get("metrics", {})
                lat = (c0.get("detection_latency") or {}).get("median_sec")
                lines.append(
                    f"| `{mname}` | `{rname}` | {_fmt(rk.get('pooled_ap'), 3)} | "
                    f"{_fmt(rk.get('patient_macro_ap'), 3)} | {_fmt(rk.get('patient_macro_auroc'), 3)} | "
                    f"{_fmt(c0.get('event_sensitivity_recording_macro'), 1, pct=True)} | "
                    f"{_fmt(c0.get('event_f1_recording_macro'), 3)} | "
                    f"{_fmt_pair(c0.get('fa_per_24h_micro'), c0.get('fa_per_24h_recording_macro'))} | "
                    f"{_fmt(c1.get('event_sensitivity_recording_macro'), 1, pct=True)} | "
                    f"{_fmt(c1.get('event_f1_recording_macro'), 3)} | "
                    f"{_fmt_pair(c1.get('fa_per_24h_micro'), c1.get('fa_per_24h_recording_macro'))} | "
                    f"{_fmt(c4.get('event_sensitivity_recording_macro'), 1, pct=True)} | "
                    f"{_fmt(c4.get('event_f1_recording_macro'), 3)} | "
                    f"{_fmt_pair(c4.get('fa_per_24h_micro'), c4.get('fa_per_24h_recording_macro'))} | "
                    f"{_fmt(lat, 1)} |"
                )
        # signal baselines table
        if cd.get("signal_baselines"):
            lines += [
                "",
                "### Signal Baselines",
                "",
                "| Baseline | Pooled AP | C0 Sens | C0 F1 | C0 FA24 (micro/macro) | C1 Sens | C1 F1 | C1 FA24 (micro/macro) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for rname, rres in sorted(cd["signal_baselines"].items()):
                rk = rres.get("ranking", {})
                c0 = rres.get("conditions", {}).get("C0_fixed_prob_0p5", {}).get("metrics", {})
                c1 = rres.get("conditions", {}).get("C1_train_oof_max_event_f1", {}).get("metrics", {})
                lines.append(
                    f"| `{rname}` | {_fmt(rk.get('pooled_ap'), 3)} | "
                    f"{_fmt(c0.get('event_sensitivity_recording_macro'), 1, pct=True)} | "
                    f"{_fmt(c0.get('event_f1_recording_macro'), 3)} | "
                    f"{_fmt_pair(c0.get('fa_per_24h_micro'), c0.get('fa_per_24h_recording_macro'))} | "
                    f"{_fmt(c1.get('event_sensitivity_recording_macro'), 1, pct=True)} | "
                    f"{_fmt(c1.get('event_f1_recording_macro'), 3)} | "
                    f"{_fmt_pair(c1.get('fa_per_24h_micro'), c1.get('fa_per_24h_recording_macro'))} |"
                )

        # C5 operating points for key readouts
        key_readouts = (
            "R0_mid_last",
            "R0_mid_last_c1",
            "R0_plus_ch_rms_latefusion",
            "R0_plus_rms2",
            "raw_rms_only",
            "raw_rms_only_c1",
        )
        lines += [
            "",
            "### C5 Descriptive Operating Points (Test-Fold Sweep; NOT for Selection)",
            "",
            "| Model | Readout | Sens@1 FA24(micro) | Sens@5 FA24(micro) | Sens@10 FA24(micro) | FA24@80% Sens(micro) | Best Event F1 | Best-F1 Latency (s) | All-pos flag |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ]
        c5_rows = 0
        for mname, mres in sorted(cd.get("models", {}).items()):
            for rname in key_readouts:
                rres = mres.get("readouts", {}).get(rname)
                if not rres:
                    continue
                c5 = rres.get("C5_descriptive_sweep", {})
                s1 = (c5.get("sensitivity_at_fa_per_24h_micro") or {}).get("1") or {}
                s5 = (c5.get("sensitivity_at_fa_per_24h_micro") or {}).get("5") or {}
                s10 = (c5.get("sensitivity_at_fa_per_24h_micro") or {}).get("10") or {}
                fa80 = (c5.get("fa_per_24h_at_sensitivity") or {}).get("0.8") or {}
                bf = c5.get("best_event_f1") or {}
                lat = (bf.get("detection_latency") or {}).get("median_sec")
                flags = [
                    bool((s1 or {}).get("all_positive_collapse")),
                    bool((s5 or {}).get("all_positive_collapse")),
                    bool((s10 or {}).get("all_positive_collapse")),
                    bool((fa80 or {}).get("all_positive_collapse")),
                    bool(bf.get("all_positive_collapse")),
                ]
                flag_s = "yes" if any(flags) else "no"
                lines.append(
                    f"| `{mname}` | `{rname}` | {_fmt(s1.get('event_sensitivity_recording_macro'), 1, pct=True)} | "
                    f"{_fmt(s5.get('event_sensitivity_recording_macro'), 1, pct=True)} | "
                    f"{_fmt(s10.get('event_sensitivity_recording_macro'), 1, pct=True)} | "
                    f"{_fmt(fa80.get('fa_per_24h_micro'), 2)} | {_fmt(bf.get('event_f1_recording_macro'), 3)} | "
                    f"{_fmt(lat, 1)} | {flag_s} |"
                )
                c5_rows += 1
        if c5_rows == 0:
            lines.append("| — | — | — | — | — | — | — | — |")

        # same-readout Step0 comparisons
        comps = cd.get("comparisons") or {}
        if comps:
            lines += [
                "",
                "### Same-Readout Step-0 Comparisons (Matched Readouts; C0 / C1 Event Metrics)",
                "",
                "| Pair | Readout | Δ Pooled AP | Δ Pat-AP | Δ Pat-AUC | Δ C0 Sens | Δ C0 F1 | Δ C0 FA24 (micro/macro) | Δ C1 F1 | Δ C1 FA24 (micro/macro) |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
            for pair_key, pr in sorted(comps.items()):
                for rname, rv in sorted(pr.items()):
                    rd = rv.get("ranking_delta", {})
                    c0 = (rv.get("conditions") or {}).get("C0_fixed_prob_0p5", {}).get("delta", {})
                    c1 = (rv.get("conditions") or {}).get("C1_train_oof_max_event_f1", {}).get("delta", {})
                    lines.append(
                        f"| `{pair_key}` | `{rname}` | {_fmt(rd.get('pooled_ap'), 3)} | "
                        f"{_fmt(rd.get('patient_macro_ap'), 3)} | {_fmt(rd.get('patient_macro_auroc'), 3)} | "
                        f"{_fmt(c0.get('event_sensitivity_recording_macro'), 3, pct=True)} | "
                        f"{_fmt(c0.get('event_f1_recording_macro'), 3)} | "
                        f"{_fmt_pair(c0.get('fa_per_24h_micro'), c0.get('fa_per_24h_recording_macro'))} | "
                        f"{_fmt(c1.get('event_f1_recording_macro'), 3)} | "
                        f"{_fmt_pair(c1.get('fa_per_24h_micro'), c1.get('fa_per_24h_recording_macro'))} |"
                    )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits-dir", type=Path, default=DEFAULT_LOGITS_DIR)
    parser.add_argument("--out-prefix", type=Path, default=DEFAULT_OUT_PREFIX)
    parser.add_argument("--audit-json", type=Path, default=DEFAULT_AUDIT_JSON)
    parser.add_argument("--cohorts", type=str, default="chb_mit,siena")
    parser.add_argument("--models", type=str, default="")
    parser.add_argument("--readouts", type=str, default="")
    parser.add_argument("--target-sensitivity", type=float, default=DEFAULT_TARGET_SENSITIVITY)
    parser.add_argument("--fa-budgets", type=str, default="1,5,10")
    parser.add_argument("--num-thresholds", type=int, default=DEFAULT_NUM_THRESHOLDS)
    parser.add_argument("--compare-pairs", type=str, default="safe_0M=safe_1B_stu,safe_0M=safe_1B_ema")
    args = parser.parse_args()

    cohorts_req = [x.strip() for x in args.cohorts.split(",") if x.strip()]
    model_filter = [x.strip() for x in args.models.split(",") if x.strip()] or None
    readout_filter = [x.strip() for x in args.readouts.split(",") if x.strip()] or None
    fa_budgets = tuple(float(x.strip()) for x in args.fa_budgets.split(",") if x.strip())
    compare_pairs: List[Tuple[str, str]] = []
    for item in [x.strip() for x in args.compare_pairs.split(",") if x.strip()]:
        if "=" in item:
            a, b = item.split("=", 1)
            compare_pairs.append((a.strip(), b.strip()))

    audit_payload: Dict[str, Any] = {}
    if args.audit_json.is_file():
        try:
            audit_payload = json.loads(args.audit_json.read_text(encoding="utf-8"))
        except Exception:
            audit_payload = {}

    payload: Dict[str, Any] = {
        "schema": "neobrainbert-29m-v0-2-seizure-calibration-audit/1",
        "benchmark_role": "confirmation_pilot",
        "overlap_status": "unresolved",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "policy": {
            "C0": "fixed probability 0.5 (logit 0.0)",
            "C1": "outer-train inner-OOF threshold maximizing event F1",
            "C2": "outer-train inner-OOF threshold achieving target sensitivity",
            "C3": "outer-train inner-OOF threshold achieving FA/24h budget",
            "C4": "outer-train inner-OOF Platt calibration applied at 0.5",
            "C5": "descriptive test-fold threshold sweep only (not for selection)",
            "selection_split": "outer_train_inner_oof",
            "test_sweep_transductive_only": True,
        },
        "config": {
            "logits_dir": str(args.logits_dir),
            "target_sensitivity": float(args.target_sensitivity),
            "fa_budgets_per_24h": list(fa_budgets),
            "num_thresholds": int(args.num_thresholds),
            "collar_sec": COLLAR_SEC,
            "merge_gap_sec": MERGE_GAP_SEC,
            "min_duration_sec": MIN_DURATION_SEC,
            "max_fa_per_hour": MAX_FA_PER_HOUR,
        },
        "cohorts": {},
    }

    for cid in cohorts_req:
        cohort = load_cohort(args.logits_dir, cid)
        if cohort is None:
            print(f"[skip] cohort {cid}: missing cohort arrays/meta in {args.logits_dir}", flush=True)
            continue
        meta = cohort["meta"]
        bg_sub = bool(meta.get("background_subsampled", True))
        payload["background_subsampled"] = bg_sub
        payload["background_subsampled_by_cohort"] = payload.get("background_subsampled_by_cohort", {})
        payload["background_subsampled_by_cohort"][cid] = bg_sub

        c_out: Dict[str, Any] = {
            "benchmark_role": "confirmation_pilot",
            "overlap_status": "unresolved",
            "background_subsampled": bg_sub,
            "n_samples": int(meta.get("n_samples", 0)),
            "n_positive": int(meta.get("n_positive", 0)),
            "n_outer_folds": int(meta.get("n_outer_folds", 0)),
            "subjects": list(meta.get("subjects") or []),
            "models": {},
            "signal_baselines": {},
        }
        n_folds_hint = int(meta.get("n_outer_folds", 0))

        paths, _ = _load_model_bundles(
            args.logits_dir, cid, model_filter=model_filter, readout_filter=readout_filter
        )
        print(
            f"[cohort] {cid}: found {len(paths)} bundles "
            f"({sum(1 for k in paths if k != 'signal_baselines')} models + signal baselines)",
            flush=True,
        )
        for bname, bpath in sorted(paths.items()):
            npz = np.load(bpath, allow_pickle=False)
            readouts_available = sorted(
                {
                    k[: -len("__test_logits")]
                    for k in npz.files
                    if k.endswith("__test_logits")
                }
            )
            if readout_filter is not None:
                readouts_available = [r for r in readouts_available if r in set(readout_filter)]
            print(f"  [bundle] {bname}: {len(readouts_available)} readouts", flush=True)
            if bname == "signal_baselines":
                target = c_out["signal_baselines"]
                for rname in readouts_available:
                    target[rname] = calibrate_readout(
                        npz, rname, cohort,
                        target_sensitivity=args.target_sensitivity,
                        fa_budgets=fa_budgets,
                        num_thresholds=args.num_thresholds,
                        n_folds_hint=n_folds_hint,
                    )
                continue
            model_meta: Dict[str, Any] = {}
            if audit_payload:
                am = (
                    audit_payload.get("cohorts", {})
                    .get(cid, {})
                    .get("models", {})
                    .get(bname)
                )
                if isinstance(am, dict):
                    model_meta = {
                        k: am.get(k)
                        for k in ("bundle_dir", "component", "gamma", "posthoc_counterfactual_intervention")
                    }
            out_readouts: Dict[str, Any] = {}
            for rname in readouts_available:
                out_readouts[rname] = calibrate_readout(
                    npz, rname, cohort,
                    target_sensitivity=args.target_sensitivity,
                    fa_budgets=fa_budgets,
                    num_thresholds=args.num_thresholds,
                    n_folds_hint=n_folds_hint,
                )
            c_out["models"][bname] = {
                "source_meta": model_meta,
                "logits_file": bpath,
                "readouts": out_readouts,
            }

        # same-readout comparisons, restricted to standard C0/C1 conditions
        if compare_pairs:
            readouts_for_cmp = (
                readout_filter
                if readout_filter is not None
                else [
                    "R0_mid_last",
                    "R0_mid_last_c1",
                    "R0_plus_ch_rms_latefusion",
                    "R0_plus_rms2",
                    "raw_rms_only",
                    "raw_rms_only_c1",
                    "raw_bandpower",
                    "raw_bandpower_c1",
                ]
            )
            c_out["comparisons"] = _compare_models(
                c_out["models"],
                compare_pairs,
                readouts_for_cmp,
                ("C0_fixed_prob_0p5", "C1_train_oof_max_event_f1"),
            )
        payload["cohorts"][cid] = c_out
        _write_json_atomic(args.out_prefix.with_suffix(".json"), payload)
        print(f"[cohort done] {cid}", flush=True)

    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")
    _write_json_atomic(out_json, payload)
    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

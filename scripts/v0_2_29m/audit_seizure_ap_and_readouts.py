#!/usr/bin/env python3
"""Seizure AP decomposition & readout audit for CHB-MIT and Siena confirmation pilots.

Governance:
  - 3-patient CHB-MIT (chb01,02,03) and 3-patient Siena (PN00,05,09) are
    explicitly tagged ``benchmark_role = "confirmation_pilot"`` (remaining
    patients reserved for true independent confirmation).
  - ``overlap_status = "unresolved"`` (never ``OOD-Unseen``).
  - ``posthoc_gamma < 1.0`` models are strictly tagged
    ``posthoc_counterfactual_intervention = True``.
  - ``within_fold_zscore_pooled_ap`` is strictly tagged
    ``transductive_scale_diagnostic_only = True``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, balanced_accuracy_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from neobert.eeg.eval_suite.datasets import load_chb_mit, load_siena
from neobert.eeg.eval_suite.runner import _eval_szcore_if_seizure
from neobert.eeg.eval_suite.schema import BlockedDatasetResult, EvalEpochDataset, subject_loso_splits
from neobert.eeg.neuroatlas_adapter import load_l1_trunk
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse
from scripts.ablation_5m.eval_spectral_intervention import _extract_taps_general
from scripts.ablation_5m.eval_stage_r_readouts_and_fusion import (
    GRAM_EPS,
    GRAM_SHRINK,
    _batch_gram_np,
    _fit_predict_csp_scores,
)
from scripts.run_alignment_v2_29m import _precompute_windows
from scripts.v0_2_29m.eval_v0_2_milestone_suite import (
    _free_model,
    _resolve_device,
    apply_spectral_gamma,
)

DEFAULT_DATA_ROOT = REPO_ROOT / "evaluation" / "alignment_v2" / "data"
DEFAULT_MODELS = (
    "safe_0M=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000000M:student,"
    "v01_500M=checkpoints/NeoBrainBERT-29M-v0.1/payload/L1/T29_000500M:student,"
    "safe_500M_stu=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M:student,"
    "safe_500M_ema=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M:teacher_ema,"
    "safe_500M_g0=checkpoints/NeoBrainBERT-29M-v0.2/safe/T29V2_000500M:student:0.0"
)
BP_BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0),
)


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _parse_models(raw: str) -> List[Tuple[str, Path, str, float]]:
    out: List[Tuple[str, Path, str, float]] = []
    for item in [x.strip() for x in raw.split(",") if x.strip()]:
        name, rhs = item.split("=", 1)
        parts = rhs.split(":")
        bdir = Path(parts[0].strip())
        comp = parts[1].strip() if len(parts) > 1 else "student"
        gamma = float(parts[2].strip()) if len(parts) > 2 else 1.0
        out.append((name.strip(), bdir, comp, gamma))
    return out


# ---------------------------------------------------------------------------
# Signal-only baselines on raw microvolt windows (bit-exact alignment by key)
# ---------------------------------------------------------------------------
def compute_raw_signal_baselines(signals_uv: np.ndarray, sfreq: float) -> Dict[str, np.ndarray]:
    """Compute RMS-only (C+2), FFT log-bandpower (6*C), and line length (C) features."""
    x = np.asarray(signals_uv, dtype=np.float64)
    n_w, n_ch, n_t = x.shape

    rms_ch = np.sqrt(np.mean(x ** 2, axis=-1))  # (N, C)
    log_rms_ch = np.log(rms_ch + 1e-6)
    rms_feat = np.concatenate(
        [log_rms_ch, log_rms_ch.mean(axis=1, keepdims=True), log_rms_ch.std(axis=1, keepdims=True)],
        axis=1,
    ).astype(np.float32)

    freqs = np.fft.rfftfreq(n_t, d=1.0 / float(sfreq))
    pwr = np.abs(np.fft.rfft(x, axis=-1)) ** 2
    if n_t % 2 == 0 and pwr.shape[-1] > 2:
        pwr[..., 1:-1] *= 2.0
    elif pwr.shape[-1] > 1:
        pwr[..., 1:] *= 2.0
    bp_cols = []
    for lo, hi in BP_BANDS_HZ:
        mk = (freqs >= lo) & (freqs < hi)
        if np.any(mk):
            bp_cols.append(np.log(pwr[..., mk].sum(axis=-1) + 1e-6))
        else:
            bp_cols.append(np.zeros((n_w, n_ch), dtype=np.float64))
    bp_cols.append(np.log(pwr.sum(axis=-1) + 1e-6))
    bandpower = np.concatenate(bp_cols, axis=1).astype(np.float32)

    line_len = np.mean(np.abs(np.diff(x, axis=-1)), axis=-1).astype(np.float32)
    return {
        "raw_rms_only": rms_feat,
        "raw_bandpower": bandpower,
        "raw_line_length": line_len,
    }


def _align_raw_to_native(ds_raw: EvalEpochDataset, ds_nat: EvalEpochDataset) -> np.ndarray:
    key_raw = {
        (r, round(float(s), 4), round(float(e), 4)): i
        for i, (r, s, e) in enumerate(zip(ds_raw.recording_ids, ds_raw.starts_sec.tolist(), ds_raw.ends_sec.tolist()))
    }
    idxs = []
    for r, s, e in zip(ds_nat.recording_ids, ds_nat.starts_sec.tolist(), ds_nat.ends_sec.tolist()):
        k = (r, round(float(s), 4), round(float(e), 4))
        if k not in key_raw:
            raise RuntimeError(f"raw/native alignment mismatch for window {k}")
        idxs.append(key_raw[k])
    return ds_raw.signals_uv[np.asarray(idxs, dtype=np.int64)]


# ---------------------------------------------------------------------------
# Complete AP / drift / precision@recall / SzCORE diagnostic decomposition
# ---------------------------------------------------------------------------
def _precision_at_recall(y_bin: np.ndarray, scores: np.ndarray, target_recall: float) -> Optional[float]:
    if y_bin.sum() == 0 or y_bin.sum() == y_bin.size:
        return None
    prec, rec, _thr = precision_recall_curve(y_bin, scores)
    ok = rec >= float(target_recall)
    if not np.any(ok):
        return None
    return float(np.max(prec[ok]))


def compute_seizure_diagnostics(
    y_true: np.ndarray,
    probs: np.ndarray,
    logits: np.ndarray,
    subject_ids: Sequence[str],
    ds: Optional[EvalEpochDataset] = None,
    *,
    background_subsampled: bool = True,
) -> Dict[str, Any]:
    yt = np.asarray(y_true, dtype=np.int64).reshape(-1)
    pr = np.asarray(probs, dtype=np.float64)
    p1 = pr[:, 1] if pr.ndim == 2 else pr.reshape(-1)
    lg = np.asarray(logits, dtype=np.float64).reshape(-1)
    subjs = np.asarray([str(s) for s in subject_ids])
    yp = (p1 >= 0.5).astype(np.int64)

    pooled_ap = float(average_precision_score(yt, p1)) if np.unique(yt).size >= 2 else float("nan")
    pooled_auroc = float(roc_auc_score(yt, p1)) if np.unique(yt).size >= 2 else float("nan")

    per_patient: Dict[str, Dict[str, Any]] = {}
    pat_aps: List[float] = []
    pat_aucs: List[float] = []
    pat_bas: List[float] = []
    logit_means: List[float] = []
    logit_stds: List[float] = []
    z_logits = np.zeros_like(lg)

    for sid in sorted(np.unique(subjs).tolist()):
        mk = subjs == sid
        ys = yt[mk]
        ps = p1[mk]
        ls = lg[mk]
        yps = yp[mk]
        n_w = int(ys.size)
        n_pos = int(ys.sum())
        prev = float(n_pos / max(n_w, 1))
        has_both = np.unique(ys).size >= 2
        ap_s = float(average_precision_score(ys, ps)) if has_both else None
        auc_s = float(roc_auc_score(ys, ps)) if has_both else None
        ba_s = float(balanced_accuracy_score(ys, yps)) if has_both else None
        if ap_s is not None:
            pat_aps.append(ap_s)
        if auc_s is not None:
            pat_aucs.append(auc_s)
        if ba_s is not None:
            pat_bas.append(ba_s)
        lm = float(np.mean(ls))
        lsd = float(np.std(ls))
        logit_means.append(lm)
        logit_stds.append(max(lsd, 1e-6))
        z_logits[mk] = (ls - lm) / max(lsd, 1e-6)
        per_patient[sid] = {
            "n_windows": n_w,
            "n_pos": n_pos,
            "prevalence": prev,
            "ap": ap_s,
            "ap_over_prevalence": None if (ap_s is None or prev <= 0.0) else float(ap_s / prev),
            "auroc": auc_s,
            "ba": ba_s,
            "precision_at_recall_50": _precision_at_recall(ys, ps, 0.50),
            "precision_at_recall_80": _precision_at_recall(ys, ps, 0.80),
            "prob_mean": float(np.mean(ps)),
            "prob_std": float(np.std(ps)),
            "prob_p95": float(np.quantile(ps, 0.95)),
            "logit_mean": lm,
            "logit_std": lsd,
            "logit_p05": float(np.quantile(ls, 0.05)),
            "logit_p95": float(np.quantile(ls, 0.95)),
            "pos_logit_mean": float(np.mean(ls[ys == 1])) if n_pos > 0 else None,
            "neg_logit_mean": float(np.mean(ls[ys == 0])) if n_pos < n_w else None,
        }

    pat_macro_ap = float(np.mean(pat_aps)) if pat_aps else float("nan")
    pat_macro_auc = float(np.mean(pat_aucs)) if pat_aucs else float("nan")
    subj_macro_ba = float(np.mean(pat_bas)) if pat_bas else float("nan")
    z_pooled_ap = float(average_precision_score(yt, z_logits)) if np.unique(yt).size >= 2 else float("nan")

    out: Dict[str, Any] = {
        "pooled_ap": pooled_ap,
        "pooled_auroc": pooled_auroc,
        "patient_macro_ap": pat_macro_ap,
        "patient_macro_auroc": pat_macro_auc,
        "subject_macro_ba": subj_macro_ba,
        "overall_prevalence": float(yt.mean()),
        "pooled_ap_over_prevalence": float(pooled_ap / max(float(yt.mean()), 1e-12)) if np.isfinite(pooled_ap) else None,
        "per_patient": per_patient,
        "fold_logit_drift": {
            "logit_mean_span": float(max(logit_means) - min(logit_means)) if logit_means else 0.0,
            "logit_std_ratio": float(max(logit_stds) / max(min(logit_stds), 1e-6)) if logit_stds else 1.0,
            "pooled_minus_patient_macro_ap": float(pooled_ap - pat_macro_ap) if (np.isfinite(pooled_ap) and np.isfinite(pat_macro_ap)) else None,
        },
        "within_fold_zscore_pooled_ap": z_pooled_ap,
        "transductive_scale_diagnostic_only": True,
    }
    if ds is not None:
        p2 = pr if pr.ndim == 2 else np.stack([1.0 - p1, p1], axis=1)
        sz = _eval_szcore_if_seizure(ds, p2)
        if sz is not None:
            out["szcore"] = {
                "event_sensitivity": sz.get("event_sensitivity"),
                "event_precision": sz.get("event_precision"),
                "event_f1": sz.get("event_f1"),
                "event_sens_at_fa_auc_szcore": sz.get("event_sens_at_fa_auc_szcore"),
                "fa_per_24h": sz.get("fa_per_24h"),
                "background_subsampled": bool(background_subsampled),
            }
    return out


# ---------------------------------------------------------------------------
# Leak-free linear, late-fusion, and latent-CSP OOF runners
# ---------------------------------------------------------------------------
def _fit_logreg_binary_logits(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, c_val: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    sc = StandardScaler().fit(x_tr)
    clf = LogisticRegression(penalty="l2", C=float(c_val), solver="lbfgs", max_iter=1000, random_state=42)
    clf.fit(sc.transform(x_tr), y_tr)
    lg = clf.decision_function(sc.transform(x_te)).astype(np.float64)
    p1 = 1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0)))
    probs = np.stack([1.0 - p1, p1], axis=1)
    return probs, lg


def _select_c_binary(x_tr: np.ndarray, y_tr: np.ndarray, s_tr: np.ndarray, c_grid: Sequence[float] = (0.01, 0.1, 1.0, 10.0)) -> float:
    uniq_s = np.unique(s_tr)
    if uniq_s.size < 2:
        return 1.0
    n_sp = min(3, int(uniq_s.size))
    scores: Dict[float, List[float]] = {float(c): [] for c in c_grid}
    for ti, vi in GroupKFold(n_splits=n_sp).split(x_tr, y_tr, s_tr):
        if np.unique(y_tr[ti]).size < 2 or np.unique(y_tr[vi]).size < 2:
            continue
        for c in c_grid:
            pr, _ = _fit_logreg_binary_logits(x_tr[ti], y_tr[ti], x_tr[vi], c_val=c)
            scores[float(c)].append(float(average_precision_score(y_tr[vi], pr[:, 1])))
    best_c, best_sc = 1.0, -float("inf")
    for c in c_grid:
        sc = float(np.mean(scores[float(c)])) if scores[float(c)] else -float("inf")
        if sc > best_sc + 1e-12:
            best_sc = sc
            best_c = float(c)
    return best_c


def _sync_outer_fold_ids(splits, n: int) -> np.ndarray:
    fold_ids = np.full(int(n), -1, dtype=np.int64)
    for fi, sp in enumerate(splits):
        fold_ids[np.asarray(sp.test_idx, dtype=np.int64)] = int(fi)
    return fold_ids


def _eval_linear_loso_detail(
    feats: np.ndarray,
    ds: EvalEpochDataset,
    splits,
    *,
    background_subsampled: bool,
    fixed_c: Optional[float] = None,
) -> Dict[str, Any]:
    """LOSO linear probe with optional fixed C and inner-OOF logits saved for calibration.

    ``test_logits`` are outer-fold test predictions (one fold per patient).
    ``inner_folds[fi]`` stores inner patient-grouped OOF logits for the outer training fold
    so thresholds / Platt parameters can be selected without touching the test patient.
    """
    x = np.asarray(feats, dtype=np.float64)
    y = np.asarray(ds.labels, dtype=np.int64)
    subjs = np.asarray(ds.subject_ids)
    n = int(len(y))
    probs = np.zeros((n, 2), dtype=np.float64)
    logits = np.zeros(n, dtype=np.float64)
    fold_ids = _sync_outer_fold_ids(splits, n)
    c_bests: List[float] = []
    inner_folds: List[Dict[str, Any]] = []

    for fi, sp in enumerate(splits):
        tr = np.asarray(sp.train_idx, dtype=np.int64)
        te = np.asarray(sp.test_idx, dtype=np.int64)
        c_best = float(fixed_c) if fixed_c is not None else float(_select_c_binary(x[tr], y[tr], subjs[tr]))
        c_bests.append(c_best)
        pr, lg = _fit_logreg_binary_logits(x[tr], y[tr], x[te], c_val=c_best)
        probs[te] = pr
        logits[te] = lg

        inner_logits = np.full(tr.size, np.nan, dtype=np.float64)
        inner_valid = np.zeros(tr.size, dtype=bool)
        uniq_s = np.unique(subjs[tr])
        if uniq_s.size >= 2:
            n_sp = min(3, int(uniq_s.size))
            for ti, vi in GroupKFold(n_splits=n_sp).split(x[tr], y[tr], subjs[tr]):
                if np.unique(y[tr][ti]).size < 2 or np.unique(y[tr][vi]).size < 2:
                    continue
                _pr_i, lg_i = _fit_logreg_binary_logits(
                    x[tr][ti], y[tr][ti], x[tr][vi], c_val=c_best
                )
                inner_logits[vi] = lg_i
                inner_valid[vi] = True
        inner_folds.append(
            {
                "fold_index": int(fi),
                "train_idx": tr,
                "inner_logits": inner_logits,
                "inner_valid": inner_valid,
            }
        )

    diag = compute_seizure_diagnostics(
        y, probs, logits, ds.subject_ids, ds=ds, background_subsampled=background_subsampled
    )
    return {
        "diagnostics": diag,
        "test_logits": logits,
        "test_probs": probs,
        "outer_fold_ids": fold_ids,
        "c_bests": c_bests,
        "inner_folds": inner_folds,
    }


def _eval_linear_loso(feats: np.ndarray, ds: EvalEpochDataset, splits, *, background_subsampled: bool) -> Dict[str, Any]:
    return _eval_linear_loso_detail(
        feats, ds, splits, background_subsampled=background_subsampled
    )["diagnostics"]


def _eval_linear_loso_fixed_c(
    feats: np.ndarray,
    ds: EvalEpochDataset,
    splits,
    *,
    background_subsampled: bool,
    c_val: float = 1.0,
) -> Dict[str, Any]:
    return _eval_linear_loso_detail(
        feats, ds, splits, background_subsampled=background_subsampled, fixed_c=float(c_val)
    )


def _eval_late_fusion_loso_detail(
    feats_r0: np.ndarray,
    feats_rms: np.ndarray,
    ds: EvalEpochDataset,
    splits,
    *,
    background_subsampled: bool,
) -> Dict[str, Any]:
    """Leak-free outer-train inner-OOF logit stacking of R0 + raw_rms_only.

    Also produces inner-OOF fusion logits on each outer training fold (by cross-validating
    the second-level stacker over the outer-train base OOF logits) for threshold/Platt calibration.
    """
    xa = np.asarray(feats_r0, dtype=np.float64)
    xb = np.asarray(feats_rms, dtype=np.float64)
    y = np.asarray(ds.labels, dtype=np.int64)
    subjs = np.asarray(ds.subject_ids)
    n = int(len(y))
    probs = np.zeros((n, 2), dtype=np.float64)
    logits = np.zeros(n, dtype=np.float64)
    fold_ids = _sync_outer_fold_ids(splits, n)
    inner_folds: List[Dict[str, Any]] = []

    for fi, sp in enumerate(splits):
        tr = np.asarray(sp.train_idx, dtype=np.int64)
        te = np.asarray(sp.test_idx, dtype=np.int64)
        s_tr = subjs[tr]
        uniq_s = np.unique(s_tr)
        if uniq_s.size >= 2:
            oof_a = np.zeros(tr.size, dtype=np.float64)
            oof_b = np.zeros(tr.size, dtype=np.float64)
            valid_oof = np.zeros(tr.size, dtype=bool)
            for ti, vi in GroupKFold(n_splits=min(3, int(uniq_s.size))).split(xa[tr], y[tr], s_tr):
                if np.unique(y[tr][ti]).size < 2:
                    continue
                _, oof_a[vi] = _fit_logreg_binary_logits(xa[tr][ti], y[tr][ti], xa[tr][vi], c_val=1.0)
                _, oof_b[vi] = _fit_logreg_binary_logits(xb[tr][ti], y[tr][ti], xb[tr][vi], c_val=1.0)
                valid_oof[vi] = True
            z_tr = np.stack([oof_a[valid_oof], oof_b[valid_oof]], axis=1)
            y_z = y[tr][valid_oof]
        else:
            z_tr = np.zeros((0, 2), dtype=np.float64)
            y_z = np.zeros(0, dtype=np.int64)
            valid_oof = np.zeros(tr.size, dtype=bool)
        _, te_a = _fit_logreg_binary_logits(xa[tr], y[tr], xa[te], c_val=1.0)
        _, te_b = _fit_logreg_binary_logits(xb[tr], y[tr], xb[te], c_val=1.0)
        z_te = np.stack([te_a, te_b], axis=1)
        if y_z.size >= 4 and np.unique(y_z).size >= 2:
            pr, lg = _fit_logreg_binary_logits(z_tr, y_z, z_te, c_val=1.0)
        else:
            lg = 0.5 * (te_a + te_b)
            p1 = 1.0 / (1.0 + np.exp(-np.clip(lg, -50.0, 50.0)))
            pr = np.stack([1.0 - p1, p1], axis=1)
        probs[te] = pr
        logits[te] = lg

        inner_logits = np.full(tr.size, np.nan, dtype=np.float64)
        inner_valid = np.zeros(tr.size, dtype=bool)
        if valid_oof.any():
            s_z = s_tr[valid_oof]
            uniq_z = np.unique(s_z)
            if uniq_z.size >= 2 and y_z.size >= 4 and np.unique(y_z).size >= 2:
                pos_valid = np.nonzero(valid_oof)[0]
                for zi, zv in GroupKFold(n_splits=min(3, int(uniq_z.size))).split(z_tr, y_z, s_z):
                    if np.unique(y_z[zi]).size < 2 or np.unique(y_z[zv]).size < 2:
                        continue
                    _pr_z, lg_z = _fit_logreg_binary_logits(z_tr[zi], y_z[zi], z_tr[zv], c_val=1.0)
                    pos = pos_valid[zv]
                    inner_logits[pos] = lg_z
                    inner_valid[pos] = True
        inner_folds.append(
            {
                "fold_index": int(fi),
                "train_idx": tr,
                "inner_logits": inner_logits,
                "inner_valid": inner_valid,
            }
        )

    diag = compute_seizure_diagnostics(
        y, probs, logits, ds.subject_ids, ds=ds, background_subsampled=background_subsampled
    )
    return {
        "diagnostics": diag,
        "test_logits": logits,
        "test_probs": probs,
        "outer_fold_ids": fold_ids,
        "c_bests": [1.0] * len(splits),
        "inner_folds": inner_folds,
    }


def _eval_late_fusion_loso(
    feats_r0: np.ndarray,
    feats_rms: np.ndarray,
    ds: EvalEpochDataset,
    splits,
    *,
    background_subsampled: bool,
) -> Dict[str, Any]:
    return _eval_late_fusion_loso_detail(
        feats_r0, feats_rms, ds, splits, background_subsampled=background_subsampled
    )["diagnostics"]


def _eval_latent_csp_loso_detail(
    g_tc: np.ndarray,
    ds: EvalEpochDataset,
    splits,
    *,
    background_subsampled: bool,
) -> Dict[str, Any]:
    gm = np.asarray(g_tc, dtype=np.float64)
    trs = np.maximum(np.trace(gm, axis1=1, axis2=2), 1e-12)
    g_tn = gm / trs[:, None, None]
    y = np.asarray(ds.labels, dtype=np.int64)
    subjs = np.asarray(ds.subject_ids)
    n = int(len(y))
    probs = np.zeros((n, 2), dtype=np.float64)
    logits = np.zeros(n, dtype=np.float64)
    fold_ids = _sync_outer_fold_ids(splits, n)
    inner_folds: List[Dict[str, Any]] = []

    for fi, sp in enumerate(splits):
        tr = np.asarray(sp.train_idx, dtype=np.int64)
        te = np.asarray(sp.test_idx, dtype=np.int64)
        _preds, lg_2, pr_2 = _fit_predict_csp_scores(gm[tr], g_tn[tr], y[tr], gm[te], n_cls=2)
        probs[te] = pr_2
        logits[te] = (lg_2[:, 1] - lg_2[:, 0]).astype(np.float64)

        inner_logits = np.full(tr.size, np.nan, dtype=np.float64)
        inner_valid = np.zeros(tr.size, dtype=bool)
        uniq_s = np.unique(subjs[tr])
        if uniq_s.size >= 2:
            for ti, vi in GroupKFold(n_splits=min(3, int(uniq_s.size))).split(gm[tr], y[tr], subjs[tr]):
                if np.unique(y[tr][ti]).size < 2:
                    continue
                _p, lg_i, _pr_i = _fit_predict_csp_scores(
                    gm[tr][ti], g_tn[tr][ti], y[tr][ti], gm[tr][vi], n_cls=2
                )
                inner_logits[vi] = (lg_i[:, 1] - lg_i[:, 0]).astype(np.float64)
                inner_valid[vi] = True
        inner_folds.append(
            {
                "fold_index": int(fi),
                "train_idx": tr,
                "inner_logits": inner_logits,
                "inner_valid": inner_valid,
            }
        )

    diag = compute_seizure_diagnostics(
        y, probs, logits, ds.subject_ids, ds=ds, background_subsampled=background_subsampled
    )
    return {
        "diagnostics": diag,
        "test_logits": logits,
        "test_probs": probs,
        "outer_fold_ids": fold_ids,
        "c_bests": [float("nan")] * len(splits),
        "inner_folds": inner_folds,
    }


def _eval_latent_csp_loso(g_tc: np.ndarray, ds: EvalEpochDataset, splits, *, background_subsampled: bool) -> Dict[str, Any]:
    return _eval_latent_csp_loso_detail(
        g_tc, ds, splits, background_subsampled=background_subsampled
    )["diagnostics"]


def _extract_model_seizure_feats(
    model: torch.nn.Module,
    precomp,
    ch_names: Sequence[str],
    dev: torch.device,
    *,
    batch_size: int = 8,
) -> Dict[str, Any]:
    patches_l, coords_l, valid_l, rms_l = precomp
    n = len(patches_l)
    num_layers = int(model.config.num_hidden_layers)
    mid_idx = max(0, num_layers // 2 - 1)
    p_arr = torch.stack(patches_l, dim=0).numpy()
    c_arr = torch.stack(coords_l, dim=0).numpy()
    v_arr = torch.stack(valid_l, dim=0).numpy()
    vm_d, sd_d, g_d = _extract_taps_general(
        model, p_arr, c_arr, v_arr, ch_names, dev,
        tap_map_fn=lambda st, _cap, mi=mid_idx, nl=num_layers: {"mid": st[mi], "last": st[nl]},
        tap_names=("mid", "last"),
        batch_size=batch_size,
    )
    rms2 = np.stack(rms_l, axis=0).astype(np.float32)
    return {"vm": vm_d, "sd": sd_d, "gram": g_d, "rms2": rms2}


def _save_cohort_logits_arrays(
    logits_dir: Path,
    cid: str,
    ds: EvalEpochDataset,
    splits,
    *,
    background_subsampled: bool,
    max_bg_windows: Optional[int],
) -> None:
    """Persist per-window cohort arrays + event metadata for CPU calibration post-processing."""
    logits_dir.mkdir(parents=True, exist_ok=True)
    fold_ids = _sync_outer_fold_ids(splits, len(ds))
    np.savez_compressed(
        str(logits_dir / f"cohort_{cid}.npz"),
        labels=np.asarray(ds.labels, dtype=np.int64),
        subject_ids=np.asarray(ds.subject_ids, dtype=str),
        recording_ids=np.asarray(ds.recording_ids, dtype=str),
        starts_sec=np.asarray(ds.starts_sec, dtype=np.float64),
        ends_sec=np.asarray(ds.ends_sec, dtype=np.float64),
        fold_ids=fold_ids,
    )
    ev_map = ds.metadata.get("events_by_recording", {}) or {}
    dur_map = ds.metadata.get("duration_hours_by_recording", {}) or {}
    meta = {
        "cohort": cid,
        "n_samples": int(len(ds)),
        "n_positive": int((np.asarray(ds.labels) == 1).sum()),
        "subjects": sorted(set(str(x) for x in ds.subject_ids)),
        "n_outer_folds": int(len(splits)),
        "background_subsampled": bool(background_subsampled),
        "max_bg_windows_per_file": max_bg_windows,
        "events_by_recording": {
            str(k): [[float(a), float(b)] for a, b in v] for k, v in ev_map.items()
        },
        "duration_hours_by_recording": {str(k): float(v) for k, v in dur_map.items()},
    }
    (logits_dir / f"cohort_{cid}_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def _save_logits_bundle(path: Path, detail_map: Dict[str, Dict[str, Any]]) -> None:
    """Persist OOF test logits and inner-OOF train-fold logits for all readouts of one model/cohort."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays: Dict[str, np.ndarray] = {}
    for rname, det in detail_map.items():
        arrays[f"{rname}__test_logits"] = np.asarray(det["test_logits"], dtype=np.float64)
        c_bests = det.get("c_bests") or []
        arrays[f"{rname}__c_bests"] = np.asarray(c_bests, dtype=np.float64)
        for fi, inner in enumerate(det.get("inner_folds") or []):
            arrays[f"{rname}__fold{fi}__train_idx"] = np.asarray(inner["train_idx"], dtype=np.int64)
            arrays[f"{rname}__fold{fi}__inner_logits"] = np.asarray(
                inner["inner_logits"], dtype=np.float64
            )
            arrays[f"{rname}__fold{fi}__inner_valid"] = np.asarray(
                inner["inner_valid"], dtype=bool
            )
    np.savez_compressed(str(path), **arrays)


def _render_md(payload: Dict[str, Any]) -> str:
    lines: List[str] = [
        "# Seizure AP Decomposition & Readout Audit (`CHB-MIT`, `Siena` Confirmation Pilots)",
        "",
        "> **Governance Banner**",
        "> - `benchmark_role = confirmation_pilot` (3-patient `chb01,02,03` & `PN00,05,09`; remaining patients reserved for independent confirmation).",
        "> - `overlap_status = unresolved`.",
        "> - `within_fold_zscore_pooled_ap` is **transductive scale diagnostic only** (`transductive_scale_diagnostic_only = True`).",
        f"> - `background_subsampled = {payload.get('background_subsampled')}` (when `True`, treat `FA/24h` as subsampled estimate only; rerun with `--full-continuous-fa` for true continuous `FA/24h`).",
        "> - Readouts suffixed `_c1` are fixed-`C=1` linear controls (single-model R0 and raw-signal baselines); they isolate the fusion benefit from inner-fold AP hyperparameter selection.",
        f"> - Per-window outer-test and inner-train-OOF logits are saved under `{payload.get('logits_dir')}` for the CPU `Seizure Calibration Audit` (`C0-C5`).",
        "",
    ]
    for cid in ("chb_mit", "siena"):
        cd = payload.get("cohorts", {}).get(cid)
        if not cd:
            continue
        lines += [
            f"## Cohort: `{cid}` (`n={cd['n_samples']}`, `pos={cd['n_positive']}`, `subjs={cd['n_subjects']}`)",
            "",
            "| Model / Signal | Readout | Pooled AP | Pat-Macro AP | Z-Logit AP* | Pooled AUC | Pat-Macro AUC | BA% | Logit Span | `FA/24h` |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for bname, bres in sorted(cd.get("signal_baselines", {}).items()):
            lines.append(
                f"| `signal` | `{bname}` | {bres['pooled_ap']:.3f} | {bres['patient_macro_ap']:.3f} | "
                f"{bres['within_fold_zscore_pooled_ap']:.3f} | {bres['pooled_auroc']:.3f} | "
                f"{bres['patient_macro_auroc']:.3f} | {bres['subject_macro_ba']*100:.1f} | "
                f"{bres['fold_logit_drift']['logit_mean_span']:.2f} | "
                f"{(bres.get('szcore') or {}).get('fa_per_24h', float('nan')):.1f} |"
            )
        for mname, mres in cd.get("models", {}).items():
            tag = f"`{mname}`*" if mres.get("posthoc_counterfactual_intervention") else f"`{mname}`"
            for rname, rres in mres.get("readouts", {}).items():
                lines.append(
                    f"| {tag} | `{rname}` | {rres['pooled_ap']:.3f} | {rres['patient_macro_ap']:.3f} | "
                    f"{rres['within_fold_zscore_pooled_ap']:.3f} | {rres['pooled_auroc']:.3f} | "
                    f"{rres['patient_macro_auroc']:.3f} | {rres['subject_macro_ba']*100:.1f} | "
                    f"{rres['fold_logit_drift']['logit_mean_span']:.2f} | "
                    f"{(rres.get('szcore') or {}).get('fa_per_24h', float('nan')):.1f} |"
                )
        lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=str, default=DEFAULT_MODELS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--full-continuous-fa", action="store_true")
    parser.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    parser.add_argument("--out-prefix", type=Path, default=REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "seizure_ap_audit")
    parser.add_argument(
        "--logits-dir",
        type=Path,
        default=REPO_ROOT / "evaluation" / "v0_2_29m" / "diagnostics" / "seizure_ap_logits",
        help="Directory for per-window OOF and inner-train-OOF logits (CPU calibration input).",
    )
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    dev = _resolve_device(args.device)
    model_specs = _parse_models(args.models)
    max_bg = None if args.full_continuous_fa else 180
    bg_sub = not args.full_continuous_fa
    out_json = args.out_prefix.with_suffix(".json")
    out_md = args.out_prefix.with_suffix(".md")

    payload: Dict[str, Any] = (
        json.loads(out_json.read_text(encoding="utf-8"))
        if (args.resume and out_json.is_file())
        else {
            "schema": "neobrainbert-29m-v0-2-seizure-ap-audit/1",
            "benchmark_role": "confirmation_pilot",
            "overlap_status": "unresolved",
            "background_subsampled": bg_sub,
            "created_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "cohorts": {},
        }
    )
    payload["logits_dir"] = str(args.logits_dir)
    payload["logits_schema"] = "per-window outer-test logits + inner-train-OOF logits v1"

    ref_trunk, _, _ = load_l1_trunk(model_specs[0][1], component="student", device=torch.device("cpu"))
    cohort_loaders = [
        (
            "chb_mit",
            lambda pm: load_chb_mit(
                data_dir=args.data_root / "chb_mit", patients=("chb01", "chb02", "chb03"),
                max_sz_files_per_patient=2, max_bg_files_per_patient=1,
                max_bg_windows_per_file=max_bg, preprocess_mode=pm, confound_filter="none", download=False,
            ),
        ),
        (
            "siena",
            lambda pm: load_siena(
                data_dir=args.data_root / "siena", patients=("PN00", "PN05", "PN09"),
                max_files_per_patient=2, max_bg_windows_per_file=max_bg,
                exclude_files=("PN00-3.edf",), max_download_mb=600.0,
                preprocess_mode=pm, confound_filter="none", download=False,
            ),
        ),
    ]

    caches: Dict[str, Dict[str, Any]] = {}
    try:
        for cid, loader in cohort_loaders:
            ds_nat = loader("native_p2")
            ds_raw = loader("raw_epoch")
            if isinstance(ds_nat, BlockedDatasetResult) or isinstance(ds_raw, BlockedDatasetResult):
                print(f"[skip-cohort] {cid} blocked", flush=True)
                continue
            raw_aligned = _align_raw_to_native(ds_raw, ds_nat)
            sig_feats = compute_raw_signal_baselines(raw_aligned, ds_raw.sfreq)
            del ds_raw, raw_aligned
            sps = subject_loso_splits(ds_nat.subject_ids, val_frac=0.0, seed=42)
            precomp = _precompute_windows(ref_trunk, ds_nat, confound_filter="none", dev=torch.device("cpu"))
            c_entry = payload["cohorts"].setdefault(
                cid,
                {
                    "benchmark_role": "confirmation_pilot",
                    "overlap_status": "unresolved",
                    "n_samples": int(len(ds_nat)),
                    "n_positive": int((ds_nat.labels == 1).sum()),
                    "n_subjects": int(len(ds_nat.unique_subjects)),
                    "signal_baselines": {},
                    "signal_baselines_c1": {},
                    "models": {},
                },
            )
            c_entry.setdefault("signal_baselines_c1", {})
            _save_cohort_logits_arrays(
                args.logits_dir,
                cid,
                ds_nat,
                sps,
                background_subsampled=bg_sub,
                max_bg_windows=max_bg,
            )
            sig_details: Dict[str, Dict[str, Any]] = {}
            for bname, bf in sig_feats.items():
                det = _eval_linear_loso_detail(bf, ds_nat, sps, background_subsampled=bg_sub)
                sig_details[bname] = det
                if not (args.resume and bname in c_entry["signal_baselines"]):
                    c_entry["signal_baselines"][bname] = det["diagnostics"]
                det_c1 = _eval_linear_loso_fixed_c(
                    bf, ds_nat, sps, background_subsampled=bg_sub, c_val=1.0
                )
                sig_details[f"{bname}_c1"] = det_c1
                c_entry["signal_baselines_c1"][f"{bname}_c1"] = det_c1["diagnostics"]
            _save_logits_bundle(args.logits_dir / f"signal_baselines_{cid}.npz", sig_details)
            _write_json_atomic(out_json, payload)
            caches[cid] = {"ds": ds_nat, "splits": sps, "precomp": precomp, "raw_rms_only": sig_feats["raw_rms_only"]}
    finally:
        _free_model(ref_trunk, torch.device("cpu"))

    for mname, bdir, comp, gamma in model_specs:
        need = any(
            (
                mname not in payload["cohorts"][cid]["models"]
                or not (args.logits_dir / f"{mname}_{cid}.npz").is_file()
            )
            for cid in caches
        )
        if args.resume and not need:
            print(f"[skip] {mname}: already complete (including logits)", flush=True)
            continue
        print(f"[load] {mname}: {bdir} ({comp}, gamma={gamma}) on {dev}", flush=True)
        model, _, _ = load_l1_trunk(bdir, component=comp, device=dev)
        if dev.type == "mps":
            _disable_sparse(model)
        model.eval()
        try:
            with apply_spectral_gamma(model, gamma):
                for cid, cc in caches.items():
                    logits_path = args.logits_dir / f"{mname}_{cid}.npz"
                    if (
                        args.resume
                        and mname in payload["cohorts"][cid]["models"]
                        and logits_path.is_file()
                    ):
                        print(
                            f"  [resume-skip] {mname}/{cid} (metrics + logits present)",
                            flush=True,
                        )
                        continue
                    t0 = time.perf_counter()
                    ext = _extract_model_seizure_feats(model, cc["precomp"], cc["ds"].channel_names, dev)
                    vm_m, vm_l = ext["vm"]["mid"], ext["vm"]["last"]
                    vm_ml = np.concatenate([vm_m, vm_l], axis=1)
                    r2_m = np.concatenate([vm_m, ext["sd"]["mid"]], axis=1)
                    r2_l = np.concatenate([vm_l, ext["sd"]["last"]], axis=1)
                    r2_ml = np.concatenate([vm_ml, ext["sd"]["mid"], ext["sd"]["last"]], axis=1)
                    ds, sps = cc["ds"], cc["splits"]
                    details = {
                        "R0_mid": _eval_linear_loso_detail(vm_m, ds, sps, background_subsampled=bg_sub),
                        "R0_mid_c1": _eval_linear_loso_fixed_c(
                            vm_m, ds, sps, background_subsampled=bg_sub, c_val=1.0
                        ),
                        "R0_last": _eval_linear_loso_detail(vm_l, ds, sps, background_subsampled=bg_sub),
                        "R0_last_c1": _eval_linear_loso_fixed_c(
                            vm_l, ds, sps, background_subsampled=bg_sub, c_val=1.0
                        ),
                        "R0_mid_last": _eval_linear_loso_detail(vm_ml, ds, sps, background_subsampled=bg_sub),
                        "R0_mid_last_c1": _eval_linear_loso_fixed_c(
                            vm_ml, ds, sps, background_subsampled=bg_sub, c_val=1.0
                        ),
                        "R0_plus_rms2": _eval_linear_loso_detail(
                            np.concatenate([vm_ml, ext["rms2"]], axis=1),
                            ds, sps, background_subsampled=bg_sub,
                        ),
                        "R0_plus_ch_rms_latefusion": _eval_late_fusion_loso_detail(
                            vm_ml, cc["raw_rms_only"], ds, sps, background_subsampled=bg_sub
                        ),
                        "R2_mid": _eval_linear_loso_detail(r2_m, ds, sps, background_subsampled=bg_sub),
                        "R2_last": _eval_linear_loso_detail(r2_l, ds, sps, background_subsampled=bg_sub),
                        "R2_mid_last": _eval_linear_loso_detail(r2_ml, ds, sps, background_subsampled=bg_sub),
                        "R6_mid_csp_lda": _eval_latent_csp_loso_detail(
                            ext["gram"]["mid"], ds, sps, background_subsampled=bg_sub
                        ),
                        "R6_last_csp_lda": _eval_latent_csp_loso_detail(
                            ext["gram"]["last"], ds, sps, background_subsampled=bg_sub
                        ),
                    }
                    _save_logits_bundle(logits_path, details)
                    readouts = {k: v["diagnostics"] for k, v in details.items()}
                    payload["cohorts"][cid]["models"][mname] = {
                        "bundle_dir": str(bdir),
                        "component": comp,
                        "gamma": float(gamma),
                        "posthoc_counterfactual_intervention": abs(gamma - 1.0) > 1e-12,
                        "logits_file": str(logits_path),
                        "readouts": readouts,
                    }
                    payload["updated_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
                    _write_json_atomic(out_json, payload)
                    print(
                        f"  [done] {mname}/{cid} ({time.perf_counter()-t0:.1f}s) | "
                        f"R0_ml AP={readouts['R0_mid_last']['pooled_ap']:.3f}/pat={readouts['R0_mid_last']['patient_macro_ap']:.3f} | "
                        f"R2_ml AP={readouts['R2_mid_last']['pooled_ap']:.3f} | R6_mid AP={readouts['R6_mid_csp_lda']['pooled_ap']:.3f}",
                        flush=True,
                    )
        finally:
            _free_model(model, dev)

    out_md.write_text(_render_md(payload), encoding="utf-8")
    print(f"[complete] wrote {out_json} and {out_md}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

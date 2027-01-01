#!/usr/bin/env python3
"""Pure-CPU traditional BCI baselines & few-shot calibration efficiency metrics.

Exact protocol parity with Part 4 of scripts/ablation_5m/eval_bnci_eog_and_fewshot.py:
  - Test set strictly fixed to Self E per subject (A01..A09)
  - Same budgets & exact RNG seeds (1000*sd+b+s, 2000*sd+b+s, 3000*sd+sh+s)
  - Evaluates BOTH B3_mi_8_30 (8-30 Hz) and B0_native (0.5-45 Hz, notch 50/60)

Baselines (zero extra packages, zero target-test leakage):
  - CSP + Weighted Shrinkage LDA (m=3 pairs; exact sample-weighted shrinkage LDA)
  - Riemannian Log-Euclidean TS + LR (Arsigny 2006 / Barachant 2013): closed-form
    precomputed logm(P_i) tangent vectors (exact Log-Euclidean geodesic norm)
  - Riemannian Log-Euclidean MDM (nearest weighted class Fréchet mean in logm space)
  - Exact AIRM Karcher TS + LR parity check on other8_full & selfT_max (sd=0)
  - Optional compact PyTorch EEGNet-8,2 (--run-eegnet; skipped with --skip-eegnet)

Efficiency Metrics (combined with existing bnci_eog_and_fewshot.json Part 4):
  - Calibration Sample Savings Rate R = 1 - N_pretrained / N_random
  - Low-Label Log-Shot AUC over shots in [4, 32] (log2(shots)/3.0) and over [0, 32]
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from scipy.linalg import eigh
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.preprocess import preprocess_native_recording, slice_native_epoch
from scripts.ablation_5m.eval_bnci2014_001_matrix import _load_bnci_sessions
from scripts.ablation_5m.eval_bnci_eog_and_fewshot import C_GRID_FAST, _stratified_budget_idx

FEWSHOT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "bnci_eog_and_fewshot.json"
OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "bnci_baselines_and_efficiency.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "BNCI_FEWSHOT_CURVE_AND_BASELINES.md"

TRIU_I, TRIU_J = np.triu_indices(22)
TRIU_SCALE = np.where(TRIU_I == TRIU_J, 1.0, math.sqrt(2.0)).astype(np.float64)


# ---------------------------------------------------------------------------
# SPD covariance, Log-Euclidean & warm-started AIRM Riemannian primitives
# ---------------------------------------------------------------------------
def _oas_cov_single(x: np.ndarray) -> np.ndarray:
    """Oracle Approximating Shrinkage (OAS) SPD covariance for (C, T)."""
    xc = x.astype(np.float64) - x.astype(np.float64).mean(axis=1, keepdims=True)
    c, t = xc.shape
    s = (xc @ xc.T) / max(1, t - 1)
    s = 0.5 * (s + s.T)
    tr = float(np.trace(s))
    if not np.isfinite(tr) or tr <= 1e-12:
        return np.eye(c, dtype=np.float64)
    mu = tr / float(c)
    s_norm2 = float(np.sum(s * s))
    tr2 = tr * tr
    num = (1.0 - 2.0 / c) * s_norm2 + tr2
    den = (t + 1.0 - 2.0 / c) * (s_norm2 - tr2 / c)
    rho = 1.0 if den <= 1e-20 else float(np.clip(num / den, 0.0, 1.0))
    cov = (1.0 - rho) * s + rho * mu * np.eye(c, dtype=np.float64)
    eps = max(1e-6 * mu, 1e-10)
    cov[np.diag_indices(c)] += eps
    return cov


def _spd_powm(mat: np.ndarray, p: float) -> np.ndarray:
    vals, vecs = eigh(0.5 * (mat + mat.T))
    vals = np.maximum(vals, 1e-12)
    return (vecs * (vals ** p)) @ vecs.T


def _spd_expm(mat: np.ndarray) -> np.ndarray:
    vals, vecs = eigh(0.5 * (mat + mat.T))
    vals = np.clip(vals, -30.0, 30.0)
    return (vecs * np.exp(vals)) @ vecs.T


def _precompute_log_euclid(covs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Batched logm(C_i) -> (log_covs [N,22,22], le_feats [N,253])."""
    ew, ev = np.linalg.eigh(covs)
    ew = np.maximum(ew, 1e-12)
    log_covs = (ev * np.log(ew)[:, None, :]) @ np.swapaxes(ev, -1, -2)
    log_covs = 0.5 * (log_covs + np.swapaxes(log_covs, -1, -2))
    le_feats = (log_covs[:, TRIU_I, TRIU_J] * TRIU_SCALE[None, :]).astype(np.float64)
    return log_covs, le_feats


def _riemannian_mean_airm(
    covs: np.ndarray,
    log_covs: np.ndarray,
    weights: Optional[np.ndarray] = None,
    *,
    max_iter: int = 8,
    tol: float = 1e-4,
) -> np.ndarray:
    """Exact AIRM Karcher/Fréchet mean warm-started from Log-Euclidean mean."""
    n = covs.shape[0]
    if weights is None:
        w = np.full(n, 1.0 / n, dtype=np.float64)
    else:
        w = np.asarray(weights, dtype=np.float64)
        w = w / max(float(w.sum()), 1e-12)
    m_log = np.tensordot(w, log_covs, axes=(0, 0))
    m = _spd_expm(0.5 * (m_log + m_log.T))
    if n == 1:
        return m
    for _ in range(max_iter):
        vm, um = eigh(0.5 * (m + m.T))
        vm = np.maximum(vm, 1e-12)
        m_sqrt = (um * np.sqrt(vm)) @ um.T
        m_isqrt = (um / np.sqrt(vm)) @ um.T
        whitened = m_isqrt @ covs @ m_isqrt
        whitened = 0.5 * (whitened + np.swapaxes(whitened, -1, -2))
        ew, ev = np.linalg.eigh(whitened)
        ew = np.maximum(ew, 1e-12)
        logw = (ev * np.log(ew)[:, None, :]) @ np.swapaxes(ev, -1, -2)
        j = np.tensordot(w, logw, axes=(0, 0))
        j = 0.5 * (j + j.T)
        crit = float(np.linalg.norm(j, ord="fro"))
        m = m_sqrt @ _spd_expm(j) @ m_sqrt
        m = 0.5 * (m + m.T)
        if crit < tol:
            break
    return m


def _tangent_project_airm(covs: np.ndarray, m_ref: np.ndarray) -> np.ndarray:
    """Barachant (2012) AIRM tangent space projection -> (N, 253) via BLAS `@`."""
    m_isqrt = _spd_powm(m_ref, -0.5)
    whitened = m_isqrt @ covs @ m_isqrt
    whitened = 0.5 * (whitened + np.swapaxes(whitened, -1, -2))
    ew, ev = np.linalg.eigh(whitened)
    ew = np.maximum(ew, 1e-12)
    logw = (ev * np.log(ew)[:, None, :]) @ np.swapaxes(ev, -1, -2)
    return (logw[:, TRIU_I, TRIU_J] * TRIU_SCALE[None, :]).astype(np.float64)


def _standardize_weighted(
    x_tr: np.ndarray,
    x_te: np.ndarray,
    sample_weight: Optional[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray]:
    if sample_weight is None:
        sc = StandardScaler()
        return sc.fit_transform(x_tr), sc.transform(x_te)
    w = np.asarray(sample_weight, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    mean = w @ x_tr
    diff = x_tr - mean[None, :]
    var = w @ (diff * diff)
    std = np.sqrt(np.maximum(var, 0.0))
    std = np.where(std < 1e-8, 1.0, std)
    return diff / std[None, :], (x_te - mean[None, :]) / std[None, :]


def _fit_predict_ts_lr_from_feats(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: Optional[np.ndarray],
    x_te: np.ndarray,
    n_cls: int,
    *,
    sample_weight: Optional[np.ndarray] = None,
    fixed_c: Optional[float] = None,
    seed: int = 42,
) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if fixed_c is not None:
            xs_tr, xs_te = _standardize_weighted(x_tr, x_te, sample_weight)
            clf = LogisticRegression(
                penalty="l2", C=fixed_c, solver="lbfgs", max_iter=300, tol=1e-3, random_state=seed
            )
            clf.fit(xs_tr, y_tr, sample_weight=sample_weight)
            return clf.predict(xs_te)
        if g_tr is not None and len(np.unique(g_tr)) >= 2:
            ns = min(3, len(np.unique(g_tr)))
            inner = list(GroupKFold(n_splits=ns).split(x_tr, y_tr, g_tr))
        else:
            min_cnt = int(np.min(np.bincount(y_tr, minlength=n_cls)))
            ns = max(2, min(3, min_cnt))
            inner = list(StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed).split(x_tr, y_tr))
        scores = {c: [] for c in C_GRID_FAST}
        for ti, vi in inner:
            if np.unique(y_tr[ti]).size < n_cls:
                continue
            sc_i = StandardScaler()
            xti = sc_i.fit_transform(x_tr[ti])
            xvi = sc_i.transform(x_tr[vi])
            yvi = y_tr[vi]
            gvi = None if g_tr is None else g_tr[vi]
            us = None if gvi is None else np.unique(gvi)
            for cv in C_GRID_FAST:
                clf_i = LogisticRegression(
                    penalty="l2", C=cv, solver="lbfgs", max_iter=300, tol=1e-3, random_state=seed
                )
                clf_i.fit(xti, y_tr[ti])
                pr = clf_i.predict(xvi)
                if gvi is not None and us is not None:
                    scores[cv].append(float(np.mean([balanced_accuracy_score(yvi[gvi == u], pr[gvi == u]) for u in us])))
                else:
                    scores[cv].append(float(balanced_accuracy_score(yvi, pr)))
        best_c = max(C_GRID_FAST, key=lambda c: float(np.mean(scores[c])) if scores[c] else -float("inf"))
        xs_tr, xs_te = _standardize_weighted(x_tr, x_te, None)
        return LogisticRegression(
            penalty="l2", C=best_c, solver="lbfgs", max_iter=300, tol=1e-3, random_state=seed
        ).fit(xs_tr, y_tr).predict(xs_te)


def _fit_predict_mdm_log_euclid(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    n_cls: int,
    sample_weight: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Exact weighted Log-Euclidean MDM (Euclidean distance in logm triu-sqrt2 space)."""
    w = np.ones(len(y_tr), dtype=np.float64) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    means = np.empty((n_cls, x_tr.shape[1]), dtype=np.float64)
    for k in range(n_cls):
        mk = y_tr == k
        wk = w[mk]
        wk = wk / max(float(wk.sum()), 1e-12)
        means[k] = wk @ x_tr[mk]
    # Squared Euclidean distance (N_te, K) == ||logm(P_i) - mean_k||_F^2
    diff = x_te[:, None, :] - means[None, :, :]
    d2 = np.sum(diff * diff, axis=-1)
    return np.argmin(d2, axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# CSP + Weighted Shrinkage LDA
# ---------------------------------------------------------------------------
def _trace_norm_weighted_cov(covs_tn: np.ndarray, w: np.ndarray) -> np.ndarray:
    wn = w / max(float(w.sum()), 1e-12)
    out = np.tensordot(wn, covs_tn, axes=(0, 0))
    out = 0.5 * (out + out.T)
    mu = max(float(np.trace(out)) / out.shape[0], 1e-12)
    return 0.99 * out + 0.01 * mu * np.eye(out.shape[0], dtype=np.float64)


def _fit_csp_filters(
    covs_tn: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    n_cls: int,
    m_pairs: int = 3,
) -> np.ndarray:
    c_dim = covs_tn.shape[1]
    if n_cls == 2:
        c0 = _trace_norm_weighted_cov(covs_tn[y == 0], weights[y == 0])
        c1 = _trace_norm_weighted_cov(covs_tn[y == 1], weights[y == 1])
        _vals, vecs = eigh(c0, c0 + c1)
        idx = np.concatenate([np.arange(m_pairs), np.arange(c_dim - m_pairs, c_dim)])
        return vecs[:, idx].T
    filters = []
    for k in range(n_cls):
        mk = y == k
        ck = _trace_norm_weighted_cov(covs_tn[mk], weights[mk])
        cr = _trace_norm_weighted_cov(covs_tn[~mk], weights[~mk])
        _vals, vecs = eigh(ck, ck + cr)
        idx = np.concatenate([np.arange(m_pairs), np.arange(c_dim - m_pairs, c_dim)])
        filters.append(vecs[:, idx].T)
    return np.concatenate(filters, axis=0)


def _csp_features(covs: np.ndarray, w_filt: np.ndarray) -> np.ndarray:
    # var_{n,f} = w_f^T C_n w_f via batched matmul: (F, C) @ (N, C, C) -> (N, F, C)
    wc = np.matmul(w_filt[None, :, :], covs)
    var = np.sum(wc * w_filt[None, :, :], axis=-1)
    var = np.maximum(var, 1e-12)
    var = var / np.maximum(var.sum(axis=1, keepdims=True), 1e-12)
    return np.log(var).astype(np.float64)


def _fit_predict_weighted_shrinkage_lda(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    n_cls: int,
    weights: Optional[np.ndarray] = None,
    shrink: float = 0.15,
) -> np.ndarray:
    """Exact weighted shrinkage LDA (equal priors for balanced accuracy)."""
    n, d = x_tr.shape
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w = w / max(float(w.sum()), 1e-12)
    means = np.zeros((n_cls, d), dtype=np.float64)
    sw = np.zeros((d, d), dtype=np.float64)
    for k in range(n_cls):
        mk = y_tr == k
        wk_raw = w[mk]
        wk_sum = float(wk_raw.sum())
        wk = wk_raw / max(wk_sum, 1e-12)
        xk = x_tr[mk]
        mu = wk @ xk
        means[k] = mu
        diff = xk - mu[None, :]
        sw += (diff.T * (wk[None, :] * wk_sum)) @ diff
    sw = 0.5 * (sw + sw.T)
    mu_tr = max(float(np.trace(sw)) / float(d), 1e-12)
    sw_reg = (1.0 - shrink) * sw + shrink * mu_tr * np.eye(d, dtype=np.float64)
    coef = np.linalg.solve(sw_reg, means.T).T
    bias = -0.5 * np.sum(means * coef, axis=1)
    return np.argmax(x_te @ coef.T + bias[None, :], axis=1).astype(np.int64)


def _build_bnci_covariances(
    sess_records,
    bandpass: Tuple[float, float],
    notches: Tuple[float, ...],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build OAS-regularized 22x22 SPD covs + trace-normalized covs; free raw waveforms."""
    covs_l, y_l, s_l, ss_l = [], [], [], []
    for sid, sess, _b_eog, mi_runs in sess_records:
        for fs, eeg, _eog, trials, ys in mi_runs:
            qc = preprocess_native_recording(
                eeg, sfreq=fs, reference_type="average",
                target_sfreq=256.0, bandpass=bandpass, notch_freqs=notches,
                window_seconds=15.0, allow_sparse=False,
            )
            off = int(round(2.0 * fs))
            ep_n = int(round(4.0 * fs))
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + off
                if onset < 0 or onset + ep_n > eeg.shape[1]:
                    continue
                yc = int(y_r) - 1
                if yc not in (0, 1, 2, 3):
                    continue
                ep, _cv, _ = slice_native_epoch(qc, fs, onset, ep_n, drop_initial_sec=0.0)
                covs_l.append(_oas_cov_single(ep))
                y_l.append(yc)
                s_l.append(sid)
                ss_l.append(sess)
    covs = np.stack(covs_l, axis=0).astype(np.float64)
    trs = np.maximum(np.trace(covs, axis1=1, axis2=2), 1e-12)
    covs_tn = covs / trs[:, None, None]
    return covs, covs_tn, np.asarray(y_l, dtype=np.int64), np.asarray(s_l), np.asarray(ss_l)


def _eval_baselines_for_track(
    track_name: str,
    covs: np.ndarray,
    covs_tn: np.ndarray,
    log_covs: np.ndarray,
    le_feats: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    sessions: np.ndarray,
    *,
    subjects_subset: Optional[Sequence[str]] = None,
    n_seeds: int = 5,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    uniq_s = list(subjects_subset) if subjects_subset is not None else sorted(np.unique(subjs).tolist())
    methods = ("csp_lda", "riem_ts_lr", "riem_mdm")
    out: Dict[str, Any] = {}
    airm_parity: Dict[str, Any] = {}

    for task_tag, mask, n_cls, budgets in (
        ("4cls", None, 4, (32, 64, 128, 256)),
        ("2cls", y <= 1, 2, (32, 64, 128)),
    ):
        cm = covs[mask] if mask is not None else covs
        ctm = covs_tn[mask] if mask is not None else covs_tn
        lcm = log_covs[mask] if mask is not None else log_covs
        lem = le_feats[mask] if mask is not None else le_feats
        ym = y[mask] if mask is not None else y
        sm = subjs[mask] if mask is not None else subjs
        ssm = sessions[mask] if mask is not None else sessions
        selft_max_b = max(budgets)
        conds = (
            [f"selfT_{b}" for b in budgets]
            + [f"other8_{b}" for b in budgets]
            + ["other8_full"]
            + [f"fewshot_unw_{sh}" for sh in (4, 8, 16, 32)]
            + [f"fewshot_bal_{sh}" for sh in (4, 8, 16, 32)]
        )
        per_subj: Dict[str, Dict[str, Dict[str, float]]] = {m: {c: {} for c in conds} for m in methods}
        airm_o8: Dict[str, float] = {}
        airm_st: Dict[str, float] = {}
        le_st0: Dict[str, float] = {}

        for s in uniq_s:
            t_s = time.perf_counter()
            te_idx = np.where((sm == s) & (ssm == "E"))[0]
            st_idx = np.where((sm == s) & (ssm == "T"))[0]
            ot_idx = np.where(sm != s)[0]
            c_te, le_te, y_te = cm[te_idx], lem[te_idx], ym[te_idx]

            def _run_pool(idx_tr, g_tr, sw, sd_tag, fixed_c=None):
                w_use = np.ones(len(idx_tr), dtype=np.float64) if sw is None else sw
                wf = _fit_csp_filters(ctm[idx_tr], ym[idx_tr], w_use, n_cls, m_pairs=3)
                p_csp = _fit_predict_weighted_shrinkage_lda(
                    _csp_features(cm[idx_tr], wf), ym[idx_tr], _csp_features(c_te, wf), n_cls, weights=sw
                )
                p_ts = _fit_predict_ts_lr_from_feats(
                    lem[idx_tr], ym[idx_tr], g_tr, le_te, n_cls,
                    sample_weight=sw, fixed_c=fixed_c, seed=sd_tag,
                )
                p_mdm = _fit_predict_mdm_log_euclid(lem[idx_tr], ym[idx_tr], le_te, n_cls, sample_weight=sw)
                return (
                    float(balanced_accuracy_score(y_te, p_csp)),
                    float(balanced_accuracy_score(y_te, p_ts)),
                    float(balanced_accuracy_score(y_te, p_mdm)),
                )

            # 1. Self T matched budgets
            for b in budgets:
                v_m = {m: [] for m in methods}
                for sd in range(n_seeds):
                    rng = np.random.default_rng(1000 * sd + b + int(s[1:]))
                    sel = st_idx[_stratified_budget_idx(ym[st_idx], None, b, rng)]
                    a, b_s, c_s = _run_pool(sel, None, None, 1000 * sd + b, fixed_c=None)
                    v_m["csp_lda"].append(a); v_m["riem_ts_lr"].append(b_s); v_m["riem_mdm"].append(c_s)
                    if b == selft_max_b and sd == 0:
                        le_st0[s] = b_s
                        m_airm = _riemannian_mean_airm(cm[sel], lcm[sel], max_iter=8, tol=1e-4)
                        p_a = _fit_predict_ts_lr_from_feats(
                            _tangent_project_airm(cm[sel], m_airm), ym[sel], None,
                            _tangent_project_airm(c_te, m_airm), n_cls, seed=1000 * sd + b,
                        )
                        airm_st[s] = float(balanced_accuracy_score(y_te, p_a))
                for m in methods:
                    per_subj[m][f"selfT_{b}"][s] = float(np.mean(v_m[m]))

            # 2. Other 8 matched budgets
            for b in budgets:
                v_m = {m: [] for m in methods}
                for sd in range(n_seeds):
                    rng = np.random.default_rng(2000 * sd + b + int(s[1:]))
                    sel = ot_idx[_stratified_budget_idx(ym[ot_idx], sm[ot_idx], b, rng)]
                    a, b_s, c_s = _run_pool(sel, sm[sel], None, 2000 * sd + b, fixed_c=None)
                    v_m["csp_lda"].append(a); v_m["riem_ts_lr"].append(b_s); v_m["riem_mdm"].append(c_s)
                for m in methods:
                    per_subj[m][f"other8_{b}"][s] = float(np.mean(v_m[m]))

            # 3. Other 8 full (zero-calibration) + AIRM Karcher parity check
            a, b_s, c_s = _run_pool(ot_idx, sm[ot_idx], None, 42, fixed_c=None)
            per_subj["csp_lda"]["other8_full"][s] = a
            per_subj["riem_ts_lr"]["other8_full"][s] = b_s
            per_subj["riem_mdm"]["other8_full"][s] = c_s

            m_o8 = _riemannian_mean_airm(cm[ot_idx], lcm[ot_idx], max_iter=8, tol=1e-4)
            p_o8_airm = _fit_predict_ts_lr_from_feats(
                _tangent_project_airm(cm[ot_idx], m_o8), ym[ot_idx], sm[ot_idx],
                _tangent_project_airm(c_te, m_o8), n_cls, seed=42,
            )
            airm_o8[s] = float(balanced_accuracy_score(y_te, p_o8_airm))

            # 4. Few-shot (unweighted & 50% self-balanced, fixed C=1.0 for TS+LR parity)
            for sh in (4, 8, 16, 32):
                vu = {m: [] for m in methods}
                vb = {m: [] for m in methods}
                for sd in range(n_seeds):
                    rng = np.random.default_rng(3000 * sd + sh + int(s[1:]))
                    sel_s = st_idx[_stratified_budget_idx(ym[st_idx], None, sh * n_cls, rng)]
                    pool = np.concatenate([ot_idx, sel_s])
                    n_o, n_s = len(ot_idx), len(sel_s)
                    au, bu, cu = _run_pool(pool, None, None, 3000 * sd + sh, fixed_c=1.0)
                    vu["csp_lda"].append(au); vu["riem_ts_lr"].append(bu); vu["riem_mdm"].append(cu)
                    nt = float(n_o + n_s)
                    sw = np.empty(n_o + n_s, dtype=np.float64)
                    sw[:n_o] = (0.5 * nt) / float(n_o)
                    sw[n_o:] = (0.5 * nt) / float(n_s)
                    ab, bb, cb = _run_pool(pool, None, sw, 3000 * sd + sh, fixed_c=1.0)
                    vb["csp_lda"].append(ab); vb["riem_ts_lr"].append(bb); vb["riem_mdm"].append(cb)
                for m in methods:
                    per_subj[m][f"fewshot_unw_{sh}"][s] = float(np.mean(vu[m]))
                    per_subj[m][f"fewshot_bal_{sh}"][s] = float(np.mean(vb[m]))

            print(
                f"  [base] {track_name:10s} {task_tag} {s} ({time.perf_counter()-t_s:4.1f}s) | "
                f"CSP o8={per_subj['csp_lda']['other8_full'][s]*100:.1f} b16={per_subj['csp_lda']['fewshot_bal_16'][s]*100:.1f} | "
                f"LE-TS o8={per_subj['riem_ts_lr']['other8_full'][s]*100:.1f} (AIRM={airm_o8[s]*100:.1f}) b16={per_subj['riem_ts_lr']['fewshot_bal_16'][s]*100:.1f} | "
                f"MDM b16={per_subj['riem_mdm']['fewshot_bal_16'][s]*100:.1f}",
                flush=True,
            )

        out[task_tag] = {
            "methods": {
                m: {
                    c: {
                        "mean_ba": float(np.mean(list(per_subj[m][c].values()))),
                        "per_subject": per_subj[m][c],
                    }
                    for c in conds
                }
                for m in methods
            }
        }
        le_o8_m = float(np.mean(list(per_subj["riem_ts_lr"]["other8_full"].values())))
        ai_o8_m = float(np.mean(list(airm_o8.values())))
        le_st_m = float(np.mean(list(le_st0.values())))
        ai_st_m = float(np.mean(list(airm_st.values())))
        airm_parity[task_tag] = {
            "other8_full": {
                "log_euclid_ba_pct": le_o8_m * 100.0,
                "airm_karcher_ba_pct": ai_o8_m * 100.0,
                "diff_airm_minus_le_pp": (ai_o8_m - le_o8_m) * 100.0,
                "per_subject_airm": airm_o8,
            },
            f"selfT_{selft_max_b}_sd0": {
                "log_euclid_ba_pct": le_st_m * 100.0,
                "airm_karcher_ba_pct": ai_st_m * 100.0,
                "diff_airm_minus_le_pp": (ai_st_m - le_st_m) * 100.0,
                "per_subject_airm": airm_st,
                "per_subject_le": le_st0,
            },
        }
    return out, airm_parity


# ---------------------------------------------------------------------------
# Efficiency Metrics: Calibration Sample Savings Rate R & Log-Shot AUC
# ---------------------------------------------------------------------------
def _sample_savings_rate(
    n_shots_curve: Sequence[int],
    ba_curve: Sequence[float],
    target_ba: float,
    n_ref: int,
) -> Dict[str, Any]:
    mono = np.maximum.accumulate(np.asarray(ba_curve, dtype=np.float64))
    xs = np.asarray([float(n) for n in n_shots_curve], dtype=np.float64)
    if mono[0] >= target_ba:
        return {"n_needed": float(xs[0]), "savings_pct": float((1.0 - xs[0] / n_ref) * 100.0), "status": "reached_at_min"}
    if mono[-1] < target_ba:
        return {"n_needed": None, "savings_pct": None, "status": "not_reached"}
    for i in range(1, len(xs)):
        if mono[i] >= target_ba:
            y0, y1 = mono[i - 1], mono[i]
            l0, l1 = math.log2(xs[i - 1] + 1.0), math.log2(xs[i] + 1.0)
            frac = 0.0 if y1 <= y0 + 1e-12 else (target_ba - y0) / (y1 - y0)
            n_need = max(0.0, (2.0 ** (l0 + frac * (l1 - l0))) - 1.0)
            return {"n_needed": float(n_need), "savings_pct": float((1.0 - n_need / n_ref) * 100.0), "status": "interpolated"}
    return {"n_needed": None, "savings_pct": None, "status": "not_reached"}


def _log_shot_auc(shots: Sequence[int], bas: Sequence[float], include_zero: bool = False) -> float:
    if include_zero:
        u = np.asarray([math.log2(float(s) + 1.0) for s in shots], dtype=np.float64)
    else:
        u = np.asarray([math.log2(float(s)) for s in shots], dtype=np.float64)
    y = np.asarray(bas, dtype=np.float64) * 100.0
    span = float(u[-1] - u[0])
    return float(np.trapezoid(y, u) / span) if hasattr(np, "trapezoid") else float(np.trapz(y, u) / span)


def _curve_target_n(
    n_shots_curve: Sequence[int],
    ba_curve: Sequence[float],
    target_ba: float,
) -> Dict[str, Any]:
    """Monotone log-linear interpolated self-trial count N_self(tau) to reach target_ba."""
    mono = np.maximum.accumulate(np.asarray(ba_curve, dtype=np.float64))
    xs = np.asarray([float(n) for n in n_shots_curve], dtype=np.float64)
    if mono[0] >= target_ba:
        return {"n_needed": float(xs[0]), "status": "reached_at_min"}
    if mono[-1] < target_ba:
        return {"n_needed": None, "status": "NR"}
    for i in range(1, len(xs)):
        if mono[i] >= target_ba:
            y0, y1 = mono[i - 1], mono[i]
            l0, l1 = math.log2(xs[i - 1] + 1.0), math.log2(xs[i] + 1.0)
            frac = 0.0 if y1 <= y0 + 1e-12 else (target_ba - y0) / (y1 - y0)
            n_need = max(0.0, (2.0 ** (l0 + frac * (l1 - l0))) - 1.0)
            return {"n_needed": float(n_need), "status": "interpolated"}
    return {"n_needed": None, "status": "NR"}


def _compute_efficiency(baselines: Dict[str, Any]) -> Dict[str, Any]:
    fewshot_data = json.loads(FEWSHOT_JSON.read_text(encoding="utf-8")) if FEWSHOT_JSON.is_file() else {}
    p4_all = fewshot_data.get("Part4_matched_and_fewshot", {})
    eff: Dict[str, Any] = {}
    shots = (4, 8, 16, 32)
    trad_names = ("csp_lda", "riem_ts_lr", "riem_mdm")
    target_map = {
        "4cls": (0.45, 0.50, 0.55, 0.60),
        "2cls": (0.62, 0.65, 0.70, 0.75),
    }

    for track in baselines:
        t_eff: Dict[str, Any] = {}
        for task_tag, n_cls, selft_budgets in (
            ("4cls", 4, (32, 64, 128, 256)),
            ("2cls", 2, (32, 64, 128)),
        ):
            selft_max = f"selfT_{max(selft_budgets)}"
            curves: Dict[str, Dict[str, float]] = {}
            for m, dm in baselines[track][task_tag]["methods"].items():
                curves[m] = {c: dm[c]["mean_ba"] for c in dm}
            if track in p4_all and task_tag in p4_all[track]:
                vm = p4_all[track][task_tag]["valid_mean_mid"]
                curves["random_3seed"] = {c: vm[c]["rnd_ba"] for c in vm}
                for mk in ("c5", "final_student", "final_ema"):
                    curves[mk] = {c: vm[c]["models"][mk]["ba"] for c in vm}

            n_self_0_32 = [0] + [sh * n_cls for sh in shots]
            conds_0_32 = ["other8_full"] + [f"fewshot_bal_{sh}" for sh in shots]
            conds_4_32 = [f"fewshot_bal_{sh}" for sh in shots]
            conds_selft = [f"selfT_{b}" for b in selft_budgets]
            target_rnd_b32 = curves.get("random_3seed", {}).get("fewshot_bal_32")
            target_rnd_st = curves.get("random_3seed", {}).get(selft_max)
            n_ref_b32 = 32 * n_cls
            n_ref_st = max(selft_budgets)
            targets = target_map[task_tag]

            # First pass: raw AUCs & common target N(tau)
            m_eff: Dict[str, Any] = {}
            for mname, cv in curves.items():
                b_4_32 = [cv[c] for c in conds_4_32]
                b_0_32 = [cv[c] for c in conds_0_32]
                b_selft = [cv[c] for c in conds_selft]
                auc_4_32 = _log_shot_auc(shots, b_4_32, include_zero=False)
                auc_0_32 = _log_shot_auc(n_self_0_32, b_0_32, include_zero=True)
                auc_0_4 = 0.5 * (cv["other8_full"] + cv["fewshot_bal_4"]) * 100.0
                entry: Dict[str, Any] = {
                    "other8_full_ba_pct": cv["other8_full"] * 100.0,
                    "fewshot_bal_4_ba_pct": cv["fewshot_bal_4"] * 100.0,
                    "fewshot_bal_16_ba_pct": cv["fewshot_bal_16"] * 100.0,
                    "fewshot_bal_32_ba_pct": cv["fewshot_bal_32"] * 100.0,
                    "selfT_max_ba_pct": cv[selft_max] * 100.0,
                    "auc_0_4_pct": auc_0_4,
                    "auc_4_32_pct": auc_4_32,
                    "auc_0_32_pct": auc_0_32,
                    "metric_b_fewshot_n_for_target": {
                        f"{int(round(tau * 100))}": _curve_target_n(n_self_0_32, b_0_32, tau)
                        for tau in targets
                    },
                    "metric_b_selft_n_for_target": {
                        f"{int(round(tau * 100))}": _curve_target_n(selft_budgets, b_selft, tau)
                        for tau in targets
                    },
                }
                if target_rnd_b32 is not None:
                    entry["savings_vs_rnd_bal32"] = _sample_savings_rate(n_self_0_32, b_0_32, target_rnd_b32, n_ref_b32)
                if target_rnd_st is not None:
                    entry["savings_vs_rnd_selfT_max"] = _sample_savings_rate(n_self_0_32, b_0_32, target_rnd_st, n_ref_st)
                m_eff[mname] = entry

            # Metric C: relative to strongest traditional baseline (by auc_4_32_pct)
            best_trad = max(trad_names, key=lambda m: m_eff[m]["auc_4_32_pct"])
            bt_cv = curves[best_trad]
            bt_auc4 = m_eff[best_trad]["auc_4_32_pct"]
            bt_auc0 = m_eff[best_trad]["auc_0_32_pct"]
            for mname, cv in curves.items():
                me = m_eff[mname]
                me["metric_c_vs_best_trad"] = {
                    "best_trad_name": best_trad,
                    "auc_4_32_delta_pp": me["auc_4_32_pct"] - bt_auc4,
                    "auc_4_32_ratio": me["auc_4_32_pct"] / max(bt_auc4, 1e-12),
                    "auc_0_32_delta_pp": me["auc_0_32_pct"] - bt_auc0,
                    "auc_0_32_ratio": me["auc_0_32_pct"] / max(bt_auc0, 1e-12),
                    "delta_0sh_pp": (cv["other8_full"] - bt_cv["other8_full"]) * 100.0,
                    "delta_4sh_pp": (cv["fewshot_bal_4"] - bt_cv["fewshot_bal_4"]) * 100.0,
                    "delta_16sh_pp": (cv["fewshot_bal_16"] - bt_cv["fewshot_bal_16"]) * 100.0,
                    "delta_32sh_pp": (cv["fewshot_bal_32"] - bt_cv["fewshot_bal_32"]) * 100.0,
                    "delta_selfT_max_pp": (cv[selft_max] - bt_cv[selft_max]) * 100.0,
                }

            t_eff[task_tag] = {
                "has_neural_part4": track in p4_all and task_tag in p4_all[track],
                "best_trad_name": best_trad,
                "common_ba_targets_pct": [int(round(t * 100)) for t in targets],
                "target_rnd_bal32_pct": None if target_rnd_b32 is None else target_rnd_b32 * 100.0,
                "target_rnd_selfT_max_pct": None if target_rnd_st is None else target_rnd_st * 100.0,
                "models": m_eff,
            }
        eff[track] = t_eff
    return eff


def _render_md(payload: Dict[str, Any]) -> str:
    def _fmt_r(d):
        if not d:
            return "—"
        if d["savings_pct"] is None:
            return d["status"]
        return f"{d['savings_pct']:.1f}% (`N={d['n_needed']:.1f}`)"

    def _fmt_n(d):
        if d["status"] == "NR":
            return "NR"
        if d["status"] == "reached_at_min":
            return "0" if d["n_needed"] == 0.0 else f"≤{d['n_needed']:.0f}"
        return f"{d['n_needed']:.1f}"

    lines = [
        "# BNCI2014_001 Few-Shot Calibration Curve: Traditional BCI Baselines & Efficiency Metrics (`A / B / C`)",
        "",
        "- Exact protocol parity with `Part 4` of `eval_bnci_eog_and_fewshot.py` (test strictly `Self E`, same budgets and RNG seeds).",
        "- Traditional baselines computed on CPU (zero extra packages): `CSP + weighted shrinkage LDA`, `Riemannian Log-Euclidean TS + LR` (Arsigny 2006 / Barachant 2013), `Riemannian Log-Euclidean MDM`.",
        "- AIRM Karcher parity check (`other8_full` & `selfT_max`, `sd=0`) verifies agreement between Log-Euclidean and iterative Affine-Invariant Riemannian geometry.",
        "- Note: neural `Part 4` entries come from `bnci_eog_and_fewshot.json` (`B3_mi_8_30` populated automatically once `task-1464` finishes).",
        "",
    ]
    for track, td in payload["efficiency"].items():
        lines.append(f"## Track: `{track}`")
        lines.append("")
        for task_tag in ("4cls", "2cls"):
            kd = td[task_tag]
            targs = [str(t) for t in kd["common_ba_targets_pct"]]
            lines.append(f"### `{task_tag}` (neural `Part 4` present: `{kd['has_neural_part4']}`, strongest trad: `{kd['best_trad_name']}`)")
            lines.append("")
            lines.append("#### Metric A: Learning Curve & Savings vs `Random`")
            lines.append("")
            lines.append("| Model | `other8` (0sh) | `bal_4sh` | `bal_16sh` | `bal_32sh` | `selfT_max` | `AUC [0..4]` | `AUC [4..32]` | `AUC [0..32]` | `R vs Rnd bal_32` | `R vs Rnd selfT_max` |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|")
            for mn, md in kd["models"].items():
                lines.append(
                    f"| `{mn}` | {md['other8_full_ba_pct']:.2f}% | {md['fewshot_bal_4_ba_pct']:.2f}% | "
                    f"{md['fewshot_bal_16_ba_pct']:.2f}% | {md['fewshot_bal_32_ba_pct']:.2f}% | "
                    f"{md['selfT_max_ba_pct']:.2f}% | {md['auc_0_4_pct']:.2f}% | {md['auc_4_32_pct']:.2f}% | {md['auc_0_32_pct']:.2f}% | "
                    f"{_fmt_r(md.get('savings_vs_rnd_bal32'))} | {_fmt_r(md.get('savings_vs_rnd_selfT_max'))} |"
                )
            lines.append("")
            lines.append("#### Metric B: Self-Calibration Trials `N(τ)` to Reach Common BA Targets (Few-Shot / Pure `selfT`)")
            lines.append("")
            hdr_t = " | ".join(f"`≥{t}%`" for t in targs)
            sep_t = "|".join("---:" for _ in targs)
            lines.append(f"| Model | {hdr_t} |")
            lines.append(f"|---|{sep_t}|")
            for mn, md in kd["models"].items():
                cells = [
                    f"{_fmt_n(md['metric_b_fewshot_n_for_target'][t])} / {_fmt_n(md['metric_b_selft_n_for_target'][t])}"
                    for t in targs
                ]
                lines.append(f"| `{mn}` | " + " | ".join(cells) + " |")
            lines.append("")
            lines.append(f"#### Metric C: Relative to Strongest Traditional Baseline (`{kd['best_trad_name']}`)")
            lines.append("")
            lines.append("| Model | `AUC[4..32] Δ` (ratio) | `AUC[0..32] Δ` (ratio) | `Δ@0sh` | `Δ@4sh` | `Δ@16sh` | `Δ@32sh` | `Δ@selfT_max` |")
            lines.append("|---|---|---|---:|---:|---:|---:|---:|")
            for mn, md in kd["models"].items():
                mc = md["metric_c_vs_best_trad"]
                lines.append(
                    f"| `{mn}` | {mc['auc_4_32_delta_pp']:+.2f} pp ({mc['auc_4_32_ratio']:.3f}×) | "
                    f"{mc['auc_0_32_delta_pp']:+.2f} pp ({mc['auc_0_32_ratio']:.3f}×) | "
                    f"{mc['delta_0sh_pp']:+.2f} | {mc['delta_4sh_pp']:+.2f} | {mc['delta_16sh_pp']:+.2f} | "
                    f"{mc['delta_32sh_pp']:+.2f} | {mc['delta_selfT_max_pp']:+.2f} |"
                )
            lines.append("")

    lines.append("## AIRM Karcher vs Log-Euclidean Parity Check")
    lines.append("")
    lines.append("| Track | Task | Split | Log-Euclidean BA | AIRM Karcher BA | `AIRM - LE` (pp) |")
    lines.append("|---|---|---|---:|---:|---:|")
    for track, pt in payload["airm_vs_log_euclid_parity"].items():
        for task_tag, pk in pt.items():
            for spl, sv in pk.items():
                lines.append(
                    f"| `{track}` | `{task_tag}` | `{spl}` | {sv['log_euclid_ba_pct']:.2f}% | "
                    f"{sv['airm_karcher_ba_pct']:.2f}% | {sv['diff_airm_minus_le_pp']:+.2f} |"
                )
    lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--recompute-efficiency-only", action="store_true")
    parser.add_argument("--skip-eegnet", action="store_true", default=True)
    parser.add_argument("--run-eegnet", action="store_true")
    args = parser.parse_args()

    t0 = time.perf_counter()
    if args.recompute_efficiency_only:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        payload["schema"] = "neobrainbert-bnci-baselines-and-efficiency/3"
        payload["efficiency"] = _compute_efficiency(payload["baselines"])
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        OUT_MD.write_text(_render_md(payload), encoding="utf-8")
        print(f"[recompute] refreshed {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.2f}s", flush=True)
        return 0
    if args.run_eegnet:
        print("[warn] --run-eegnet requested but deferred in this CPU baseline pass (keep MPS free while task-1464 runs).", flush=True)

    sess_records, _ = _load_bnci_sessions()
    tracks = [
        ("B3_mi_8_30", (8.0, 30.0), ()),
        ("B0_native", (0.5, 45.0), (50.0, 60.0)),
    ]
    subj_sub = ["A01"] if args.dry_run else None
    n_seeds = 1 if args.dry_run else 5

    baselines: Dict[str, Any] = {}
    airm_parity: Dict[str, Any] = {}
    for tname, bp, nt in tracks:
        tc = time.perf_counter()
        covs, covs_tn, y, subjs, sessions = _build_bnci_covariances(sess_records, bp, nt)
        tl = time.perf_counter()
        log_covs, le_feats = _precompute_log_euclid(covs)
        # Verify Log-Euclidean geodesic norm identity on first 5 pairs
        max_geod_err = 0.0
        for i, j in ((0, 1), (0, 100), (50, 200), (1000, 1500), (2000, 2500)):
            d_vec = float(np.sum((le_feats[i] - le_feats[j]) ** 2))
            d_mat = float(np.sum((log_covs[i] - log_covs[j]) ** 2))
            max_geod_err = max(max_geod_err, abs(d_vec - d_mat))
        assert max_geod_err < 1e-10, f"Log-Euclidean norm mismatch: {max_geod_err}"
        min_eig = float(min(np.min(np.linalg.eigvalsh(covs[i])) for i in (0, len(covs) // 2, len(covs) - 1)))
        print(
            f"[cov+le] {tname}: shape={covs.shape} mem={covs.nbytes/1e6:.1f}MB "
            f"cov={tl-tc:.1f}s logm={time.perf_counter()-tl:.2f}s min_eig={min_eig:.3e} geod_err={max_geod_err:.2e}",
            flush=True,
        )
        res_t, par_t = _eval_baselines_for_track(
            tname, covs, covs_tn, log_covs, le_feats, y, subjs, sessions,
            subjects_subset=subj_sub, n_seeds=n_seeds,
        )
        baselines[tname] = res_t
        airm_parity[tname] = par_t
        del covs, covs_tn, log_covs, le_feats
        gc.collect()
        if args.dry_run:
            break

    if args.dry_run:
        print(f"[dry-run] PASS in {time.perf_counter()-t0:.1f}s", flush=True)
        return 0

    efficiency = _compute_efficiency(baselines)
    payload: Dict[str, Any] = {
        "schema": "neobrainbert-bnci-baselines-and-efficiency/2",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "n_seeds": n_seeds,
        "riemannian_metric": "log_euclidean_spd_plus_airm_karcher_parity",
        "baselines": baselines,
        "airm_vs_log_euclid_parity": airm_parity,
        "efficiency": efficiency,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_md(payload), encoding="utf-8")
    print(f"[done] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

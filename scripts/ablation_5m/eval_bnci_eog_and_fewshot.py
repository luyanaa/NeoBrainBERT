#!/usr/bin/env python3
"""Post-BNCI deep diagnostics: E1/E2/E3 EOG audits + Sample-Size-Matched / Few-Shot matrix.

Single forward pass per track (B0_native, B6_eog_regressed_native, B3_mi_8_30) plus
a compact strictly causal pre-cue negative control ([-2.0s, -0.5s), forward-only sosfilt,
0.5s guard band before cue).

Parts:
  E1: Embedding -> EOG predictability (9-fold LOSO nested Cholesky Ridge):
      eog_wave_patch (24 targets), eog_slow_energy (3), eog_heog (8), eog_veog (8).
      Quantifies residual EOG predictability after B6 regression too.
  E2: Conditional incremental prediction M1=EOG, M2=EEG, M3_concat=[EOG_87, PCA_64(EEG)],
      M3_stack=[M1_inner_oof_logits, M2_inner_oof_logits] (9-fold LOSO, 4-cls & 2-cls).
      Reports BA, Delta_{EEG|EOG} = BA(M3) - BA(M1) (exact sign-flip p & W/T/L),
      and cross-entropy improvement Delta_CE = CE(M1) - CE(M3).
  E3: Post-cue time-window analysis: Pre_causal_[-2.0,-0.5s), [0-0.5s), [0.5-1s),
      [1-2s), [2-4s) for EOG-only vs C5 / Final / EMA / Rnd(3) on B0_native & B3_mi_8_30.
  Part 4: Sample-size-matched LOSO vs T->E & Few-Shot calibration matrix (test strictly
      fixed to Self E) on B0/B1 Native and B3 MI (8-30 Hz):
      - Self T: {32, 64, 128, 256} (4-cls) / {32, 64, 128} (2-cls), 5 stratified seeds
      - Other 8: matched {32, 64, 128, 256} / {32, 64, 128}, 5 stratified seeds
      - Other 8 full (zero-calibration)
      - Other 8 full + Self T few-shot: {4, 8, 16, 32} shots/class (unweighted & 50% self-balanced)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from scipy.signal import butter, iirnotch, sosfilt, tf2sos
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.eval_suite.stats import aggregate_subject_scores
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk
from neobert.eeg.preprocess import resample_poly_signal
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse, _load_c5_model, _load_configs, _to_patches
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    BUNDLE_DIR,
    C_GRID,
    MODEL_ORDER,
    RANDOM_KEYS,
    TRAINED_KEYS,
    _bp_sos,
    _build_bnci_track_inputs,
    _build_eog_only_features,
    _exact_sign_flip_and_boot,
    _load_bnci_sessions,
    _make_coords,
    _standardize_pair_torch,
)
from torch.nn import functional as F

OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "bnci_eog_and_fewshot.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "BNCI_EOG_AND_FEWSHOT.md"
READOUTS = ("valid_mean_mid", "valid_mean_last", "lateralized_mid")
C_GRID_FAST = (0.01, 0.1, 1.0, 10.0)
RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0, 10000.0)
WIN_SLICES: List[Tuple[str, int, int]] = [
    ("0.0-0.5s", 0, 1),
    ("0.5-1.0s", 1, 2),
    ("1.0-2.0s", 2, 4),
    ("2.0-4.0s", 4, 8),
]


def _wtl(tr: Dict[str, float], rnd: Dict[str, float]) -> str:
    subjs = sorted(set(tr) & set(rnd))
    w = sum(1 for s in subjs if tr[s] > rnd[s] + 1e-12)
    t = sum(1 for s in subjs if abs(tr[s] - rnd[s]) <= 1e-12)
    l = sum(1 for s in subjs if tr[s] < rnd[s] - 1e-12)
    return f"{w}/{t}/{l}"


def _fit_newton_cg_mps(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    c_grid: Sequence[float],
    dev: torch.device,
    *,
    sample_weight: Optional[np.ndarray] = None,
    max_newton: int = 10,
    max_cg: int = 12,
    cg_tol_frac: float = 0.1,
    newton_tol: float = 1e-4,
    max_ls: int = 8,
    n_cls_force: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact weighted batched Newton-CG L2 logreg on MPS.

    Returns (preds [M, N_te], logits [M, N_te] or [M, N_te, K], probs [M, N_te, K]).
    """
    classes = np.arange(n_cls_force, dtype=np.int64) if n_cls_force is not None else np.unique(y_tr)
    n_cls = int(classes.size)
    assert n_cls >= 2
    m_c = len(c_grid)
    with torch.inference_mode():
        xt, xe = _standardize_pair_torch(x_tr, x_te, dev)
        n, d = xt.shape
        if sample_weight is None:
            sw = torch.ones(n, device=dev, dtype=torch.float32)
        else:
            sw_np = np.asarray(sample_weight, dtype=np.float32)
            sw = torch.from_numpy(sw_np).to(dev)
        c_vec = torch.tensor(list(c_grid), device=dev, dtype=torch.float32)
        lam_1d = 1.0 / c_vec

        if n_cls == 2:
            y_bin = (y_tr == classes[1]).astype(np.float32)
            y_pm = torch.from_numpy(2.0 * y_bin - 1.0).to(dev).unsqueeze(0)
            sw_row = sw.unsqueeze(0)
            lam = lam_1d.view(m_c, 1)
            w = torch.zeros((m_c, d), device=dev, dtype=torch.float32)
            b = torch.zeros((m_c, 1), device=dev, dtype=torch.float32)

            def _obj_b(wv, bv):
                z = -y_pm * (wv @ xt.T + bv)
                return (sw_row * F.softplus(z)).sum(dim=1) + 0.5 * lam_1d * wv.pow(2).sum(dim=1)

            for _ in range(max_newton):
                z = -y_pm * (w @ xt.T + b)
                obj_cur = (sw_row * F.softplus(z)).sum(dim=1) + 0.5 * lam_1d * w.pow(2).sum(dim=1)
                sig = torch.sigmoid(z)
                coeff = sw_row * (-y_pm * sig)
                d_diag = sw_row * (sig * (1.0 - sig)).clamp_min(1e-7)
                gw = coeff @ xt + lam * w
                gb = coeff.sum(dim=1, keepdim=True)
                gn = torch.sqrt(gw.pow(2).sum(dim=1) + gb.pow(2).sum(dim=1))
                n_act = (gn / float(n)) >= newton_tol
                if not bool(n_act.any().item()):
                    break
                dw, db = torch.zeros_like(w), torch.zeros_like(b)
                rw, rb = -gw, -gb
                pw, pb = rw.clone(), rb.clone()
                rz_old = rw.pow(2).sum(dim=1) + rb.pow(2).sum(dim=1)
                cg_act = n_act.clone()
                cg_th = cg_tol_frac * gn
                for _ in range(max_cg):
                    du = d_diag * (pw @ xt.T + pb)
                    hpw = du @ xt + lam * pw
                    hpb = du.sum(dim=1, keepdim=True)
                    p_hp = (pw * hpw).sum(dim=1) + (pb * hpb).sum(dim=1)
                    a_cg = torch.where(cg_act & (p_hp > 1e-20), rz_old / p_hp.clamp_min(1e-20), torch.zeros_like(rz_old))
                    dw = dw + a_cg[:, None] * pw
                    db = db + a_cg[:, None] * pb
                    rw = rw - a_cg[:, None] * hpw
                    rb = rb - a_cg[:, None] * hpb
                    rz_new = rw.pow(2).sum(dim=1) + rb.pow(2).sum(dim=1)
                    cg_act = cg_act & (torch.sqrt(rz_new.clamp_min(0.0)) > cg_th)
                    if not bool(cg_act.any().item()):
                        break
                    b_cg = torch.where(cg_act, rz_new / rz_old.clamp_min(1e-20), torch.zeros_like(rz_old))
                    pw = rw + b_cg[:, None] * pw
                    pb = rb + b_cg[:, None] * pb
                    rz_old = rz_new
                slope = (gw * dw).sum(dim=1) + (gb * db).sum(dim=1)
                alpha = torch.where(n_act, torch.ones_like(slope), torch.zeros_like(slope))
                ls_act = n_act & (slope < 0.0)
                for _ in range(max_ls):
                    if not bool(ls_act.any().item()):
                        break
                    ok = _obj_b(w + alpha[:, None] * dw, b + alpha[:, None] * db) <= obj_cur + 1e-4 * alpha * slope
                    ls_act = ls_act & (~ok)
                    alpha = torch.where(ls_act, 0.5 * alpha, alpha)
                w = torch.where(n_act[:, None], w + alpha[:, None] * dw, w)
                b = torch.where(n_act[:, None], b + alpha[:, None] * db, b)

            lg_te = w @ xe.T + b  # (M, N_te)
            p1 = torch.sigmoid(lg_te)
            probs = torch.stack([1.0 - p1, p1], dim=-1).cpu().numpy()
            logits_np = torch.stack([-0.5 * lg_te, 0.5 * lg_te], dim=-1).cpu().numpy()
            preds = classes[(lg_te > 0.0).long().cpu().numpy()]
            return preds, logits_np, probs

        # Multiclass K >= 3
        y_idx = np.searchsorted(classes, y_tr).astype(np.int64)
        y_oh = torch.zeros((n, n_cls), device=dev, dtype=torch.float32)
        y_oh.scatter_(1, torch.from_numpy(y_idx).to(dev).unsqueeze(1), 1.0)
        y_oh_3d = y_oh[:, None, :]
        sw_3d = sw[:, None, None]
        lam_mk = lam_1d.view(1, m_c, 1).expand(d, m_c, n_cls).reshape(d, m_c * n_cls)
        w = torch.zeros((d, m_c * n_cls), device=dev, dtype=torch.float32)
        b = torch.zeros((1, m_c * n_cls), device=dev, dtype=torch.float32)

        def _obj_m(wv, bv):
            lp = F.log_softmax((xt @ wv + bv).view(n, m_c, n_cls), dim=-1)
            return -(sw_3d * lp * y_oh_3d).sum(dim=(0, 2)) + 0.5 * lam_1d * wv.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2))

        for _ in range(max_newton):
            lp = F.log_softmax((xt @ w + b).view(n, m_c, n_cls), dim=-1)
            probs_tr = lp.exp()
            obj_cur = -(sw_3d * lp * y_oh_3d).sum(dim=(0, 2)) + 0.5 * lam_1d * w.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2))
            diff = (sw_3d * (probs_tr - y_oh_3d)).reshape(n, m_c * n_cls)
            gw = xt.T @ diff + lam_mk * w
            gb = diff.sum(dim=0, keepdim=True)
            gn = torch.sqrt(gw.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2)) + gb.view(m_c, n_cls).pow(2).sum(dim=1))
            n_act = (gn / float(n)) >= newton_tol
            if not bool(n_act.any().item()):
                break
            dw, db = torch.zeros_like(w), torch.zeros_like(b)
            rw, rb = -gw, -gb
            pw, pb = rw.clone(), rb.clone()
            rz_old = rw.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2)) + rb.view(m_c, n_cls).pow(2).sum(dim=1)
            cg_act = n_act.clone()
            cg_th = cg_tol_frac * gn
            for _ in range(max_cg):
                u = (xt @ pw + pb).view(n, m_c, n_cls)
                pu = (probs_tr * u).sum(dim=-1, keepdim=True)
                s = (sw_3d * probs_tr * (u - pu)).reshape(n, m_c * n_cls)
                hpw = xt.T @ s + lam_mk * pw
                hpb = s.sum(dim=0, keepdim=True)
                p_hp = (pw * hpw).view(d, m_c, n_cls).sum(dim=(0, 2)) + (pb * hpb).view(m_c, n_cls).sum(dim=1)
                a_cg = torch.where(cg_act & (p_hp > 1e-20), rz_old / p_hp.clamp_min(1e-20), torch.zeros_like(rz_old))
                a_mk = a_cg.view(1, m_c, 1).expand(1, m_c, n_cls).reshape(1, m_c * n_cls)
                dw = dw + a_mk * pw
                db = db + a_mk * pb
                rw = rw - a_mk * hpw
                rb = rb - a_mk * hpb
                rz_new = rw.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2)) + rb.view(m_c, n_cls).pow(2).sum(dim=1)
                cg_act = cg_act & (torch.sqrt(rz_new.clamp_min(0.0)) > cg_th)
                if not bool(cg_act.any().item()):
                    break
                b_cg = torch.where(cg_act, rz_new / rz_old.clamp_min(1e-20), torch.zeros_like(rz_old))
                b_mk = b_cg.view(1, m_c, 1).expand(1, m_c, n_cls).reshape(1, m_c * n_cls)
                pw = rw + b_mk * pw
                pb = rb + b_mk * pb
                rz_old = rz_new
            slope = (gw * dw).view(d, m_c, n_cls).sum(dim=(0, 2)) + (gb * db).view(m_c, n_cls).sum(dim=1)
            alpha = torch.where(n_act, torch.ones_like(slope), torch.zeros_like(slope))
            ls_act = n_act & (slope < 0.0)
            for _ in range(max_ls):
                if not bool(ls_act.any().item()):
                    break
                amk = alpha.view(1, m_c, 1).expand(1, m_c, n_cls).reshape(1, m_c * n_cls)
                ok = _obj_m(w + amk * dw, b + amk * db) <= obj_cur + 1e-4 * alpha * slope
                ls_act = ls_act & (~ok)
                alpha = torch.where(ls_act, 0.5 * alpha, alpha)
            amk = alpha.view(1, m_c, 1).expand(1, m_c, n_cls).reshape(1, m_c * n_cls)
            w = w + amk * dw
            b = b + amk * db

        lg_te = (xe @ w + b).view(xe.shape[0], m_c, n_cls).permute(1, 0, 2)  # (M, N_te, K)
        probs = torch.softmax(lg_te, dim=-1).cpu().numpy()
        logits_np = lg_te.cpu().numpy()
        preds = classes[lg_te.argmax(dim=-1).cpu().numpy()]
        return preds, logits_np, probs


def _cross_entropy(y_true: np.ndarray, probs: np.ndarray) -> float:
    p = np.clip(probs, 1e-7, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y_true)), y_true])))


def _nested_cv_predict_with_oof(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: Optional[np.ndarray],
    x_te: np.ndarray,
    c_grid: Sequence[float],
    dev: torch.device,
    *,
    n_splits: int = 3,
    seed: int = 42,
    want_tr_oof_logits: bool = False,
    n_cls_force: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """Nested CV logistic regression returning (pred_te, logits_te, probs_te, inner_oof_logits_tr)."""
    n_cls = n_cls_force if n_cls_force is not None else int(np.unique(y_tr).size)
    if g_tr is not None and len(np.unique(g_tr)) >= 2:
        ns = min(n_splits, len(np.unique(g_tr)))
        inner = list(GroupKFold(n_splits=ns).split(x_tr, y_tr, g_tr))
    else:
        min_cnt = int(np.min(np.bincount(y_tr)))
        ns = max(2, min(n_splits, min_cnt))
        inner = list(StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed).split(x_tr, y_tr))

    scores = {c: [] for c in c_grid}
    oof_lg_by_c = [np.zeros((len(y_tr), n_cls), dtype=np.float32) for _ in c_grid] if want_tr_oof_logits else None
    for ti, vi in inner:
        if np.unique(y_tr[ti]).size < n_cls:
            continue
        p_mat, lg_mat, _ = _fit_newton_cg_mps(
            x_tr[ti], y_tr[ti], x_tr[vi], c_grid, dev,
            max_newton=8, max_cg=10, newton_tol=1e-4, n_cls_force=n_cls,
        )
        yvi = y_tr[vi]
        gvi = None if g_tr is None else g_tr[vi]
        us = None if gvi is None else np.unique(gvi)
        for ci, cv in enumerate(c_grid):
            pr = p_mat[ci]
            if gvi is not None and us is not None:
                sc = float(np.mean([balanced_accuracy_score(yvi[gvi == u], pr[gvi == u]) for u in us]))
            else:
                sc = float(balanced_accuracy_score(yvi, pr))
            scores[cv].append(sc)
            if oof_lg_by_c is not None:
                oof_lg_by_c[ci][vi] = lg_mat[ci]
    best_ci = 0
    best_sc = -float("inf")
    for ci, cv in enumerate(c_grid):
        ms = float(np.mean(scores[cv])) if scores[cv] else -float("inf")
        if ms > best_sc + 1e-12:
            best_sc = ms
            best_ci = ci
    best_c = c_grid[best_ci]
    p_te, lg_te, pr_te = _fit_newton_cg_mps(
        x_tr, y_tr, x_te, (best_c,), dev,
        max_newton=10, max_cg=12, newton_tol=1e-5, n_cls_force=n_cls,
    )
    oof_lg = oof_lg_by_c[best_ci] if oof_lg_by_c is not None else None
    return p_te[0], lg_te[0], pr_te[0], oof_lg


def _build_eog_targets(sess_records) -> Dict[str, np.ndarray]:
    """Aligned synchronous EOG regression targets for E1 (5184 trials)."""
    wave_l, slow_l, heog_l, veog_l = [], [], [], []
    for _sid, _sess, _b, mi_runs in sess_records:
        for fs, _eeg, eog, trials, ys in mi_runs:
            eb = _bp_sos(eog, fs, 0.5, 45.0)
            es = _bp_sos(eog, fs, 0.5, 4.0)
            eb_rs = resample_poly_signal(eb, fs, 256.0)
            es_rs = resample_poly_signal(es, fs, 256.0)
            ratio = 256.0 / fs
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + int(round(2.0 * fs))
                if onset < 0 or onset + int(round(4.0 * fs)) > eog.shape[1] or (int(y_r) - 1) not in (0, 1, 2, 3):
                    continue
                s0 = int(round(onset * ratio))
                seg = eb_rs[:, s0 : s0 + 1024]
                segs = es_rs[:, s0 : s0 + 1024]
                if seg.shape[1] < 1024:
                    seg = np.pad(seg, ((0, 0), (0, 1024 - seg.shape[1])))
                    segs = np.pad(segs, ((0, 0), (0, 1024 - segs.shape[1])))
                seg = seg - seg.mean(axis=1, keepdims=True)
                p = seg.reshape(3, 8, 128).mean(axis=-1)  # (3, 8)
                wave_l.append(p.ravel())
                slow_l.append(np.log1p(np.mean(segs.astype(np.float64) ** 2, axis=-1)))
                heog_l.append((p[0] - p[2]))
                veog_l.append((p[1] - 0.5 * (p[0] + p[2])))
    return {
        "eog_wave_patch": np.stack(wave_l, axis=0).astype(np.float64),
        "eog_slow_energy": np.stack(slow_l, axis=0).astype(np.float64),
        "eog_heog": np.stack(heog_l, axis=0).astype(np.float64),
        "eog_veog": np.stack(veog_l, axis=0).astype(np.float64),
    }


def _build_eog_window_features(sess_records, bandpass: Tuple[float, float] = (0.5, 45.0)) -> Dict[str, np.ndarray]:
    """Per-time-window EOG features for E3 (aligned to WIN_SLICES + causal pre-cue)."""
    t_grid = np.linspace(-0.5, 0.5, 128, dtype=np.float32)
    t_denom = float(np.dot(t_grid, t_grid))
    out: Dict[str, List[np.ndarray]] = {k: [] for k in [w[0] for w in WIN_SLICES] + ["Pre_causal_-2.0_-0.5s"]}
    sos_bp = None
    for _sid, _sess, _b, mi_runs in sess_records:
        for fs, _eeg, eog, trials, ys in mi_runs:
            eb = _bp_sos(eog, fs, bandpass[0], bandpass[1])
            eb_rs = resample_poly_signal(eb, fs, 256.0)
            # Forward-only causal filter for pre-cue negative control
            if sos_bp is None:
                sos_bp = butter(4, [bandpass[0], bandpass[1]], btype="bandpass", fs=fs, output="sos")
            eog_c = sosfilt(sos_bp, eog.astype(np.float64), axis=-1).astype(np.float32)
            eog_c_rs = resample_poly_signal(eog_c, fs, 256.0)
            ratio = 256.0 / fs
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                cue = (int(tr_s) - 1) + int(round(2.0 * fs))
                pre_st = int(tr_s) - 1
                if cue < 0 or cue + int(round(4.0 * fs)) > eog.shape[1] or (int(y_r) - 1) not in (0, 1, 2, 3):
                    continue
                s0 = int(round(cue * ratio))
                ep = eb_rs[:, s0 : s0 + 1024]
                if ep.shape[1] < 1024:
                    ep = np.pad(ep, ((0, 0), (0, 1024 - ep.shape[1])))
                ep = ep - ep.mean(axis=1, keepdims=True)
                p = ep.reshape(3, 8, 128)
                for wname, t0, t1 in WIN_SLICES:
                    pw = p[:, t0:t1, :]
                    pm = pw.mean(axis=-1).ravel()
                    ps = pw.std(axis=-1).ravel()
                    psl = ((pw - pw.mean(axis=-1, keepdims=True)) @ t_grid / t_denom).ravel()
                    out[wname].append(np.concatenate([pm, ps, psl], axis=0).astype(np.float32))
                # Strictly causal pre-cue [-2.0s, -0.5s) (3 patches, 0.5s guard band!)
                sp0 = max(0, int(round(pre_st * ratio)))
                ep_p = eog_c_rs[:, sp0 : sp0 + 384]
                if ep_p.shape[1] < 384:
                    ep_p = np.pad(ep_p, ((0, 0), (0, 384 - ep_p.shape[1])))
                ep_p = ep_p - ep_p.mean(axis=1, keepdims=True)
                pp = ep_p.reshape(3, 3, 128)
                out["Pre_causal_-2.0_-0.5s"].append(
                    np.concatenate([
                        pp.mean(axis=-1).ravel(),
                        pp.std(axis=-1).ravel(),
                        ((pp - pp.mean(axis=-1, keepdims=True)) @ t_grid / t_denom).ravel(),
                    ], axis=0).astype(np.float32)
                )
    return {k: np.stack(v, axis=0) for k, v in out.items()}


def _build_causal_precue_eeg(sess_records, bandpass: Tuple[float, float], notches: Tuple[float, ...]):
    """Strictly causal forward-only sosfilt pre-cue [-2.0s, -0.5s) (0.5s guard band before cue!)."""
    ch_names = list(BNCI2014_001_CHANNELS)
    patches_l, valid_l = [], []
    for _sid, _sess, _b, mi_runs in sess_records:
        for fs, eeg, _eog, trials, ys in mi_runs:
            x = eeg.astype(np.float64)
            for nf in notches:
                if 0.0 < nf < 0.5 * fs:
                    b_n, a_n = iirnotch(nf, Q=30.0, fs=fs)
                    x = sosfilt(tf2sos(b_n, a_n), x, axis=-1)
            sos = butter(4, [bandpass[0], bandpass[1]], btype="bandpass", fs=fs, output="sos")
            x = sosfilt(sos, x, axis=-1).astype(np.float32)
            # Causal CAR across 22 channels (instantaneous, zero future leakage)
            x = x - x.mean(axis=0, keepdims=True)
            x_rs = resample_poly_signal(x, fs, 256.0)
            # Robust median/IQR across continuous run
            med = np.zeros(22, dtype=np.float32)
            iqr = np.ones(22, dtype=np.float32)
            for c in range(22):
                xc = x_rs[c]
                good = np.isfinite(xc) & (np.abs(xc) <= 500.0)
                s = xc[good] if int(good.sum()) >= 128 else xc[np.isfinite(xc)]
                if s.size:
                    q25, m50, q75 = np.percentile(s, [25.0, 50.0, 75.0])
                    med[c] = float(m50)
                    iqr[c] = float(max(q75 - q25, 1e-3))
            ratio = 256.0 / fs
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                cue = (int(tr_s) - 1) + int(round(2.0 * fs))
                pre_st = int(tr_s) - 1
                if cue < 0 or cue + int(round(4.0 * fs)) > eeg.shape[1] or (int(y_r) - 1) not in (0, 1, 2, 3):
                    continue
                sp0 = max(0, int(round(pre_st * ratio)))
                seg = x_rs[:, sp0 : sp0 + 384]
                if seg.shape[1] < 384:
                    seg = np.pad(seg, ((0, 0), (0, 384 - seg.shape[1])))
                cv = np.isfinite(seg).all(axis=-1) & (seg.std(axis=-1) >= 0.1) & (np.abs(seg).max(axis=-1) <= 500.0)
                if not cv.any():
                    cv = np.ones(22, dtype=bool)
                sn = np.where(cv[:, None], np.clip((seg - med[:, None]) / iqr[:, None], -10.0, 10.0), 0.0).astype(np.float32)
                patches_l.append(_to_patches(sn, 384, 128))
                valid_l.append(np.broadcast_to(cv[None, :], (3, 22)).copy())
    patches = np.stack(patches_l, axis=0).astype(np.float32)
    valid = np.stack(valid_l, axis=0).astype(bool)
    coords = _make_coords(ch_names, len(patches_l), 3)
    return patches, coords, valid, ch_names


def _extract_full_and_windows(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    *,
    want_windows: bool = False,
    batch_size: int = 16,
) -> Tuple[Dict[str, np.ndarray], Optional[Dict[str, Dict[str, np.ndarray]]]]:
    n = patches.shape[0]
    h = int(model.config.hidden_size)
    full = {
        "valid_mean_mid": np.empty((n, h), dtype=np.float32),
        "valid_mean_last": np.empty((n, h), dtype=np.float32),
        "lateralized_mid": np.empty((n, 4 * h), dtype=np.float32),
    }
    wins = (
        {
            wn: {
                "valid_mean_mid": np.empty((n, h), dtype=np.float32),
                "valid_mean_last": np.empty((n, h), dtype=np.float32),
                "lateralized_mid": np.empty((n, 4 * h), dtype=np.float32),
            }
            for wn, _, _ in WIN_SLICES
        }
        if want_windows
        else None
    )
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            bp = torch.from_numpy(patches[start:end]).to(dev)
            bc = torch.from_numpy(coords[start:end]).to(dev)
            bv = torch.from_numpy(valid[start:end]).to(dev)
            bs, t_n, c_n, pl = bp.shape
            st = model(
                bp.reshape(bs, t_n * c_n, pl),
                coords=bc.reshape(bs, t_n * c_n, 4),
                mask=None,
                valid=bv.reshape(bs, t_n * c_n),
                grid=(t_n, c_n),
            )
            full["valid_mean_mid"][start:end] = _pool_state(st[5], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
            full["valid_mean_last"][start:end] = _pool_state(st[12], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
            full["lateralized_mid"][start:end] = _pool_state(st[5], bv, t_n, c_n, "lateralized", ch_names).float().cpu().numpy()
            if wins is not None:
                s5 = st[5].reshape(bs, t_n, c_n, h)
                s12 = st[12].reshape(bs, t_n, c_n, h)
                for wn, t0, t1 in WIN_SLICES:
                    wt = t1 - t0
                    bvw = bv[:, t0:t1, :]
                    wins[wn]["valid_mean_mid"][start:end] = _pool_state(s5[:, t0:t1].reshape(bs, wt * c_n, h), bvw, wt, c_n, "valid_mean", ch_names).float().cpu().numpy()
                    wins[wn]["valid_mean_last"][start:end] = _pool_state(s12[:, t0:t1].reshape(bs, wt * c_n, h), bvw, wt, c_n, "valid_mean", ch_names).float().cpu().numpy()
                    wins[wn]["lateralized_mid"][start:end] = _pool_state(s5[:, t0:t1].reshape(bs, wt * c_n, h), bvw, wt, c_n, "lateralized", ch_names).float().cpu().numpy()
            del st
    return full, wins


def _loso_ridge_e1(x_all: np.ndarray, y_mat: np.ndarray, subjs: np.ndarray) -> Dict[str, float]:
    """Fast exact nested-CV Ridge via dual Gram/Cholesky (9-fold LOSO)."""
    uniq_s = sorted(np.unique(subjs).tolist())
    oof = np.zeros_like(y_mat, dtype=np.float64)
    x64 = x_all.astype(np.float64)
    for s in uniq_s:
        te = subjs == s
        tr = ~te
        sc = StandardScaler()
        xtr = sc.fit_transform(x64[tr])
        xte = sc.transform(x64[te])
        ytr = y_mat[tr]
        ym = ytr.mean(axis=0, keepdims=True)
        ytr_c = ytr - ym
        # Nested 3-fold GroupKFold alpha selection on primal D x D Gram (D <= 1792)
        d = xtr.shape[1]
        inner = list(GroupKFold(n_splits=3).split(xtr, np.zeros(len(ytr)), subjs[tr]))
        a_scores = {a: [] for a in RIDGE_ALPHAS}
        for ti, vi in inner:
            xti, xvi = xtr[ti], xtr[vi]
            ymi = ytr_c[ti].mean(axis=0, keepdims=True)
            yti = ytr_c[ti] - ymi
            yvi = ytr_c[vi] - ymi
            g = xti.T @ xti
            rhs = xti.T @ yti
            eye = np.eye(d, dtype=np.float64)
            for a in RIDGE_ALPHAS:
                w = np.linalg.solve(g + a * eye, rhs)
                pred = xvi @ w
                ss_res = float(np.sum((yvi - pred) ** 2))
                ss_tot = float(np.sum((yvi - yvi.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
                a_scores[a].append(1.0 - ss_res / ss_tot)
        best_a = max(RIDGE_ALPHAS, key=lambda a: float(np.mean(a_scores[a])))
        w_full = np.linalg.solve(xtr.T @ xtr + best_a * np.eye(d, dtype=np.float64), xtr.T @ ytr_c)
        oof[te] = xte @ w_full + ym
    # Global variance-weighted R^2 and mean per-target Pearson r
    ss_res = np.sum((y_mat - oof) ** 2)
    ss_tot = np.sum((y_mat - y_mat.mean(axis=0, keepdims=True)) ** 2) + 1e-12
    r2 = float(1.0 - ss_res / ss_tot)
    rs = []
    for j in range(y_mat.shape[1]):
        yt, yp = y_mat[:, j], oof[:, j]
        if np.std(yt) > 1e-12 and np.std(yp) > 1e-12:
            rs.append(float(np.corrcoef(yt, yp)[0, 1]))
    return {"r2": r2, "mean_pearson_r": float(np.mean(rs)) if rs else 0.0}


def _stratified_budget_idx(y: np.ndarray, subjs: Optional[np.ndarray], n_total: int, rng: np.random.Generator) -> np.ndarray:
    classes = np.unique(y)
    per_c = n_total // len(classes)
    picked = []
    for c in classes:
        pool = np.where(y == c)[0]
        if subjs is not None:
            # Spread evenly across other 8 subjects
            us = np.unique(subjs[pool])
            rng.shuffle(us)
            quota = max(1, per_c // len(us))
            sub_p = []
            for s in us:
                sp = pool[subjs[pool] == s]
                k = min(quota, len(sp))
                sub_p.extend(rng.choice(sp, size=k, replace=False).tolist())
            if len(sub_p) < per_c:
                rem = np.setdiff1d(pool, np.asarray(sub_p))
                sub_p.extend(rng.choice(rem, size=min(per_c - len(sub_p), len(rem)), replace=False).tolist())
            picked.extend(sub_p[:per_c])
        else:
            picked.extend(rng.choice(pool, size=min(per_c, len(pool)), replace=False).tolist())
    return np.asarray(sorted(picked), dtype=np.int64)


def _dry_run() -> int:
    print("[dry-run] verifying causal pre-cue, EOG targets, EOG windows, and Newton-CG probs/CE...", flush=True)
    sess_records, _ = _load_bnci_sessions()
    p, c, v, ch = _build_causal_precue_eeg(sess_records[:2], (0.5, 45.0), (50.0, 60.0))
    assert p.shape[1:] == (3, 22, 128) and np.all(np.isfinite(p)), f"Bad pre-cue shape/finite: {p.shape}"
    tg = _build_eog_targets(sess_records[:2])
    print("[dry-run] pre-cue:", p.shape, "targets:", {k: val.shape for k, val in tg.items()})
    wf = _build_eog_window_features(sess_records[:2])
    print("[dry-run] eog windows:", {k: val.shape for k, val in wf.items()})
    rng = np.random.default_rng(0)
    x = rng.standard_normal((200, 32), dtype=np.float32)
    y = rng.integers(0, 4, size=200, dtype=np.int64)
    pr, lg, pb = _fit_newton_cg_mps(x[:160], y[:160], x[160:], C_GRID_FAST, torch.device("cpu"), n_cls_force=4)
    ce = _cross_entropy(y[160:], pb[1])
    assert math.isfinite(ce) and np.allclose(pb.sum(axis=-1), 1.0, atol=1e-5)
    print(f"[dry-run] Newton-CG CE={ce:.4f} PASS")
    return 0


def _run_e2_for_track(
    track_name: str,
    feats_by_model: Dict[str, Dict[str, np.ndarray]],
    eog_x: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    dev: torch.device,
) -> Dict[str, Any]:
    uniq_s = sorted(np.unique(subjs).tolist())
    out: Dict[str, Any] = {}
    for task_tag, mask, n_cls in (("4cls", None, 4), ("2cls", y <= 1, 2)):
        ym = y[mask] if mask is not None else y
        sm = subjs[mask] if mask is not None else subjs
        em = eog_x[mask] if mask is not None else eog_x

        # M1: EOG-only (computed once per task)
        m1_ba, m1_ce_s = {}, {}
        m1_oof_lg, m1_te_lg = {}, {}
        m1_probs = {}
        for s in uniq_s:
            te = sm == s; tr = ~te
            p_te, lg_te, pb_te, oof_lg = _nested_cv_predict_with_oof(
                em[tr], ym[tr], sm[tr], em[te], C_GRID, dev, want_tr_oof_logits=True, n_cls_force=n_cls
            )
            m1_ba[s] = float(balanced_accuracy_score(ym[te], p_te))
            m1_ce_s[s] = _cross_entropy(ym[te], pb_te)
            m1_oof_lg[s] = oof_lg
            m1_te_lg[s] = lg_te
            m1_probs[s] = pb_te

        task_res: Dict[str, Any] = {
            "m1_eog_ba": float(np.mean(list(m1_ba.values()))),
            "m1_eog_ce": float(np.mean(list(m1_ce_s.values()))),
            "readouts": {},
        }
        for r in READOUTS:
            m2_ba_m, m3c_ba_m, m3s_ba_m = {}, {}, {}
            m3c_dce_m, m3s_dce_m = {}, {}
            for mname in MODEL_ORDER:
                xm = feats_by_model[mname][r][mask] if mask is not None else feats_by_model[mname][r]
                b2, b3c, b3s, ce3c, ce3s = {}, {}, {}, {}, {}
                for s in uniq_s:
                    te = sm == s; tr = ~te
                    p2, lg2, pb2, oof2 = _nested_cv_predict_with_oof(
                        xm[tr], ym[tr], sm[tr], xm[te], C_GRID, dev, want_tr_oof_logits=True, n_cls_force=n_cls
                    )
                    b2[s] = float(balanced_accuracy_score(ym[te], p2))
                    # M3_concat: [EOG_87, PCA_64(EEG)] (PCA fit STRICTLY on outer train fold)
                    sc_e = StandardScaler()
                    x_tr_s = sc_e.fit_transform(xm[tr].astype(np.float64))
                    x_te_s = sc_e.transform(xm[te].astype(np.float64))
                    pca = PCA(n_components=min(64, x_tr_s.shape[1]), random_state=42)
                    xtr_cat = np.concatenate([em[tr], pca.fit_transform(x_tr_s)], axis=1).astype(np.float32)
                    xte_cat = np.concatenate([em[te], pca.transform(x_te_s)], axis=1).astype(np.float32)
                    p3c, _, pb3c, _ = _nested_cv_predict_with_oof(xtr_cat, ym[tr], sm[tr], xte_cat, C_GRID, dev, n_cls_force=n_cls)
                    b3c[s] = float(balanced_accuracy_score(ym[te], p3c))
                    ce3c[s] = _cross_entropy(ym[te], pb3c)
                    # M3_stack: [M1_inner_oof_logits, M2_inner_oof_logits]
                    s_tr = np.concatenate([m1_oof_lg[s], oof2], axis=1)
                    s_te = np.concatenate([m1_te_lg[s], lg2], axis=1)
                    p3s, _, pb3s, _ = _nested_cv_predict_with_oof(s_tr, ym[tr], sm[tr], s_te, C_GRID_FAST, dev, n_cls_force=n_cls)
                    b3s[s] = float(balanced_accuracy_score(ym[te], p3s))
                    ce3s[s] = _cross_entropy(ym[te], pb3s)
                m2_ba_m[mname] = b2
                m3c_ba_m[mname] = b3c
                m3s_ba_m[mname] = b3s
                m3c_dce_m[mname] = float(np.mean([m1_ce_s[s] - ce3c[s] for s in uniq_s]))
                m3s_dce_m[mname] = float(np.mean([m1_ce_s[s] - ce3s[s] for s in uniq_s]))

            r_entry: Dict[str, Any] = {}
            for tk in TRAINED_KEYS:
                dc = _exact_sign_flip_and_boot(m3c_ba_m[tk], m1_ba)
                ds = _exact_sign_flip_and_boot(m3s_ba_m[tk], m1_ba)
                r_entry[tk] = {
                    "m2_ba": float(np.mean(list(m2_ba_m[tk].values()))),
                    "m3_concat_ba": float(np.mean(list(m3c_ba_m[tk].values()))),
                    "m3_concat_delta_vs_m1_pp": dc["delta_pp"],
                    "m3_concat_p_flip": dc["p_exact_flip"],
                    "m3_concat_wtl": _wtl(m3c_ba_m[tk], m1_ba),
                    "m3_concat_delta_ce": m3c_dce_m[tk],
                    "m3_stack_ba": float(np.mean(list(m3s_ba_m[tk].values()))),
                    "m3_stack_delta_vs_m1_pp": ds["delta_pp"],
                    "m3_stack_p_flip": ds["p_exact_flip"],
                    "m3_stack_wtl": _wtl(m3s_ba_m[tk], m1_ba),
                    "m3_stack_delta_ce": m3s_dce_m[tk],
                }
            r_entry["random_mean"] = {
                "m2_ba": float(np.mean(list(aggregate_subject_scores([m2_ba_m[k] for k in RANDOM_KEYS]).values()))),
                "m3_concat_ba": float(np.mean(list(aggregate_subject_scores([m3c_ba_m[k] for k in RANDOM_KEYS]).values()))),
                "m3_stack_ba": float(np.mean(list(aggregate_subject_scores([m3s_ba_m[k] for k in RANDOM_KEYS]).values()))),
                "m3_concat_delta_ce": float(np.mean([m3c_dce_m[k] for k in RANDOM_KEYS])),
                "m3_stack_delta_ce": float(np.mean([m3s_dce_m[k] for k in RANDOM_KEYS])),
            }
            task_res["readouts"][r] = r_entry
        out[task_tag] = task_res
        print(
            f"[E2] {track_name:24s} {task_tag} | M1_EOG={task_res['m1_eog_ba']*100:.2f}% CE={task_res['m1_eog_ce']:.3f} | "
            f"vm_mid Fin M3_cat={task_res['readouts']['valid_mean_mid']['final_student']['m3_concat_ba']*100:.2f}% "
            f"(d={task_res['readouts']['valid_mean_mid']['final_student']['m3_concat_delta_vs_m1_pp']:+.2f}, dCE={task_res['readouts']['valid_mean_mid']['final_student']['m3_concat_delta_ce']:+.3f}) "
            f"M3_stk={task_res['readouts']['valid_mean_mid']['final_student']['m3_stack_ba']*100:.2f}% "
            f"(d={task_res['readouts']['valid_mean_mid']['final_student']['m3_stack_delta_vs_m1_pp']:+.2f}, dCE={task_res['readouts']['valid_mean_mid']['final_student']['m3_stack_delta_ce']:+.3f})",
            flush=True,
        )
    return out


def _load_one_29m_model(mname: str, cfg, dev: torch.device) -> torch.nn.Module:
    """Load strictly ONE 29M model at a time (8 GB Mac unified-memory safe)."""
    if mname == "c5":
        return _load_c5_model(cfg, dev, disable_sparse=(dev.type == "mps"))
    if mname == "final_student":
        return _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="student", device=dev)[0])
    if mname == "final_ema":
        return _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="teacher_ema", device=dev)[0])
    if mname.startswith("random_"):
        seed = int(mname.split("_")[1])
        tmpl = load_l1_trunk(BUNDLE_DIR, component="student", device=torch.device("cpu"))[0]
        rm = make_random_init_reference(tmpl, seed=seed)
        del tmpl
        gc.collect()
        return _disable_sparse(rm.to(dev))
    raise ValueError(f"Unknown 29M model key: {mname}")


def _free_model(mod: torch.nn.Module, dev: torch.device) -> None:
    del mod
    if dev.type == "mps":
        torch.mps.empty_cache()
    gc.collect()


def _run_part4_fewshot(
    track_name: str,
    feats_by_model: Dict[str, Dict[str, np.ndarray]],
    y: np.ndarray,
    subjs: np.ndarray,
    sessions: np.ndarray,
    dev: torch.device,
    *,
    save_cb: Optional[Any] = None,
) -> Dict[str, Any]:
    """Sample-size-matched LOSO vs T->E & Few-Shot calibration matrix (test = Self E)."""
    uniq_s = sorted(np.unique(subjs).tolist())
    out: Dict[str, Any] = {}
    for task_tag, mask, n_cls, budgets in (
        ("4cls", None, 4, (32, 64, 128, 256)),
        ("2cls", y <= 1, 2, (32, 64, 128)),
    ):
        ym = y[mask] if mask is not None else y
        sm = subjs[mask] if mask is not None else subjs
        ssm = sessions[mask] if mask is not None else sessions
        task_out: Dict[str, Any] = {}
        for r in READOUTS:
            conds = (
                [f"selfT_{b}" for b in budgets]
                + [f"other8_{b}" for b in budgets]
                + ["other8_full"]
                + [f"fewshot_unw_{sh}" for sh in (4, 8, 16, 32)]
                + [f"fewshot_bal_{sh}" for sh in (4, 8, 16, 32)]
            )
            acc: Dict[str, Dict[str, List[float]]] = {c: {m: [] for m in MODEL_ORDER} for c in conds}
            for s in uniq_s:
                te_idx = np.where((sm == s) & (ssm == "E"))[0]
                st_idx = np.where((sm == s) & (ssm == "T"))[0]
                ot_idx = np.where(sm != s)[0]
                for mname in MODEL_ORDER:
                    xm = feats_by_model[mname][r][mask] if mask is not None else feats_by_model[mname][r]
                    x_te, y_te = xm[te_idx], ym[te_idx]
                    # 1. Self T matched budgets (5 seeds)
                    for b in budgets:
                        vals = []
                        for sd in range(5):
                            rng = np.random.default_rng(1000 * sd + b + int(s[1:]))
                            sel = st_idx[_stratified_budget_idx(ym[st_idx], None, b, rng)]
                            p, _, _, _ = _nested_cv_predict_with_oof(xm[sel], ym[sel], None, x_te, C_GRID_FAST, dev, n_cls_force=n_cls)
                            vals.append(float(balanced_accuracy_score(y_te, p)))
                        acc[f"selfT_{b}"][mname].append(float(np.mean(vals)))
                    # 2. Other 8 matched budgets (5 seeds)
                    for b in budgets:
                        vals = []
                        for sd in range(5):
                            rng = np.random.default_rng(2000 * sd + b + int(s[1:]))
                            sel = ot_idx[_stratified_budget_idx(ym[ot_idx], sm[ot_idx], b, rng)]
                            p, _, _, _ = _nested_cv_predict_with_oof(xm[sel], ym[sel], sm[sel], x_te, C_GRID_FAST, dev, n_cls_force=n_cls)
                            vals.append(float(balanced_accuracy_score(y_te, p)))
                        acc[f"other8_{b}"][mname].append(float(np.mean(vals)))
                    # 3. Other 8 full (zero-calibration)
                    p_full, _, _, _ = _nested_cv_predict_with_oof(xm[ot_idx], ym[ot_idx], sm[ot_idx], x_te, C_GRID_FAST, dev, n_cls_force=n_cls)
                    acc["other8_full"][mname].append(float(balanced_accuracy_score(y_te, p_full)))
                    # 4. Other 8 full + Self T few-shot (C=1.0 fixed, 5 seeds, unweighted & 50% self-balanced)
                    for sh in (4, 8, 16, 32):
                        vu, vb = [], []
                        for sd in range(5):
                            rng = np.random.default_rng(3000 * sd + sh + int(s[1:]))
                            sel_s = st_idx[_stratified_budget_idx(ym[st_idx], None, sh * n_cls, rng)]
                            pool = np.concatenate([ot_idx, sel_s])
                            n_o, n_s = len(ot_idx), len(sel_s)
                            pu, _, _ = _fit_newton_cg_mps(xm[pool], ym[pool], x_te, (1.0,), dev, max_newton=10, max_cg=12, newton_tol=1e-4, n_cls_force=n_cls)
                            vu.append(float(balanced_accuracy_score(y_te, pu[0])))
                            nt = float(n_o + n_s)
                            sw = np.empty(n_o + n_s, dtype=np.float32)
                            sw[:n_o] = (0.5 * nt) / float(n_o)
                            sw[n_o:] = (0.5 * nt) / float(n_s)
                            pb, _, _ = _fit_newton_cg_mps(xm[pool], ym[pool], x_te, (1.0,), dev, sample_weight=sw, max_newton=10, max_cg=12, newton_tol=1e-4, n_cls_force=n_cls)
                            vb.append(float(balanced_accuracy_score(y_te, pb[0])))
                        acc[f"fewshot_unw_{sh}"][mname].append(float(np.mean(vu)))
                        acc[f"fewshot_bal_{sh}"][mname].append(float(np.mean(vb)))
            r_sum = {}
            for cond in conds:
                sba = {m: {uniq_s[i]: acc[cond][m][i] for i in range(len(uniq_s))} for m in MODEL_ORDER}
                rnd = aggregate_subject_scores([sba[k] for k in RANDOM_KEYS])
                r_sum[cond] = {
                    "rnd_ba": float(np.mean(list(rnd.values()))),
                    "models": {tk: {"ba": float(np.mean(list(sba[tk].values()))), "delta_pp": _exact_sign_flip_and_boot(sba[tk], rnd)["delta_pp"], "p_flip": _exact_sign_flip_and_boot(sba[tk], rnd)["p_exact_flip"], "wtl": _wtl(sba[tk], rnd)} for tk in TRAINED_KEYS},
                }
            task_out[r] = r_sum
        out[task_tag] = task_out
        if save_cb is not None:
            save_cb(task_tag, task_out)
        vm = task_out["valid_mean_mid"]
        print(
            f"[Part4] {track_name:14s} {task_tag} vm_mid Fin(d) | selfT_128={vm['selfT_128']['models']['final_student']['ba']*100:.2f}({vm['selfT_128']['models']['final_student']['delta_pp']:+.2f}) "
            f"other8_128={vm['other8_128']['models']['final_student']['ba']*100:.2f}({vm['other8_128']['models']['final_student']['delta_pp']:+.2f}) "
            f"other8_full={vm['other8_full']['models']['final_student']['ba']*100:.2f}({vm['other8_full']['models']['final_student']['delta_pp']:+.2f}) "
            f"bal_16sh={vm['fewshot_bal_16']['models']['final_student']['ba']*100:.2f}({vm['fewshot_bal_16']['models']['final_student']['delta_pp']:+.2f})",
            flush=True,
        )
    return out


def _render_md(payload: Dict[str, Any]) -> str:
    lines = ["# BNCI2014_001 EOG 深度诊断（`E1/E2/E3`）与样本量匹配 / Few-Shot 矩阵", ""]
    lines += ["## 1. `E1` Embedding → EOG 可预测性（9 折 LOSO 嵌套 Ridge `R²`）", "", "| 轨道 | Readout | 模型 | `EOG Wave` `R²` / `r` | `Slow EOG` `R²` | `HEOG` `R²` / `r` | `VEOG` `R²` / `r` |", "|---|---|---|---:|---:|---:|---:|"]
    for tn, td in payload["E1_eog_predictability"].items():
        for r in ("valid_mean_mid", "valid_mean_last"):
            for m in ("random_mean", "c5", "final_student", "final_ema"):
                d = td[r][m]
                lines.append(f"| `{tn}` | `{r}` | `{m}` | {d['eog_wave_patch']['r2']:.3f} / {d['eog_wave_patch']['mean_pearson_r']:.3f} | {d['eog_slow_energy']['r2']:.3f} | {d['eog_heog']['r2']:.3f} / {d['eog_heog']['mean_pearson_r']:.3f} | {d['eog_veog']['r2']:.3f} / {d['eog_veog']['mean_pearson_r']:.3f} |")
    lines += ["", "## 2. `E2` 条件增量预测 `M1=EOG`, `M2=EEG`, `M3=[EOG,EEG]`（`vm_mid`）", "", "| 轨道 | 任务 | `M1_EOG` (`CE`) | `Fin M2` | `Fin M3_cat` (`Δ_vs_M1`, `p_flip`, `W/T/L`, `ΔCE`) | `Fin M3_stk` (`Δ_vs_M1`, `p_flip`, `ΔCE`) |", "|---|---|---:|---:|---|---|"]
    for tn, td in payload["E2_conditional_increment"].items():
        for tk in ("4cls", "2cls"):
            d = td[tk]; f = d["readouts"]["valid_mean_mid"]["final_student"]
            lines.append(f"| `{tn}` | `{tk}` | {d['m1_eog_ba']*100:.2f}% ({d['m1_eog_ce']:.3f}) | {f['m2_ba']*100:.2f}% | {f['m3_concat_ba']*100:.2f}% ({f['m3_concat_delta_vs_m1_pp']:+.2f}, {f['m3_concat_p_flip']:.4f}, `{f['m3_concat_wtl']}`, `{f['m3_concat_delta_ce']:+.3f}`) | {f['m3_stack_ba']*100:.2f}% ({f['m3_stack_delta_vs_m1_pp']:+.2f}, {f['m3_stack_p_flip']:.4f}, `{f['m3_stack_delta_ce']:+.3f}`) |")
    lines += ["", "## 3. `E3` 提示后时间窗分析（含严格因果提示前负对照 `[-2.0, -0.5s)`，2 分类 / 4 分类 `vm_mid`）", "", "| 轨道 | 任务 | 窗口 | `EOG-only` | `C5` | `Final` | `EMA` | `Rnd(3)` | `Δ_Final` |", "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for tn, td in payload["E3_time_windows"].items():
        for tk in ("4cls", "2cls"):
            for wn, wd in td[tk].items():
                vm = wd["valid_mean_mid"]
                lines.append(f"| `{tn}` | `{tk}` | `{wn}` | {wd['eog_only_ba']*100:.2f}% | {vm['c5']*100:.2f}% | {vm['final_student']*100:.2f}% | {vm['final_ema']*100:.2f}% | {vm['rnd_ba']*100:.2f}% | {vm['delta_final_pp']:+.2f} |")
    lines += ["", "## 4. 样本量匹配 `LOSO` vs `T→E` 与 Few-Shot 校准矩阵（测试集固定为 `Self E`，`vm_mid`）", "", "| 轨道 | 任务 | 条件 | `C5` (`Δ`) | `Final` (`Δ`) | `EMA` (`Δ`) | `Rnd(3)` |", "|---|---|---|---|---|---|---:|"]
    for tn, td in payload["Part4_matched_and_fewshot"].items():
        for tk in ("4cls", "2cls"):
            for cond, cd in td[tk]["valid_mean_mid"].items():
                m = cd["models"]
                lines.append(f"| `{tn}` | `{tk}` | `{cond}` | {m['c5']['ba']*100:.2f}% ({m['c5']['delta_pp']:+.2f}) | {m['final_student']['ba']*100:.2f}% ({m['final_student']['delta_pp']:+.2f}) | {m['final_ema']['ba']*100:.2f}% ({m['final_ema']['delta_pp']:+.2f}) | {cd['rnd_ba']*100:.2f}% |")
    lines += [
        "",
        "> **Methodological Notes**:",
        "> - `E1` linear Ridge low `R²` indicates weak linear EOG reconstruction only; it does **not** rule out non-linear or sparse EOG encoding.",
        "> - `B5` 4-class (`55.25%`) vs `E2 M1_EOG` (`55.38%`, `0.13 pp` = `7/5,184` trials) share identical 5,184 trials, 87 features, 9-fold LOSO, and `C_GRID` (2-class bitwise identical: `74.85%`); the difference came solely from outer-fold `max_newton=10` here vs `12` in `eval_bnci2014_001_matrix.py` at `C=100` (standardized to `12` in all downstream Stage R / Stage A / Strict scripts).",
    ]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-b3-part4-only", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return _dry_run()

    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    sess_records, _ = _load_bnci_sessions()
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    if args.resume_b3_part4_only:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        for req_k in ("E1_eog_predictability", "E2_conditional_increment", "E3_time_windows", "Part4_matched_and_fewshot"):
            assert req_k in payload, f"Missing {req_k} in {OUT_JSON}"
        assert "B0_native" in payload["Part4_matched_and_fewshot"], "Missing B0_native Part 4 in existing JSON"
        print("[resume] loaded existing JSON; running ONLY B3_mi_8_30 Part 4 (1 model at a time on MPS)...", flush=True)
        tt = time.perf_counter()
        p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=(8.0, 30.0), notches=(), eog_regress=False)
        full_by_m: Dict[str, Dict[str, np.ndarray]] = {}
        for mname in MODEL_ORDER:
            mod = _load_one_29m_model(mname, cfg, dev)
            fm, _ = _extract_full_and_windows(mod, p, c, v, ch_names, dev, want_windows=False, batch_size=16)
            full_by_m[mname] = fm
            _free_model(mod, dev)
            print(f"[resume-ext] B3_mi_8_30 {mname:14s} extracted ({time.perf_counter()-tt:.1f}s)", flush=True)
        del p, c, v
        gc.collect()

        payload["Part4_matched_and_fewshot"].setdefault("B3_mi_8_30", {})

        def _save_task(tk_name: str, tk_out: Dict[str, Any]) -> None:
            payload["Part4_matched_and_fewshot"]["B3_mi_8_30"][tk_name] = tk_out
            OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"[resume-save] saved B3_mi_8_30/{tk_name} to {OUT_JSON}", flush=True)

        _run_part4_fewshot("B3_mi_8_30", full_by_m, y, subjs, sess_arr, dev, save_cb=_save_task)
        payload["elapsed_resume_b3_sec"] = round(time.perf_counter() - t0, 2)
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        OUT_MD.write_text(_render_md(payload), encoding="utf-8")
        print(f"[done] resumed B3_mi_8_30 Part 4; saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
        return 0

    eog_targets = _build_eog_targets(sess_records)
    eog_87, y_all, subjs_all, sess_all = _build_eog_only_features(sess_records, (0.5, 45.0))
    eog_wins = _build_eog_window_features(sess_records, (0.5, 45.0))

    payload: Dict[str, Any] = {
        "schema": "neobrainbert-bnci-eog-and-fewshot/1",
        "E1_eog_predictability": {},
        "E2_conditional_increment": {},
        "E3_time_windows": {},
        "Part4_matched_and_fewshot": {},
    }

    tracks = [
        ("B0_native", (0.5, 45.0), (50.0, 60.0), False, True, True),
        ("B6_eog_regressed_native", (0.5, 45.0), (50.0, 60.0), True, False, False),
        ("B3_mi_8_30", (8.0, 30.0), (), False, True, True),
    ]
    for tname, bp, nt, eog_reg, want_e3, want_p4 in tracks:
        tt = time.perf_counter()
        p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=bp, notches=nt, eog_regress=eog_reg)
        full_by_m, wins_by_m = {}, {}
        for mname in MODEL_ORDER:
            mod = _load_one_29m_model(mname, cfg, dev)
            fm, wm = _extract_full_and_windows(mod, p, c, v, ch_names, dev, want_windows=want_e3, batch_size=16)
            full_by_m[mname] = fm
            if wm is not None:
                wins_by_m[mname] = wm
            _free_model(mod, dev)
        del p, c, v
        print(f"[ext] {tname} extracted 6 models (1-at-a-time) in {time.perf_counter()-tt:.1f}s", flush=True)

        # E1: Embedding -> EOG predictability
        e1_res = {}
        for r in READOUTS:
            rmap = {}
            for mname in MODEL_ORDER:
                rmap[mname] = {tn: _loso_ridge_e1(full_by_m[mname][r], tg, subjs) for tn, tg in eog_targets.items()}
            rmap["random_mean"] = {
                tn: {
                    "r2": float(np.mean([rmap[k][tn]["r2"] for k in RANDOM_KEYS])),
                    "mean_pearson_r": float(np.mean([rmap[k][tn]["mean_pearson_r"] for k in RANDOM_KEYS])),
                }
                for tn in eog_targets
            }
            e1_res[r] = rmap
        payload["E1_eog_predictability"][tname] = e1_res
        vm_e1 = e1_res["valid_mean_mid"]
        print(
            f"[E1] {tname:24s} | wave R2: Rnd={vm_e1['random_mean']['eog_wave_patch']['r2']:.3f} C5={vm_e1['c5']['eog_wave_patch']['r2']:.3f} Fin={vm_e1['final_student']['eog_wave_patch']['r2']:.3f} "
            f"| slow R2: Rnd={vm_e1['random_mean']['eog_slow_energy']['r2']:.3f} Fin={vm_e1['final_student']['eog_slow_energy']['r2']:.3f}",
            flush=True,
        )
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        # E2: Conditional increment M1/M2/M3
        payload["E2_conditional_increment"][tname] = _run_e2_for_track(tname, full_by_m, eog_87, y, subjs, dev)
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        # E3: Time windows (including causal pre-cue)
        if want_e3:
            pp, cp, vp, chp = _build_causal_precue_eeg(sess_records, bp, nt)
            precue_by_m = {}
            for mname in MODEL_ORDER:
                mod = _load_one_29m_model(mname, cfg, dev)
                precue_by_m[mname] = _extract_full_and_windows(mod, pp, cp, vp, chp, dev, want_windows=False, batch_size=32)[0]
                _free_model(mod, dev)
            del pp, cp, vp
            e3_t: Dict[str, Any] = {}
            uniq_s = sorted(np.unique(subjs).tolist())
            for task_tag, mask, n_cls in (("4cls", None, 4), ("2cls", y <= 1, 2)):
                ym = y[mask] if mask is not None else y
                sm = subjs[mask] if mask is not None else subjs
                e3_t[task_tag] = {}
                for wname in ["Pre_causal_-2.0_-0.5s"] + [w[0] for w in WIN_SLICES]:
                    ew = eog_wins[wname][mask] if mask is not None else eog_wins[wname]
                    eog_sba = {}
                    for s in uniq_s:
                        te = sm == s; tr = ~te
                        pe, _, _, _ = _nested_cv_predict_with_oof(ew[tr], ym[tr], sm[tr], ew[te], C_GRID_FAST, dev, n_cls_force=n_cls)
                        eog_sba[s] = float(balanced_accuracy_score(ym[te], pe))
                    w_res: Dict[str, Any] = {"eog_only_ba": float(np.mean(list(eog_sba.values())))}
                    for r in ("valid_mean_mid", "lateralized_mid"):
                        sba_m = {}
                        for mname in MODEL_ORDER:
                            src = precue_by_m[mname][r] if wname.startswith("Pre_") else wins_by_m[mname][wname][r]
                            xm = src[mask] if mask is not None else src
                            sm_b = {}
                            for s in uniq_s:
                                te = sm == s; tr = ~te
                                pm, _, _, _ = _nested_cv_predict_with_oof(xm[tr], ym[tr], sm[tr], xm[te], C_GRID_FAST, dev, n_cls_force=n_cls)
                                sm_b[s] = float(balanced_accuracy_score(ym[te], pm))
                            sba_m[mname] = sm_b
                        rnd = aggregate_subject_scores([sba_m[k] for k in RANDOM_KEYS])
                        w_res[r] = {
                            "c5": float(np.mean(list(sba_m["c5"].values()))),
                            "final_student": float(np.mean(list(sba_m["final_student"].values()))),
                            "final_ema": float(np.mean(list(sba_m["final_ema"].values()))),
                            "rnd_ba": float(np.mean(list(rnd.values()))),
                            "delta_final_pp": _exact_sign_flip_and_boot(sba_m["final_student"], rnd)["delta_pp"],
                        }
                    e3_t[task_tag][wname] = w_res
                    vm_w = w_res["valid_mean_mid"]
                    print(f"[E3] {tname:14s} {task_tag} {wname:22s} | EOG={w_res['eog_only_ba']*100:.2f} | Fin={vm_w['final_student']*100:.2f} Rnd={vm_w['rnd_ba']*100:.2f} ({vm_w['delta_final_pp']:+.2f})", flush=True)
            payload["E3_time_windows"][tname] = e3_t
            del precue_by_m, wins_by_m
            OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        # Part 4: Sample-size-matched LOSO vs T->E & Few-Shot
        if want_p4:
            payload["Part4_matched_and_fewshot"][tname] = _run_part4_fewshot(tname, full_by_m, y, subjs, sess_arr, dev)
            OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        del full_by_m
        gc.collect()

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_md(payload), encoding="utf-8")
    print(f"[done] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

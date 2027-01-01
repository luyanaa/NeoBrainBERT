#!/usr/bin/env python3
"""P0 BNCI2014_001 (BCI Competition IV-2a) B0-B8 Evaluation Matrix.

Tracks (all strictly zero-leakage; overlap_status="unresolved", 0 exact/alias matches
against the 116 gen-2499 pretraining corpora):
  B0_native_4cls          : P2 Native (0.5-45 Hz, notch 50/60, CAR, 15s QC), 4-class
  B1_native_2cls          : Exact subset of B0 features (left vs right hand, 0 extra forward pass)
  B2_clean4_4/2cls        : Continuous 4-40 Hz, full 4s (8 patches)
  B2_clean3_bakas_4/2cls  : Continuous 4-40 Hz, drop initial 1s (6 patches, Bakas 2025)
  B3_mi_8_30_4/2cls       : Continuous 8-30 Hz, 4s
  B4_slow_05_4_4/2cls     : Continuous 0.5-4 Hz, 4s
  B5_eog_only             : Pure 3-channel EOG baseline (0.5-45 Hz & 0.5-4 Hz, no neural model)
  B6_eog_regressed_native : Schlogl et al. (2007) EOG regression fitted ONLY on unlabeled
                            calibration runs (trial.size == 0) per session, then P2 Native
  B6b_eog_regressed_slow  : Same EOG-regressed continuous EEG, then 0.5-4 Hz (EOG vs SCP)
  B7_central_only         : 17 symmetric sensorimotor channels (no Fz, P1/Pz/P2/POz) BEFORE CAR
  B8_eegmmidb_to_bnci     : Zero-shot cross-dataset L/R transfer:
                              B8a: EEGMMIDB-64ch -> BNCI-22ch
                              B8b: EEGMMIDB-common22ch -> BNCI-22ch (+ reverse BNCI -> EEGMMIDB-22ch)

Splits:
  - Primary: 9-fold Leave-One-Subject-Out (LOSO, T+E pooled per subject), nested GroupKFold
             inner-CV C + fixed C=1.0, subject-level paired bootstrap (10,000) & exact
             paired sign-flip (2^9 = 512 permutations) vs 3-seed Random.
  - Secondary: Within-subject cross-session (T train -> E test, macro-avg across 9 subjects).
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from torch.nn import functional as F
from scipy.io import loadmat
from scipy.signal import butter, sosfiltfilt
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.data import coords_from_names
from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.eval_suite.datasets.eegmmidb import load_eegmmidb
from neobert.eeg.eval_suite.stats import aggregate_subject_scores
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk, overlap_status_for_dataset
from neobert.eeg.preprocess import (
    preprocess_native_recording,
    resample_poly_signal,
    slice_native_epoch,
)
from scripts.ablation_5m.audit_stage3_v1_v2 import (
    PROTO_DIR,
    _align_trials,
    _disable_sparse,
    _load_c5_model,
    _load_configs,
    _to_patches,
)
from scripts.run_eegmmidb_ablation import _eegbci_run_path, _read_and_standardize_raw

BUNDLE_DIR = REPO_ROOT / "checkpoints" / "NeoBrainBERT-29M-v0.1" / "payload" / "final_l1"
BNCI_DIR = REPO_ROOT / "evaluation" / "alignment_v2" / "data" / "bnci2014_001"
OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "bnci2014_001_matrix.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "BNCI2014_001_MATRIX.md"

CENTRAL_17_CHANNELS = [
    "FC3", "FC1", "FCz", "FC2", "FC4",
    "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
    "CP3", "CP1", "CPz", "CP2", "CP4",
]
CENTRAL_17_IDX = [BNCI2014_001_CHANNELS.index(ch) for ch in CENTRAL_17_CHANNELS]

READOUTS = ("valid_mean_mid", "valid_mean_last", "lateralized_mid")
MODEL_ORDER = ("random_42", "random_43", "random_44", "c5", "final_student", "final_ema")
TRAINED_KEYS = ("c5", "final_student", "final_ema")
RANDOM_KEYS = ("random_42", "random_43", "random_44")
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)


def _exact_sign_flip_and_boot(
    trained_ba: Dict[str, float],
    random_ba: Dict[str, float],
    *,
    n_boot: int = 10_000,
    seed: int = 42,
) -> Dict[str, float]:
    subjs = sorted(set(trained_ba.keys()) & set(random_ba.keys()))
    d = np.asarray([(trained_ba[s] - random_ba[s]) * 100.0 for s in subjs], dtype=np.float64)
    n = d.size
    obs = float(np.mean(d))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    bm = d[idx].mean(axis=1)
    ci_lo, ci_hi = np.quantile(bm, [0.025, 0.975])
    p_boot = float(min(1.0, 2.0 * min(np.mean(bm <= 0.0), np.mean(bm >= 0.0))))

    if n <= 12:
        # Exact 2^n sign-flip test (2^9 = 512 for BNCI).
        signs = np.asarray(list(itertools.product([-1.0, 1.0], repeat=n)), dtype=np.float64)
        pm = (signs * d[None, :]).mean(axis=1)
        p_flip = float(np.mean(np.abs(pm) >= abs(obs) - 1e-12))
    else:
        signs = rng.choice([-1.0, 1.0], size=(50_000, n))
        pm = (signs * d[None, :]).mean(axis=1)
        p_flip = float((np.sum(np.abs(pm) >= abs(obs) - 1e-12) + 1) / (50_000 + 1))

    return {
        "n_subjects": int(n),
        "delta_pp": obs,
        "ci_low_pp": float(ci_lo),
        "ci_high_pp": float(ci_hi),
        "p_boot": p_boot,
        "p_exact_flip": p_flip,
    }


def _make_coords(ch_names: Sequence[str], n: int, n_patches: int) -> np.ndarray:
    c4 = coords_from_names(ch_names, strict=False, normalize=False, allow_bipolar=True)
    centres = (torch.arange(n_patches, dtype=torch.float32) + 0.5) * 0.5
    centres = centres - centres.mean()
    c_one = c4[None, :, :].expand(n_patches, len(ch_names), 4).clone()
    c_one[..., 3] = centres[:, None]
    return np.repeat(c_one.numpy()[None, ...], n, axis=0).astype(np.float32)


def _bp_sos(x: np.ndarray, fs: float, lo: float, hi: float) -> np.ndarray:
    sos = butter(4, [lo, hi], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, x.astype(np.float64), axis=-1).astype(np.float32)


def _fit_session_eog_regression(runs: Sequence[Any]) -> Tuple[np.ndarray, Dict[str, float]]:
    """Schlogl et al. (2007) EOG regression fitted ONLY on unlabeled calibration runs."""
    cal_eegs, cal_eogs = [], []
    fs_ref = 250.0
    for run in runs:
        x_full = np.asarray(run.X, dtype=np.float32)
        if x_full.ndim != 2 or x_full.shape[1] < 25:
            continue
        trials = np.atleast_1d(np.asarray(run.trial, dtype=np.int64))
        if trials.size != 0:
            continue
        fs_ref = float(np.asarray(run.fs).item())
        eeg = x_full[:, :22].T
        eog = x_full[:, 22:25].T
        # Guard against rare non-finite rows in raw calibration data
        ok = np.all(np.isfinite(eeg), axis=0) & np.all(np.isfinite(eog), axis=0)
        if not np.all(ok):
            eeg = eeg[:, ok]
            eog = eog[:, ok]
        if eeg.shape[1] < 500:
            continue
        eeg_f = _bp_sos(eeg, fs_ref, 0.5, 45.0)
        eog_f = _bp_sos(eog, fs_ref, 0.5, 45.0)
        cal_eegs.append(eeg_f)
        cal_eogs.append(eog_f)
    if not cal_eegs:
        raise RuntimeError("No valid unlabeled EOG calibration runs found in session")
    x_mat = np.concatenate(cal_eegs, axis=1).T.astype(np.float64)  # (N, 22)
    e_mat = np.concatenate(cal_eogs, axis=1).T.astype(np.float64)  # (N, 3)
    x_c = x_mat - x_mat.mean(axis=0, keepdims=True)
    e_c = e_mat - e_mat.mean(axis=0, keepdims=True)
    gram = e_c.T @ e_c
    reg = 1e-4 * (float(np.trace(gram)) / 3.0)
    b_eog = np.linalg.solve(gram + reg * np.eye(3, dtype=np.float64), e_c.T @ x_c)
    assert np.all(np.isfinite(b_eog)), "Non-finite EOG regression coefficients"
    x_clean = x_c - e_c @ b_eog
    r2_broad = float(1.0 - np.var(x_clean) / max(np.var(x_c), 1e-12))

    # Also measure 0.5-4 Hz variance explained on calibration
    x_slow = _bp_sos(x_c.T, fs_ref, 0.5, 4.0).T
    xc_slow = _bp_sos(x_clean.T, fs_ref, 0.5, 4.0).T
    r2_slow = float(1.0 - np.var(xc_slow) / max(np.var(x_slow), 1e-12))
    return b_eog.astype(np.float64), {
        "n_cal_runs": len(cal_eegs),
        "n_cal_samples": int(x_mat.shape[0]),
        "cal_r2_broad": r2_broad,
        "cal_r2_slow_05_4": r2_slow,
        "b_fro_norm": float(np.linalg.norm(b_eog)),
    }


def _load_bnci_sessions(subjects: Sequence[int] = tuple(range(1, 10)), sessions: Sequence[str] = ("T", "E")):
    """Load raw BNCI .mat session structs and fit per-session calibration EOG weights."""
    sess_records = []
    eog_stats = {}
    for s in subjects:
        for sess in sessions:
            fname = f"A{s:02d}{sess}.mat"
            fpath = BNCI_DIR / fname
            assert fpath.is_file(), f"Missing {fpath}"
            raw = loadmat(str(fpath), struct_as_record=False, squeeze_me=True)["data"]
            runs = list(raw) if isinstance(raw, np.ndarray) else [raw]
            b_eog, st = _fit_session_eog_regression(runs)
            eog_stats[f"A{s:02d}{sess}"] = st
            mi_runs = []
            for run in runs:
                x_full = np.asarray(run.X, dtype=np.float32)
                if x_full.ndim != 2 or x_full.shape[1] < 25:
                    continue
                trials = np.atleast_1d(np.asarray(run.trial, dtype=np.int64))
                ys = np.atleast_1d(np.asarray(run.y, dtype=np.int64))
                if trials.size == 0 or ys.size == 0:
                    continue
                fs = float(np.asarray(run.fs).item())
                eeg = x_full[:, :22].T
                eog = x_full[:, 22:25].T
                med_std = float(np.median(np.std(eeg, axis=-1)))
                if 0.0 < med_std < 1e-2:
                    eeg = eeg * 1e6
                    eog = eog * 1e6
                mi_runs.append((fs, eeg, eog, trials, ys))
            sess_records.append((f"A{s:02d}", sess, b_eog, mi_runs))
    return sess_records, eog_stats


def _build_bnci_track_inputs(
    sess_records,
    *,
    bandpass: Tuple[float, float] = (0.5, 45.0),
    notches: Tuple[float, ...] = (50.0, 60.0),
    drop_sec: float = 0.0,
    eog_regress: bool = False,
    ch_indices: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str], Dict[str, float]]:
    ch_names = list(BNCI2014_001_CHANNELS) if ch_indices is None else [BNCI2014_001_CHANNELS[i] for i in ch_indices]
    n_ch = len(ch_names)
    n_pat = int(round((4.0 - drop_sec) * 2.0))
    patches_l, valid_l, labels_l, subjs_l, sess_l = [], [], [], [], []
    mi_r2_b, mi_r2_s = [], []

    for sid, sess, b_eog, mi_runs in sess_records:
        for fs, eeg, eog, trials, ys in mi_runs:
            eeg_in = eeg
            if eog_regress:
                eog_f = _bp_sos(eog, fs, 0.5, 45.0)
                eog_fc = eog_f - eog_f.mean(axis=1, keepdims=True)
                proj = (eog_fc.T @ b_eog).T.astype(np.float32)
                eeg_in = eeg - proj
                # MI-run variance reduction sanity stats
                eb = _bp_sos(eeg, fs, 0.5, 45.0)
                ecb = _bp_sos(eeg_in, fs, 0.5, 45.0)
                mi_r2_b.append(float(1.0 - np.var(ecb) / max(np.var(eb), 1e-12)))
                es = _bp_sos(eeg, fs, 0.5, 4.0)
                ecs = _bp_sos(eeg_in, fs, 0.5, 4.0)
                mi_r2_s.append(float(1.0 - np.var(ecs) / max(np.var(es), 1e-12)))
            if ch_indices is not None:
                eeg_in = eeg_in[list(ch_indices)]
            qc = preprocess_native_recording(
                eeg_in, sfreq=fs, reference_type="average",
                target_sfreq=256.0, bandpass=bandpass, notch_freqs=notches,
                window_seconds=15.0, allow_sparse=False,
            )
            off = int(round(2.0 * fs))
            ep_n = int(round(4.0 * fs))
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + off
                if onset < 0 or onset + ep_n > eeg_in.shape[1]:
                    continue
                yc = int(y_r) - 1
                if yc not in (0, 1, 2, 3):
                    continue
                ep, cv, _ = slice_native_epoch(qc, fs, onset, ep_n, drop_initial_sec=drop_sec)
                patches_l.append(_to_patches(ep, n_pat * 128, 128))
                valid_l.append(np.broadcast_to(cv[None, :], (n_pat, n_ch)).copy())
                labels_l.append(yc)
                subjs_l.append(sid)
                sess_l.append(sess)

    patches = np.stack(patches_l, axis=0).astype(np.float32)
    valid = np.stack(valid_l, axis=0).astype(bool)
    coords = _make_coords(ch_names, len(patches_l), n_pat)
    labels = np.asarray(labels_l, dtype=np.int64)
    subjs = np.asarray(subjs_l)
    sessions_arr = np.asarray(sess_l)
    stats = {}
    if eog_regress and mi_r2_b:
        stats = {
            "mi_r2_broad_mean": float(np.mean(mi_r2_b)),
            "mi_r2_slow_05_4_mean": float(np.mean(mi_r2_s)),
        }
    return patches, coords, valid, labels, subjs, sessions_arr, ch_names, stats


def _build_eog_only_features(sess_records, bandpass: Tuple[float, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    feats_l, labels_l, subjs_l, sess_l = [], [], [], []
    bands = ((0.5, 4.0), (4.0, 8.0), (8.0, 13.0), (13.0, 30.0), (30.0, 45.0))
    use_bands = [b for b in bands if b[0] >= bandpass[0] - 1e-6 and b[1] <= bandpass[1] + 1e-6]
    t_grid = np.linspace(-0.5, 0.5, 128, dtype=np.float32)
    t_denom = float(np.dot(t_grid, t_grid))
    for sid, sess, _b_eog, mi_runs in sess_records:
        for fs, _eeg, eog, trials, ys in mi_runs:
            eog_f = _bp_sos(eog, fs, bandpass[0], bandpass[1])
            eog_rs = resample_poly_signal(eog_f, fs, 256.0)
            ratio = 256.0 / fs
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + int(round(2.0 * fs))
                if onset < 0 or onset + int(round(4.0 * fs)) > eog.shape[1]:
                    continue
                yc = int(y_r) - 1
                if yc not in (0, 1, 2, 3):
                    continue
                s0 = int(round(onset * ratio))
                ep = eog_rs[:, s0 : s0 + 1024]
                if ep.shape[1] < 1024:
                    ep = np.pad(ep, ((0, 0), (0, 1024 - ep.shape[1])))
                ep = ep - ep.mean(axis=1, keepdims=True)
                p = ep.reshape(3, 8, 128)
                pm = p.mean(axis=-1).ravel()
                ps = p.std(axis=-1).ravel()
                psl = ((p - p.mean(axis=-1, keepdims=True)) @ t_grid / t_denom).ravel()
                spec = np.abs(np.fft.rfft(ep, axis=-1)) ** 2
                freqs = np.fft.rfftfreq(1024, d=1.0 / 256.0)
                bp_feats = []
                for lo, hi in use_bands:
                    msk = (freqs >= lo) & (freqs <= hi)
                    bp_feats.append(np.log1p(spec[:, msk].mean(axis=-1)))
                feats_l.append(np.concatenate([pm, ps, psl] + bp_feats, axis=0).astype(np.float32))
                labels_l.append(yc)
                subjs_l.append(sid)
                sess_l.append(sess)
    return np.stack(feats_l, axis=0), np.asarray(labels_l, dtype=np.int64), np.asarray(subjs_l), np.asarray(sess_l)


def _extract_model_readouts(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    n = patches.shape[0]
    h = int(model.config.hidden_size)
    out = {
        "valid_mean_mid": np.empty((n, h), dtype=np.float32),
        "valid_mean_last": np.empty((n, h), dtype=np.float32),
        "lateralized_mid": np.empty((n, 4 * h), dtype=np.float32),
    }
    with torch.inference_mode():
        for start in range(0, n, batch_size):
            end = min(n, start + batch_size)
            bp = torch.from_numpy(patches[start:end]).to(dev)
            bc = torch.from_numpy(coords[start:end]).to(dev)
            bv = torch.from_numpy(valid[start:end]).to(dev)
            bs, t_n, c_n, pl = bp.shape
            states = model(
                bp.reshape(bs, t_n * c_n, pl),
                coords=bc.reshape(bs, t_n * c_n, 4),
                mask=None,
                valid=bv.reshape(bs, t_n * c_n),
                grid=(t_n, c_n),
            )
            mm = _pool_state(states[5], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
            ml = _pool_state(states[12], bv, t_n, c_n, "valid_mean", ch_names).float().cpu().numpy()
            out["valid_mean_mid"][start:end] = mm
            out["valid_mean_last"][start:end] = ml
            out["lateralized_mid"][start:end] = _pool_state(states[5], bv, t_n, c_n, "lateralized", ch_names).float().cpu().numpy()
            del states
    return out


def _standardize_pair_torch(x_tr: np.ndarray, x_te: np.ndarray, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    xt = torch.from_numpy(np.ascontiguousarray(x_tr, dtype=np.float32)).to(dev)
    xe = torch.from_numpy(np.ascontiguousarray(x_te, dtype=np.float32)).to(dev)
    mean = xt.mean(dim=0, keepdim=True)
    std = xt.std(dim=0, unbiased=False, keepdim=True)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    return (xt - mean) / std, (xe - mean) / std


def _fit_batched_l2_logreg_mps(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
    c_grid: Sequence[float],
    dev: torch.device,
    *,
    max_newton: int = 15,
    max_cg: int = 15,
    cg_tol_frac: float = 0.1,
    newton_tol: float = 1e-5,
    max_ls: int = 8,
    return_params: bool = False,
):
    """Exact batched Hessian-Free Truncated Newton (Newton-CG + Armijo) on MPS.

    Minimizes the identical strongly convex sklearn objective across all C in c_grid
    simultaneously:
      - Binary (K==2):     sum_i softplus(-y_pm_i * (x_i w + b)) + (1 / (2C)) ||w||_2^2
      - Multiclass (K>=3): sum_i CE(x_i W + b, y_i)             + (1 / (2C)) ||W||_F^2
    """
    classes = np.unique(y_tr)
    n_cls = int(classes.size)
    assert n_cls >= 2, f"Need >=2 classes, got {n_cls}"
    m_c = len(c_grid)
    with torch.inference_mode():
        xt, xe = _standardize_pair_torch(x_tr, x_te, dev)
        n, d = xt.shape
        c_vec = torch.tensor(list(c_grid), device=dev, dtype=torch.float32)

        if n_cls == 2:
            y_bin = (y_tr == classes[1]).astype(np.float32)
            y_pm = torch.from_numpy(2.0 * y_bin - 1.0).to(dev).unsqueeze(0)  # (1, N)
            lam_1d = 1.0 / c_vec  # (M,)
            lam = lam_1d.view(m_c, 1)
            w = torch.zeros((m_c, d), device=dev, dtype=torch.float32)
            b = torch.zeros((m_c, 1), device=dev, dtype=torch.float32)

            def _obj_b(wv: torch.Tensor, bv: torch.Tensor) -> torch.Tensor:
                z = -y_pm * (wv @ xt.T + bv)
                return F.softplus(z).sum(dim=1) + 0.5 * lam_1d * wv.pow(2).sum(dim=1)

            for _ in range(max_newton):
                z = -y_pm * (w @ xt.T + b)
                obj_cur = F.softplus(z).sum(dim=1) + 0.5 * lam_1d * w.pow(2).sum(dim=1)
                sig = torch.sigmoid(z)
                coeff = -y_pm * sig
                d_diag = (sig * (1.0 - sig)).clamp_min(1e-7)
                gw = coeff @ xt + lam * w
                gb = coeff.sum(dim=1, keepdim=True)
                g_norm = torch.sqrt(gw.pow(2).sum(dim=1) + gb.pow(2).sum(dim=1))
                n_act = (g_norm / float(n)) >= newton_tol
                if not bool(n_act.any().item()):
                    break

                # Per-C CG solve: H * d = -g
                dw = torch.zeros_like(w)
                db = torch.zeros_like(b)
                rw = -gw
                rb = -gb
                pw = rw.clone()
                pb = rb.clone()
                rz_old = rw.pow(2).sum(dim=1) + rb.pow(2).sum(dim=1)
                cg_act = n_act.clone()
                cg_thresh = cg_tol_frac * g_norm
                for _ in range(max_cg):
                    u = pw @ xt.T + pb
                    du = d_diag * u
                    hpw = du @ xt + lam * pw
                    hpb = du.sum(dim=1, keepdim=True)
                    p_hp = (pw * hpw).sum(dim=1) + (pb * hpb).sum(dim=1)
                    a_cg = torch.where(cg_act & (p_hp > 1e-20), rz_old / p_hp.clamp_min(1e-20), torch.zeros_like(rz_old))
                    dw = dw + a_cg[:, None] * pw
                    db = db + a_cg[:, None] * pb
                    rw = rw - a_cg[:, None] * hpw
                    rb = rb - a_cg[:, None] * hpb
                    rz_new = rw.pow(2).sum(dim=1) + rb.pow(2).sum(dim=1)
                    cg_act = cg_act & (torch.sqrt(rz_new.clamp_min(0.0)) > cg_thresh)
                    if not bool(cg_act.any().item()):
                        break
                    b_cg = torch.where(cg_act, rz_new / rz_old.clamp_min(1e-20), torch.zeros_like(rz_old))
                    pw = rw + b_cg[:, None] * pw
                    pb = rb + b_cg[:, None] * pb
                    rz_old = rz_new

                # Per-C vectorized Armijo backtracking
                slope = (gw * dw).sum(dim=1) + (gb * db).sum(dim=1)
                alpha = torch.where(n_act, torch.ones_like(slope), torch.zeros_like(slope))
                ls_act = n_act & (slope < 0.0)
                for _ in range(max_ls):
                    if not bool(ls_act.any().item()):
                        break
                    obj_try = _obj_b(w + alpha[:, None] * dw, b + alpha[:, None] * db)
                    ok = obj_try <= obj_cur + 1e-4 * alpha * slope
                    ls_act = ls_act & (~ok)
                    alpha = torch.where(ls_act, 0.5 * alpha, alpha)
                w = torch.where(n_act[:, None], w + alpha[:, None] * dw, w)
                b = torch.where(n_act[:, None], b + alpha[:, None] * db, b)

            logits_te = w @ xe.T + b  # (M, N_te)
            pred_idx = (logits_te > 0.0).long().cpu().numpy()
            preds = classes[pred_idx]
            if return_params:
                return preds, (w.cpu().numpy().astype(np.float64), b.cpu().numpy().astype(np.float64))
            return preds

        # Multiclass K >= 3 via 2D SGEMM batching: (N, D) @ (D, M*K)
        y_idx = np.searchsorted(classes, y_tr).astype(np.int64)
        y_oh = torch.zeros((n, n_cls), device=dev, dtype=torch.float32)
        y_oh.scatter_(1, torch.from_numpy(y_idx).to(dev).unsqueeze(1), 1.0)
        y_oh_3d = y_oh[:, None, :]  # (N, 1, K)
        lam_1d = 1.0 / c_vec  # (M,)
        lam_mk = lam_1d.view(1, m_c, 1).expand(d, m_c, n_cls).reshape(d, m_c * n_cls)
        w = torch.zeros((d, m_c * n_cls), device=dev, dtype=torch.float32)
        b = torch.zeros((1, m_c * n_cls), device=dev, dtype=torch.float32)

        def _obj_m(wv: torch.Tensor, bv: torch.Tensor) -> torch.Tensor:
            lg = (xt @ wv + bv).view(n, m_c, n_cls)
            lp = F.log_softmax(lg, dim=-1)
            ce = -(lp * y_oh_3d).sum(dim=(0, 2))
            reg = 0.5 * lam_1d * wv.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2))
            return ce + reg

        for _ in range(max_newton):
            lg = (xt @ w + b).view(n, m_c, n_cls)
            lp = F.log_softmax(lg, dim=-1)
            probs = lp.exp()
            obj_cur = -(lp * y_oh_3d).sum(dim=(0, 2)) + 0.5 * lam_1d * w.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2))
            diff = (probs - y_oh_3d).reshape(n, m_c * n_cls)
            gw = xt.T @ diff + lam_mk * w
            gb = diff.sum(dim=0, keepdim=True)
            g_norm = torch.sqrt(gw.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2)) + gb.view(m_c, n_cls).pow(2).sum(dim=1))
            n_act = (g_norm / float(n)) >= newton_tol
            if not bool(n_act.any().item()):
                break

            dw = torch.zeros_like(w)
            db = torch.zeros_like(b)
            rw = -gw
            rb = -gb
            pw = rw.clone()
            pb = rb.clone()
            rz_old = rw.view(d, m_c, n_cls).pow(2).sum(dim=(0, 2)) + rb.view(m_c, n_cls).pow(2).sum(dim=1)
            cg_act = n_act.clone()
            cg_thresh = cg_tol_frac * g_norm
            for _ in range(max_cg):
                u = (xt @ pw + pb).view(n, m_c, n_cls)
                pu = (probs * u).sum(dim=-1, keepdim=True)
                s = (probs * (u - pu)).reshape(n, m_c * n_cls)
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
                cg_act = cg_act & (torch.sqrt(rz_new.clamp_min(0.0)) > cg_thresh)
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
                obj_try = _obj_m(w + amk * dw, b + amk * db)
                ok = obj_try <= obj_cur + 1e-4 * alpha * slope
                ls_act = ls_act & (~ok)
                alpha = torch.where(ls_act, 0.5 * alpha, alpha)
            amk = alpha.view(1, m_c, 1).expand(1, m_c, n_cls).reshape(1, m_c * n_cls)
            w = w + amk * dw
            b = b + amk * db

        logits_te = (xe @ w + b).view(xe.shape[0], m_c, n_cls)
        pred_idx = logits_te.argmax(dim=-1).T.cpu().numpy()  # (M, N_te)
        preds = classes[pred_idx]
        if return_params:
            w_out = w.view(d, m_c, n_cls).permute(1, 0, 2).cpu().numpy().astype(np.float64)
            b_out = b.view(m_c, n_cls).cpu().numpy().astype(np.float64)
            return preds, (w_out, b_out)
        return preds


def _fit_predict_inner_cv(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: Optional[np.ndarray],
    x_te: np.ndarray,
    *,
    seed: int = 42,
    dev: Optional[torch.device] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if dev is None:
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    if g_tr is not None and len(np.unique(g_tr)) >= 2:
        n_sp = min(3, len(np.unique(g_tr)))
        inner = list(GroupKFold(n_splits=n_sp).split(x_tr, y_tr, g_tr))
    else:
        inner = list(StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(x_tr, y_tr))
    scores = {c: [] for c in C_GRID}
    for ti, vi in inner:
        if np.unique(y_tr[ti]).size < 2:
            continue
        preds_mat = _fit_batched_l2_logreg_mps(
            x_tr[ti], y_tr[ti], x_tr[vi], C_GRID, dev,
            max_newton=8, max_cg=10, newton_tol=1e-4,
        )
        yvi = y_tr[vi]
        gvi = None if g_tr is None else g_tr[vi]
        us = None if gvi is None else np.unique(gvi)
        for ci, c_val in enumerate(C_GRID):
            pred = preds_mat[ci]
            if gvi is not None and us is not None:
                sc_val = float(np.mean([balanced_accuracy_score(yvi[gvi == u], pred[gvi == u]) for u in us]))
            else:
                sc_val = float(balanced_accuracy_score(yvi, pred))
            scores[c_val].append(sc_val)
    best_c = C_GRID[0]
    best_sc = -float("inf")
    for c_val in C_GRID:
        ms = float(np.mean(scores[c_val])) if scores[c_val] else -float("inf")
        if ms > best_sc + 1e-12:
            best_sc = ms
            best_c = c_val
    fit_cs = (best_c,) if abs(best_c - 1.0) < 1e-12 else (best_c, 1.0)
    out_preds = _fit_batched_l2_logreg_mps(
        x_tr, y_tr, x_te, fit_cs, dev,
        max_newton=12, max_cg=12, newton_tol=1e-5,
    )
    pred_cv = out_preds[0]
    pred_c1 = out_preds[0] if len(fit_cs) == 1 else out_preds[1]
    return pred_cv, pred_c1


def _verify_probe_parity() -> int:
    from scipy.special import expit, log_softmax

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    print(f"[parity] testing _fit_batched_l2_logreg_mps on device={dev}...", flush=True)
    rng = np.random.default_rng(42)
    test_cs = (0.01, 0.1, 1.0, 10.0, 100.0)
    ok_all = True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        # 1. Binary parity (N=600, D=256, K=2)
        xb = rng.standard_normal((750, 256), dtype=np.float32)
        wb_true = rng.standard_normal(256).astype(np.float32) * 0.2
        yb = (xb @ wb_true + rng.standard_normal(750) * 1.5 > 0).astype(np.int64)
        xb_tr, yb_tr, xb_te, yb_te = xb[:600], yb[:600], xb[600:], yb[600:]
        sc = StandardScaler()
        xbs_tr = sc.fit_transform(xb_tr.astype(np.float64))
        xbs_te = sc.transform(xb_te.astype(np.float64))
        preds_b, (wb_f, bb_f) = _fit_batched_l2_logreg_mps(
            xb_tr, yb_tr, xb_te, test_cs, dev,
            max_newton=12, max_cg=12, newton_tol=1e-5, return_params=True,
        )
        ypm = 2.0 * yb_tr.astype(np.float64) - 1.0
        for ci, cv in enumerate(test_cs):
            clf = LogisticRegression(penalty="l2", C=cv, solver="lbfgs", max_iter=2000, tol=1e-8, random_state=42).fit(xbs_tr, yb_tr)
            ps = clf.predict(xbs_te)
            ws, bs = clf.coef_[0], clf.intercept_[0]
            def _obj_b(wv, bv):
                z = -ypm * (xbs_tr @ wv + bv)
                return float(np.sum(np.logaddexp(0.0, z)) + 0.5 / cv * np.dot(wv, wv))
            o_sk = _obj_b(ws, bs)
            o_fi = _obj_b(wb_f[ci], float(bb_f[ci, 0]))
            rel = abs(o_fi - o_sk) / max(abs(o_sk), 1e-12)
            ba_sk = balanced_accuracy_score(yb_te, ps) * 100.0
            ba_fi = balanced_accuracy_score(yb_te, preds_b[ci]) * 100.0
            print(f"  [bin C={cv:5.2f}] obj_sk={o_sk:.4f} obj_fista={o_fi:.4f} abs={abs(o_fi-o_sk):.4e} rel={rel:.4e} | BA sk={ba_sk:.2f}% fista={ba_fi:.2f}% diff={ba_fi-ba_sk:+.2f}pp", flush=True)
            if cv <= 10.0 and (rel > 1e-3 or abs(ba_fi - ba_sk) > 0.5):
                ok_all = False

        # 2. Multiclass parity (N=800, D=256, K=4)
        xm = rng.standard_normal((1000, 256), dtype=np.float32)
        wm_true = rng.standard_normal((256, 4)).astype(np.float32) * 0.15
        ym = np.argmax(xm @ wm_true + rng.standard_normal((1000, 4)) * 1.5, axis=1).astype(np.int64)
        xm_tr, ym_tr, xm_te, ym_te = xm[:800], ym[:800], xm[800:], ym[800:]
        scm = StandardScaler()
        xms_tr = scm.fit_transform(xm_tr.astype(np.float64))
        xms_te = scm.transform(xm_te.astype(np.float64))
        preds_m, (wm_f, bm_f) = _fit_batched_l2_logreg_mps(
            xm_tr, ym_tr, xm_te, test_cs, dev,
            max_newton=12, max_cg=12, newton_tol=1e-5, return_params=True,
        )
        for ci, cv in enumerate(test_cs):
            clf = LogisticRegression(penalty="l2", C=cv, solver="lbfgs", max_iter=2000, tol=1e-8, random_state=42).fit(xms_tr, ym_tr)
            ps = clf.predict(xms_te)
            ws, bs = clf.coef_.T, clf.intercept_
            def _obj_m(wv, bv):
                ls = log_softmax(xms_tr @ wv + bv[None, :], axis=1)
                return float(-np.sum(ls[np.arange(len(ym_tr)), ym_tr]) + 0.5 / cv * np.sum(wv * wv))
            o_sk = _obj_m(ws, bs)
            o_fi = _obj_m(wm_f[ci], bm_f[ci])
            rel = abs(o_fi - o_sk) / max(abs(o_sk), 1e-12)
            ba_sk = balanced_accuracy_score(ym_te, ps) * 100.0
            ba_fi = balanced_accuracy_score(ym_te, preds_m[ci]) * 100.0
            print(f"  [4cl C={cv:5.2f}] obj_sk={o_sk:.4f} obj_fista={o_fi:.4f} abs={abs(o_fi-o_sk):.4e} rel={rel:.4e} | BA sk={ba_sk:.2f}% fista={ba_fi:.2f}% diff={ba_fi-ba_sk:+.2f}pp", flush=True)
            if cv <= 10.0 and (rel > 1e-3 or abs(ba_fi - ba_sk) > 0.5):
                ok_all = False

    # 3. Speed benchmark at BNCI max dimensions (4608, 1792, K=4) x 6 C values
    xb_tr = rng.standard_normal((4608, 1792), dtype=np.float32)
    yb_tr = rng.integers(0, 4, size=4608, dtype=np.int64)
    xb_te = rng.standard_normal((576, 1792), dtype=np.float32)
    # Warmup
    _ = _fit_batched_l2_logreg_mps(xb_tr[:256], yb_tr[:256], xb_te[:64], C_GRID, dev, max_newton=2, max_cg=2)
    if dev.type == "mps":
        torch.mps.synchronize()
    t0 = time.perf_counter()
    preds_sp = _fit_batched_l2_logreg_mps(
        xb_tr, yb_tr, xb_te, C_GRID, dev,
        max_newton=8, max_cg=10, newton_tol=1e-4,
    )
    if dev.type == "mps":
        torch.mps.synchronize()
    dt = time.perf_counter() - t0
    print(f"  [bench 4608x1792 K=4 x6C inner-cv] {dt:.3f}s (preds shape={preds_sp.shape})", flush=True)
    if dt > 3.5:
        print(f"  [bench WARN] {dt:.3f}s > 3.5s threshold", flush=True)
    assert ok_all, "Probe parity check FAILED against sklearn!"
    assert dt <= 3.5, f"Probe benchmark too slow: {dt:.3f}s > 3.5s"
    print("[parity] PASS", flush=True)
    return 0


def _eval_loso_and_te(feats: np.ndarray, y: np.ndarray, subjs: np.ndarray, sessions: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    x_all = np.asarray(feats, dtype=np.float64)
    uniq_s = sorted(np.unique(subjs).tolist())
    # Primary: 9-fold LOSO
    loso_cv: Dict[str, float] = {}
    loso_c1: Dict[str, float] = {}
    for s in uniq_s:
        te = subjs == s
        tr = ~te
        p_cv, p_c1 = _fit_predict_inner_cv(x_all[tr], y[tr], subjs[tr], x_all[te], seed=seed)
        loso_cv[s] = float(balanced_accuracy_score(y[te], p_cv))
        loso_c1[s] = float(balanced_accuracy_score(y[te], p_c1))
    # Secondary: Within-subject T -> E
    te_cv: Dict[str, float] = {}
    te_c1: Dict[str, float] = {}
    for s in uniq_s:
        tr = (subjs == s) & (sessions == "T")
        te = (subjs == s) & (sessions == "E")
        if np.any(tr) and np.any(te):
            p_cv, p_c1 = _fit_predict_inner_cv(x_all[tr], y[tr], None, x_all[te], seed=seed)
            te_cv[s] = float(balanced_accuracy_score(y[te], p_cv))
            te_c1[s] = float(balanced_accuracy_score(y[te], p_c1))
    return {
        "loso_cv": loso_cv,
        "loso_c1": loso_c1,
        "te_cv": te_cv,
        "te_c1": te_c1,
    }


def _summarize_track_feats(feats_by_model: Dict[str, Dict[str, np.ndarray]], y: np.ndarray, subjs: np.ndarray, sessions: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    if mask is not None:
        ym, sm, ssm = y[mask], subjs[mask], sessions[mask]
    else:
        ym, sm, ssm = y, subjs, sessions
    out: Dict[str, Any] = {}
    for r in READOUTS:
        r_res: Dict[str, Any] = {"models": {}, "vs_random_loso": {}, "vs_random_te": {}}
        sba = {}
        for mname in MODEL_ORDER:
            xm = feats_by_model[mname][r][mask] if mask is not None else feats_by_model[mname][r]
            seed = 42 if not mname.startswith("random_") else int(mname.split("_")[1])
            ev = _eval_loso_and_te(xm, ym, sm, ssm, seed=seed)
            sba[mname] = ev
            r_res["models"][mname] = {
                "loso_ba_cv": float(np.mean(list(ev["loso_cv"].values()))),
                "loso_ba_c1": float(np.mean(list(ev["loso_c1"].values()))),
                "te_ba_cv": float(np.mean(list(ev["te_cv"].values()))),
                "te_ba_c1": float(np.mean(list(ev["te_c1"].values()))),
                "per_subject_loso_cv": ev["loso_cv"],
                "per_subject_te_cv": ev["te_cv"],
            }
        rl_cv = aggregate_subject_scores([sba[k]["loso_cv"] for k in RANDOM_KEYS])
        rl_c1 = aggregate_subject_scores([sba[k]["loso_c1"] for k in RANDOM_KEYS])
        rt_cv = aggregate_subject_scores([sba[k]["te_cv"] for k in RANDOM_KEYS])
        rt_c1 = aggregate_subject_scores([sba[k]["te_c1"] for k in RANDOM_KEYS])
        r_res["random_mean_loso_cv"] = float(np.mean(list(rl_cv.values())))
        r_res["random_mean_loso_c1"] = float(np.mean(list(rl_c1.values())))
        r_res["random_mean_te_cv"] = float(np.mean(list(rt_cv.values())))
        r_res["random_mean_te_c1"] = float(np.mean(list(rt_c1.values())))
        for tk in TRAINED_KEYS:
            sl_cv = _exact_sign_flip_and_boot(sba[tk]["loso_cv"], rl_cv)
            sl_c1 = _exact_sign_flip_and_boot(sba[tk]["loso_c1"], rl_c1)
            st_cv = _exact_sign_flip_and_boot(sba[tk]["te_cv"], rt_cv)
            r_res["vs_random_loso"][tk] = {"cv": sl_cv, "c1": sl_c1}
            r_res["vs_random_te"][tk] = {"cv": st_cv}
        out[r] = r_res
    return out


def _eval_zeroshot(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: np.ndarray,
    x_te: np.ndarray,
    y_te: np.ndarray,
    g_te: np.ndarray,
    seed: int = 42,
) -> Tuple[Dict[str, float], Dict[str, float]]:
    p_cv, p_c1 = _fit_predict_inner_cv(x_tr.astype(np.float64), y_tr, g_tr, x_te.astype(np.float64), seed=seed)
    us = sorted(np.unique(g_te).tolist())
    return (
        {s: float(balanced_accuracy_score(y_te[g_te == s], p_cv[g_te == s])) for s in us},
        {s: float(balanced_accuracy_score(y_te[g_te == s], p_c1[g_te == s])) for s in us},
    )


def _build_eegmmidb_native_inputs(rows_v1: List[dict], ch_subset: Optional[Sequence[str]] = None) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str], np.ndarray, np.ndarray]:
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    # Probe channel names from first run
    sample_raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, int(rows_v1[0]["subject"]), int(rows_v1[0]["run"]))))
    all_names = list(sample_raw.ch_names)
    if ch_subset is None:
        keep_idx = list(range(len(all_names)))
        out_names = all_names
    else:
        norm_map = {n.rstrip(".").upper(): i for i, n in enumerate(all_names)}
        keep_idx = [norm_map[ch.rstrip(".").upper()] for ch in ch_subset]
        out_names = list(ch_subset)

    n = len(rows_v1)
    n_ch = len(out_names)
    patches = np.empty((n, 8, n_ch, 128), dtype=np.float32)
    valid = np.empty((n, 8, n_ch), dtype=bool)
    by_sr: Dict[Tuple[int, int], List[int]] = {}
    for i, r in enumerate(rows_v1):
        by_sr.setdefault((int(r["subject"]), int(r["run"])), []).append(i)
    for (subj, run), idxs in sorted(by_sr.items()):
        raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, subj, run)))
        sfreq = float(raw.info["sfreq"])
        duv = (raw.get_data() * 1e6).astype(np.float32)
        if ch_subset is not None:
            duv = duv[keep_idx]
        qc = preprocess_native_recording(duv, sfreq, "average", window_seconds=15.0, allow_sparse=False)
        for i in idxs:
            ep, cv, _ = slice_native_epoch(qc, sfreq, int(rows_v1[i]["native_start_sample"]), 640)
            patches[i] = _to_patches(ep, 1024, 128)
            valid[i] = np.broadcast_to(cv[None, :], (8, n_ch)).copy()
    coords = _make_coords(out_names, n, 8)
    y = np.asarray([int(r["label"]) for r in rows_v1], dtype=np.int64)
    subjs = np.asarray([f"S{int(r['subject']):03d}" for r in rows_v1])
    return patches, coords, valid, out_names, y, subjs


def _dry_run() -> int:
    print("[dry-run] verifying BNCI2014_001 EOG calibration & EEGMMIDB 22ch mapping...", flush=True)
    sess_records, eog_stats = _load_bnci_sessions()
    r2b = [v["cal_r2_broad"] for v in eog_stats.values()]
    r2s = [v["cal_r2_slow_05_4"] for v in eog_stats.values()]
    print(f"[dry-run] loaded {len(sess_records)} sessions | cal_r2_broad mean={np.mean(r2b):.4f} [{np.min(r2b):.4f}, {np.max(r2b):.4f}] | cal_r2_slow mean={np.mean(r2s):.4f} [{np.min(r2s):.4f}, {np.max(r2s):.4f}]")
    print(f"[dry-run] A04T stats: {eog_stats['A04T']}")
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    sr = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, int(rows_v1[0]["subject"]), int(rows_v1[0]["run"]))))
    norm_map = {n.rstrip(".").upper(): i for i, n in enumerate(sr.ch_names)}
    missing = [ch for ch in BNCI2014_001_CHANNELS if ch.rstrip(".").upper() not in norm_map]
    print(f"[dry-run] BNCI 22ch -> EEGMMIDB missing: {missing} (matched {22-len(missing)}/22)")
    assert not missing, f"Unmatched BNCI channels in EEGMMIDB: {missing}"
    # Check lateralized partition on 22ch and 17ch
    from neobert.eeg.neuroatlas_adapter import _hemisphere_indices
    l22, r22, m22 = _hemisphere_indices(BNCI2014_001_CHANNELS)
    l17, r17, m17 = _hemisphere_indices(CENTRAL_17_CHANNELS)
    print(f"[dry-run] hemi_groups 22ch: L={len(l22)} R={len(r22)} mid={len(m22)} | 17ch: L={len(l17)} R={len(r17)} mid={len(m17)}")
    return 0


def _render_md(payload: Dict[str, Any]) -> str:
    lines = [
        "# BNCI2014_001 (BCI Competition IV-2a) `B0–B8` Evaluation Matrix (29M)",
        "",
        f"- **Overlap audit**: `overlap_status = \"{payload['overlap_status']}\"` (0 exact/alias matches in 116 gen-2499 pretraining corpora; report strictly as cross-subject / cross-dataset transfer, NOT `OOD-Unseen`).",
        "- **Primary split**: 9-fold LOSO (`T+E` pooled, nested GroupKFold inner-CV `C` + fixed `C=1.0`), paired bootstrap (`10,000`) & exact paired sign-flip (`2^9 = 512`).",
        "- **Secondary split**: Within-subject `T → E` macro-averaged across 9 subjects.",
        f"- **EOG regression calibration** (`B6/B6b`, Schlögl 2007 on unlabeled `trial.size==0` runs only): mean cal `R²_broad = {payload['eog_calibration_summary']['mean_cal_r2_broad']:.4f}`, mean cal `R²_slow(0.5-4Hz) = {payload['eog_calibration_summary']['mean_cal_r2_slow']:.4f}`.",
        "",
        "## 1. Tracks `B0–B4`, `B6–B7` — Primary 9-Fold LOSO (`vm_last` & `lat_mid`)",
        "",
        "| Track | Readout | `C5` | `Final` | `EMA` | `Rnd(3)` | `Δ_C5` (`p_flip`) | `Δ_Final` (`p_flip`) | `Δ_EMA` (`p_flip`) | `Final` `T→E` |",
        "|---|---|---:|---:|---:|---:|---|---|---|---|",
    ]
    for tname, td in payload["tracks"].items():
        for r in ("valid_mean_last", "lateralized_mid"):
            rd = td[r]
            m = rd["models"]
            v = rd["vs_random_loso"]
            lines.append(
                f"| `{tname}` | `{r}` | {m['c5']['loso_ba_cv']*100:.2f}% | {m['final_student']['loso_ba_cv']*100:.2f}% | "
                f"{m['final_ema']['loso_ba_cv']*100:.2f}% | {rd['random_mean_loso_cv']*100:.2f}% | "
                f"{v['c5']['cv']['delta_pp']:+.2f} ({v['c5']['cv']['p_exact_flip']:.4f}) | "
                f"{v['final_student']['cv']['delta_pp']:+.2f} ({v['final_student']['cv']['p_exact_flip']:.4f}) | "
                f"{v['final_ema']['cv']['delta_pp']:+.2f} ({v['final_ema']['cv']['p_exact_flip']:.4f}) | "
                f"{m['final_student']['te_ba_cv']*100:.2f}% |"
            )
    lines.extend([
        "",
        "## 2. `B5` EOG-Only Baseline (No Neural Model)",
        "",
        "| Variant | `4-class` LOSO (CV / C=1) | `4-class` `T→E` | `2-class L/R` LOSO (CV / C=1) | `2-class L/R` `T→E` |",
        "|---|---|---|---|---|",
    ])
    for vk, vd in payload["b5_eog_only"].items():
        lines.append(
            f"| `{vk}` | {vd['4cls']['loso_ba_cv']*100:.2f}% / {vd['4cls']['loso_ba_c1']*100:.2f}% | {vd['4cls']['te_ba_cv']*100:.2f}% | "
            f"{vd['2cls']['loso_ba_cv']*100:.2f}% / {vd['2cls']['loso_ba_c1']*100:.2f}% | {vd['2cls']['te_ba_cv']*100:.2f}% |"
        )
    lines.extend([
        "",
        "## 3. `B8` Zero-Shot Cross-Dataset L/R Transfer",
        "",
        "| Transfer | Readout | `C5` | `Final` | `EMA` | `Rnd(3)` | `Δ_Final` (`p_flip`) |",
        "|---|---|---:|---:|---:|---:|---|",
    ])
    for zname, zd in payload["b8_zeroshot_transfer"].items():
        for r in ("valid_mean_last", "lateralized_mid"):
            rd = zd[r]
            m = rd["models"]
            vf = rd["vs_random"]["final_student"]["cv"]
            lines.append(
                f"| `{zname}` | `{r}` | {m['c5']['ba_cv']*100:.2f}% | {m['final_student']['ba_cv']*100:.2f}% | "
                f"{m['final_ema']['ba_cv']*100:.2f}% | {rd['random_mean_cv']*100:.2f}% | "
                f"{vf['delta_pp']:+.2f} ({vf['p_exact_flip']:.4f}) |"
            )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verify-probe-parity", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return _dry_run()
    if args.verify_probe_parity:
        return _verify_probe_parity()

    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    c5 = _load_c5_model(cfg, dev, disable_sparse=(dev.type == "mps"))
    final_stu = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="student", device=dev)[0])
    final_ema = _disable_sparse(load_l1_trunk(BUNDLE_DIR, component="teacher_ema", device=dev)[0])
    models: Dict[str, torch.nn.Module] = {"c5": c5, "final_student": final_stu, "final_ema": final_ema}
    for s in (42, 43, 44):
        models[f"random_{s}"] = _disable_sparse(make_random_init_reference(final_stu, seed=s).to(dev))

    sess_records, eog_stats = _load_bnci_sessions()
    payload: Dict[str, Any] = {
        "schema": "neobrainbert-bnci2014-001-matrix/1",
        "overlap_status": overlap_status_for_dataset("bnci2014_001"),
        "central_17_channels": CENTRAL_17_CHANNELS,
        "eog_calibration_per_session": eog_stats,
        "eog_calibration_summary": {
            "mean_cal_r2_broad": float(np.mean([v["cal_r2_broad"] for v in eog_stats.values()])),
            "mean_cal_r2_slow": float(np.mean([v["cal_r2_slow_05_4"] for v in eog_stats.values()])),
        },
        "b5_eog_only": {},
        "tracks": {},
        "b8_zeroshot_transfer": {},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    # B5: EOG-only baseline (fast, CPU)
    for tag, bp in (("eog_05_45", (0.5, 45.0)), ("eog_05_4", (0.5, 4.0))):
        xf, yf, sf, ssf = _build_eog_only_features(sess_records, bp)
        ev4 = _eval_loso_and_te(xf, yf, sf, ssf, seed=42)
        m2 = yf <= 1
        ev2 = _eval_loso_and_te(xf[m2], yf[m2], sf[m2], ssf[m2], seed=42)
        payload["b5_eog_only"][tag] = {
            "n_features": int(xf.shape[1]),
            "4cls": {
                "loso_ba_cv": float(np.mean(list(ev4["loso_cv"].values()))),
                "loso_ba_c1": float(np.mean(list(ev4["loso_c1"].values()))),
                "te_ba_cv": float(np.mean(list(ev4["te_cv"].values()))),
            },
            "2cls": {
                "loso_ba_cv": float(np.mean(list(ev2["loso_cv"].values()))),
                "loso_ba_c1": float(np.mean(list(ev2["loso_c1"].values()))),
                "te_ba_cv": float(np.mean(list(ev2["te_cv"].values()))),
            },
        }
        print(
            f"[B5] {tag:10s} | 4cls LOSO={payload['b5_eog_only'][tag]['4cls']['loso_ba_cv']*100:.2f}% | "
            f"2cls LOSO={payload['b5_eog_only'][tag]['2cls']['loso_ba_cv']*100:.2f}%",
            flush=True,
        )
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    track_specs = [
        ("B0_B1_native", (0.5, 45.0), (50.0, 60.0), 0.0, False, None),
        ("B2_clean4_4_40", (4.0, 40.0), (), 0.0, False, None),
        ("B2_clean3_bakas", (4.0, 40.0), (), 1.0, False, None),
        ("B3_mi_8_30", (8.0, 30.0), (), 0.0, False, None),
        ("B4_slow_05_4", (0.5, 4.0), (), 0.0, False, None),
        ("B6_eog_regressed_native", (0.5, 45.0), (50.0, 60.0), 0.0, True, None),
        ("B6b_eog_regressed_slow", (0.5, 4.0), (), 0.0, True, None),
        ("B7_central_17ch_native", (0.5, 45.0), (50.0, 60.0), 0.0, False, CENTRAL_17_IDX),
    ]

    bnci_b1_feats: Optional[Dict[str, Dict[str, np.ndarray]]] = None
    bnci_b1_meta: Optional[Tuple[np.ndarray, np.ndarray]] = None

    for base_tag, bp, notches, drop_sec, eog_reg, ch_idx in track_specs:
        tt = time.perf_counter()
        p, c, v, y, subjs, sess_arr, ch_names, tstats = _build_bnci_track_inputs(
            sess_records, bandpass=bp, notches=notches, drop_sec=drop_sec, eog_regress=eog_reg, ch_indices=ch_idx
        )
        feats_by_model = {mname: _extract_model_readouts(models[mname], p, c, v, ch_names, dev, batch_size=16) for mname in MODEL_ORDER}
        print(f"[BNCI-ext] {base_tag} extracted 6 models in {time.perf_counter()-tt:.1f}s; probing...", flush=True)
        del p, c, v
        m2 = y <= 1
        tag4 = "B0_native_4cls" if base_tag == "B0_B1_native" else f"{base_tag}_4cls"
        tag2 = "B1_native_2cls" if base_tag == "B0_B1_native" else f"{base_tag}_2cls"
        res4 = _summarize_track_feats(feats_by_model, y, subjs, sess_arr, mask=None)
        res2 = _summarize_track_feats(feats_by_model, y, subjs, sess_arr, mask=m2)
        if tstats:
            res4["eog_mi_stats"] = tstats
            res2["eog_mi_stats"] = tstats
        payload["tracks"][tag4] = res4
        payload["tracks"][tag2] = res2
        if base_tag == "B0_B1_native":
            bnci_b1_feats = {mname: {r: feats_by_model[mname][r][m2].copy() for r in READOUTS} for mname in MODEL_ORDER}
            bnci_b1_meta = (y[m2].copy(), subjs[m2].copy())
        del feats_by_model
        gc.collect()
        for tg, rr in ((tag4, res4), (tag2, res2)):
            vl = rr["valid_mean_last"]
            lm = rr["lateralized_mid"]
            print(
                f"[BNCI] {tg:28s} ({time.perf_counter()-tt:4.1f}s) | "
                f"vm_last: C5={vl['models']['c5']['loso_ba_cv']*100:.2f} Fin={vl['models']['final_student']['loso_ba_cv']*100:.2f} "
                f"EMA={vl['models']['final_ema']['loso_ba_cv']*100:.2f} Rnd={vl['random_mean_loso_cv']*100:.2f} "
                f"| lat_mid: C5={lm['models']['c5']['loso_ba_cv']*100:.2f} Fin={lm['models']['final_student']['loso_ba_cv']*100:.2f} Rnd={lm['random_mean_loso_cv']*100:.2f}",
                flush=True,
            )
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    # B8: Zero-shot cross-dataset L/R transfer
    assert bnci_b1_feats is not None and bnci_b1_meta is not None
    y_b1, s_b1 = bnci_b1_meta
    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    for ztag, ch_sub, bs in (("B8a_eegmmidb64_to_bnci22", None, 8), ("B8b_eegmmidb22_to_bnci22", BNCI2014_001_CHANNELS, 16)):
        p_e, c_e, v_e, n_e, y_e, s_e = _build_eegmmidb_native_inputs(rows_v1, ch_subset=ch_sub)
        e_feats = {mname: _extract_model_readouts(models[mname], p_e, c_e, v_e, n_e, dev, batch_size=bs) for mname in MODEL_ORDER}
        del p_e, c_e, v_e
        directions = [(ztag, e_feats, y_e, s_e, bnci_b1_feats, y_b1, s_b1)]
        if ch_sub is not None:
            directions.append(("B8c_bnci22_to_eegmmidb22", bnci_b1_feats, y_b1, s_b1, e_feats, y_e, s_e))
        for dname, ftr, ytr, gtr, fte, yte, gte in directions:
            d_res: Dict[str, Any] = {}
            for r in READOUTS:
                r_res: Dict[str, Any] = {"models": {}, "vs_random": {}}
                sba = {}
                for mname in MODEL_ORDER:
                    seed = 42 if not mname.startswith("random_") else int(mname.split("_")[1])
                    scv, sc1 = _eval_zeroshot(ftr[mname][r], ytr, gtr, fte[mname][r], yte, gte, seed=seed)
                    sba[mname] = (scv, sc1)
                    r_res["models"][mname] = {
                        "ba_cv": float(np.mean(list(scv.values()))),
                        "ba_c1": float(np.mean(list(sc1.values()))),
                    }
                rcv = aggregate_subject_scores([sba[k][0] for k in RANDOM_KEYS])
                rc1 = aggregate_subject_scores([sba[k][1] for k in RANDOM_KEYS])
                r_res["random_mean_cv"] = float(np.mean(list(rcv.values())))
                r_res["random_mean_c1"] = float(np.mean(list(rc1.values())))
                for tk in TRAINED_KEYS:
                    r_res["vs_random"][tk] = {
                        "cv": _exact_sign_flip_and_boot(sba[tk][0], rcv),
                        "c1": _exact_sign_flip_and_boot(sba[tk][1], rc1),
                    }
                d_res[r] = r_res
            payload["b8_zeroshot_transfer"][dname] = d_res
            vl = d_res["valid_mean_last"]
            print(
                f"[B8] {dname:26s} | vm_last C5={vl['models']['c5']['ba_cv']*100:.2f} "
                f"Fin={vl['models']['final_student']['ba_cv']*100:.2f} Rnd={vl['random_mean_cv']*100:.2f} "
                f"(dFin={vl['vs_random']['final_student']['cv']['delta_pp']:+.2f}, p={vl['vs_random']['final_student']['cv']['p_exact_flip']:.4f})",
                flush=True,
            )
        del e_feats
        gc.collect()
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_md(payload), encoding="utf-8")
    print(f"[BNCI] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

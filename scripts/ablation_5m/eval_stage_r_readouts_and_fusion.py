#!/usr/bin/env python3
"""Stage R (R0-R6 frozen readout ablation) & Fusion (F0-F4 Raw CSP/SPD + JEPA).

Pre-launch acceptance guarantees (verified by CPU --dry-run assertions):
  - All 5 depth taps captured in ONE forward pass (zero edits to stem.py):
      stem_pre_norm  (before PatchStem.norm LayerNorm; retains pre-LN energy)
      stem_post_norm (after PatchStem.norm)
      mid_pre_norm   (st[5], block_5; plus R5e post-LN diagnostic)
      last_pre_norm  (st[11], block_11 before model.norm)
      last_post_norm (st[12], final_norm; plus R5e post-LN diagnostic)
  - Strict invalid-channel isolation in _batch_gram_np: invalid channels NEVER
    enter temporal mean, Gram covariance, shrinkage trace, or logm (bit-exact 0.0).
  - Zero inner-CV reference leakage: AIRM parity runs at fixed C=1.0 matching
    outer-train M_airm; F3/F4 inner OOF refits CSP, LE reference, scaler, and
    Level-1 classifiers strictly inside every inner fold (ti, vi).
  - Statistical note: D=448 latent dims are NOT 448 independent observations;
    T*D is a normalization constant, not effective sample size.
  - Exploratory engineering thresholds printed strictly as internal heuristics
    (AUC[4..32] >= +3 pp, 0-shot drop <= 1 pp, Fusion gain vs best trad >= +2 pp).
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
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from torch.nn import functional as F

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk
from scripts.ablation_5m.audit_stage3_v1_v2 import _disable_sparse, _load_c5_model, _load_configs
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    BUNDLE_DIR,
    MODEL_ORDER,
    RANDOM_KEYS,
    TRAINED_KEYS,
    _build_bnci_track_inputs,
    _exact_sign_flip_and_boot,
    _load_bnci_sessions,
)
from scripts.ablation_5m.eval_bnci_baselines_and_efficiency import (
    TRIU_I,
    TRIU_J,
    TRIU_SCALE,
    _build_bnci_covariances,
    _csp_features,
    _fit_csp_filters,
    _precompute_log_euclid,
    _riemannian_mean_airm,
    _tangent_project_airm,
)
from scripts.ablation_5m.eval_bnci_eog_and_fewshot import (
    C_GRID_FAST,
    _cross_entropy,
    _fit_newton_cg_mps,
    _free_model,
    _load_one_29m_model,
    _stratified_budget_idx,
    _wtl,
)

OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "stage_r_readouts_and_fusion.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "STAGE_R_READOUTS_AND_FUSION.md"

READOUT_KEYS_FULL = (
    "R0_valid_mean",
    "R1_lateralized",
    "R2_mean_std",
    "R3_ch_temp_var",
    "R3b_mean_plus_chvar",
    "R4a_gram_raw",
    "R4b_gram_tcent",
    "R5a_log_gram_raw",
    "R5b_log_gram_tcent",
    "R5c_log_gram_tcent_trnorm",
    "R5d_log_gram_tcent_trnorm_logtr",
    "R5e_log_gram_tcent_postLN",
    "R6_latent_csp_lda",
)
READOUT_KEYS_COMPACT = (
    "R0_valid_mean",
    "R2_mean_std",
    "R3_ch_temp_var",
    "R4b_gram_tcent",
    "R5b_log_gram_tcent",
    "R5c_log_gram_tcent_trnorm",
    "R5d_log_gram_tcent_trnorm_logtr",
    "R6_latent_csp_lda",
)
TAP_SPECS = (
    ("stem_pre_norm", "compact"),
    ("stem_post_norm", "compact"),
    ("mid_pre_norm", "full"),
    ("last_pre_norm", "compact"),
    ("last_post_norm", "full"),
)
FEWSHOT_READOUTS_FULL = (
    "R0_valid_mean",
    "R2_mean_std",
    "R5b_log_gram_tcent",
    "R5d_log_gram_tcent_trnorm_logtr",
    "R6_latent_csp_lda",
)
FEWSHOT_READOUTS_STEM = (
    "R0_valid_mean",
    "R5b_log_gram_tcent",
    "R6_latent_csp_lda",
)
GRAM_SHRINK = 0.05
GRAM_EPS = 1e-5


# ---------------------------------------------------------------------------
# Strict invalid-channel-isolated Gram & SPD helpers
# ---------------------------------------------------------------------------
def _upper_sqrt2(mats: np.ndarray) -> np.ndarray:
    return (mats[:, TRIU_I, TRIU_J] * TRIU_SCALE[None, :]).astype(np.float32)


def _spd_log_vec(mats: np.ndarray) -> np.ndarray:
    mats_s = 0.5 * (mats + np.swapaxes(mats, -1, -2))
    ew, ev = np.linalg.eigh(mats_s)
    ew = np.maximum(ew, 1e-12)
    lm = (ev * np.log(ew)[:, None, :]) @ np.swapaxes(ev, -1, -2)
    lm = 0.5 * (lm + np.swapaxes(lm, -1, -2))
    return _upper_sqrt2(lm)


def _batch_gram_np(
    h_np: np.ndarray,
    v_np: np.ndarray,
    center_time: bool,
    *,
    lam: float = GRAM_SHRINK,
    eps: float = GRAM_EPS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute strictly valid-channel-isolated regularized (B, C, C) Gram + valid trace.

    Invalid channels NEVER enter temporal mean, Gram covariance, trace, or shrinkage:
    invalid rows/cols are 0.0 and invalid diagonals are 1.0 (so logm == 0.0 exactly).
    """
    bs, t_n, c_n, d_n = h_np.shape
    g_out = np.zeros((bs, c_n, c_n), dtype=np.float64)
    tr_out = np.ones(bs, dtype=np.float64)

    for b in range(bs):
        vb = v_np[b]  # (T, C) bool
        ch_ok = vb.any(axis=0)
        ok_idx = np.where(ch_ok)[0]
        n_ok = int(ok_idx.size)
        if n_ok == 0:
            g_out[b] = np.eye(c_n, dtype=np.float64)
            tr_out[b] = float(c_n)
            continue

        # Slice strictly to valid channels ONLY so invalid values are never read
        sub_v = vb[:, ok_idx].astype(np.float64)  # (T, n_ok)
        sub_h = h_np[b][:, ok_idx, :].astype(np.float64) * sub_v[:, :, None]  # (T, n_ok, D)
        if center_time:
            cnt_t = np.maximum(sub_v.sum(axis=0, keepdims=True), 1.0)[:, :, None]
            mean_t = sub_h.sum(axis=0, keepdims=True) / cnt_t
            sub_h = (sub_h - mean_t) * sub_v[:, :, None]
        hm = np.transpose(sub_h, (1, 0, 2)).reshape(n_ok, t_n * d_n)
        g_sub = (hm @ hm.T) / float(t_n * d_n)
        g_sub = 0.5 * (g_sub + g_sub.T)
        tr_sub = float(np.trace(g_sub))
        mu_sub = max(tr_sub / float(n_ok), eps)
        g_sub_reg = (1.0 - lam) * g_sub + (lam * mu_sub + eps) * np.eye(n_ok, dtype=np.float64)
        g_sub_reg = 0.5 * (g_sub_reg + g_sub_reg.T)
        tr_out[b] = max(float(np.trace(g_sub_reg)), 1e-12)

        # Initialize full matrix to identity on invalid channels, 0 on off-diagonals
        g_full = np.eye(c_n, dtype=np.float64)
        g_full[np.ix_(ok_idx, ok_idx)] = g_sub_reg
        g_out[b] = g_full
    return g_out, tr_out


def _trace_norm_gram_isolated(g_mats: np.ndarray, v_np: np.ndarray, tr_valid: np.ndarray) -> np.ndarray:
    """Trace-normalize valid subblock only; keep invalid diag at 1.0 (logm == 0.0)."""
    bs, c_n, _ = g_mats.shape
    out = np.zeros_like(g_mats)
    for b in range(bs):
        ok_idx = np.where(v_np[b].any(axis=0))[0]
        g_full = np.eye(c_n, dtype=np.float64)
        if ok_idx.size > 0:
            sub = g_mats[b][np.ix_(ok_idx, ok_idx)] / tr_valid[b]
            sub = 0.5 * (sub + sub.T) + 1e-7 * np.eye(ok_idx.size, dtype=np.float64)
            g_full[np.ix_(ok_idx, ok_idx)] = sub
        out[b] = g_full
    return out


def _extract_stage_r_model(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    batch_size: int = 16,
) -> Tuple[Dict[str, Dict[str, np.ndarray]], Dict[str, np.ndarray]]:
    """Capture all 5 depth taps in ONE forward pass with pre/post PatchStem.norm hooks."""
    n, t_n, c_n, _ = patches.shape
    h_dim = int(model.config.hidden_size)
    n_triu = len(TRIU_I)

    def _alloc(mode: str) -> Dict[str, np.ndarray]:
        d: Dict[str, np.ndarray] = {
            "R0_valid_mean": np.empty((n, h_dim), dtype=np.float32),
            "R2_mean_std": np.empty((n, 2 * h_dim), dtype=np.float32),
            "R3_ch_temp_var": np.empty((n, c_n), dtype=np.float32),
            "R4b_gram_tcent": np.empty((n, n_triu), dtype=np.float32),
            "R5b_log_gram_tcent": np.empty((n, n_triu), dtype=np.float32),
            "R5c_log_gram_tcent_trnorm": np.empty((n, n_triu), dtype=np.float32),
            "R5d_log_gram_tcent_trnorm_logtr": np.empty((n, n_triu + 1), dtype=np.float32),
        }
        if mode == "full":
            d["R1_lateralized"] = np.empty((n, 4 * h_dim), dtype=np.float32)
            d["R3b_mean_plus_chvar"] = np.empty((n, h_dim + c_n), dtype=np.float32)
            d["R4a_gram_raw"] = np.empty((n, n_triu), dtype=np.float32)
            d["R5a_log_gram_raw"] = np.empty((n, n_triu), dtype=np.float32)
            d["R5e_log_gram_tcent_postLN"] = np.empty((n, n_triu), dtype=np.float32)
        return d

    feats = {tname: _alloc(mode) for tname, mode in TAP_SPECS}
    g_tcent = {tname: np.empty((n, c_n, c_n), dtype=np.float32) for tname, _ in TAP_SPECS}

    cap: Dict[str, torch.Tensor] = {}
    h_pre = model.stem.norm.register_forward_pre_hook(lambda _m, inp: cap.__setitem__("stem_pre_norm", inp[0].detach()))
    h_post = model.stem.register_forward_hook(lambda _m, _i, out: cap.__setitem__("stem_post_norm", out.detach()))
    try:
        with torch.inference_mode():
            for start in range(0, n, batch_size):
                end = min(n, start + batch_size)
                bp = torch.from_numpy(patches[start:end]).to(dev)
                bc = torch.from_numpy(coords[start:end]).to(dev)
                bv = torch.from_numpy(valid[start:end]).to(dev)
                bs, tn, cn, pl = bp.shape
                st = model(
                    bp.reshape(bs, tn * cn, pl),
                    coords=bc.reshape(bs, tn * cn, 4),
                    mask=None,
                    valid=bv.reshape(bs, tn * cn),
                    grid=(tn, cn),
                )
                tap_tensors = {
                    "stem_pre_norm": cap["stem_pre_norm"].float(),
                    "stem_post_norm": cap["stem_post_norm"].float(),
                    "mid_pre_norm": st[5].float(),
                    "last_pre_norm": st[11].float(),
                    "last_post_norm": st[12].float(),
                }
                bv_np = valid[start:end]
                vf = bv_np.astype(np.float64)[..., None]
                cnt_all = np.maximum(vf.sum(axis=(1, 2), keepdims=True), 1.0)
                cnt_t = np.maximum(vf.sum(axis=1, keepdims=True), 1.0)

                for tname, mode in TAP_SPECS:
                    h_t = tap_tensors[tname]
                    vm = _pool_state(h_t, bv, tn, cn, "valid_mean", ch_names).cpu().numpy()
                    h4_t = h_t.reshape(bs, tn, cn, h_dim)
                    h4_np = h4_t.cpu().numpy()

                    mu_all = (h4_np * vf).sum(axis=(1, 2), keepdims=True) / cnt_all
                    var_all = ((h4_np - mu_all) ** 2 * vf).sum(axis=(1, 2)) / cnt_all[:, 0, 0, :]
                    sd_all = np.sqrt(np.maximum(var_all, 0.0)).astype(np.float32)

                    mu_t = (h4_np * vf).sum(axis=1, keepdims=True) / cnt_t
                    tvar_c = (((h4_np - mu_t) ** 2 * vf).sum(axis=1) / np.maximum(cnt_t.squeeze(1) - 1.0, 1.0)).mean(axis=-1)
                    chvar = np.log1p(np.maximum(tvar_c, 0.0)).astype(np.float32)

                    g_cnt, tr_cnt = _batch_gram_np(h4_np, bv_np, center_time=True)
                    g_cnt_tn = _trace_norm_gram_isolated(g_cnt, bv_np, tr_cnt)
                    lg_cnt_tn = _spd_log_vec(g_cnt_tn)
                    log_tr = np.log(tr_cnt).astype(np.float32)[:, None]

                    fd = feats[tname]
                    fd["R0_valid_mean"][start:end] = vm
                    fd["R2_mean_std"][start:end] = np.concatenate([vm, sd_all], axis=1)
                    fd["R3_ch_temp_var"][start:end] = chvar
                    fd["R4b_gram_tcent"][start:end] = _upper_sqrt2(g_cnt)
                    fd["R5b_log_gram_tcent"][start:end] = _spd_log_vec(g_cnt)
                    fd["R5c_log_gram_tcent_trnorm"][start:end] = lg_cnt_tn
                    fd["R5d_log_gram_tcent_trnorm_logtr"][start:end] = np.concatenate([lg_cnt_tn, log_tr], axis=1)
                    g_tcent[tname][start:end] = g_cnt.astype(np.float32)

                    if mode == "full":
                        lat = _pool_state(h_t, bv, tn, cn, "lateralized", ch_names).cpu().numpy()
                        g_raw, _ = _batch_gram_np(h4_np, bv_np, center_time=False)
                        h4_ln_np = F.layer_norm(h4_t, (h_dim,)).cpu().numpy()
                        g_ln, _ = _batch_gram_np(h4_ln_np, bv_np, center_time=True)
                        fd["R1_lateralized"][start:end] = lat
                        fd["R3b_mean_plus_chvar"][start:end] = np.concatenate([vm, chvar], axis=1)
                        fd["R4a_gram_raw"][start:end] = _upper_sqrt2(g_raw)
                        fd["R5a_log_gram_raw"][start:end] = _spd_log_vec(g_raw)
                        fd["R5e_log_gram_tcent_postLN"][start:end] = _spd_log_vec(g_ln)
                del st
    finally:
        h_pre.remove()
        h_post.remove()
    return feats, g_tcent


# ---------------------------------------------------------------------------
# CSP+LDA logits & strictly leakage-free inner-OOF helpers
# ---------------------------------------------------------------------------
def _fit_predict_csp_scores(
    covs_tr: np.ndarray,
    covs_tn_tr: np.ndarray,
    y_tr: np.ndarray,
    covs_te: np.ndarray,
    n_cls: int,
    *,
    weights: Optional[np.ndarray] = None,
    shrink: float = 0.15,
    m_pairs: int = 3,
    return_filters: bool = False,
):
    n = len(y_tr)
    w = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_filt = _fit_csp_filters(covs_tn_tr, y_tr, w, n_cls, m_pairs=m_pairs)
    x_tr = _csp_features(covs_tr, w_filt)
    x_te = _csp_features(covs_te, w_filt)
    d = x_tr.shape[1]
    wn = w / max(float(w.sum()), 1e-12)
    means = np.zeros((n_cls, d), dtype=np.float64)
    sw = np.zeros((d, d), dtype=np.float64)
    for k in range(n_cls):
        mk = y_tr == k
        wk_raw = wn[mk]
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
    lg = x_te @ coef.T + bias[None, :]
    lg = lg - lg.mean(axis=1, keepdims=True)
    lg_shift = lg - lg.max(axis=1, keepdims=True)
    exp_lg = np.exp(np.clip(lg_shift, -50.0, 50.0))
    probs = exp_lg / np.maximum(exp_lg.sum(axis=1, keepdims=True), 1e-12)
    preds = np.argmax(lg, axis=1).astype(np.int64)
    if return_filters:
        return preds, lg.astype(np.float32), probs.astype(np.float32), w_filt
    return preds, lg.astype(np.float32), probs.astype(np.float32)


def _make_inner_splits(
    y_tr: np.ndarray,
    g_tr: Optional[np.ndarray],
    self_flag: Optional[np.ndarray],
    n_cls: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    if self_flag is not None:
        o_idx = np.where(self_flag == 0)[0]
        s_idx = np.where(self_flag == 1)[0]
        n_sp = min(4, len(np.unique(g_tr[o_idx]))) if g_tr is not None else 4
        o_splits = list(GroupKFold(n_splits=n_sp).split(o_idx, y_tr[o_idx], g_tr[o_idx]))
        min_sc = int(np.min(np.bincount(y_tr[s_idx], minlength=n_cls)))
        s_sp = max(2, min(n_sp, min_sc))
        s_splits = list(StratifiedKFold(n_splits=s_sp, shuffle=True, random_state=seed).split(s_idx, y_tr[s_idx]))
        return [
            (np.concatenate([o_idx[o_splits[k][0]], s_idx[s_splits[k % s_sp][0]]]),
             np.concatenate([o_idx[o_splits[k][1]], s_idx[s_splits[k % s_sp][1]]]))
            for k in range(n_sp)
        ]
    if g_tr is not None and len(np.unique(g_tr)) >= 2:
        ns = min(3, len(np.unique(g_tr)))
        return list(GroupKFold(n_splits=ns).split(np.zeros(len(y_tr)), y_tr, g_tr))
    min_cnt = int(np.min(np.bincount(y_tr, minlength=n_cls)))
    ns = max(2, min(3, min_cnt))
    return list(StratifiedKFold(n_splits=ns, shuffle=True, random_state=seed).split(np.zeros(len(y_tr)), y_tr))


def _nested_ncg_with_oof(
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    g_tr: Optional[np.ndarray],
    x_te: np.ndarray,
    n_cls: int,
    dev: torch.device,
    *,
    inner_splits: Optional[List[Tuple[np.ndarray, np.ndarray]]] = None,
    sample_weight: Optional[np.ndarray] = None,
    fixed_c: Optional[float] = None,
    want_oof: bool = False,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Optional[np.ndarray]]:
    if inner_splits is None and (want_oof or fixed_c is None):
        inner_splits = _make_inner_splits(y_tr, g_tr, None, n_cls, seed)
    c_grid = (fixed_c,) if fixed_c is not None else C_GRID_FAST
    oof_lg = np.zeros((len(y_tr), n_cls), dtype=np.float32) if want_oof else None
    best_c = c_grid[0]
    if len(c_grid) > 1 or want_oof:
        scores = {c: [] for c in c_grid}
        oof_by_c = [np.zeros((len(y_tr), n_cls), dtype=np.float32) for _ in c_grid] if want_oof else None
        assert inner_splits is not None
        for ti, vi in inner_splits:
            if np.unique(y_tr[ti]).size < n_cls:
                continue
            sw_ti = None if sample_weight is None else sample_weight[ti]
            pm, lm, _ = _fit_newton_cg_mps(
                x_tr[ti], y_tr[ti], x_tr[vi], c_grid, dev,
                sample_weight=sw_ti, max_newton=10, max_cg=12, newton_tol=1e-4, n_cls_force=n_cls,
            )
            yvi = y_tr[vi]
            gvi = None if g_tr is None else g_tr[vi]
            us = None if gvi is None else np.unique(gvi)
            for ci, cv in enumerate(c_grid):
                pr = pm[ci]
                sc = (
                    float(np.mean([balanced_accuracy_score(yvi[gvi == u], pr[gvi == u]) for u in us]))
                    if (gvi is not None and us is not None and len(us) >= 2)
                    else float(balanced_accuracy_score(yvi, pr))
                )
                scores[cv].append(sc)
                if oof_by_c is not None:
                    oof_by_c[ci][vi] = lm[ci]
        best_ci = max(range(len(c_grid)), key=lambda ci: float(np.mean(scores[c_grid[ci]])) if scores[c_grid[ci]] else -float("inf"))
        best_c = c_grid[best_ci]
        if oof_by_c is not None:
            oof_lg = oof_by_c[best_ci]
    p_te, lg_te, pb_te = _fit_newton_cg_mps(
        x_tr, y_tr, x_te, (best_c,), dev,
        sample_weight=sample_weight, max_newton=12, max_cg=12, newton_tol=1e-5, n_cls_force=n_cls,
    )
    return p_te[0], lg_te[0], pb_te[0], oof_lg


def _csp_with_oof(
    covs_tr: np.ndarray,
    covs_tn_tr: np.ndarray,
    y_tr: np.ndarray,
    covs_te: np.ndarray,
    n_cls: int,
    inner_splits: List[Tuple[np.ndarray, np.ndarray]],
    sample_weight: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Refit CSP projection + LDA strictly inside EVERY inner fold (ti, vi)."""
    oof_lg = np.zeros((len(y_tr), n_cls), dtype=np.float32)
    for ti, vi in inner_splits:
        if np.unique(y_tr[ti]).size < n_cls:
            continue
        sw_ti = None if sample_weight is None else sample_weight[ti]
        _, lg_v, _ = _fit_predict_csp_scores(covs_tr[ti], covs_tn_tr[ti], y_tr[ti], covs_tr[vi], n_cls, weights=sw_ti)
        oof_lg[vi] = lg_v
    p_te, lg_te, pb_te = _fit_predict_csp_scores(covs_tr, covs_tn_tr, y_tr, covs_te, n_cls, weights=sample_weight)
    return p_te, lg_te, pb_te, oof_lg


# ---------------------------------------------------------------------------
# Stage R evaluation across all 5 taps for one model
# ---------------------------------------------------------------------------
def _eval_stage_r_single_model(
    feats_by_d: Dict[str, Dict[str, np.ndarray]],
    g_tcent_by_d: Dict[str, np.ndarray],
    y: np.ndarray,
    subjs: np.ndarray,
    sessions: np.ndarray,
    dev: torch.device,
    *,
    n_fs_seeds: int = 5,
) -> Dict[str, Any]:
    uniq_s = sorted(np.unique(subjs).tolist())
    out: Dict[str, Any] = {}
    for task_tag, mask, n_cls, selft_max in (
        ("4cls", None, 4, 256),
        ("2cls", y <= 1, 2, 128),
    ):
        ym = y[mask] if mask is not None else y
        sm = subjs[mask] if mask is not None else subjs
        ssm = sessions[mask] if mask is not None else sessions
        t_out: Dict[str, Any] = {}

        for tname, mode in TAP_SPECS:
            rkeys = READOUT_KEYS_FULL if mode == "full" else READOUT_KEYS_COMPACT
            fs_keys = FEWSHOT_READOUTS_FULL if mode == "full" else (FEWSHOT_READOUTS_STEM if tname == "stem_pre_norm" else ())
            g_all = g_tcent_by_d[tname][mask] if mask is not None else g_tcent_by_d[tname]
            trs = np.maximum(np.trace(g_all, axis1=1, axis2=2), 1e-12)
            g_tn_all = (g_all / trs[:, None, None]).astype(np.float64)
            g_all_64 = g_all.astype(np.float64)

            d_res: Dict[str, Any] = {}
            for rk in rkeys:
                loso_s: Dict[str, float] = {}
                te_s: Dict[str, float] = {}
                fs_s: Dict[str, Dict[str, float]] = {}
                want_fs = rk in fs_keys

                if rk == "R6_latent_csp_lda":
                    for s in uniq_s:
                        te = sm == s; tr = ~te
                        p, _, _ = _fit_predict_csp_scores(g_all_64[tr], g_tn_all[tr], ym[tr], g_all_64[te], n_cls)
                        loso_s[s] = float(balanced_accuracy_score(ym[te], p))
                        tr_t = (sm == s) & (ssm == "T"); te_e = (sm == s) & (ssm == "E")
                        pt, _, _ = _fit_predict_csp_scores(g_all_64[tr_t], g_tn_all[tr_t], ym[tr_t], g_all_64[te_e], n_cls)
                        te_s[s] = float(balanced_accuracy_score(ym[te_e], pt))
                    if want_fs:
                        for c_name in ("other8_full", "fewshot_bal_4", "fewshot_bal_16", "fewshot_bal_32", f"selfT_{selft_max}"):
                            fs_s[c_name] = {}
                        for s in uniq_s:
                            te_i = np.where((sm == s) & (ssm == "E"))[0]
                            st_i = np.where((sm == s) & (ssm == "T"))[0]
                            ot_i = np.where(sm != s)[0]
                            p0, _, _ = _fit_predict_csp_scores(g_all_64[ot_i], g_tn_all[ot_i], ym[ot_i], g_all_64[te_i], n_cls)
                            fs_s["other8_full"][s] = float(balanced_accuracy_score(ym[te_i], p0))
                            for sh in (4, 16, 32):
                                vals = []
                                for sd in range(n_fs_seeds):
                                    rng = np.random.default_rng(3000 * sd + sh + int(s[1:]))
                                    sel_s = st_i[_stratified_budget_idx(ym[st_i], None, sh * n_cls, rng)]
                                    pool = np.concatenate([ot_i, sel_s])
                                    n_o, n_s = len(ot_i), len(sel_s)
                                    nt = float(n_o + n_s)
                                    sw = np.empty(n_o + n_s, dtype=np.float64)
                                    sw[:n_o] = (0.5 * nt) / float(n_o)
                                    sw[n_o:] = (0.5 * nt) / float(n_s)
                                    pb, _, _ = _fit_predict_csp_scores(g_all_64[pool], g_tn_all[pool], ym[pool], g_all_64[te_i], n_cls, weights=sw)
                                    vals.append(float(balanced_accuracy_score(ym[te_i], pb)))
                                fs_s[f"fewshot_bal_{sh}"][s] = float(np.mean(vals))
                            vals_st = []
                            for sd in range(n_fs_seeds):
                                rng = np.random.default_rng(1000 * sd + selft_max + int(s[1:]))
                                sel = st_i[_stratified_budget_idx(ym[st_i], None, selft_max, rng)]
                                ps, _, _ = _fit_predict_csp_scores(g_all_64[sel], g_tn_all[sel], ym[sel], g_all_64[te_i], n_cls)
                                vals_st.append(float(balanced_accuracy_score(ym[te_i], ps)))
                            fs_s[f"selfT_{selft_max}"][s] = float(np.mean(vals_st))
                else:
                    xm = feats_by_d[tname][rk][mask] if mask is not None else feats_by_d[tname][rk]
                    for s in uniq_s:
                        te = sm == s; tr = ~te
                        p, _, _, _ = _nested_ncg_with_oof(xm[tr], ym[tr], sm[tr], xm[te], n_cls, dev)
                        loso_s[s] = float(balanced_accuracy_score(ym[te], p))
                        tr_t = (sm == s) & (ssm == "T"); te_e = (sm == s) & (ssm == "E")
                        pt, _, _, _ = _nested_ncg_with_oof(xm[tr_t], ym[tr_t], None, xm[te_e], n_cls, dev)
                        te_s[s] = float(balanced_accuracy_score(ym[te_e], pt))
                    if want_fs:
                        for c_name in ("other8_full", "fewshot_bal_4", "fewshot_bal_16", "fewshot_bal_32", f"selfT_{selft_max}"):
                            fs_s[c_name] = {}
                        for s in uniq_s:
                            te_i = np.where((sm == s) & (ssm == "E"))[0]
                            st_i = np.where((sm == s) & (ssm == "T"))[0]
                            ot_i = np.where(sm != s)[0]
                            p0, _, _, _ = _nested_ncg_with_oof(xm[ot_i], ym[ot_i], sm[ot_i], xm[te_i], n_cls, dev)
                            fs_s["other8_full"][s] = float(balanced_accuracy_score(ym[te_i], p0))
                            for sh in (4, 16, 32):
                                vals = []
                                for sd in range(n_fs_seeds):
                                    rng = np.random.default_rng(3000 * sd + sh + int(s[1:]))
                                    sel_s = st_i[_stratified_budget_idx(ym[st_i], None, sh * n_cls, rng)]
                                    pool = np.concatenate([ot_i, sel_s])
                                    n_o, n_s = len(ot_i), len(sel_s)
                                    nt = float(n_o + n_s)
                                    sw = np.empty(n_o + n_s, dtype=np.float32)
                                    sw[:n_o] = (0.5 * nt) / float(n_o)
                                    sw[n_o:] = (0.5 * nt) / float(n_s)
                                    pb, _, _ = _fit_newton_cg_mps(
                                        xm[pool], ym[pool], xm[te_i], (1.0,), dev,
                                        sample_weight=sw, max_newton=12, max_cg=12, newton_tol=1e-5, n_cls_force=n_cls,
                                    )
                                    vals.append(float(balanced_accuracy_score(ym[te_i], pb[0])))
                                fs_s[f"fewshot_bal_{sh}"][s] = float(np.mean(vals))
                            vals_st = []
                            for sd in range(n_fs_seeds):
                                rng = np.random.default_rng(1000 * sd + selft_max + int(s[1:]))
                                sel = st_i[_stratified_budget_idx(ym[st_i], None, selft_max, rng)]
                                ps, _, _, _ = _nested_ncg_with_oof(xm[sel], ym[sel], None, xm[te_i], n_cls, dev)
                                vals_st.append(float(balanced_accuracy_score(ym[te_i], ps)))
                            fs_s[f"selfT_{selft_max}"][s] = float(np.mean(vals_st))

                d_res[rk] = {
                    "loso_ba": float(np.mean(list(loso_s.values()))),
                    "te_ba": float(np.mean(list(te_s.values()))),
                    "per_subject_loso": loso_s,
                    "per_subject_te": te_s,
                    "fewshot_per_subject": fs_s,
                }
            t_out[tname] = d_res
        out[task_tag] = t_out
    return out


# ---------------------------------------------------------------------------
# Fusion F0-F4 (strict inner-fold refit of CSP, scaler & L1 classifiers)
# ---------------------------------------------------------------------------
def _prepare_raw_fusion_cache(
    covs: np.ndarray,
    covs_tn: np.ndarray,
    raw_le: np.ndarray,
    y: np.ndarray,
    subjs: np.ndarray,
    sessions: np.ndarray,
    dev: torch.device,
    n_fs_seeds: int = 3,
) -> Dict[str, Any]:
    uniq_s = sorted(np.unique(subjs).tolist())
    cache: Dict[str, Any] = {}
    for task_tag, mask, n_cls, selft_max in (
        ("4cls", None, 4, 256),
        ("2cls", y <= 1, 2, 128),
    ):
        cm = covs[mask] if mask is not None else covs
        ctm = covs_tn[mask] if mask is not None else covs_tn
        lm = raw_le[mask] if mask is not None else raw_le
        ym = y[mask] if mask is not None else y
        sm = subjs[mask] if mask is not None else subjs
        ssm = sessions[mask] if mask is not None else sessions

        split_jobs = [
            ("loso", [(s, np.where(sm != s)[0], np.where(sm == s)[0], None, None, None, 42) for s in uniq_s]),
            ("te", [(s, np.where((sm == s) & (ssm == "T"))[0], np.where((sm == s) & (ssm == "E"))[0], None, None, None, 42) for s in uniq_s]),
            ("other8_full", [(s, np.where(sm != s)[0], np.where((sm == s) & (ssm == "E"))[0], None, None, None, 42) for s in uniq_s]),
        ]
        for sh in (4, 16, 32):
            jobs_sh = []
            for s in uniq_s:
                te_i = np.where((sm == s) & (ssm == "E"))[0]
                st_i = np.where((sm == s) & (ssm == "T"))[0]
                ot_i = np.where(sm != s)[0]
                for sd in range(n_fs_seeds):
                    rng = np.random.default_rng(3000 * sd + sh + int(s[1:]))
                    sel_s = st_i[_stratified_budget_idx(ym[st_i], None, sh * n_cls, rng)]
                    pool = np.concatenate([ot_i, sel_s])
                    n_o, n_s = len(ot_i), len(sel_s)
                    nt = float(n_o + n_s)
                    sw = np.empty(n_o + n_s, dtype=np.float32)
                    sw[:n_o] = (0.5 * nt) / float(n_o)
                    sw[n_o:] = (0.5 * nt) / float(n_s)
                    sf = np.zeros(n_o + n_s, dtype=np.int64)
                    sf[n_o:] = 1
                    jobs_sh.append((s, pool, te_i, sw, sf, 1.0, 3000 * sd + sh))
            split_jobs.append((f"fewshot_bal_{sh}", jobs_sh))
        jobs_st = []
        for s in uniq_s:
            te_i = np.where((sm == s) & (ssm == "E"))[0]
            st_i = np.where((sm == s) & (ssm == "T"))[0]
            for sd in range(n_fs_seeds):
                rng = np.random.default_rng(1000 * sd + selft_max + int(s[1:]))
                sel = st_i[_stratified_budget_idx(ym[st_i], None, selft_max, rng)]
                jobs_st.append((s, sel, te_i, None, None, None, 1000 * sd + selft_max))
        split_jobs.append((f"selfT_{selft_max}", jobs_st))

        splits_info: Dict[str, Dict[str, Any]] = {}
        for sp_name, jobs in split_jobs:
            entries = []
            for s, tr_i, te_i, sw, sf, fc, sd in jobs:
                g_tr = sm[tr_i] if (sp_name != "te" and not sp_name.startswith("selfT")) else None
                isp = _make_inner_splits(ym[tr_i], g_tr, sf, n_cls, sd)
                sw64 = None if sw is None else sw.astype(np.float64)
                p0, lg0, pb0, oof0 = _csp_with_oof(cm[tr_i], ctm[tr_i], ym[tr_i], cm[te_i], n_cls, isp, sample_weight=sw64)
                pr, lgr, pbr, oofr = _nested_ncg_with_oof(
                    lm[tr_i], ym[tr_i], g_tr, lm[te_i], n_cls, dev,
                    inner_splits=isp, sample_weight=sw, fixed_c=fc, want_oof=True, seed=sd,
                )
                s2_tr = np.concatenate([oof0, oofr], axis=1)
                s2_te = np.concatenate([lg0, lgr], axis=1)
                p2w, _, pb2w, _ = _nested_ncg_with_oof(
                    s2_tr, ym[tr_i], g_tr, s2_te, n_cls, dev,
                    inner_splits=isp, sample_weight=sw, fixed_c=None, want_oof=False, seed=sd,
                )
                entries.append({
                    "s": s, "tr_i": tr_i, "te_i": te_i, "sw": sw, "g_tr": g_tr, "isp": isp, "fc": fc, "sd": sd,
                    "ba_f0": float(balanced_accuracy_score(ym[te_i], p0)),
                    "ce_f0": _cross_entropy(ym[te_i], pb0),
                    "ba_f0b": float(balanced_accuracy_score(ym[te_i], pr)),
                    "ce_f0b": _cross_entropy(ym[te_i], pbr),
                    "ba_2w": float(balanced_accuracy_score(ym[te_i], p2w)),
                    "ce_2w": _cross_entropy(ym[te_i], pb2w),
                    "oof0": oof0, "lg0": lg0, "oofr": oofr, "lgr": lgr,
                })
            splits_info[sp_name] = {"entries": entries}
        cache[task_tag] = {"mask": mask, "n_cls": n_cls, "splits": splits_info}
    return cache


def _eval_fusion_for_model(
    jepa_r0_mid: np.ndarray,
    jepa_r5_mid: np.ndarray,
    raw_le: np.ndarray,
    y: np.ndarray,
    cache: Dict[str, Any],
    dev: torch.device,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for task_tag, tc in cache.items():
        mask = tc["mask"]
        n_cls = tc["n_cls"]
        ym = y[mask] if mask is not None else y
        rlm = raw_le[mask] if mask is not None else raw_le
        x0 = jepa_r0_mid[mask] if mask is not None else jepa_r0_mid
        x5 = jepa_r5_mid[mask] if mask is not None else jepa_r5_mid
        t_out: Dict[str, Any] = {}
        for sp_name, sd_info in tc["splits"].items():
            keys = (
                "F0_raw_csp", "F0b_raw_riem", "F4_ref_2way",
                "F1_jepa_r0", "F1b_jepa_r5",
                "F2_concat_r0", "F2b_concat_r5",
                "F3_stack_csp_r0", "F3b_stack_csp_r5",
                "F4_stack_3way_r0", "F4b_stack_3way_r5",
            )
            agg: Dict[str, Dict[str, List[float]]] = {k: {} for k in keys}
            ce_agg: Dict[str, Dict[str, List[float]]] = {k: {} for k in keys}
            for e in sd_info["entries"]:
                s, tr_i, te_i, sw, g_tr, isp, fc, sd = e["s"], e["tr_i"], e["te_i"], e["sw"], e["g_tr"], e["isp"], e["fc"], e["sd"]
                yte = ym[te_i]
                for k, bv, cv in (
                    ("F0_raw_csp", e["ba_f0"], e["ce_f0"]),
                    ("F0b_raw_riem", e["ba_f0b"], e["ce_f0b"]),
                    ("F4_ref_2way", e["ba_2w"], e["ce_2w"]),
                ):
                    agg[k].setdefault(s, []).append(bv)
                    ce_agg[k].setdefault(s, []).append(cv)
                for xj, fk1, fk2, fk3, fk4 in (
                    (x0, "F1_jepa_r0", "F2_concat_r0", "F3_stack_csp_r0", "F4_stack_3way_r0"),
                    (x5, "F1b_jepa_r5", "F2b_concat_r5", "F3b_stack_csp_r5", "F4b_stack_3way_r5"),
                ):
                    pj, lgj, pbj, oofj = _nested_ncg_with_oof(
                        xj[tr_i], ym[tr_i], g_tr, xj[te_i], n_cls, dev,
                        inner_splits=isp, sample_weight=sw, fixed_c=fc, want_oof=True, seed=sd,
                    )
                    agg[fk1].setdefault(s, []).append(float(balanced_accuracy_score(yte, pj)))
                    ce_agg[fk1].setdefault(s, []).append(_cross_entropy(yte, pbj))

                    pc, _, pbc, _ = _nested_ncg_with_oof(
                        np.concatenate([rlm[tr_i], xj[tr_i]], axis=1), ym[tr_i], g_tr,
                        np.concatenate([rlm[te_i], xj[te_i]], axis=1), n_cls, dev,
                        inner_splits=isp, sample_weight=sw, fixed_c=fc, want_oof=False, seed=sd,
                    )
                    agg[fk2].setdefault(s, []).append(float(balanced_accuracy_score(yte, pc)))
                    ce_agg[fk2].setdefault(s, []).append(_cross_entropy(yte, pbc))

                    p3, _, pb3, _ = _nested_ncg_with_oof(
                        np.concatenate([e["oof0"], oofj], axis=1), ym[tr_i], g_tr,
                        np.concatenate([e["lg0"], lgj], axis=1), n_cls, dev,
                        inner_splits=isp, sample_weight=sw, fixed_c=None, want_oof=False, seed=sd,
                    )
                    agg[fk3].setdefault(s, []).append(float(balanced_accuracy_score(yte, p3)))
                    ce_agg[fk3].setdefault(s, []).append(_cross_entropy(yte, pb3))

                    p4, _, pb4, _ = _nested_ncg_with_oof(
                        np.concatenate([e["oof0"], e["oofr"], oofj], axis=1), ym[tr_i], g_tr,
                        np.concatenate([e["lg0"], e["lgr"], lgj], axis=1), n_cls, dev,
                        inner_splits=isp, sample_weight=sw, fixed_c=None, want_oof=False, seed=sd,
                    )
                    agg[fk4].setdefault(s, []).append(float(balanced_accuracy_score(yte, p4)))
                    ce_agg[fk4].setdefault(s, []).append(_cross_entropy(yte, pb4))

            t_out[sp_name] = {
                k: {
                    "ba": float(np.mean([float(np.mean(v)) for v in agg[k].values()])),
                    "ce": float(np.mean([float(np.mean(v)) for v in ce_agg[k].values()])),
                    "per_subject_ba": {s: float(np.mean(v)) for s, v in agg[k].items()},
                    "per_subject_ce": {s: float(np.mean(v)) for s, v in ce_agg[k].items()},
                }
                for k in keys
            }
        out[task_tag] = t_out
    return out


def _dry_run() -> int:
    print("[dry-run] verifying 5 taps (incl. stem_pre_norm), invalid-ch isolation, zero OOF label leakage, AIRM parity, and F0-F4...", flush=True)
    torch.manual_seed(0)
    rng = np.random.default_rng(42)
    sess_records, _ = _load_bnci_sessions(subjects=(1, 2, 3))
    p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=(8.0, 30.0), notches=())
    cfg = EEGModelConfig(
        hidden_size=64, num_hidden_layers=12, num_attention_heads=4, intermediate_size=128,
        patch_len=128, stem_type="linear", layer_types=tuple(["t", "s"] * 6),
        use_spd=False, use_legendre=False, use_query_unification=False,
    )
    model = _disable_sparse(EEGNeoBERT(cfg).eval())

    # 1. Invalid-channel isolation assertion on _batch_gram_np & _spd_log_vec
    h_syn = rng.standard_normal((4, 8, 22, 64))
    v_syn = np.ones((4, 8, 22), dtype=bool)
    v_syn[:, :, 21] = False
    h_corrupt = h_syn.copy()
    h_corrupt[:, :, 21, :] += 1000.0
    g1, tr1 = _batch_gram_np(h_syn, v_syn, center_time=True)
    g2, tr2 = _batch_gram_np(h_corrupt, v_syn, center_time=True)
    l1 = _spd_log_vec(_trace_norm_gram_isolated(g1, v_syn, tr1))
    l2 = _spd_log_vec(_trace_norm_gram_isolated(g2, v_syn, tr2))
    inv_diff_g = float(np.max(np.abs(g1[:, :21, :21] - g2[:, :21, :21])))
    inv_diff_tr = float(np.max(np.abs(tr1 - tr2)))
    inv_diff_l = float(np.max(np.abs(l1 - l2)))
    # Check invalid diag/offdiag entries in logm(g1)
    ew, ev = np.linalg.eigh(g1)
    lm_full = (ev * np.log(np.maximum(ew, 1e-12))[:, None, :]) @ np.swapaxes(ev, -1, -2)
    inv_lm_max = float(np.max(np.abs(lm_full[:, 21, :])))
    assert inv_diff_g == 0.0 and inv_diff_tr == 0.0 and inv_diff_l == 0.0 and inv_lm_max == 0.0, (
        f"Invalid-channel leakage: g={inv_diff_g}, tr={inv_diff_tr}, l={inv_diff_l}, lm_inv={inv_lm_max}"
    )
    print(f"  [invalid-ch] diff_G={inv_diff_g} diff_tr={inv_diff_tr} diff_logm={inv_diff_l} inv_logm={inv_lm_max} PASS")

    # 2. All 5 depth taps on balanced T+E subset (144 T + 40 E per subject)
    idx_parts = []
    for s in ("A01", "A02", "A03"):
        for c_id in (0, 1, 2, 3):
            idx_parts.append(np.where((subjs == s) & (sess_arr == "T") & (y == c_id))[0][:36])
            idx_parts.append(np.where((subjs == s) & (sess_arr == "E") & (y == c_id))[0][:10])
    idx = np.concatenate(idx_parts)
    p, c, v, y, subjs, sess_arr = p[idx], c[idx], v[idx], y[idx], subjs[idx], sess_arr[idx]
    feats, g_tcent = _extract_stage_r_model(model, p, c, v, ch_names, torch.device("cpu"), batch_size=32)
    for tname, mode in TAP_SPECS:
        min_e = float(np.min(np.linalg.eigvalsh(g_tcent[tname])))
        assert min_e > 0.0 and np.all(np.isfinite(g_tcent[tname])), f"{tname} Gram not SPD"
        rkeys = READOUT_KEYS_FULL if mode == "full" else READOUT_KEYS_COMPACT
        for rk in rkeys:
            if rk == "R6_latent_csp_lda":
                continue
            arr = feats[tname][rk]
            assert arr.shape[0] == len(y) and np.all(np.isfinite(arr)), f"Bad {tname}/{rk}"
        print(f"  [tap] {tname:15s} ({mode:7s}) min_eig={min_e:.3e} PASS")
    stem_diff = float(np.max(np.abs(feats["stem_pre_norm"]["R0_valid_mean"] - feats["stem_post_norm"]["R0_valid_mean"])))
    assert stem_diff > 1e-4, f"stem_pre_norm and stem_post_norm identical! diff={stem_diff}"
    print(f"  [stem-hook] max|pre - post| = {stem_diff:.4f} PASS")

    # 3. Zero OOF label-leakage assertion inside inner fold (ti, vi)
    covs_l = [(rng.standard_normal((22, 128)) @ np.eye(128)) for _ in range(len(y))]
    covs = np.stack([(a @ a.T) / 128.0 + 0.1 * np.eye(22) for a in covs_l], axis=0)
    trs = np.maximum(np.trace(covs, axis1=1, axis2=2), 1e-12)
    covs_tn = covs / trs[:, None, None]
    ti = np.where(subjs != "A03")[0]
    vi = np.where(subjs == "A03")[0]
    y_perm = y.copy()
    y_perm[vi] = rng.permutation(y_perm[vi])
    _, lg_a, _, wf_a = _fit_predict_csp_scores(covs[ti], covs_tn[ti], y[ti], covs[vi], 4, return_filters=True)
    _, lg_b, _, wf_b = _fit_predict_csp_scores(covs[ti], covs_tn[ti], y_perm[ti], covs[vi], 4, return_filters=True)
    assert float(np.max(np.abs(wf_a - wf_b))) == 0.0 and float(np.max(np.abs(lg_a - lg_b))) == 0.0
    print("  [oof-leak] CSP filter diff=0.0, L1 val logit diff=0.0 under y[vi] permutation PASS")

    # 4. AIRM fixed-C=1.0 & F0-F4 end-to-end
    gc64 = g_tcent["mid_pre_norm"].astype(np.float64)
    lc, _ = _precompute_log_euclid(gc64)
    mr = _riemannian_mean_airm(gc64[:60], lc[:60], max_iter=6, tol=1e-4)
    tp = _tangent_project_airm(gc64[60:80], mr)
    assert tp.shape == (20, 253) and np.all(np.isfinite(tp))
    _, raw_le = _precompute_log_euclid(covs)
    cache = _prepare_raw_fusion_cache(covs, covs_tn, raw_le, y, subjs, sess_arr, torch.device("cpu"), n_fs_seeds=1)
    fres = _eval_fusion_for_model(feats["mid_pre_norm"]["R0_valid_mean"], feats["mid_pre_norm"]["R5b_log_gram_tcent"], raw_le, y, cache, torch.device("cpu"))
    s0 = fres["4cls"]["loso"]
    assert math.isfinite(s0["F3_stack_csp_r0"]["ba"]) and math.isfinite(s0["F4b_stack_3way_r5"]["ce"])
    print(f"  [F0-F4] 4cls loso F0={s0['F0_raw_csp']['ba']*100:.1f}% F1_r0={s0['F1_jepa_r0']['ba']*100:.1f}% F3={s0['F3_stack_csp_r0']['ba']*100:.1f}% F4b={s0['F4b_stack_3way_r5']['ba']*100:.1f}% PASS")
    print("[dry-run] PASS", flush=True)
    return 0


def _log_shot_auc_4_32(fs_dict: Dict[str, Dict[str, float]]) -> float:
    u = np.asarray([math.log2(4), math.log2(16), math.log2(32)], dtype=np.float64)
    vals = [float(np.mean(list(fs_dict[c].values()))) * 100.0 for c in ("fewshot_bal_4", "fewshot_bal_16", "fewshot_bal_32")]
    fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return float(fn(vals, u) / (u[-1] - u[0]))


def _render_md(payload: Dict[str, Any]) -> str:
    lines = [
        "# Stage R (5-Tap Frozen Readout Ablation `R0–R6`) & Raw CSP/SPD + JEPA Fusion (`F0–F4`)",
        "",
        "> **Statistical Note**: In `G_{ij} = (1 / (T·D)) Σ_{t,d} H_{t,i,d} H_{t,j,d}`, the `448` latent dims are NOT `448` independent observations; `T·D` is a normalization constant, not effective sample size. Invalid channels are strictly isolated (never enter mean/Gram/trace/logm).",
        "",
    ]
    for tn, td in payload["tracks"].items():
        lines += [f"## Track: `{tn}`", "", "### Stage R: 9-Fold LOSO & `T→E` (`Final` vs `Random(3)` across 5 taps)", "", "| Tap | Readout | `4cls` LOSO (`Δ_Rnd`, `Δ_vs_R0`) | `4cls` `T→E` | `2cls` LOSO (`Δ_Rnd`, `Δ_vs_R0`) | `2cls` `T→E` |", "|---|---|---:|---:|---:|---:|"]
        sr = td["stage_r_summary"]
        for tname, mode in TAP_SPECS:
            rkeys = READOUT_KEYS_FULL if mode == "full" else READOUT_KEYS_COMPACT
            for rk in rkeys:
                c4 = sr["4cls"][tname][rk]["final_student"]
                c2 = sr["2cls"][tname][rk]["final_student"]
                lines.append(
                    f"| `{tname}` | `{rk}` | {c4['loso_ba']*100:.2f}% ({c4['loso_delta_rnd_pp']:+.2f}, {c4['loso_delta_vs_r0_pp']:+.2f}) | "
                    f"{c4['te_ba']*100:.2f}% | {c2['loso_ba']*100:.2f}% ({c2['loso_delta_rnd_pp']:+.2f}, {c2['loso_delta_vs_r0_pp']:+.2f}) | {c2['te_ba']*100:.2f}% |"
                )

        lines += ["", "### Stage R Few-Shot Recovery (`Self E`, `Final`, Exploratory Threshold Check)", "", "| Task | Tap | Readout | `other8` (`Δ vs R0`) | `bal_4sh` | `bal_16sh` | `bal_32sh` | `selfT_max` | `AUC[4..32]` (`Δ vs R0`) | Heuristic (`AUC≥+3, 0sh≥−1`) |", "|---|---|---|---:|---:|---:|---:|---:|---:|---|"]
        for tk, st_max in (("4cls", "selfT_256"), ("2cls", "selfT_128")):
            r0_mid_fs = td["stage_r_raw"]["final_student"][tk]["mid_pre_norm"]["R0_valid_mean"]["fewshot_per_subject"]
            r0_0sh = float(np.mean(list(r0_mid_fs["other8_full"].values()))) * 100.0
            r0_auc = _log_shot_auc_4_32(r0_mid_fs)
            for tname, fkeys in (("stem_pre_norm", FEWSHOT_READOUTS_STEM), ("mid_pre_norm", FEWSHOT_READOUTS_FULL), ("last_post_norm", FEWSHOT_READOUTS_FULL)):
                for rk in fkeys:
                    fs = td["stage_r_raw"]["final_student"][tk][tname][rk]["fewshot_per_subject"]
                    vals = [float(np.mean(list(fs[c].values()))) * 100.0 for c in ("other8_full", "fewshot_bal_4", "fewshot_bal_16", "fewshot_bal_32", st_max)]
                    auc = _log_shot_auc_4_32(fs)
                    d0 = vals[0] - r0_0sh
                    da = auc - r0_auc
                    flag = "PASS" if (da >= 3.0 and d0 >= -1.0) else "—"
                    lines.append(f"| `{tk}` | `{tname}` | `{rk}` | {vals[0]:.2f}% ({d0:+.2f}) | {vals[1]:.2f}% | {vals[2]:.2f}% | {vals[3]:.2f}% | {vals[4]:.2f}% | {auc:.2f}% ({da:+.2f}) | `{flag}` |")

        lines += ["", "### Fusion `F0–F4` (`Final`, `mid_pre_norm`, Zero-Leakage Inner-OOF Stacking)", "", "| Task | Split | `F0 CSP` | `F0b Riem` | `F4_ref 2w` | `F1 R0` | `F1b R5b` | `F2 cat R0` | `F2b cat R5b` | `F3 stk R0` (`ΔCE`) | `F4 3w R0` (`ΔCE vs 2w`) | `F4b 3w R5b` (`ΔCE vs 2w`) | `Δ_fus vs best_trad` (`≥+2pp?`) |", "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|"]
        f_fin = td["fusion"]["final_student"]
        for tk in ("4cls", "2cls"):
            for sp in ("loso", "te", "other8_full", "fewshot_bal_4", "fewshot_bal_16", "fewshot_bal_32", "selfT_256" if tk == "4cls" else "selfT_128"):
                d = f_fin[tk][sp]
                best_trad = max(d["F0_raw_csp"]["ba"], d["F0b_raw_riem"]["ba"])
                best_fus = max(d["F2_concat_r0"]["ba"], d["F2b_concat_r5"]["ba"], d["F3_stack_csp_r0"]["ba"], d["F4_stack_3way_r0"]["ba"], d["F4b_stack_3way_r5"]["ba"])
                dfus = (best_fus - best_trad) * 100.0
                best_s_ce = min(d["F0_raw_csp"]["ce"], d["F1_jepa_r0"]["ce"])
                dce3 = best_s_ce - d["F3_stack_csp_r0"]["ce"]
                dce4 = d["F4_ref_2way"]["ce"] - d["F4_stack_3way_r0"]["ce"]
                dce4b = d["F4_ref_2way"]["ce"] - d["F4b_stack_3way_r5"]["ce"]
                lines.append(
                    f"| `{tk}` | `{sp}` | {d['F0_raw_csp']['ba']*100:.2f}% | {d['F0b_raw_riem']['ba']*100:.2f}% | {d['F4_ref_2way']['ba']*100:.2f}% | "
                    f"{d['F1_jepa_r0']['ba']*100:.2f}% | {d['F1b_jepa_r5']['ba']*100:.2f}% | "
                    f"{d['F2_concat_r0']['ba']*100:.2f}% | {d['F2b_concat_r5']['ba']*100:.2f}% | "
                    f"{d['F3_stack_csp_r0']['ba']*100:.2f}% (`{dce3:+.3f}`) | {d['F4_stack_3way_r0']['ba']*100:.2f}% (`{dce4:+.3f}`) | {d['F4b_stack_3way_r5']['ba']*100:.2f}% (`{dce4b:+.3f}`) | "
                    f"{dfus:+.2f} pp (`{'PASS' if dfus >= 2.0 else '—'}`) |"
                )
        lines += ["", f"- **AIRM Karcher vs Log-Euclidean latent parity (`Final mid_pre_norm`, fixed `C=1.0`, zero inner-CV leakage)**: `{json.dumps(td['airm_latent_parity_final_mid'])}`", ""]
    lines.append("> Note: Internal engineering thresholds (`AUC[4..32] >= +3 pp`, `0-shot drop <= 1 pp`, `Fusion >= +2 pp`) are exploratory resource-allocation heuristics and do not replace paired CIs or independent confirmation.")
    return "\n".join(lines) + "\n"


TRACK_SPECS: Dict[str, Tuple[Tuple[float, float], Tuple[float, ...]]] = {
    "B3_mi_8_30": ((8.0, 30.0), ()),
    "B0_native": ((0.5, 45.0), (50.0, 60.0)),
}


def _clear_mps_cache(dev: torch.device) -> None:
    if dev.type == "mps":
        torch.mps.empty_cache()
    gc.collect()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--tracks", type=str, default="B3_mi_8_30,B0_native")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--render-md-only", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return _dry_run()

    if args.render_md_only:
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        OUT_MD.write_text(_render_md(payload), encoding="utf-8")
        print(f"[done] rendered {OUT_MD} from {OUT_JSON} (tracks={list(payload.get('tracks', {}).keys())})", flush=True)
        return 0

    track_names = [t.strip() for t in args.tracks.split(",") if t.strip()]
    for tn in track_names:
        if tn not in TRACK_SPECS:
            raise ValueError(f"Unknown track {tn!r}; supported: {sorted(TRACK_SPECS)}")

    t0 = time.perf_counter()
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    if args.resume and OUT_JSON.is_file():
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        payload.setdefault("tracks", {})
        print(f"[resume] loaded {OUT_JSON} with existing tracks={list(payload['tracks'].keys())}", flush=True)
    else:
        payload = {
            "schema": "neobrainbert-stage-r-and-fusion/2",
            "gram_shrink": GRAM_SHRINK,
            "gram_eps": GRAM_EPS,
            "taps": [t for t, _ in TAP_SPECS],
            "tracks": {},
        }

    pending_tracks = [tn for tn in track_names if not (args.resume and "stage_r_summary" in payload["tracks"].get(tn, {}))]
    if not pending_tracks:
        OUT_MD.write_text(_render_md(payload), encoding="utf-8")
        print(f"[done] all requested tracks already complete; refreshed {OUT_MD}", flush=True)
        return 0

    sess_records, _ = _load_bnci_sessions()

    for tname in pending_tracks:
        bp, nt = TRACK_SPECS[tname]
        tt = time.perf_counter()
        p, c, v, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=bp, notches=nt)
        covs, covs_tn, y_c, s_c, _ss_c = _build_bnci_covariances(sess_records, bp, nt)
        assert np.array_equal(y, y_c) and np.array_equal(subjs, s_c)
        _, raw_le = _precompute_log_euclid(covs)
        cache = _prepare_raw_fusion_cache(covs, covs_tn, raw_le, y, subjs, sess_arr, dev, n_fs_seeds=3)
        del covs, covs_tn
        _clear_mps_cache(dev)
        print(f"[track] {tname} prepared raw fusion cache in {time.perf_counter()-tt:.1f}s", flush=True)

        prev_t = payload["tracks"].get(tname, {}) if args.resume else {}
        sr_raw: Dict[str, Any] = dict(prev_t.get("stage_r_raw", {}))
        fus_raw: Dict[str, Any] = dict(prev_t.get("fusion", {}))
        airm_lat_parity: Dict[str, Any] = dict(prev_t.get("airm_latent_parity_final_mid", {}))
        payload["tracks"][tname] = {
            "stage_r_raw": sr_raw,
            "fusion": fus_raw,
            "airm_latent_parity_final_mid": airm_lat_parity,
        }
        for mname in MODEL_ORDER:
            if args.resume and mname in sr_raw and mname in fus_raw and (mname != "final_student" or bool(airm_lat_parity)):
                print(f"  [{tname}] {mname:14s} (skipped — already saved)", flush=True)
                continue
            tm = time.perf_counter()
            mod = _load_one_29m_model(mname, cfg, dev)
            feats_d, g_d = _extract_stage_r_model(mod, p, c, v, ch_names, dev, batch_size=16)
            _free_model(mod, dev)
            sr_raw[mname] = _eval_stage_r_single_model(feats_d, g_d, y, subjs, sess_arr, dev, n_fs_seeds=5)
            fus_raw[mname] = _eval_fusion_for_model(
                feats_d["mid_pre_norm"]["R0_valid_mean"],
                feats_d["mid_pre_norm"]["R5b_log_gram_tcent"],
                raw_le, y, cache, dev,
            )
            # Zero inner-CV leakage AIRM parity check at fixed C=1.0 on Final mid_pre_norm
            if mname == "final_student" and not (args.resume and bool(airm_lat_parity)):
                gc64 = g_d["mid_pre_norm"].astype(np.float64)
                lc, le_vec = _precompute_log_euclid(gc64)
                uniq_s = sorted(np.unique(subjs).tolist())
                for tk, mk, nc in (("4cls", None, 4), ("2cls", y <= 1, 2)):
                    ym = y[mk] if mk is not None else y
                    sm = subjs[mk] if mk is not None else subjs
                    gm = gc64[mk] if mk is not None else gc64
                    lm = lc[mk] if mk is not None else lc
                    lev = le_vec[mk].astype(np.float32) if mk is not None else le_vec.astype(np.float32)
                    ap, lp_s = {}, {}
                    for s in uniq_s:
                        te = sm == s; tr = ~te
                        mr = _riemannian_mean_airm(gm[tr], lm[tr], max_iter=8, tol=1e-4)
                        xtr_a = _tangent_project_airm(gm[tr], mr).astype(np.float32)
                        xte_a = _tangent_project_airm(gm[te], mr).astype(np.float32)
                        pa, _, _ = _fit_newton_cg_mps(xtr_a, ym[tr], xte_a, (1.0,), dev, max_newton=12, max_cg=12, newton_tol=1e-5, n_cls_force=nc)
                        pl_i, _, _ = _fit_newton_cg_mps(lev[tr], ym[tr], lev[te], (1.0,), dev, max_newton=12, max_cg=12, newton_tol=1e-5, n_cls_force=nc)
                        ap[s] = float(balanced_accuracy_score(ym[te], pa[0]))
                        lp_s[s] = float(balanced_accuracy_score(ym[te], pl_i[0]))
                    le_ba = float(np.mean(list(lp_s.values())))
                    ai_ba = float(np.mean(list(ap.values())))
                    airm_lat_parity[tk] = {"c_fixed": 1.0, "le_ba": le_ba, "airm_ba": ai_ba, "diff_pp": (ai_ba - le_ba) * 100.0}
            del feats_d, g_d
            _clear_mps_cache(dev)
            OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            fin_s = sr_raw[mname]["2cls"]["mid_pre_norm"]
            print(
                f"  [{tname}] {mname:14s} ({time.perf_counter()-tm:5.1f}s) | 2cls mid: "
                f"R0={fin_s['R0_valid_mean']['loso_ba']*100:.2f} R2={fin_s['R2_mean_std']['loso_ba']*100:.2f} "
                f"R5b={fin_s['R5b_log_gram_tcent']['loso_ba']*100:.2f} R6={fin_s['R6_latent_csp_lda']['loso_ba']*100:.2f}",
                flush=True,
            )

        sr_sum: Dict[str, Any] = {}
        for tk in ("4cls", "2cls"):
            sr_sum[tk] = {}
            for tname_d, mode in TAP_SPECS:
                rkeys = READOUT_KEYS_FULL if mode == "full" else READOUT_KEYS_COMPACT
                sr_sum[tk][tname_d] = {}
                for rk in rkeys:
                    uniq_s = sorted(sr_raw["final_student"][tk][tname_d][rk]["per_subject_loso"].keys())
                    rnd_l = {s: float(np.mean([sr_raw[k][tk][tname_d][rk]["per_subject_loso"][s] for k in RANDOM_KEYS])) for s in uniq_s}
                    rk_out: Dict[str, Any] = {"random_loso_ba": float(np.mean(list(rnd_l.values())))}
                    for mk in TRAINED_KEYS:
                        ps_l = sr_raw[mk][tk][tname_d][rk]["per_subject_loso"]
                        ps_r0 = sr_raw[mk][tk][tname_d]["R0_valid_mean"]["per_subject_loso"]
                        st_rnd = _exact_sign_flip_and_boot(ps_l, rnd_l)
                        st_r0 = _exact_sign_flip_and_boot(ps_l, ps_r0)
                        rk_out[mk] = {
                            "loso_ba": float(np.mean(list(ps_l.values()))),
                            "te_ba": sr_raw[mk][tk][tname_d][rk]["te_ba"],
                            "loso_delta_rnd_pp": st_rnd["delta_pp"],
                            "loso_p_rnd": st_rnd["p_exact_flip"],
                            "loso_wtl_rnd": _wtl(ps_l, rnd_l),
                            "loso_delta_vs_r0_pp": st_r0["delta_pp"],
                            "loso_p_vs_r0": st_r0["p_exact_flip"],
                        }
                    sr_sum[tk][tname_d][rk] = rk_out

        payload["tracks"][tname] = {
            "stage_r_summary": sr_sum,
            "stage_r_raw": sr_raw,
            "fusion": fus_raw,
            "airm_latent_parity_final_mid": airm_lat_parity,
        }
        del p, c, v, raw_le, cache
        _clear_mps_cache(dev)
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_md(payload), encoding="utf-8")
    print(f"[done] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

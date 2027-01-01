#!/usr/bin/env python3
"""Stage A Subject Adaptation: Strict Regime U (U0/U1/U2 + Quarantined U3) & Regime L.

Pre-launch acceptance guarantees (verified by CPU --dry-run assertions):
  - Regime U (Unlabeled Calibration Spatial Alignment — ZERO cross-subject BNCI ref!):
      U0_strict_zero_cal  : strict_zero_cal=True  (no target stats at all)
      U1_cal_runs_T       : strict_zero_cal=False (target Self T EOG cal runs trial==0):
                            whiten, scale (external EEGMMIDB-22ch RMS), align_extref
      U2_mi_trials_T      : strict_zero_cal=False (target Self T unlabeled MI trials):
                            whiten, scale, align_extref
      U3_transductive_E   : transductive=True (Self E stats; QUARANTINED research upper bound!)
  - CAR rank deficiency (rank=21 < 22) handled via shrinkage lambda=0.05 (cond < 1e4).
  - Regime L (Labeled Few-Shot Adaptation — matched 3-seed Random control!):
      Evaluates random_42, random_43, random_44, c5, final_student with IDENTICAL adapters:
        A0_frozen_linear, A1_subj_affine_ln, A2_input_ch_adapter, A2_readout_lowrank_r8
      Enforces <= 1% of 29M (<= 292,000 trainable params) on EVERY adapter!
      Reports interaction I_adapt = (BA_{PT+adapt} - BA_{PT}) - (BA_{Rnd3+adapt} - BA_{Rnd3})
      with paired bootstrap CI95, exact 2^9=512 sign-flip p, and W/T/L.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from scipy.io import loadmat
from scipy.signal import iirnotch, sosfiltfilt, tf2sos
from sklearn.metrics import balanced_accuracy_score
from torch import nn
from torch.nn import functional as F

from neobert.eeg.benchmark import make_random_init_reference
from neobert.eeg.eval_suite.datasets.bnci2014_001 import BNCI2014_001_CHANNELS
from neobert.eeg.model import EEGModelConfig, EEGNeoBERT
from neobert.eeg.neuroatlas_adapter import _pool_state, load_l1_trunk
from neobert.eeg.preprocess import resample_poly_signal
from neobert.eeg.probe import ConstrainedLinear
from scripts.ablation_5m.audit_stage3_v1_v2 import PROTO_DIR, _disable_sparse, _load_c5_model, _load_configs, _to_patches
from scripts.ablation_5m.eval_bnci2014_001_matrix import (
    BNCI_DIR,
    BUNDLE_DIR,
    RANDOM_KEYS,
    TRAINED_KEYS,
    _bp_sos,
    _build_bnci_track_inputs,
    _exact_sign_flip_and_boot,
    _load_bnci_sessions,
    _make_coords,
)
from scripts.ablation_5m.eval_bnci_baselines_and_efficiency import _spd_expm, _spd_powm
from scripts.ablation_5m.eval_bnci_eog_and_fewshot import (
    _fit_newton_cg_mps,
    _free_model,
    _load_one_29m_model,
    _stratified_budget_idx,
    _wtl,
)
from scripts.ablation_5m.eval_stage_r_readouts_and_fusion import _batch_gram_np, _spd_log_vec
from scripts.run_eegmmidb_ablation import _eegbci_run_path, _read_and_standardize_raw

OUT_JSON = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "stage_a_subject_adaptation.json"
OUT_MD = REPO_ROOT / "evaluation" / "alignment_v2_1" / "reports" / "STAGE_A_SUBJECT_ADAPTATION.md"
ALIGN_SHRINK = 0.05
MAX_ADAPTER_PARAMS = 292_000  # <= 1% of 29M backbone
STAGE_A_MODELS = ("random_42", "random_43", "random_44", "c5", "final_student")


# ---------------------------------------------------------------------------
# Regime U: CAR-rank-safe covariance shrinkage & external EEGMMIDB-22ch ref
# ---------------------------------------------------------------------------
def _shrink_cov_check(cov: np.ndarray, lam: float = ALIGN_SHRINK) -> Tuple[np.ndarray, Dict[str, float]]:
    c = 0.5 * (cov.astype(np.float64) + cov.astype(np.float64).T)
    ev_raw = np.linalg.eigvalsh(c)
    cond_raw = float(ev_raw[-1] / max(ev_raw[0], 1e-18))
    mu = max(float(np.trace(c)) / float(c.shape[0]), 1e-12)
    cs = (1.0 - lam) * c + lam * mu * np.eye(c.shape[0], dtype=np.float64)
    cs = 0.5 * (cs + cs.T)
    ev_sh = np.linalg.eigvalsh(cs)
    cond_sh = float(ev_sh[-1] / max(ev_sh[0], 1e-18))
    return cs, {
        "min_eig_raw": float(ev_raw[0]),
        "cond_raw": cond_raw,
        "min_eig_shrunk": float(ev_sh[0]),
        "cond_shrunk": cond_sh,
    }


def _cont_filter_car(eeg: np.ndarray, fs: float, bandpass: Tuple[float, float], notches: Tuple[float, ...]) -> np.ndarray:
    x = eeg.astype(np.float64)
    for nf in notches:
        if 0.0 < nf < 0.5 * fs:
            bn, an = iirnotch(nf, Q=30.0, fs=fs)
            x = sosfiltfilt(tf2sos(bn, an), x, axis=-1)
    x = _bp_sos(x, fs, bandpass[0], bandpass[1]).astype(np.float64)
    return x - x.mean(axis=0, keepdims=True)


def _compute_external_eegmmidb_ref(
    bandpass: Tuple[float, float],
    notches: Tuple[float, ...],
    max_runs: int = 0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Compute strictly external 22ch covariance & per-channel RMS from EEGMMIDB (zero BNCI leak)."""
    rows_v1 = json.loads((PROTO_DIR / "splits" / "p0_1_rows.json").read_text(encoding="utf-8"))
    raw_dir = PROTO_DIR / "data" / "eegmmidb_raw"
    sr_pairs = sorted({(int(r["subject"]), int(r["run"])) for r in rows_v1})
    if max_runs > 0:
        sr_pairs = sr_pairs[:max_runs]
    sample_raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, sr_pairs[0][0], sr_pairs[0][1])))
    norm_map = {n.rstrip(".").upper(): i for i, n in enumerate(sample_raw.ch_names)}
    keep_idx = [norm_map[ch.rstrip(".").upper()] for ch in BNCI2014_001_CHANNELS]

    log_covs, rms_list = [], []
    for subj, run in sr_pairs:
        raw = _read_and_standardize_raw(str(_eegbci_run_path(raw_dir, subj, run)))
        fs = float(raw.info["sfreq"])
        duv = (raw.get_data() * 1e6).astype(np.float64)[keep_idx]
        xf = _cont_filter_car(duv, fs, bandpass, notches)
        xf = xf - xf.mean(axis=1, keepdims=True)
        c_raw = (xf @ xf.T) / max(1, xf.shape[1] - 1)
        c_sh, _ = _shrink_cov_check(c_raw)
        ew, ev = np.linalg.eigh(c_sh)
        ew = np.maximum(ew, 1e-12)
        log_covs.append((ev * np.log(ew)[None, :]) @ ev.T)
        rms_list.append(np.sqrt(np.maximum(np.diag(c_sh), 1e-12)))
    c_ext = _spd_expm(np.mean(log_covs, axis=0))
    c_ext, st = _shrink_cov_check(c_ext, lam=0.0)
    rms_ext = np.mean(rms_list, axis=0).astype(np.float64)
    st["n_ext_runs"] = len(sr_pairs)
    return c_ext, rms_ext, st


def _estimate_session_covs(
    sess_records,
    bandpass: Tuple[float, float],
    notches: Tuple[float, ...],
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, Any]]:
    """Compute shrunk covariances strictly per session:
       - cov_t_cal[sid] : Self T unlabeled EOG cal runs (trial.size==0) ONLY
       - cov_t_mi[sid]  : Self T unlabeled MI trials ONLY
       - cov_e_mi[sid]  : Self E unlabeled MI trials (ONLY for quarantined U3!)
    """
    cov_t_cal: Dict[str, np.ndarray] = {}
    cov_t_mi: Dict[str, np.ndarray] = {}
    cov_e_mi: Dict[str, np.ndarray] = {}
    stats: Dict[str, Any] = {}

    for sid, sess, _b_eog, mi_runs in sess_records:
        mi_segs = []
        for fs, eeg, _eog, trials, ys in mi_runs:
            xf = _cont_filter_car(eeg, fs, bandpass, notches)
            off = int(round(2.0 * fs))
            ep_n = int(round(4.0 * fs))
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + off
                if onset < 0 or onset + ep_n > xf.shape[1] or (int(y_r) - 1) not in (0, 1, 2, 3):
                    continue
                seg = xf[:, onset : onset + ep_n]
                seg = seg - seg.mean(axis=1, keepdims=True)
                mi_segs.append(seg)
        x_mi = np.concatenate(mi_segs, axis=1)
        c_mi_sh, st_mi = _shrink_cov_check((x_mi @ x_mi.T) / max(1, x_mi.shape[1] - 1))

        if sess == "E":
            cov_e_mi[sid] = c_mi_sh
            stats.setdefault(sid, {})["mi_trials_E_transductive"] = st_mi
        else:
            cov_t_mi[sid] = c_mi_sh
            fpath = BNCI_DIR / f"{sid}T.mat"
            raw = loadmat(str(fpath), struct_as_record=False, squeeze_me=True)["data"]
            runs = list(raw) if isinstance(raw, np.ndarray) else [raw]
            cal_segs = []
            for run in runs:
                x_full = np.asarray(run.X, dtype=np.float32)
                trials = np.atleast_1d(np.asarray(run.trial, dtype=np.int64))
                if x_full.ndim == 2 and x_full.shape[1] >= 25 and trials.size == 0:
                    fs_r = float(np.asarray(run.fs).item())
                    eeg_r = x_full[:, :22].T
                    ok = np.all(np.isfinite(eeg_r), axis=0)
                    if int(ok.sum()) >= 500:
                        xc = _cont_filter_car(eeg_r[:, ok], fs_r, bandpass, notches)
                        cal_segs.append(xc - xc.mean(axis=1, keepdims=True))
            x_cal = np.concatenate(cal_segs, axis=1)
            c_cal_sh, st_cal = _shrink_cov_check((x_cal @ x_cal.T) / max(1, x_cal.shape[1] - 1))
            cov_t_cal[sid] = c_cal_sh
            stats.setdefault(sid, {})["cal_runs_T"] = st_cal
            stats.setdefault(sid, {})["mi_trials_T"] = st_mi
    return cov_t_cal, cov_t_mi, cov_e_mi, stats


def _build_aligned_bnci_patches(
    sess_records,
    bandpass: Tuple[float, float],
    notches: Tuple[float, ...],
    align_by_subj: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    ch_names = list(BNCI2014_001_CHANNELS)
    patches_l, valid_l, y_l, s_l, ss_l = [], [], [], [], []
    for sid, sess, _b_eog, mi_runs in sess_records:
        m_mat = align_by_subj[sid].astype(np.float64)
        for fs, eeg, _eog, trials, ys in mi_runs:
            xf = _cont_filter_car(eeg, fs, bandpass, notches)
            xa = (m_mat @ xf).astype(np.float32)
            x_rs = resample_poly_signal(xa, fs, 256.0)
            med = np.median(x_rs, axis=1, keepdims=True).astype(np.float32)
            q75, q25 = np.percentile(x_rs, [75.0, 25.0], axis=1, keepdims=True)
            iqr = np.maximum((q75 - q25).astype(np.float32), 1e-3)
            xn = np.clip((x_rs - med) / iqr, -10.0, 10.0).astype(np.float32)
            ratio = 256.0 / fs
            off = int(round(2.0 * fs))
            ep_n = int(round(4.0 * fs))
            for tr_s, y_r in zip(trials.tolist(), ys.tolist()):
                onset = (int(tr_s) - 1) + off
                if onset < 0 or onset + ep_n > eeg.shape[1] or (int(y_r) - 1) not in (0, 1, 2, 3):
                    continue
                s0 = int(round(onset * ratio))
                ep = xn[:, s0 : s0 + 1024]
                if ep.shape[1] < 1024:
                    ep = np.pad(ep, ((0, 0), (0, 1024 - ep.shape[1])))
                patches_l.append(_to_patches(ep, 1024, 128))
                valid_l.append(np.ones((8, 22), dtype=bool))
                y_l.append(int(y_r) - 1)
                s_l.append(sid)
                ss_l.append(sess)
    return (
        np.stack(patches_l, axis=0).astype(np.float32),
        _make_coords(ch_names, len(patches_l), 8),
        np.stack(valid_l, axis=0).astype(bool),
        np.asarray(y_l, dtype=np.int64),
        np.asarray(s_l),
        np.asarray(ss_l),
        ch_names,
    )


def _extract_r0_r5b(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    ch_names: Sequence[str],
    dev: torch.device,
    batch_size: int = 16,
) -> Tuple[np.ndarray, np.ndarray]:
    n, t_n, c_n, _ = patches.shape
    h_dim = int(model.config.hidden_size)
    r0 = np.empty((n, h_dim), dtype=np.float32)
    r5b = np.empty((n, 253), dtype=np.float32)
    with torch.inference_mode():
        for st_i in range(0, n, batch_size):
            en_i = min(n, st_i + batch_size)
            bp = torch.from_numpy(patches[st_i:en_i]).to(dev)
            bc = torch.from_numpy(coords[st_i:en_i]).to(dev)
            bv = torch.from_numpy(valid[st_i:en_i]).to(dev)
            bs, tn, cn, pl = bp.shape
            st = model(bp.reshape(bs, tn * cn, pl), bc.reshape(bs, tn * cn, 4), mask=None, valid=bv.reshape(bs, tn * cn), grid=(tn, cn))
            h5 = st[5].float()
            r0[st_i:en_i] = _pool_state(h5, bv, tn, cn, "valid_mean", ch_names).cpu().numpy()
            g_cnt, _ = _batch_gram_np(h5.reshape(bs, tn, cn, h_dim).cpu().numpy(), valid[st_i:en_i], center_time=True)
            r5b[st_i:en_i] = _spd_log_vec(g_cnt)
            del st
    return r0, r5b


# ---------------------------------------------------------------------------
# Regime L: Budget-compliant adapters (<= 292k params = <= 1% of 29M)
# ---------------------------------------------------------------------------
class SubjectAffineLNHead(nn.Module):
    """A1: Identity-initialized residual affine over LayerNorm(h_mid) + linear head."""

    def __init__(self, hidden_size: int, num_classes: int):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, 1, hidden_size))
        self.beta = nn.Parameter(torch.zeros(1, 1, hidden_size))
        self.head = nn.Linear(hidden_size, num_classes)

    def pool(self, tokens: torch.Tensor, valid_flat: torch.Tensor) -> torch.Tensor:
        h_ln = F.layer_norm(tokens, (tokens.shape[-1],))
        h_mod = tokens + (self.gamma - 1.0) * h_ln + self.beta
        w = valid_flat.to(h_mod.dtype).unsqueeze(-1)
        return (h_mod * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)

    def forward(self, tokens: torch.Tensor, valid_flat: torch.Tensor) -> torch.Tensor:
        return self.head(self.pool(tokens, valid_flat))


class InputChannelAdapter(nn.Module):
    """A2_input: Zero-init residual CxC spatial adapter (step-0 max_abs == 0.0!)."""

    def __init__(self, num_channels: int = 22, init_alpha: float = 0.1):
        super().__init__()
        self.w_ch = nn.Parameter(torch.zeros(num_channels, num_channels))
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        return patches + self.alpha * torch.einsum("ij,btjp->btip", self.w_ch, patches)


class LowRankAttentiveProbe(nn.Module):
    """A2_readout_r8: Low-rank cross-attention pooling probe (<= 1% of 29M!)."""

    def __init__(
        self,
        hidden_size: int,
        num_classes: int,
        d_attn: int = 128,
        num_queries: int = 4,
        num_heads: int = 4,
        hidden: int = 64,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.d_attn = int(d_attn)
        self.num_queries = int(num_queries)
        self.num_heads = int(num_heads)
        self.head_dim = self.d_attn // self.num_heads
        self.in_proj = nn.Linear(hidden_size, self.d_attn, bias=False)
        self.norm = nn.LayerNorm(self.d_attn)
        self.queries = nn.Parameter(torch.randn(1, self.num_queries, self.d_attn) * 0.02)
        self.q_proj = nn.Linear(self.d_attn, self.d_attn, bias=False)
        self.kv_proj = nn.Linear(self.d_attn, 2 * self.d_attn, bias=False)
        self.out_proj = nn.Linear(self.d_attn, self.d_attn, bias=False)
        self.fc1 = ConstrainedLinear(self.num_queries * self.d_attn, hidden, max_norm=1.0)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = ConstrainedLinear(hidden, num_classes, max_norm=0.25)

    def forward(self, x: torch.Tensor, valid: Optional[torch.Tensor] = None) -> torch.Tensor:
        bs, tok, _ = x.shape
        h = self.norm(self.in_proj(x))
        q = self.q_proj(self.queries.expand(bs, -1, -1)).reshape(bs, self.num_queries, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv_proj(h).reshape(bs, tok, 2, self.num_heads, self.head_dim)
        k, v = kv.permute(2, 0, 3, 1, 4).unbind(dim=0)
        attn_mask = None
        if valid is not None:
            safe = valid.bool() | ~valid.bool().any(dim=-1, keepdim=True)
            attn_mask = safe[:, None, None, :]
        pooled = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        pooled = self.out_proj(pooled.transpose(1, 2).reshape(bs, self.num_queries, self.d_attn)).reshape(bs, -1)
        return self.fc2(self.dropout(F.gelu(self.fc1(pooled))))

    @torch.no_grad()
    def constrain(self) -> None:
        self.fc1.constrain()
        self.fc2.constrain()


def _extract_mid_tokens_batched(
    model: torch.nn.Module,
    patches: np.ndarray,
    coords: np.ndarray,
    valid: np.ndarray,
    dev: torch.device,
    idx: np.ndarray,
    batch_size: int = 32,
) -> Tuple[torch.Tensor, torch.Tensor]:
    toks, vals = [], []
    with torch.inference_mode():
        for st_i in range(0, len(idx), batch_size):
            sl = idx[st_i : st_i + batch_size]
            bp = torch.from_numpy(patches[sl]).to(dev)
            bc = torch.from_numpy(coords[sl]).to(dev)
            bv = torch.from_numpy(valid[sl]).to(dev)
            bs, tn, cn, pl = bp.shape
            st = model(bp.reshape(bs, tn * cn, pl), bc.reshape(bs, tn * cn, 4), mask=None, valid=bv.reshape(bs, tn * cn), grid=(tn, cn))
            toks.append(st[5].float().cpu())
            vals.append(bv.reshape(bs, tn * cn).cpu())
            del st
    return torch.cat(toks, dim=0), torch.cat(vals, dim=0)


def _train_a1_affine(
    tok_tr: torch.Tensor, val_tr: torch.Tensor, y_tr: np.ndarray,
    tok_te: torch.Tensor, val_te: torch.Tensor, n_cls: int,
    dev: torch.device, *, sample_weight: Optional[np.ndarray] = None,
    epochs: int = 35, lr: float = 5e-3, wd: float = 1e-2, seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    head = SubjectAffineLNHead(tok_tr.shape[-1], n_cls).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yt = torch.from_numpy(y_tr).long().to(dev)
    sw = None if sample_weight is None else torch.from_numpy(sample_weight.astype(np.float32)).to(dev)
    bs = min(128, len(y_tr))
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(len(y_tr), generator=rng)
        for st_i in range(0, len(y_tr), bs):
            sl = perm[st_i : st_i + bs]
            lv = F.cross_entropy(head(tok_tr[sl].to(dev), val_tr[sl].to(dev)), yt[sl], reduction="none")
            loss = lv.mean() if sw is None else (lv * sw[sl]).sum() / sw[sl].sum().clamp_min(1e-8)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    head.eval()
    with torch.inference_mode():
        return torch.cat([head(tok_te[i : i + 128].to(dev), val_te[i : i + 128].to(dev)).argmax(-1).cpu() for i in range(0, tok_te.shape[0], 128)]).numpy()


def _train_a2_r8(
    tok_tr: torch.Tensor, val_tr: torch.Tensor, y_tr: np.ndarray,
    tok_te: torch.Tensor, val_te: torch.Tensor, n_cls: int,
    dev: torch.device, *, sample_weight: Optional[np.ndarray] = None,
    epochs: int = 25, lr: float = 2e-3, wd: float = 1e-2, seed: int = 42,
) -> np.ndarray:
    torch.manual_seed(seed)
    probe = LowRankAttentiveProbe(tok_tr.shape[-1], n_cls).to(dev)
    opt = torch.optim.AdamW(probe.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yt = torch.from_numpy(y_tr).long().to(dev)
    sw = None if sample_weight is None else torch.from_numpy(sample_weight.astype(np.float32)).to(dev)
    bs = min(128, len(y_tr))
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        probe.train()
        perm = torch.randperm(len(y_tr), generator=rng)
        for st_i in range(0, len(y_tr), bs):
            sl = perm[st_i : st_i + bs]
            lv = F.cross_entropy(probe(tok_tr[sl].to(dev), val_tr[sl].to(dev)), yt[sl], reduction="none")
            loss = lv.mean() if sw is None else (lv * sw[sl]).sum() / sw[sl].sum().clamp_min(1e-8)
            opt.zero_grad(); loss.backward(); opt.step(); probe.constrain()
        sched.step()
    probe.eval()
    with torch.inference_mode():
        return torch.cat([probe(tok_te[i : i + 128].to(dev), val_te[i : i + 128].to(dev)).argmax(-1).cpu() for i in range(0, tok_te.shape[0], 128)]).numpy()


def _fit_raw_head_anchor(x_tr: np.ndarray, y_tr: np.ndarray, n_cls: int, dev: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fit L2 linear classifier on standardized x_tr and convert exactly back to raw scale."""
    mu = x_tr.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.where(x_tr.std(axis=0, keepdims=True) < 1e-8, 1.0, x_tr.std(axis=0, keepdims=True)).astype(np.float32)
    xs = ((x_tr - mu) / sd).astype(np.float32)
    xt = torch.from_numpy(xs).to(dev)
    head_s = nn.Linear(x_tr.shape[1], n_cls).to(dev)
    opt = torch.optim.LBFGS(head_s.parameters(), lr=0.5, max_iter=40)
    yt = torch.from_numpy(y_tr).long().to(dev)

    def _closure():
        opt.zero_grad()
        loss = F.cross_entropy(head_s(xt), yt) + 0.5 / float(len(y_tr)) * head_s.weight.pow(2).sum()
        loss.backward()
        return loss

    opt.step(_closure)
    w_std = head_s.weight.detach().cpu().numpy()
    b_std = head_s.bias.detach().cpu().numpy()
    w_raw = w_std / sd
    b_raw = b_std - (w_raw @ mu.T).ravel()
    return torch.from_numpy(w_raw.astype(np.float32)), torch.from_numpy(b_raw.astype(np.float32))


def _train_a2_input_adapter(
    trunk: torch.nn.Module,
    p_tr: np.ndarray, c_tr: np.ndarray, v_tr: np.ndarray, y_tr: np.ndarray,
    p_te: np.ndarray, c_te: np.ndarray, v_te: np.ndarray, n_cls: int,
    dev: torch.device, *, init_wb: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    epochs: int = 10, lr: float = 5e-3, bs: int = 16, anchor_l2: float = 0.01, seed: int = 42,
) -> np.ndarray:
    """Frozen trunk + zero-init residual 22x22 channel adapter (optionally anchored to other8 head)."""
    for pr in trunk.parameters():
        pr.requires_grad_(False)
    trunk.eval()
    torch.manual_seed(seed)
    adapter = InputChannelAdapter(p_tr.shape[2], init_alpha=0.1).to(dev)
    head = nn.Linear(int(trunk.config.hidden_size), n_cls).to(dev)
    w0 = b0 = None
    if init_wb is not None:
        w0 = init_wb[0].to(dev)
        b0 = init_wb[1].to(dev)
        head.weight.data.copy_(w0)
        head.bias.data.copy_(b0)
    opt = torch.optim.AdamW(list(adapter.parameters()) + list(head.parameters()), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    yt = torch.from_numpy(y_tr).long().to(dev)
    rng = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        adapter.train(); head.train()
        perm = torch.randperm(len(y_tr), generator=rng)
        for st_i in range(0, len(y_tr), bs):
            sl = perm[st_i : st_i + bs]
            bp = adapter(torch.from_numpy(p_tr[sl.numpy()]).to(dev))
            bc = torch.from_numpy(c_tr[sl.numpy()]).to(dev)
            bv = torch.from_numpy(v_tr[sl.numpy()]).to(dev)
            b, tn, cn, pl = bp.shape
            st = trunk(bp.reshape(b, tn * cn, pl), bc.reshape(b, tn * cn, 4), mask=None, valid=bv.reshape(b, tn * cn), grid=(tn, cn))
            vf = bv.reshape(b, tn * cn).float().unsqueeze(-1)
            pooled = (st[5].float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
            loss = F.cross_entropy(head(pooled), yt[sl])
            if w0 is not None and b0 is not None:
                loss = loss + anchor_l2 * ((head.weight - w0).pow(2).sum() + (head.bias - b0).pow(2).sum())
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    adapter.eval(); head.eval()
    preds = []
    with torch.inference_mode():
        for st_i in range(0, len(p_te), bs):
            bp = adapter(torch.from_numpy(p_te[st_i : st_i + bs]).to(dev))
            bc = torch.from_numpy(c_te[st_i : st_i + bs]).to(dev)
            bv = torch.from_numpy(v_te[st_i : st_i + bs]).to(dev)
            b, tn, cn, pl = bp.shape
            st = trunk(bp.reshape(b, tn * cn, pl), bc.reshape(b, tn * cn, 4), mask=None, valid=bv.reshape(b, tn * cn), grid=(tn, cn))
            vf = bv.reshape(b, tn * cn).float().unsqueeze(-1)
            pooled = (st[5].float() * vf).sum(dim=1) / vf.sum(dim=1).clamp_min(1.0)
            preds.append(head(pooled).argmax(dim=-1).cpu().numpy())
    return np.concatenate(preds, axis=0)


def _compute_i_adapt(
    pt_adapt: Dict[str, float], pt_a0: Dict[str, float],
    rnd_adapt: Dict[str, float], rnd_a0: Dict[str, float],
) -> Dict[str, Any]:
    """I_adapt = (BA_{PT+adapt} - BA_{PT}) - (BA_{Rnd3+adapt} - BA_{Rnd3})."""
    subjs = sorted(pt_adapt.keys())
    pt_gain = {s: pt_adapt[s] - pt_a0[s] for s in subjs}
    rnd_gain = {s: rnd_adapt[s] - rnd_a0[s] for s in subjs}
    st = _exact_sign_flip_and_boot(pt_gain, rnd_gain)
    st["pt_gain_pp"] = float(np.mean(list(pt_gain.values())) * 100.0)
    st["rnd_gain_pp"] = float(np.mean(list(rnd_gain.values())) * 100.0)
    st["wtl"] = _wtl(pt_gain, rnd_gain)
    return st


def _dry_run() -> int:
    print("[dry-run] verifying U0/U1/U2/U3 covs, zero Self-E leak, external EEGMMIDB ref, param budget <=292k, identity init & I_adapt...", flush=True)
    sess_records, _ = _load_bnci_sessions(subjects=(1, 2))
    c_tcal, c_tmi, c_emi, st_meta = _estimate_session_covs(sess_records, (8.0, 30.0), ())
    c_ext, rms_ext, st_ext = _compute_external_eegmmidb_ref((8.0, 30.0), (), max_runs=4)
    assert st_ext["min_eig_shrunk"] > 0.0 and st_ext["cond_shrunk"] < 1e4
    print(f"  [ext-ref] EEGMMIDB-22ch ({st_ext['n_ext_runs']} runs) cond={st_ext['cond_shrunk']:.2f} min_eig={st_ext['min_eig_shrunk']:.3e} PASS")
    for sid, sd_map in st_meta.items():
        for tag, sd in sd_map.items():
            assert sd["min_eig_shrunk"] > 0.0 and sd["cond_shrunk"] < 1e4
            print(f"  [U-cov] {sid} {tag:24s} raw={sd['cond_raw']:.1e} -> shrunk={sd['cond_shrunk']:.1f} PASS")

    # Zero Self-E leakage check: corrupt Self E waveforms by +9999.0 and verify U1/U2 matrices change by 0.0
    sess_corrupt = []
    for sid, sess, b_eog, mi_runs in sess_records:
        if sess == "E":
            mi_c = [(fs, eeg + 9999.0, eog, tr, ys) for fs, eeg, eog, tr, ys in mi_runs]
            sess_corrupt.append((sid, sess, b_eog, mi_c))
        else:
            sess_corrupt.append((sid, sess, b_eog, mi_runs))
    c_tcal2, c_tmi2, _, _ = _estimate_session_covs(sess_corrupt, (8.0, 30.0), ())
    for s in c_tcal:
        assert float(np.max(np.abs(c_tcal[s] - c_tcal2[s]))) == 0.0
        assert float(np.max(np.abs(c_tmi[s] - c_tmi2[s]))) == 0.0
    print("  [zero-SelfE-leak] U1 & U2 covariance diff under +9999 Self-E corruption = 0.0 PASS")

    # Parameter budget check on REAL 29M hidden_size=448, K=4 (MUST be <= 292,000 = 1% of 29M!)
    p_a0 = 448 * 4 + 4
    p_a1 = sum(p.numel() for p in SubjectAffineLNHead(448, 4).parameters())
    p_a2in = sum(p.numel() for p in InputChannelAdapter(22).parameters()) + p_a0
    p_a2r8 = sum(p.numel() for p in LowRankAttentiveProbe(448, 4).parameters())
    for name, cnt in (("A0", p_a0), ("A1", p_a1), ("A2_input", p_a2in), ("A2_readout_r8", p_a2r8)):
        assert cnt <= MAX_ADAPTER_PARAMS, f"{name} exceeds 1% budget: {cnt} > {MAX_ADAPTER_PARAMS}"
    print(f"  [budget<=292k] A0={p_a0} A1={p_a1} A2_in={p_a2in} A2_r8={p_a2r8} ({p_a2r8/29e6*100:.2f}%) PASS")

    # Step-0 identity + gradient isolation check
    torch.manual_seed(0)
    cfg = EEGModelConfig(
        hidden_size=64, num_hidden_layers=12, num_attention_heads=4, intermediate_size=128,
        patch_len=128, stem_type="linear", layer_types=tuple(["t", "s"] * 6),
        use_spd=False, use_legendre=False, use_query_unification=False,
    )
    trunk = _disable_sparse(EEGNeoBERT(cfg).eval())
    for pr in trunk.parameters():
        pr.requires_grad_(False)
    m_ext_s = _spd_powm(c_ext, 0.5)
    pa, ca, va, _, _, _, _ = _build_aligned_bnci_patches(sess_records, (8.0, 30.0), (), {s: m_ext_s @ _spd_powm(c_tcal[s], -0.5) for s in c_tcal})
    xp, xc, xv = torch.from_numpy(pa[:4]), torch.from_numpy(ca[:4]), torch.from_numpy(va[:4])
    b, tn, cn, pl = xp.shape
    st0 = trunk(xp.reshape(b, tn * cn, pl), xc.reshape(b, tn * cn, 4), mask=None, valid=xv.reshape(b, tn * cn), grid=(tn, cn))[5]
    vf = xv.reshape(b, tn * cn).float().unsqueeze(-1)
    assert float(((st0 * vf).sum(1) / vf.sum(1).clamp_min(1.0) - SubjectAffineLNHead(64, 4).pool(st0, xv.reshape(b, tn * cn))).abs().max().item()) < 1e-6
    a2 = InputChannelAdapter(22, init_alpha=0.1)
    xa = a2(xp)
    assert float((xp - xa).abs().max().item()) == 0.0
    trunk(xa.reshape(b, tn * cn, pl), xc.reshape(b, tn * cn, 4), mask=None, valid=xv.reshape(b, tn * cn), grid=(tn, cn))[5].pow(2).mean().backward()
    assert a2.w_ch.grad is not None and float(a2.w_ch.grad.abs().max().item()) > 0.0 and all(pr.grad is None for pr in trunk.parameters())
    print("  [identity+grad] A1=0.0, A2_in=0.0, trunk_grad=None PASS")

    # I_adapt test
    ia = _compute_i_adapt({f"A{i}": 0.55 for i in range(9)}, {f"A{i}": 0.45 for i in range(9)}, {f"A{i}": 0.40 for i in range(9)}, {f"A{i}": 0.35 for i in range(9)})
    assert abs(ia["delta_pp"] - 5.0) < 1e-9
    print(f"  [I_adapt] delta={ia['delta_pp']:+.2f}pp PASS")
    print("[dry-run] PASS", flush=True)
    return 0


def _render_md(payload: Dict[str, Any]) -> str:
    lines = [
        "# Stage A Subject Adaptation: Strict Regime U (`U0/U1/U2` + Quarantined `U3`) & Regime L (`I_adapt`)",
        "",
        f"- **Parameter budget**: all adapters strictly `<= {MAX_ADAPTER_PARAMS:,}` (`<= 1%` of 29M backbone).",
        "- **External reference**: `U1/U2 align_extref` & `scale` use external `EEGMMIDB-22ch` statistics ONLY (zero cross-subject BNCI leakage).",
        "- **Matched 3-seed Random control**: `random_42/43/44` run through identical adapters to isolate `I_adapt = (PT+adapt − PT) − (Rnd3+adapt − Rnd3)`.",
        "",
    ]
    pc = payload["trainable_params_final"]
    for tn, td in payload["tracks"].items():
        lines += [f"## Track: `{tn}`", "", "### Regime U (`other8_full → Self E`, `Final`, Strict Separation)", "", "| Mode | Strict 0-cal? | Coords | `4cls R0` | `4cls R5b` | `2cls R0` | `2cls R5b` |", "|---|---|---|---:|---:|---:|---:|"]
        for mode, md in td["regime_u"]["final_student"].items():
            for ck, d in md.items():
                lines.append(f"| `{mode}` | `{'YES' if mode == 'U0_strict_zero_cal' else 'NO'}` | `{ck}` | {d['4cls_R0']*100:.2f}% | {d['4cls_R5b']*100:.2f}% | {d['2cls_R0']*100:.2f}% | {d['2cls_R5b']*100:.2f}% |")
        lines += ["", "### Quarantined `U3` Transductive Research Upper Bound (Uses `Self E` — NOT Formal Test!)", "", "| Mode | Coords | `4cls R0` | `4cls R5b` | `2cls R0` | `2cls R5b` |", "|---|---|---:|---:|---:|---:|"]
        for mode, md in td["regime_u3_transductive_upper_bound"]["final_student"].items():
            for ck, d in md.items():
                lines.append(f"| `{mode}` | `{ck}` | {d['4cls_R0']*100:.2f}% | {d['4cls_R5b']*100:.2f}% | {d['2cls_R0']*100:.2f}% | {d['2cls_R5b']*100:.2f}% |")

        lines += ["", "### Regime L: Labeled Subject Adaptation & `I_adapt` Interaction (`Self E`, `Final` vs `Rnd(3)`)", "", "| Task | Budget | Level (`#params`) | `Final` | `Rnd(3)` | `I_adapt` (`CI95`, `p_flip`, `W/T/L`) |", "|---|---|---|---|---|---|"]
        for tk in ("4cls", "2cls"):
            for bg in ("bal_4sh", "bal_16sh", "bal_32sh", "selfT_full"):
                for lv in ("A0_frozen_linear", "A1_subj_affine_ln", "A2_input_ch_adapter", "A2_readout_lowrank_r8"):
                    fin_ba = td["regime_l"]["final_student"][tk][bg][lv]["mean_ba"] * 100.0
                    rnd_ba = td["regime_l_summary"][tk][bg][lv]["rnd_mean_ba"] * 100.0
                    ia_s = "—" if lv == "A0_frozen_linear" else (
                        f"{td['regime_l_summary'][tk][bg][lv]['i_adapt_final']['delta_pp']:+.2f} pp "
                        f"([{td['regime_l_summary'][tk][bg][lv]['i_adapt_final']['ci_low_pp']:+.2f}, {td['regime_l_summary'][tk][bg][lv]['i_adapt_final']['ci_high_pp']:+.2f}], "
                        f"{td['regime_l_summary'][tk][bg][lv]['i_adapt_final']['p_exact_flip']:.4f}, `{td['regime_l_summary'][tk][bg][lv]['i_adapt_final']['wtl']}`)"
                    )
                    lines.append(f"| `{tk}` | `{bg}` | `{lv}` ({pc[tk][lv]}) | {fin_ba:.2f}% | {rnd_ba:.2f}% | {ia_s} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.dry_run:
        return _dry_run()

    t0 = time.perf_counter()
    import yaml
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg, _ = _load_configs()
    hid = int(yaml.safe_load((BUNDLE_DIR / "model_config.yaml").read_text(encoding="utf-8"))["hidden_size"])
    pc_final = {
        tk: {
            "A0_frozen_linear": hid * nc + nc,
            "A1_subj_affine_ln": sum(p.numel() for p in SubjectAffineLNHead(hid, nc).parameters()),
            "A2_input_ch_adapter": sum(p.numel() for p in InputChannelAdapter(22).parameters()) + hid * nc + nc,
            "A2_readout_lowrank_r8": sum(p.numel() for p in LowRankAttentiveProbe(hid, nc).parameters()),
        }
        for tk, nc in (("4cls", 4), ("2cls", 2))
    }
    for tk, d in pc_final.items():
        for lv, cnt in d.items():
            assert cnt <= MAX_ADAPTER_PARAMS, f"{tk}/{lv} exceeds budget: {cnt}"

    sess_records, _ = _load_bnci_sessions()
    payload: Dict[str, Any] = {
        "schema": "neobrainbert-stage-a-subject-adaptation/2",
        "align_shrink": ALIGN_SHRINK,
        "max_adapter_params": MAX_ADAPTER_PARAMS,
        "trainable_params_final": pc_final,
        "tracks": {},
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)

    for tname, bp, nt in (("B3_mi_8_30", (8.0, 30.0), ()), ("B0_native", (0.5, 45.0), (50.0, 60.0))):
        c_tcal, c_tmi, c_emi, c_meta = _estimate_session_covs(sess_records, bp, nt)
        c_ext, rms_ext, st_ext = _compute_external_eegmmidb_ref(bp, nt, max_runs=0)
        m_ext_s = _spd_powm(c_ext, 0.5)
        uniq_s = sorted(c_tcal.keys())

        p0, c0, v0, y, subjs, sess_arr, ch_names, _ = _build_bnci_track_inputs(sess_records, bandpass=bp, notches=nt)

        def _scale_mat(cov_s: np.ndarray) -> np.ndarray:
            return np.diag(rms_ext / np.sqrt(np.maximum(np.diag(cov_s), 1e-12)))

        u_inputs = {
            "U0_strict_zero_cal": (p0, c0, v0),
            "U1_cal_runs_T_whiten": _build_aligned_bnci_patches(sess_records, bp, nt, {s: _spd_powm(c_tcal[s], -0.5) for s in uniq_s})[:3],
            "U1_cal_runs_T_scale": _build_aligned_bnci_patches(sess_records, bp, nt, {s: _scale_mat(c_tcal[s]) for s in uniq_s})[:3],
            "U1_cal_runs_T_align_extref": _build_aligned_bnci_patches(sess_records, bp, nt, {s: m_ext_s @ _spd_powm(c_tcal[s], -0.5) for s in uniq_s})[:3],
            "U2_mi_trials_T_whiten": _build_aligned_bnci_patches(sess_records, bp, nt, {s: _spd_powm(c_tmi[s], -0.5) for s in uniq_s})[:3],
            "U2_mi_trials_T_scale": _build_aligned_bnci_patches(sess_records, bp, nt, {s: _scale_mat(c_tmi[s]) for s in uniq_s})[:3],
            "U2_mi_trials_T_align_extref": _build_aligned_bnci_patches(sess_records, bp, nt, {s: m_ext_s @ _spd_powm(c_tmi[s], -0.5) for s in uniq_s})[:3],
        }
        u3_inputs = {
            "U3_transductive_E_whiten": _build_aligned_bnci_patches(sess_records, bp, nt, {s: _spd_powm(c_emi[s], -0.5) for s in uniq_s})[:3],
            "U3_transductive_E_align_extref": _build_aligned_bnci_patches(sess_records, bp, nt, {s: m_ext_s @ _spd_powm(c_emi[s], -0.5) for s in uniq_s})[:3],
        }

        regime_u: Dict[str, Any] = {}
        regime_u3: Dict[str, Any] = {}
        regime_l: Dict[str, Any] = {}
        payload["tracks"][tname] = {
            "ext_eegmmidb_ref_stats": st_ext,
            "cov_stats": c_meta,
            "regime_u": regime_u,
            "regime_u3_transductive_upper_bound": regime_u3,
            "regime_l": regime_l,
        }

        def _eval_u_dict(mod, src_dict):
            out_m: Dict[str, Any] = {}
            for umode, (pp, cc, vv) in src_dict.items():
                ck_list = ("orig_xyz", "zero_xyz") if umode in ("U1_cal_runs_T_whiten", "U2_mi_trials_T_whiten") else ("orig_xyz",)
                out_m[umode] = {}
                for ckind in ck_list:
                    c_use = cc.copy()
                    if ckind == "zero_xyz":
                        c_use[..., :3] = 0.0
                    r0, r5b = _extract_r0_r5b(mod, pp, c_use, vv, ch_names, dev, batch_size=16)
                    res_u = {}
                    for tk, mk, nc in (("4cls", None, 4), ("2cls", y <= 1, 2)):
                        ym = y[mk] if mk is not None else y
                        sm = subjs[mk] if mk is not None else subjs
                        ssm = sess_arr[mk] if mk is not None else sess_arr
                        for rtag, xm in (("R0", r0), ("R5b", r5b)):
                            xm_u = xm[mk] if mk is not None else xm
                            bas = []
                            for s in uniq_s:
                                ot = np.where(sm != s)[0]
                                te = np.where((sm == s) & (ssm == "E"))[0]
                                pr, _, _ = _fit_newton_cg_mps(xm_u[ot], ym[ot], xm_u[te], (1.0,), dev, max_newton=12, max_cg=12, newton_tol=1e-5, n_cls_force=nc)
                                bas.append(float(balanced_accuracy_score(ym[te], pr[0])))
                            res_u[f"{tk}_{rtag}"] = float(np.mean(bas))
                    out_m[umode][ckind] = res_u
            return out_m

        for mname in STAGE_A_MODELS:
            mod = _load_one_29m_model(mname, cfg, dev)
            regime_u[mname] = _eval_u_dict(mod, u_inputs)
            regime_u3[mname] = _eval_u_dict(mod, u3_inputs)

            all_idx = np.arange(len(y), dtype=np.int64)
            toks_all, vals_all = _extract_mid_tokens_batched(mod, p0, c0, v0, dev, all_idx, batch_size=32)
            vf_all = vals_all.float().unsqueeze(-1)
            pool_all = ((toks_all * vf_all).sum(dim=1) / vf_all.sum(dim=1).clamp_min(1.0)).numpy()
            lm: Dict[str, Any] = {}
            for tk, mk, nc in (("4cls", None, 4), ("2cls", y <= 1, 2)):
                idx_tk = all_idx if mk is None else np.where(mk)[0]
                ym, sm, ssm = y[idx_tk], subjs[idx_tk], sess_arr[idx_tk]
                tok_m, val_m, pl_m = toks_all[idx_tk], vals_all[idx_tk], pool_all[idx_tk]
                # Precompute other8_full raw-scale head anchors per subject for few-shot A2_input
                anchors = {s: _fit_raw_head_anchor(pl_m[np.where(sm != s)[0]], ym[np.where(sm != s)[0]], nc, dev) for s in uniq_s}
                tk_out: Dict[str, Any] = {}
                for btag, sh in (("bal_4sh", 4), ("bal_16sh", 16), ("bal_32sh", 32), ("selfT_full", None)):
                    ps_a0, ps_a1, ps_in, ps_r8 = {}, {}, {}, {}
                    for s in uniq_s:
                        te_i = np.where((sm == s) & (ssm == "E"))[0]
                        st_i = np.where((sm == s) & (ssm == "T"))[0]
                        ot_i = np.where(sm != s)[0]
                        if sh is None:
                            tr_i, sw, tr_in, init_wb = st_i, None, st_i, None
                        else:
                            rng = np.random.default_rng(3000 + sh + int(s[1:]))
                            sel_s = st_i[_stratified_budget_idx(ym[st_i], None, sh * nc, rng)]
                            tr_i = np.concatenate([ot_i, sel_s])
                            n_o, n_s = len(ot_i), len(sel_s)
                            nt = float(n_o + n_s)
                            sw = np.empty(n_o + n_s, dtype=np.float32)
                            sw[:n_o] = (0.5 * nt) / float(n_o)
                            sw[n_o:] = (0.5 * nt) / float(n_s)
                            tr_in, init_wb = sel_s, anchors[s]

                        p_a0, _, _ = _fit_newton_cg_mps(pl_m[tr_i], ym[tr_i], pl_m[te_i], (1.0,), dev, sample_weight=sw, max_newton=12, max_cg=12, newton_tol=1e-5, n_cls_force=nc)
                        ps_a0[s] = float(balanced_accuracy_score(ym[te_i], p_a0[0]))
                        p_a1 = _train_a1_affine(tok_m[tr_i], val_m[tr_i], ym[tr_i], tok_m[te_i], val_m[te_i], nc, dev, sample_weight=sw, epochs=35 if sh is not None else 45, seed=42 + int(s[1:]))
                        ps_a1[s] = float(balanced_accuracy_score(ym[te_i], p_a1))
                        p_r8 = _train_a2_r8(tok_m[tr_i], val_m[tr_i], ym[tr_i], tok_m[te_i], val_m[te_i], nc, dev, sample_weight=sw, epochs=25 if sh is not None else 35, seed=42 + int(s[1:]))
                        ps_r8[s] = float(balanced_accuracy_score(ym[te_i], p_r8))
                        gi_tr, gi_te = idx_tk[tr_in], idx_tk[te_i]
                        p_in = _train_a2_input_adapter(mod, p0[gi_tr], c0[gi_tr], v0[gi_tr], ym[tr_in], p0[gi_te], c0[gi_te], v0[gi_te], nc, dev, init_wb=init_wb, epochs=10 if sh is not None else 12, seed=42 + int(s[1:]))
                        ps_in[s] = float(balanced_accuracy_score(ym[te_i], p_in))
                    tk_out[btag] = {
                        lv: {"mean_ba": float(np.mean(list(d.values()))), "per_subject": d}
                        for lv, d in (
                            ("A0_frozen_linear", ps_a0),
                            ("A1_subj_affine_ln", ps_a1),
                            ("A2_input_ch_adapter", ps_in),
                            ("A2_readout_lowrank_r8", ps_r8),
                        )
                    }
                lm[tk] = tk_out
            regime_l[mname] = lm
            del toks_all, vals_all, pool_all
            _free_model(mod, dev)
            OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            print(f"  [stageA] {tname} {mname:14s} | U0={regime_u[mname]['U0_strict_zero_cal']['orig_xyz']['2cls_R0']*100:.2f} U1e={regime_u[mname]['U1_cal_runs_T_align_extref']['orig_xyz']['2cls_R0']*100:.2f} | L4selfT: A0={lm['4cls']['selfT_full']['A0_frozen_linear']['mean_ba']*100:.2f} A1={lm['4cls']['selfT_full']['A1_subj_affine_ln']['mean_ba']*100:.2f} A2in={lm['4cls']['selfT_full']['A2_input_ch_adapter']['mean_ba']*100:.2f} R8={lm['4cls']['selfT_full']['A2_readout_lowrank_r8']['mean_ba']*100:.2f}", flush=True)

        # Compute matched 3-seed Random I_adapt summary
        rl_sum: Dict[str, Any] = {}
        for tk in ("4cls", "2cls"):
            rl_sum[tk] = {}
            for bg in ("bal_4sh", "bal_16sh", "bal_32sh", "selfT_full"):
                rl_sum[tk][bg] = {}
                rnd_a0 = {s: float(np.mean([regime_l[k][tk][bg]["A0_frozen_linear"]["per_subject"][s] for k in RANDOM_KEYS])) for s in uniq_s}
                for lv in ("A0_frozen_linear", "A1_subj_affine_ln", "A2_input_ch_adapter", "A2_readout_lowrank_r8"):
                    rnd_lv = {s: float(np.mean([regime_l[k][tk][bg][lv]["per_subject"][s] for k in RANDOM_KEYS])) for s in uniq_s}
                    entry: Dict[str, Any] = {"rnd_mean_ba": float(np.mean(list(rnd_lv.values())))}
                    if lv != "A0_frozen_linear":
                        for mk, tag in (("c5", "i_adapt_c5"), ("final_student", "i_adapt_final")):
                            entry[tag] = _compute_i_adapt(
                                regime_l[mk][tk][bg][lv]["per_subject"],
                                regime_l[mk][tk][bg]["A0_frozen_linear"]["per_subject"],
                                rnd_lv, rnd_a0,
                            )
                    rl_sum[tk][bg][lv] = entry

        payload["tracks"][tname] = {
            "ext_eegmmidb_ref_stats": st_ext,
            "cov_stats": c_meta,
            "regime_u": regime_u,
            "regime_u3_transductive_upper_bound": regime_u3,
            "regime_l": regime_l,
            "regime_l_summary": rl_sum,
        }
        del u_inputs, u3_inputs, p0, c0, v0
        gc.collect()
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    payload["elapsed_sec"] = round(time.perf_counter() - t0, 2)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    OUT_MD.write_text(_render_md(payload), encoding="utf-8")
    print(f"[done] saved {OUT_JSON} and {OUT_MD} in {time.perf_counter()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
